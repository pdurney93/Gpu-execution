// SPDX-License-Identifier: AGPL-3.0-only
//! Transient water table with a finite surface reservoir and switchable
//! river and drain boundaries. This module uses days inside the Darcy solve.
use super::{field, Grid};
use dw_core::{
    kcycle::unconfined::{newton::Newton, Conditions, Controls, Exchange, Model, Storage},
    sparse::SparseBackend,
    Result,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum Boundary {
    /// Positive rates inject water. Separate entries preserve gross pumping.
    Well {
        cell: usize,
        rate_m3_day: f64,
        concentration: f64,
    },
    Drain {
        cell: usize,
        bed_m: f64,
        conductance_m2_day: f64,
    },
    River {
        cell: usize,
        bed_m: f64,
        stage_m: f64,
        conductance_m2_day: f64,
        concentration: f64,
    },
}

impl Boundary {
    fn cell(&self) -> usize {
        match *self {
            Self::Well { cell, .. } | Self::Drain { cell, .. } | Self::River { cell, .. } => cell,
        }
    }

    fn check(&self, n: usize) -> Result<()> {
        let valid = |x: f64| x.is_finite() && x >= 0.;
        let ok = match *self {
            Self::Well {
                rate_m3_day,
                concentration,
                ..
            } => rate_m3_day.is_finite() && valid(concentration),
            Self::Drain {
                bed_m,
                conductance_m2_day,
                ..
            } => bed_m.is_finite() && valid(conductance_m2_day),
            Self::River {
                bed_m,
                stage_m,
                conductance_m2_day,
                concentration,
                ..
            } => {
                bed_m.is_finite()
                    && stage_m.is_finite()
                    && stage_m >= bed_m
                    && valid(conductance_m2_day)
                    && valid(concentration)
            }
        };
        if !ok || self.cell() >= n {
            return Err("invalid well, drain or river".into());
        }
        Ok(())
    }

    /// Rate into the aquifer = source - diagonal * h.
    fn terms(&self, h: f64) -> (f64, f64) {
        match *self {
            Self::Well { rate_m3_day, .. } => (rate_m3_day, 0.),
            Self::Drain {
                bed_m,
                conductance_m2_day: c,
                ..
            } => {
                if h >= bed_m {
                    (c * bed_m, c)
                } else {
                    (0., 0.)
                }
            }
            Self::River {
                bed_m,
                stage_m,
                conductance_m2_day: c,
                ..
            } => {
                if h >= bed_m {
                    (c * stage_m, c)
                } else {
                    (c * (stage_m - bed_m), 0.)
                }
            }
        }
    }

    pub(crate) fn receipt(&self, head: &[f64], dt_days: f64) -> (usize, f64, f64) {
        let cell = self.cell();
        let h = head[cell];
        let (source, d) = self.terms(h);
        let concentration = match *self {
            Self::Well { concentration, .. } | Self::River { concentration, .. } => concentration,
            Self::Drain { .. } => 0.,
        };
        (cell, (source - d * h) * dt_days, concentration)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Aquifer {
    pub bottom_m: Vec<f64>,
    pub top_m: Vec<f64>,
    pub conductivity_m_day: Vec<f64>,
    /// Mobile porosity equals specific yield in the coupled water table.
    pub specific_yield: f64,
    #[serde(default)]
    pub boundaries: Vec<Boundary>,
}

/// An optional direct connection, in addition to any vertical soil flux.
/// External callers supply volumes *before* the new groundwater exchange.
#[derive(Clone, Copy)]
pub struct Contact<'a> {
    pub mask: &'a [bool],
    pub bed_m: &'a [f64],
    pub predictor_m3: &'a [f64],
}

#[derive(Debug, Serialize)]
pub struct Solution {
    pub head_m: Vec<f64>,
    /// Positive values add water to the surface.
    pub to_surface_m3: Vec<f64>,
    /// One entry for every boundary in input order, positive into groundwater.
    pub boundary_m3: Vec<f64>,
    pub active_set_iterations: usize,
    pub newton_iterations: usize,
    pub max_cell_residual_m3: f64,
}

impl Aquifer {
    pub(crate) fn validate(&self, n: usize, head: &[f64]) -> Result<()> {
        field(&self.bottom_m, n, "aquifer bottom", f64::MIN)?;
        field(&self.top_m, n, "aquifer top", f64::MIN)?;
        field(
            &self.conductivity_m_day,
            n,
            "conductivity",
            f64::MIN_POSITIVE,
        )?;
        field(head, n, "previous head", f64::MIN)?;
        if !(0. < self.specific_yield && self.specific_yield <= 1.)
            || (0..n).any(|i| {
                self.top_m[i] - self.bottom_m[i] < Controls::default().min_saturated_thickness
            })
        {
            return Err("invalid aquifer thickness or specific yield".into());
        }
        for b in &self.boundaries {
            b.check(n)?;
        }
        Ok(())
    }

    pub(crate) fn inventory(&self, i: usize, h: f64, area: f64) -> f64 {
        self.specific_yield * (h.clamp(self.bottom_m[i], self.top_m[i]) - self.bottom_m[i]) * area
    }

    /// Rebuild every active-set equation from the same accepted initial head.
    /// A drained surface can supply at most the predictor volume. A wet
    /// surface ends at the new hydraulic head. No trial updates caller state.
    pub fn solve(
        &self,
        grid: Grid,
        dt_s: f64,
        previous: &[f64],
        recharge_m3: &[f64],
        contact: Option<Contact<'_>>,
        device: &mut dyn SparseBackend,
    ) -> Result<Solution> {
        let n = grid.cells()?;
        self.validate(n, previous)?;
        field(recharge_m3, n, "integrated recharge", f64::MIN)?;
        let area = grid.area();
        let dt = dt_s / 86400.;
        if !dt.is_finite() || dt <= 0. || !(area * dt).is_normal() {
            return Err("invalid groundwater timestep".into());
        }
        if let Some(c) = contact {
            if c.mask.len() != n {
                return Err("invalid contact mask".into());
            }
            field(c.bed_m, n, "surface bed", f64::MIN)?;
            field(c.predictor_m3, n, "surface predictor", 0.)?;
        }
        let controls = Controls {
            hclose: 1e-10,
            ..Default::default()
        };
        let conditions = Conditions {
            storage: Some(Storage {
                sy: self.specific_yield,
                ss: 0.,
                dt,
            }),
            ghb: None,
        };
        let mut model = Model {
            shape: [grid.rows, grid.cols],
            dx: grid.dx_m,
            active: vec![1; n],
            fixed: vec![0; n],
            values: vec![0.; n],
            conductivity: self.conductivity_m_day.clone(),
            bottom: self.bottom_m.clone(),
            top: self.top_m.clone(),
            recharge: vec![0.; n],
            initial_head: previous.to_vec(),
        };
        let mut guess = previous.to_vec();
        let mut newton_iterations = 0;
        for active_set_iterations in 1..=32 {
            let mut conductance = vec![0.; n];
            let mut stage = vec![0.; n];
            for (r, volume) in model.recharge.iter_mut().zip(recharge_m3) {
                *r = volume / (area * dt);
            }
            for b in &self.boundaries {
                let i = b.cell();
                let (source, d) = b.terms(guess[i]);
                if d == 0. {
                    model.recharge[i] += source / area;
                } else {
                    conductance[i] += d;
                    stage[i] += source;
                }
            }
            for i in 0..n {
                if let Some(c) = contact.filter(|c| c.mask[i]) {
                    let remaining = self.specific_yield * area * (c.bed_m[i] - guess[i]).max(0.);
                    // Do not attempt a dry solve when the available supply
                    // reaches the contact storage. Its diagonal can vanish
                    // at the top before the outer active-set switch occurs.
                    if guess[i] >= c.bed_m[i] || c.predictor_m3[i] >= remaining {
                        conductance[i] += area / dt;
                        stage[i] += (area * c.bed_m[i] + c.predictor_m3[i]) / dt;
                    } else {
                        model.recharge[i] += c.predictor_m3[i] / (area * dt);
                    }
                }
                if conductance[i] > 0. {
                    stage[i] /= conductance[i];
                }
            }
            let exchange = conductance.iter().any(|&v| v > 0.).then_some(Exchange {
                conductance: &conductance,
                stage: &stage,
            });
            let solved = model
                .solve_newton(
                    &controls,
                    Newton::default(),
                    conditions,
                    exchange,
                    Some(&guess),
                    device,
                )?
                .solution;
            newton_iterations += solved.outer_iterations;
            let head = solved.head;
            let switched = self.boundaries.iter().any(|b| {
                let i = b.cell();
                b.terms(guess[i]).1 != b.terms(head[i]).1
            }) || contact.is_some_and(|c| {
                (0..n).any(|i| c.mask[i] && (guess[i] >= c.bed_m[i]) != (head[i] >= c.bed_m[i]))
            });
            if switched {
                guess = head;
                continue;
            }
            let mut to_surface_m3 = vec![0.; n];
            if let Some(c) = contact {
                for i in 0..n {
                    if c.mask[i] {
                        to_surface_m3[i] =
                            area * (head[i] - c.bed_m[i]).max(0.) - c.predictor_m3[i];
                    }
                }
            }
            let boundary_m3 = self
                .boundaries
                .iter()
                .map(|b| b.receipt(&head, dt).1)
                .collect();
            return Ok(Solution {
                head_m: head,
                to_surface_m3,
                boundary_m3,
                active_set_iterations,
                newton_iterations,
                max_cell_residual_m3: solved.balance.max_cell_residual * dt,
            });
        }
        Err("surface, drain or river active set did not converge".into())
    }
}
