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
use std::collections::HashMap;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContactMode {
    Dry,
    SupplyLimited,
    Wet,
}

fn contact_mode(head: f64, bed: f64) -> ContactMode {
    let tolerance = 8. * f64::EPSILON * head.abs().max(bed.abs()).max(1.);
    if (head - bed).abs() <= tolerance {
        ContactMode::SupplyLimited
    } else if head < bed {
        ContactMode::Dry
    } else {
        ContactMode::Wet
    }
}

/// Newton failures for which trying a different contact equation can be
/// meaningful. Backend, sparse-solver, validation and corrupt-result errors
/// deliberately do not belong to this classification. A singular Jacobian is
/// considered separately below, and only with proof of a storage-bound crossing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContactRecovery {
    LineSearchStalled,
    IterationLimit,
    SingularAtStorageCapacity,
}

fn contact_recovery(error: &str) -> Option<ContactRecovery> {
    match error {
        "Newton line search stalled" => Some(ContactRecovery::LineSearchStalled),
        "Newton iteration limit reached before physical acceptance" => {
            Some(ContactRecovery::IterationLimit)
        }
        _ => None,
    }
}

#[derive(Debug, Serialize)]
pub struct Solution {
    pub head_m: Vec<f64>,
    /// Positive values add water to the surface.
    pub to_surface_m3: Vec<f64>,
    /// One entry for every boundary in input order, positive into groundwater.
    pub boundary_m3: Vec<f64>,
    pub groundwater_storage_m3: Vec<f64>,
    pub surface_storage_m3: Vec<f64>,
    pub conservation_error_m3: Vec<f64>,
    pub max_cell_conservation_error_m3: f64,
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
            if c.mask.len() != n || c.bed_m.len() != n || c.predictor_m3.len() != n {
                return Err("invalid contact fields".into());
            }
            field(c.bed_m, n, "surface bed", f64::MIN)?;
            field(c.predictor_m3, n, "surface predictor", 0.)?;
        }
        // Apply a stricter physical closure during Newton than the independent
        // volume ledger requires. The absolute part includes only the resolved
        // roundoff floor of the largest face flux; it is not a physical tolerance
        // increase. The RMS gate must use the same scale or high-conductivity
        // solves can stall at their representation floor after closure passes.
        let head_scale = (0..n)
            .map(|i| {
                previous[i]
                    .abs()
                    .max(self.bottom_m[i].abs())
                    .max(self.top_m[i].abs())
            })
            .fold(1_f64, f64::max);
        let flow_scale = (0..n)
            .map(|i| self.conductivity_m_day[i] * (self.top_m[i] - self.bottom_m[i]))
            .fold(0_f64, f64::max)
            * head_scale;
        let flow_atol = 1e-12 / dt + 32. * f64::EPSILON * flow_scale;
        let flow_rtol = 1e-14;
        let controls = Controls {
            hclose: 1e-10,
            flow_atol,
            flow_rtol,
            ..Default::default()
        };
        let newton = Newton {
            residual_rms_tolerance: flow_atol + flow_rtol * flow_scale,
            head_equivalent_rms_tolerance: controls.hclose,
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
        let mut modes: Vec<_> = (0..n)
            .map(|i| {
                if contact.is_some_and(|c| c.mask[i]) {
                    contact_mode(guess[i], contact.unwrap().bed_m[i])
                } else {
                    ContactMode::Dry
                }
            })
            .collect();
        let contact_cells: Vec<_> = (0..n)
            .filter(|&i| contact.is_some_and(|c| c.mask[i]))
            .collect();
        // A state is global: one stationary cell must not invalidate progress
        // in another cell. Repeating a complete state is permitted while the
        // coupled head is still changing at more than representation scale.
        let mut active_states: HashMap<Vec<u8>, Vec<f64>> = HashMap::new();
        let mut newton_iterations = 0;
        let mut recovery_attempts = 0;
        let mut recovery_context: Option<String> = None;
        for active_set_iterations in 1..=32 {
            let mut state: Vec<_> = modes.iter().map(|mode| *mode as u8).collect();
            state.extend(
                self.boundaries
                    .iter()
                    .map(|b| u8::from(b.terms(guess[b.cell()]).1 > 0.)),
            );
            if let Some(old_guess) = active_states.get(&state) {
                let progressed = (0..n).any(|i| {
                    let scale = guess[i]
                        .abs()
                        .max(old_guess[i].abs())
                        .max(self.bottom_m[i].abs())
                        .max(self.top_m[i].abs())
                        .max(1.);
                    (guess[i] - old_guess[i]).abs() > 32. * f64::EPSILON * scale
                });
                if !progressed {
                    return Err(
                        "surface, drain or river active set cycled without global head progress"
                            .into(),
                    );
                }
            }
            active_states.insert(state, guess.clone());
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
                    match modes[i] {
                        ContactMode::Dry => {
                            model.recharge[i] += c.predictor_m3[i] / (area * dt);
                        }
                        ContactMode::SupplyLimited | ContactMode::Wet => {
                            conductance[i] += area / dt;
                            stage[i] += (area * c.bed_m[i] + c.predictor_m3[i]) / dt;
                        }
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
            let solved = match model.solve_newton(
                &controls,
                newton,
                conditions,
                exchange,
                Some(&guess),
                device,
            ) {
                Ok(result) => result.solution,
                Err(error) => {
                    let recovery = contact_recovery(&error).or_else(|| {
                        if error != "missing or singular CSR diagonal" {
                            return None;
                        }
                        let c = contact?;
                        let crosses_storage_bound = contact_cells.iter().any(|&i| {
                            if modes[i] != ContactMode::Dry {
                                return false;
                            }
                            let available = recharge_m3[i] + c.predictor_m3[i];
                            let upward =
                                self.specific_yield * area * (self.top_m[i] - previous[i]).max(0.);
                            let downward = self.specific_yield
                                * area
                                * (previous[i] - self.bottom_m[i]).max(0.);
                            (available > 0. && available > upward)
                                || (available < 0. && -available > downward)
                        });
                        crosses_storage_bound.then_some(ContactRecovery::SingularAtStorageCapacity)
                    });
                    if recovery.is_none() || contact_cells.is_empty() {
                        return Err(error);
                    }
                    recovery_context.get_or_insert_with(|| error.clone());
                    if recovery_attempts >= 2 * contact_cells.len() {
                        let first = recovery_context.unwrap();
                        return Err(format!(
                            "contact recovery exhausted after {recovery_attempts} cell-specific attempts; first Newton failure: {first}; last Newton failure: {error}"
                        ));
                    }
                    // Change one equation at a time so an unrelated cell is
                    // never used as an implicit retry or error suppressor.
                    let i = contact_cells[recovery_attempts % contact_cells.len()];
                    modes[i] = match modes[i] {
                        ContactMode::Dry => ContactMode::SupplyLimited,
                        ContactMode::SupplyLimited | ContactMode::Wet => ContactMode::Dry,
                    };
                    recovery_attempts += 1;
                    continue;
                }
            };
            newton_iterations += solved.outer_iterations;
            let head = solved.head;
            let boundary_switch = self.boundaries.iter().any(|b| {
                let i = b.cell();
                b.terms(guess[i]).1 != b.terms(head[i]).1
            });
            let mut contact_switch = false;
            if let Some(c) = contact {
                for i in 0..n {
                    if c.mask[i] {
                        let next = contact_mode(head[i], c.bed_m[i]);
                        contact_switch |= next != modes[i];
                        modes[i] = next;
                    }
                }
            }
            if boundary_switch || contact_switch {
                guess = head;
                continue;
            }

            let mut to_surface_m3 = vec![0.; n];
            let mut surface_storage_m3 = vec![0.; n];
            if let Some(c) = contact {
                for i in 0..n {
                    if c.mask[i] {
                        surface_storage_m3[i] = area * (head[i] - c.bed_m[i]).max(0.);
                        to_surface_m3[i] = surface_storage_m3[i] - c.predictor_m3[i];
                    }
                }
            }
            let boundary_m3 = self
                .boundaries
                .iter()
                .map(|b| b.receipt(&head, dt).1)
                .collect::<Vec<_>>();
            let mut external = vec![0.; n];
            for b in &self.boundaries {
                let (i, volume, _) = b.receipt(&head, dt);
                external[i] += volume;
            }
            let mut lateral = vec![0.; n];
            let floor = Controls::default().min_saturated_thickness;
            let transmissivity: Vec<_> = (0..n)
                .map(|i| {
                    self.conductivity_m_day[i]
                        * (head[i] - self.bottom_m[i])
                            .clamp(floor, self.top_m[i] - self.bottom_m[i])
                })
                .collect();
            for i in 0..n {
                for j in [i + 1, i + grid.cols]
                    .into_iter()
                    .enumerate()
                    .filter_map(|(axis, j)| {
                        (j < n && (axis == 1 || i % grid.cols + 1 < grid.cols)).then_some(j)
                    })
                {
                    let weight = 2. / (1. / transmissivity[i] + 1. / transmissivity[j]);
                    let volume = weight * (head[i] - head[j]) * dt;
                    lateral[i] -= volume;
                    lateral[j] += volume;
                }
            }
            let groundwater_storage_m3: Vec<_> =
                (0..n).map(|i| self.inventory(i, head[i], area)).collect();
            let mut conservation_error_m3 = vec![0.; n];
            let mut max_cell_conservation_error_m3 = 0_f64;
            for i in 0..n {
                if !surface_storage_m3[i].is_finite() || surface_storage_m3[i] < 0. {
                    return Err(format!("negative surface water in cell {i}"));
                }
                let groundwater_change =
                    groundwater_storage_m3[i] - self.inventory(i, previous[i], area);
                let surface_change = if contact.is_some_and(|c| c.mask[i]) {
                    to_surface_m3[i]
                } else {
                    0.
                };
                let scale = groundwater_change.abs()
                    + surface_change.abs()
                    + recharge_m3[i].abs()
                    + external[i].abs()
                    + lateral[i].abs();
                let tolerance = 1e-9 * (1. + scale);
                let residual =
                    groundwater_change + surface_change - recharge_m3[i] - external[i] - lateral[i];
                if !residual.is_finite() || residual.abs() > tolerance {
                    return Err(format!(
                        "cell {i} groundwater and surface conservation failed: {residual} m³ (tolerance {tolerance})"
                    ));
                }
                conservation_error_m3[i] = residual;
                max_cell_conservation_error_m3 = max_cell_conservation_error_m3.max(residual.abs());
            }
            return Ok(Solution {
                head_m: head,
                to_surface_m3,
                boundary_m3,
                groundwater_storage_m3,
                surface_storage_m3,
                conservation_error_m3,
                max_cell_conservation_error_m3,
                active_set_iterations,
                newton_iterations,
                max_cell_residual_m3: solved.balance.max_cell_residual * dt,
            });
        }
        Err("surface, drain or river active set did not converge".into())
    }
}
