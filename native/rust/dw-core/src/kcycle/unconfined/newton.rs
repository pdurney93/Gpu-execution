// SPDX-License-Identifier: AGPL-3.0-only
//! Semismooth Newton with exact physical storage, a sparse flow Jacobian,
//! Armijo backtracking and independent water balance at every accepted head.
use super::{
    neighbours, valid_head, Conditions, Controls, Exchange, Field, Forcing, Model, Result, Solution,
};
use crate::sparse::{self, SparseBackend};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NewtonError {
    /// Model, geometry, control or physical-balance validation failed.
    Model(String),
    /// The sparse backend rejected the solve or failed during execution.
    Backend(String),
    /// A backend returned a correction that cannot be used safely.
    InvalidCorrection(String),
    /// Newton's own line search failed to make nonlinear progress.
    LineSearchStalled,
    /// Newton's own nonlinear iteration budget was exhausted.
    IterationLimit,
}

impl NewtonError {
    /// Only these variants originate inside Newton's nonlinear control flow
    /// and can justify trying a different contact equation. Sparse failures,
    /// including identical message text, are never recoverable here.
    pub fn recoverable_contact(&self) -> bool {
        matches!(self, Self::LineSearchStalled | Self::IterationLimit)
    }

    pub fn into_message(self) -> String {
        match self {
            Self::Model(message)
            | Self::Backend(message)
            | Self::InvalidCorrection(message) => message,
            Self::LineSearchStalled => "Newton line search stalled".into(),
            Self::IterationLimit => {
                "Newton iteration limit reached before physical acceptance".into()
            }
        }
    }
}

impl std::fmt::Display for NewtonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(message)
            | Self::Backend(message)
            | Self::InvalidCorrection(message) => f.write_str(message),
            Self::LineSearchStalled => f.write_str("Newton line search stalled"),
            Self::IterationLimit => {
                f.write_str("Newton iteration limit reached before physical acceptance")
            }
        }
    }
}

impl std::error::Error for NewtonError {}

#[derive(Clone, Copy)]
pub struct Newton {
    pub max_iterations: usize,
    pub max_backtracks: usize,
    pub min_step_length: f64,
    pub armijo_coefficient: f64,
    pub max_head_change: f64,
    pub residual_rms_tolerance: f64,
    pub head_equivalent_rms_tolerance: f64,
    pub linear: sparse::Controls,
    pub inexact_forcing_enabled: bool,
    pub forcing_eta_initial: f64,
    pub forcing_eta_min: f64,
    pub forcing_eta_max: f64,
    pub forcing_eta_power: f64,
    pub forcing_safeguard_backtracks: usize,
    pub forcing_final_tighten_ratio: f64,
}

impl Default for Newton {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            max_backtracks: 10,
            min_step_length: 2_f64.powi(-10),
            armijo_coefficient: 1e-4,
            max_head_change: 5.,
            residual_rms_tolerance: 1e-6,
            head_equivalent_rms_tolerance: 1e-4,
            linear: sparse::Controls {
                relative_tolerance: 1e-5,
                absolute_tolerance: 1e-10,
                maximum_iterations: 60,
                restart: 20,
            },
            inexact_forcing_enabled: true,
            forcing_eta_initial: 0.1,
            forcing_eta_min: 1e-7,
            forcing_eta_max: 0.5,
            forcing_eta_power: 1.,
            forcing_safeguard_backtracks: 3,
            forcing_final_tighten_ratio: 100.,
        }
    }
}

impl Newton {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_iterations > 0
                && self.linear.maximum_iterations > 0
                && self.linear.restart > 0
                && (0.0..1.).contains(&self.linear.relative_tolerance)
                && self.linear.absolute_tolerance >= 0.
                && self.linear.absolute_tolerance.is_finite()
                && [
                    self.residual_rms_tolerance,
                    self.head_equivalent_rms_tolerance,
                    self.max_head_change,
                    self.min_step_length,
                    self.armijo_coefficient,
                    self.forcing_eta_power,
                    self.forcing_final_tighten_ratio
                ]
                .iter()
                .all(|v| *v > 0. && v.is_finite())
                && self.min_step_length <= 1.
                && self.armijo_coefficient < 1.
                && 0. < self.forcing_eta_min
                && self.forcing_eta_min <= self.forcing_eta_initial
                && self.forcing_eta_initial <= self.forcing_eta_max
                && self.forcing_eta_max < 1.,
            "invalid Newton controls"
        );
        Ok(())
    }

    fn krylov(&self, residual: f64, before: Option<f64>, backtracks: usize) -> sparse::Controls {
        let mut c = self.linear;
        if self.inexact_forcing_enabled {
            let ratio = before.map_or(1., |old| residual / old);
            let mut eta = self.forcing_eta_initial * ratio.powf(self.forcing_eta_power);
            if backtracks > self.forcing_safeguard_backtracks {
                eta *= 0.5;
            }
            if residual <= self.residual_rms_tolerance * self.forcing_final_tighten_ratio {
                eta = self.forcing_eta_min;
            }
            c.relative_tolerance = eta.clamp(self.forcing_eta_min, self.forcing_eta_max);
        }
        // A small RHS can still fail a component or head criterion. Do not
        // accept a zero correction solely on an absolute Krylov tolerance.
        c.absolute_tolerance = c.absolute_tolerance.min(0.1 * residual);
        c
    }
}

pub struct NewtonResult {
    pub solution: Solution,
    pub backtracks: usize,
}

struct Jacobian {
    offsets: Vec<i32>,
    columns: Vec<i32>,
    values: Field,
    rhs: Field,
}

impl Model {
    fn jacobian(&self, h: &[f64], c: &Controls, forcing: Forcing<'_>) -> Jacobian {
        let n = h.len();
        let area = self.dx * self.dx;
        let t = self.transmissivity(h, c);
        let slope = |i: usize| {
            if h[i] - self.bottom[i] > c.min_saturated_thickness && h[i] < self.top[i] {
                self.conductivity[i]
            } else {
                0.
            }
        };
        let mut j = Jacobian {
            offsets: Vec::with_capacity(n + 1),
            columns: Vec::with_capacity(5 * n),
            values: Vec::with_capacity(5 * n),
            rhs: vec![0.; n],
        };
        for i in 0..n {
            j.offsets.push(j.values.len() as i32);
            if self.active[i] == 0 || self.fixed[i] != 0 {
                j.columns.push(i as i32);
                j.values.push(1.);
                continue;
            }
            let mut f = -self.recharge[i] * area;
            let mut d = 0.;
            let dt = slope(i);
            if let Some(g) = forcing.conditions.ghb.filter(|g| g.factor[i] > 0.) {
                let diff = h[i] - g.stage[i];
                f += g.factor[i] * t[i] * diff;
                d += g.factor[i] * (t[i] + dt * diff);
            }
            if let Some(e) = forcing.exchange {
                f += e.conductance[i] * (h[i] - e.stage[i]);
                d += e.conductance[i];
            }
            for k in neighbours(i, self.shape[1], n) {
                if self.active[k] == 0 {
                    continue;
                }
                // Harmonic face C = 2/(1/Ti+1/Tk). Its partial with respect
                // to Ti is (C/Ti)^2 / 2, including a fixed-head neighbour.
                let face = 2. / (1. / t[i] + 1. / t[k]);
                let diff = h[i] - h[k];
                f += face * diff;
                d += face + 0.5 * (face / t[i]).powi(2) * dt * diff;
                if self.fixed[k] == 0 {
                    j.columns.push(k as i32);
                    j.values
                        .push(-face + 0.5 * (face / t[k]).powi(2) * slope(k) * diff);
                }
            }
            if let Some(s) = forcing.conditions.storage {
                let (bot, top) = (self.bottom[i], self.top[i]);
                let (sy, ss) = s.change(h[i], self.initial_head[i], bot, top, false);
                f += (sy + ss) * area / s.dt;
                // The generalized derivative uses the inward side at a
                // storage contact when the local imbalance drives rewetting.
                d += s.coefficient(h[i], h[i], bot, top, -f, false) * area / s.dt;
            }
            j.columns.push(i as i32);
            j.values.push(d);
            j.rhs[i] = -f;
        }
        j.offsets.push(j.values.len() as i32);
        j
    }

    /// Backwards-compatible string-error entry point for existing callers.
    /// Contact recovery should use solve_newton_typed so backend failures
    /// retain their provenance.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_newton(
        &self,
        c: &Controls,
        options: Newton,
        conditions: Conditions<'_>,
        exchange: Option<Exchange<'_>>,
        guess: Option<&[f64]>,
        backend: &mut dyn SparseBackend,
    ) -> Result<NewtonResult> {
        self.solve_newton_typed(c, options, conditions, exchange, guess, backend)
            .map_err(NewtonError::into_message)
    }

    /// A warm guess may change after a boundary switch. The storage history
    /// always comes from the original model.initial_head.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_newton_typed(
        &self,
        c: &Controls,
        options: Newton,
        conditions: Conditions<'_>,
        exchange: Option<Exchange<'_>>,
        guess: Option<&[f64]>,
        backend: &mut dyn SparseBackend,
    ) -> std::result::Result<NewtonResult, NewtonError> {
        options.validate().map_err(NewtonError::Model)?;
        if c.confined {
            return Err(NewtonError::Model("Newton requires unconfined flow".into()));
        }
        let forcing = Forcing {
            conditions,
            exchange,
        };
        let components = self.validate(c, forcing).map_err(NewtonError::Model)?;
        let n = self.active.len();
        if n > i32::MAX as usize / 5 {
            return Err(NewtonError::Model(
                "2D Newton CSR exceeds int32 range".into(),
            ));
        }
        let mut h = guess.unwrap_or(&self.initial_head).to_vec();
        if h.len() != n {
            return Err(NewtonError::Model(
                "wrong Newton initial guess length".into(),
            ));
        }
        for i in 0..n {
            if self.active[i] == 0 {
                h[i] = 0.;
            } else if self.fixed[i] != 0 {
                h[i] = self.values[i];
            }
            if !valid_head(h[i]) {
                return Err(NewtonError::Model("invalid Newton initial guess".into()));
            }
        }
        let mut balance = self
            .balance(&h, c, &components, forcing)
            .map_err(NewtonError::Model)?;
        let mut before = None;
        let (mut backtracks, mut previous_backtracks, mut cycles) = (0, 0, 0);
        let mut max_change = 0.;
        let initial = vec![0.; n];
        let mut trial = vec![0.; n];
        for iteration in 0..=options.max_iterations {
            if balance.accepted(c)
                && balance.residual_rms <= options.residual_rms_tolerance
                && balance.max_head_residual <= options.head_equivalent_rms_tolerance
            {
                return Ok(NewtonResult {
                    solution: Solution {
                        head: h,
                        balance,
                        outer_iterations: iteration,
                        cycles,
                        band_solves: 0,
                        max_change,
                    },
                    backtracks,
                });
            }
            if iteration == options.max_iterations {
                break;
            }
            let jac = self.jacobian(&h, c, forcing);
            let system = sparse::System {
                offsets: &jac.offsets,
                columns: &jac.columns,
                values: &jac.values,
                rhs: &jac.rhs,
                initial: &initial,
            };
            let linear = options.krylov(balance.residual_rms, before, previous_backtracks);
            let result = backend
                .solve_sparse(system, linear)
                .map_err(NewtonError::Backend)?;
            if result.x.len() != n
                || !result.x.iter().all(|v| v.is_finite())
                || result.iterations > linear.maximum_iterations
            {
                return Err(NewtonError::InvalidCorrection(
                    "invalid Newton correction".into(),
                ));
            }
            cycles += result.iterations;
            let peak = result.x.iter().fold(0_f64, |p, x| p.max(x.abs()));
            if peak <= 0. {
                return Err(NewtonError::InvalidCorrection(
                    "zero Newton step before physical acceptance".into(),
                ));
            }
            let mut length = (options.max_head_change / peak).min(1.);
            let mut accepted = false;
            for attempt in 0..=options.max_backtracks {
                for i in 0..n {
                    trial[i] = if self.active[i] != 0 && self.fixed[i] == 0 {
                        h[i] + length * result.x[i]
                    } else {
                        h[i]
                    };
                }
                if let Ok(check) = self.balance(&trial, c, &components, forcing) {
                    if check.residual_rms
                        <= balance.residual_rms * (1. - options.armijo_coefficient * length)
                    {
                        before = Some(balance.residual_rms);
                        balance = check;
                        previous_backtracks = attempt;
                        backtracks += attempt;
                        max_change = length * peak;
                        std::mem::swap(&mut h, &mut trial);
                        accepted = true;
                        break;
                    }
                }
                length *= 0.5;
                if length < options.min_step_length {
                    break;
                }
            }
            if !accepted {
                return Err(NewtonError::LineSearchStalled);
            }
        }
        Err(NewtonError::IterationLimit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kcycle::unconfined::{GeneralHead, Storage};

    #[test]
    fn directional_derivative_of_harmonic_flux_and_storage() {
        let model = Model {
            shape: [2, 3],
            dx: 2.,
            active: vec![1, 1, 1, 1, 0, 1],
            fixed: vec![1, 0, 0, 0, 0, 0],
            values: vec![2.; 6],
            conductivity: vec![1., 1.1, 1.7, 2.3, 1., 0.4],
            bottom: vec![0.; 6],
            top: vec![3.; 6],
            recharge: vec![0.01; 6],
            initial_head: vec![1.9; 6],
        };
        let h = [2., 1.2, 0.07, 3.5, 0., 2.2];
        let v = [0., -0.2, 0.1, 0.7, 0., -0.4];
        let c = Controls::default();
        let ghb = GeneralHead {
            stage: vec![1.5; 6],
            factor: vec![0., 2., 0., 0., 0., 0.],
        };
        let f = Forcing {
            conditions: Conditions {
                storage: Some(Storage {
                    dt: 0.8,
                    sy: 0.2,
                    ss: 0.02,
                }),
                ghb: Some(&ghb),
            },
            exchange: Some(Exchange {
                conductance: &[0., 0., 0., 0.5, 0., 0.1],
                stage: &[1.; 6],
            }),
        };
        let j = model.jacobian(&h, &c, f);
        let evaluate = |eps: f64| {
            model
                .jacobian(
                    &std::array::from_fn::<_, 6, _>(|i| h[i] + eps * v[i]),
                    &c,
                    f,
                )
                .rhs
        };
        let (plus, minus) = (evaluate(1e-6), evaluate(-1e-6));
        for i in [1, 2, 3, 5] {
            let exact = (j.offsets[i] as usize..j.offsets[i + 1] as usize)
                .map(|k| j.values[k] * v[j.columns[k] as usize])
                .sum::<f64>();
            let finite_difference = -(plus[i] - minus[i]) / 2e-6;
            assert!((exact - finite_difference).abs() < 1e-8, "cell {i}: exact {exact:e}, finite difference {finite_difference:e}");
        }
        let result = model
            .solve_newton(
                &c,
                Newton::default(),
                f.conditions,
                f.exchange,
                Some(&h),
                &mut sparse::Cpu,
            )
            .unwrap();
        assert!(result.solution.balance.accepted(&c));
        assert_eq!(result.solution.head[0], 2.);
    }

    #[test]
    fn backend_error_text_cannot_become_contact_recovery() {
        for message in [
            "missing or singular CSR diagonal",
            "Newton line search stalled",
            "Newton iteration limit reached before physical acceptance",
        ] {
            let error = NewtonError::Backend(message.into());
            assert!(!error.recoverable_contact());
            assert_eq!(error.into_message(), message);
        }
        assert!(NewtonError::LineSearchStalled.recoverable_contact());
        assert!(NewtonError::IterationLimit.recoverable_contact());
        assert!(!NewtonError::InvalidCorrection("bad".into()).recoverable_contact());
    }
}
