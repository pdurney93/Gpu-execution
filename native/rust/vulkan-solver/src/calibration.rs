// SPDX-License-Identifier: AGPL-3.0-only
//! One time-invariant log diffusivity, multiple chronological sources and
//! observations. Differentiation is along the accepted local branch.
use crate::{Grid, Period, Plan, Result};

/// Free-row planes for one endpoint of a weighted least-squares experiment.
/// An empty source direction represents zero. Use zero weights to exclude
/// rows from the objective without changing the forward operator.
pub struct Observation<'a> {
    pub source_direction: &'a [f64],
    pub target: &'a [f64],
    pub inverse_sigma: &'a [f64],
}

/// The derivative of an internal harmonic face w.r.t. the free site's log
/// diffusivity is c*c*r, where r is that site's positive half resistance.
/// For prescribed neighbours the other side remains constant.
pub struct Calibration<'a> {
    pub half_resistance: [&'a [f64]; 3],
    pub log_direction: &'a [f64],
    pub observations: &'a [Observation<'a>],
}

impl Grid<'_> {
    /// One recorded forward, chronological tangent and reverse adjoint
    /// sweep. DW_VK_GRADIENT_ONLY=1 omits tangent and per-step outputs.
    pub fn calibration(
        &self,
        periods: &[Period<'_>],
        experiment: &Calibration<'_>,
        restart: usize,
        lines: bool,
        pci: &str,
    ) -> Result<Plan> {
        let data = self.encode_calibration(periods, experiment)?;
        Plan::from_bytes(&data, restart, lines, "auto", pci)
    }

    pub fn encode_calibration(
        &self,
        periods: &[Period<'_>],
        experiment: &Calibration<'_>,
    ) -> Result<Vec<u8>> {
        self.encode_with(periods, crate::Analysis::Calibration(experiment))
    }
}

impl Plan {
    /// Gradient of the sum of half squared weighted errors across all
    /// endpoints. Time accumulation is performed on the device.
    pub fn log_gradient(&mut self) -> Result<Vec<f64>> {
        let s = self
            .model
            .sensitivity
            .as_ref()
            .ok_or("plan has no sensitivities")?;
        if !self.ready || !s.shared_k {
            return Err("no completed shared gradient".into());
        }
        let n = self.rows();
        // SAFETY: the last n entries of a shared series are the gradient,
        // including for the compact reverse-only layout.
        unsafe { self.engine.read(s.history + s.output_len - n, n) }
    }

    /// Retrieve a tangent and a source gradient in free-row order.
    pub fn endpoint_derivatives(&mut self, step: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        let s = self
            .model
            .sensitivity
            .as_ref()
            .ok_or("plan has no sensitivities")?;
        if !self.ready || !s.shared_k || s.gradient_only || step >= self.steps() {
            return Err("no completed derivative pair for this endpoint".into());
        }
        let n = self.rows();
        // SAFETY: the decoder proves one pair per step for the full layout.
        let mut both = unsafe { self.engine.read(s.history + 2 * step * n, 2 * n)? };
        let adjoint = both.split_off(n);
        Ok((both, adjoint))
    }
}
