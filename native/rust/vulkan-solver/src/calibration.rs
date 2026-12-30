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
    pub fn channel_partial_count(&self) -> usize {
        if let Some(schedule) = &self.model.schedule {
            let count = if schedule.wave { 9 } else { 4 };
            count * schedule.reaches * schedule.steps.len()
        } else {
            0
        }
    }

    /// Bind (exchange_h, exchange_upstream, outlet_h, outlet_upstream)
    /// in chronological, routed order for the most recent primal run.
    /// A kinematic schedule appends exchange and outlet slopes with
    /// respect to both prior discharges, then an inlet update flag.
    pub fn bind_channels(&mut self, partials: &[f64]) -> Result<()> {
        self.channels_bound = false;
        let data = self
            .model
            .sensitivity
            .as_ref()
            .filter(|s| s.linearized)
            .ok_or("prepare with DW_VK_LINEARIZE=1")?;
        let schedule = self.model.schedule.as_ref().ok_or("no schedule")?;
        let reaches = schedule.reaches;
        if !self.ready
            || reaches == 0
            || partials.len() != self.channel_partial_count()
            || partials.iter().any(|x| !x.is_finite())
        {
            return Err("expected finite channel partials for every accepted reach".into());
        }
        let width = if schedule.wave { 9 } else { 4 };
        let mut frame = Vec::with_capacity(
            crate::streams::derivative_width(schedule.wave) * reaches * self.steps(),
        );
        for step in partials.chunks_exact(width * reaches) {
            for row in step.chunks_exact(width) {
                frame.extend_from_slice(&row[..4]);
                frame.extend([0., 0.]);
            }
            if schedule.wave {
                for row in step.chunks_exact(width) {
                    if row[8] != 0. && row[8] != 1. {
                        return Err("invalid channel inlet update flag".into());
                    }
                    frame.extend_from_slice(&row[4..]);
                    frame.extend([0., 0.]);
                }
            }
        }
        // SAFETY: Model reserves derivative_width doubles per reach and step.
        unsafe {
            self.engine
                .write_fields(data.history + data.output_len, &frame)?;
        }
        self.channels_bound = true;
        Ok(())
    }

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

impl Plan {
    /// Whether this plan has one time-independent log parameter field.
    pub fn has_shared_series(&self) -> bool {
        matches!(&self.model.sensitivity,Some(s) if s.shared_k)
    }

    /// Rerun the sensitivity sweeps on the last accepted forward trajectory.
    /// The physical inputs and harmonic resistances cannot change here.
    /// Returns the weighted losses in chronological order.
    pub fn differentiate(
        &mut self,
        log_direction: &[f64],
        observations: &[Observation<'_>],
    ) -> Result<Vec<f64>> {
        self.differentiate_logged(log_direction, observations, &mut std::io::sink())
    }

    /// As differentiate, with the true residual and iteration log for each sweep.
    pub fn differentiate_logged(
        &mut self,
        log_direction: &[f64],
        observations: &[Observation<'_>],
        log: &mut impl std::io::Write,
    ) -> Result<Vec<f64>> {
        let n = self.rows();
        if !self.ready || observations.len() != self.steps() {
            return Err("expected one observation per accepted endpoint".into());
        }
        let data = self
            .model
            .sensitivity
            .as_mut()
            .ok_or("plan has no sensitivities")?;
        if !data.shared_k {
            return Err("expected a shared log diffusivity series".into());
        }
        // Validate everything, even omitted directions in reverse-only mode,
        // before changing the host copy or any resident field.
        fn check(values: &[f64], n: usize, optional: bool) -> Result<()> {
            if (values.len() != n && !(optional && values.is_empty()))
                || !values.iter().copied().all(f64::is_finite)
            {
                return Err("invalid sensitivity plane".into());
            }
            Ok(())
        }
        check(log_direction, n, true)?;
        for obs in observations {
            check(obs.source_direction, n, true)?;
            check(obs.target, n, false)?;
            check(obs.inverse_sigma, n, false)?;
        }

        fn install(dst: &mut [f64], src: &[f64]) {
            if src.is_empty() {
                dst.fill(0.);
            } else {
                dst.copy_from_slice(src);
            }
        }
        let payload = &mut data.input[3 * n..];
        let mut slots = payload.chunks_exact_mut(n);
        if !data.gradient_only {
            install(slots.next().unwrap(), log_direction);
        }
        for obs in observations {
            if !data.gradient_only {
                install(slots.next().unwrap(), obs.source_direction);
            }
            install(slots.next().unwrap(), obs.target);
            install(slots.next().unwrap(), obs.inverse_sigma);
        }
        debug_assert_eq!(slots.len(), 0);
        // SAFETY: the shared series decoder checked all offsets and proved
        // one request per step. The upload excludes the resistance prefix,
        // stored trajectory, output planes and reverse rolling workspace.
        self.ready = false;
        self.transfer_failed = true;
        unsafe {
            self.engine.write_fields(data.base + 3 * n, payload)?;
        }
        self.transfer_failed = false;
        // The recorded seed stage reinstalls archived field values and active
        // branch derivatives. A steady endpoint disconnects the adjacent step.
        let losses = unsafe {
            crate::sensitivity::run(
                &self.engine,
                &self.graph,
                &self.model,
                self.completed - 1,
                None,
                log,
            )?
        };
        self.ready = true;
        Ok(losses)
    }
}

impl Plan {
    // Save the physical inputs, schedule and its accepted history, and
    // routed partials. Neither the Krylov work arrays nor the previous
    // right hand side participate in a later linearization.
    fn linear_fields(&self) -> Result<[(usize, usize); 3]> {
        let m = &self.model;
        let data = m.sensitivity.as_ref().ok_or("linearized plan required")?;
        if !data.linearized {
            return Err("linearized plan required".into());
        }
        let schedule = m.schedule.as_ref().ok_or("schedule required")?;
        if self.transfer_failed || !self.ready || (schedule.reaches != 0 && !self.channels_bound) {
            return Err("expected a completed linearization".into());
        }
        let channels = data.history + data.output_len;
        // With one period, history aliases the live head plane before
        // the scratch vectors. Longer histories follow the forcing.
        let inputs = if self.steps() == 1 {
            schedule.history + m.rows
        } else {
            m.input.len()
        };
        // On a steady directed plane h0 carries the compensated remainder.
        // Its derivative replay needs both parts of the accepted heads.
        let extra = if self.engine.head_pair {
            (m.levels[0][19] as usize, m.rows)
        } else {
            (channels, m.doubles - channels)
        };
        Ok([
            (0, inputs),
            (schedule.upload, data.base - schedule.upload),
            extra,
        ])
    }

    /// Retain the current accepted trajectory across compatible rebinds.
    pub fn checkpoint_linearized(&mut self) -> Result<(usize, usize)> {
        let fields = self.linear_fields()?;
        let slot = self.checkpoints.save(&mut self.engine, &fields)?;
        let mut bytes = 0;
        for (_, n) in fields {
            bytes += 8 * n;
        }
        Ok((slot, bytes))
    }

    pub fn release_linearized(&mut self, slot: usize) -> Result<()> {
        self.checkpoints.release(slot)
    }

    /// Evaluate a saved Jacobian without replacing the public forward result.
    pub fn solve_checkpoint(
        &mut self,
        slot: usize,
        rhs: &[f64],
        transpose: bool,
        log: &mut impl std::io::Write,
    ) -> Result<Vec<f64>> {
        self.checkpoints.require(slot)?;
        let fields = self.linear_fields()?;
        let current = self.checkpoints.save(&mut self.engine, &fields)?;
        self.transfer_failed = true;
        self.ready = false;
        self.checkpoints.restore(&self.engine, slot, &fields)?;
        self.transfer_failed = false;
        self.ready = true;
        let result = self.solve_linearized(rhs, transpose, log);
        let failed = self.transfer_failed;
        self.transfer_failed = true;
        self.ready = false;
        self.checkpoints.restore(&self.engine, current, &fields)?;
        self.checkpoints.release(current)?;
        self.transfer_failed = failed;
        self.ready = !failed;
        result
    }

    /// Apply the inverse physical Jacobian or its transpose to chronological
    /// free-row forcing. Only the chosen sweep runs. The primal history is
    /// unchanged, including at steady-to-transient transitions.
    pub fn solve_linearized(
        &mut self,
        rhs: &[f64],
        transpose: bool,
        log: &mut impl std::io::Write,
    ) -> Result<Vec<f64>> {
        let data = self
            .model
            .sensitivity
            .as_ref()
            .filter(|s| s.linearized)
            .ok_or("prepare with DW_VK_LINEARIZE=1")?;
        if !self.channels_bound && self.model.schedule.as_ref().is_some_and(|s| s.reaches > 0) {
            return Err("bind channel partials after every forward solve".into());
        }
        if !self.ready || rhs.len() != data.output_len || !rhs.iter().copied().all(f64::is_finite) {
            return Err("expected finite forcing for each accepted endpoint".into());
        }
        self.ready = false;
        self.transfer_failed = true;
        // SAFETY: the decoder allocated exactly one in-place plane per step.
        // All transfers occur between fenced submissions with exclusive access.
        unsafe {
            self.engine.write_fields(data.history, rhs)?;
            self.transfer_failed = false;
            crate::sensitivity::run(
                &self.engine,
                &self.graph,
                &self.model,
                self.completed - 1,
                Some(transpose),
                log,
            )?;
            let values = self.engine.read(data.history, data.output_len)?;
            self.ready = true;
            Ok(values)
        }
    }
}
