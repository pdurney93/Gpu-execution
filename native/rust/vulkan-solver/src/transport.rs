// SPDX-License-Identifier: AGPL-3.0-only
//! SSPRK2 and backward Euler solute transport. Topology, forcing, dispersion
//! and accepted/trial buffers persist for the whole water interval.
use crate::{Engine, Equation, KrylovGraph, Replay, Result, Stats, REPORT};

/// Fully implicit heat reconstruction and its Newton and Krylov budgets.
#[derive(Copy, Clone)]
pub struct HeatLimiter {
    pub restart: usize,
    pub updates: usize,
    pub strongest: bool,
}

enum Physics {
    Stationary,
    Transient(usize),
    Heat(usize),
    Limited(HeatLimiter),
}

pub struct Transport {
    heat: bool,
    limiter: Option<HeatLimiter>,
    trials: [Vec<Replay>; 2],
    uniform: bool,
    engine: Engine,
    n: usize,
    faces: usize,
    base: usize,
    current: usize,
    mass: usize,
    stage_width: usize,
    staged: bool,
    implicit_only: bool,
    fixed: bool,
    linear: Option<KrylovGraph>,
    assembly: Option<Replay>,
    backups: crate::engine::Checkpoints,
    pending: bool,
    initialized: bool,
    commands: [Option<Replay>; 3],
    recorded: [Option<(f64, bool, bool, bool)>; 2],
    normal_peak: Option<f64>,
}

impl Transport {
    pub fn prepare(
        n: usize,
        faces: usize,
        terms: usize,
        ids: &[i32],
        data: &[f64],
        pci: &str,
    ) -> Result<Self> {
        Self::build(n, faces, terms, ids, data, pci, Physics::Stationary)
    }

    pub fn prepare_transient(
        n: usize,
        faces: usize,
        terms: usize,
        ids: &[i32],
        data: &[f64],
        pci: &str,
        restart: usize,
    ) -> Result<Self> {
        Self::build(n, faces, terms, ids, data, pci, Physics::Transient(restart))
    }

    pub fn prepare_heat(
        n: usize,
        faces: usize,
        terms: usize,
        ids: &[i32],
        data: &[f64],
        pci: &str,
        restart: usize,
    ) -> Result<Self> {
        Self::build(n, faces, terms, ids, data, pci, Physics::Heat(restart))
    }

    pub fn prepare_tvd(
        n: usize,
        faces: usize,
        terms: usize,
        ids: &[i32],
        data: &[f64],
        pci: &str,
        controls: HeatLimiter,
    ) -> Result<Self> {
        if controls.updates == 0 {
            return Err("positive Newton budget required".into());
        }
        Self::build(n, faces, terms, ids, data, pci, Physics::Limited(controls))
    }

    fn build(
        n: usize,
        faces: usize,
        terms: usize,
        ids: &[i32],
        data: &[f64],
        pci: &str,
        settings: Physics,
    ) -> Result<Self> {
        let limiter = match settings {
            Physics::Limited(options) => Some(options),
            _ => None,
        };
        let heat = limiter.is_some() || matches!(settings, Physics::Heat(_));
        let transient = !matches!(settings, Physics::Stationary);
        let restart = match settings {
            Physics::Stationary => 0,
            Physics::Limited(options) => options.restart,
            Physics::Transient(r) | Physics::Heat(r) => r,
        };
        if !(1..=16_000_000).contains(&n)
            || !(n..=6 * n).contains(&faces)
            || terms > i32::MAX as usize
            || ids.len() != 12 * n + 4 * faces + 1 + terms
            || data.len()
                != (if heat {
                    9 * n + faces
                } else {
                    10 * n + 3 * faces + terms
                })
            || (heat && restart == 0)
            || !data.iter().copied().all(f64::is_finite)
            || data[..2 * n].iter().any(|&x| x < 0.)
            || !data[..n].iter().any(|&x| x > 0.)
            || data[4 * n..7 * n].iter().any(|&x| x <= 0.)
        {
            return Err("invalid transport fields".into());
        }
        let side = 12 * n;
        let pointers = side + 3 * faces;
        let offsets = &ids[pointers..=pointers + faces];
        if ids[..6 * n].iter().any(|&f| f < 0 || f as usize >= faces)
            || ids[6 * n..side].iter().any(|&i| i < -1 || i >= n as i32)
            || ids[side..pointers]
                .as_chunks::<3>()
                .0
                .iter()
                .any(|&[l, r, a]| {
                    l < -1 || r < -1 || l >= n as i32 || r >= n as i32 || !(0..3).contains(&a)
                })
            || offsets[0] != 0
            || offsets[faces] != terms as i32
            || offsets.windows(2).any(|p| p[0] > p[1])
            || ids[pointers + faces + 1..]
                .iter()
                .any(|&i| i < 0 || i >= n as i32)
        {
            return Err("invalid transport connectivity".into());
        }
        if heat {
            // Each open thermal face has one coefficient per adjacent cell.
            // Never allow a malformed stencil to write the next face.
            for (face, span) in offsets.windows(2).enumerate() {
                if span[0] == span[1] {
                    continue;
                }
                let cells = &ids[side + 3 * face..side + 3 * face + 2];
                let columns = &ids[pointers + faces + 1 + span[0] as usize
                    ..pointers + faces + 1 + span[1] as usize];
                if !cells
                    .iter()
                    .copied()
                    .filter(|&i| i >= 0)
                    .eq(columns.iter().copied())
                {
                    return Err("invalid heat face connectivity".into());
                }
            }
        }
        // Bind both water and dispersion stages in one contiguous upload.
        // The two endpoint fields replace the stationary dispersion block.
        let stage_width = n + faces + terms;
        let base = if heat {
            // Static material and face data, thermal controls and rates,
            // then the end water, harmonic offsets and CSR coefficients.
            16 * n + 6 * faces + terms + 32
        } else if transient {
            10 * n + 2 * faces + 2 * stage_width
        } else {
            data.len()
        };
        // Accepted and candidate swap by offset, then intermediate, donor
        // factors, oriented face fluxes and per-block signed accounts.
        let fields = base + 4 * n + faces;
        // Three mass slots mirror the concentration slots.
        let (mass, size) = if transient {
            let mass = fields + 24 * n.div_ceil(256);
            (mass, mass + 3 * n)
        } else {
            (0, fields + 20 * n.div_ceil(256))
        };
        let linear = if restart > 0 {
            Some((n, restart))
        } else {
            None
        };
        let size = if restart > 0 {
            size + 1 + 5 * n + 9 * n.div_ceil(256) + if limiter.is_some() { 3 * faces } else { 0 }
        } else {
            size
        };
        // SAFETY: all offsets and indirect reads checked above. No command
        // uses more than the maximum of the face and cell counts.
        let engine = unsafe {
            let engine = Engine::explicit(
                pci,
                if limiter.is_some() {
                    "tvd_"
                } else if heat {
                    "ht_"
                } else {
                    "tr_"
                },
                size,
                ids,
                faces,
                linear,
                None,
            )?;
            engine.write_fields(0, data)?;
            engine
        };
        let mut plan = Self {
            heat,
            limiter,
            trials: [Vec::new(), Vec::new()],
            uniform: false,
            engine,
            n,
            faces,
            base,
            current: 0,
            mass,
            stage_width,
            staged: false,
            implicit_only: false,
            fixed: false,
            linear: None,
            assembly: None,
            backups: crate::engine::Checkpoints::default(),
            pending: false,
            initialized: false,
            commands: [None, None, None],
            recorded: [None, None],
            normal_peak: None,
        };
        if restart > 0 {
            let mut p = plan.params();
            p[29] = restart as i32;
            plan.linear =
                Some(unsafe { KrylovGraph::record(&plan.engine, Equation::Scalar(p), restart)? });
        }
        Ok(plan)
    }

    pub fn device(&self) -> &str {
        &self.engine.c.name
    }
    pub fn pipeline_seconds(&self) -> f64 {
        self.engine.pipeline_s
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.engine.c.committed()
    }
    pub fn reset(&mut self, values: &[f64]) -> Result<()> {
        let count = if self.mass == 0 || self.heat {
            self.n
        } else {
            2 * self.n
        };
        if values.len() != count
            || values
                .iter()
                .any(|&v| (!self.heat && v < 0.) || !v.is_finite())
        {
            return Err("invalid concentration".into());
        }
        self.normal_peak = None;
        self.initialized = false;
        self.pending = false;
        self.current = 0;
        unsafe {
            self.engine.write_fields(self.base, &values[..self.n])?;
            if self.heat {
                self.engine.write_fields(self.mass, &vec![0.; self.n])?;
            } else if self.mass != 0 {
                self.engine.write_fields(self.mass, &values[self.n..])?;
            }
            self.staged = false;
        }
        self.initialized = true;
        Ok(())
    }
    /// Retain a reference dispersion operator for fully wet intervals.
    /// The initial frame contains offset and CSR coefficients, followed
    /// by two positive stage multipliers and the exact end water volumes.
    /// Later frames need only the multipliers and end water. The reference
    /// fits in the unused start-water range and start stencil storage.
    pub fn proportional(&mut self, data: &[f64], bind: bool) -> Result<()> {
        self.pending = false;
        self.staged = false;
        let prefix = if bind { self.stage_width - self.n } else { 0 };
        if self.heat
            || self.mass == 0
            || self.n < 2
            || !self.initialized
            || data.len() != prefix + self.n + 2
            || !data.iter().copied().all(f64::is_finite)
            || data[prefix..].iter().any(|&v| v <= 0.)
        {
            return Err("invalid proportional dispersion fields".into());
        }
        let peak = if bind {
            data[..prefix]
                .iter()
                .copied()
                .map(f64::abs)
                .fold(0., f64::max)
        } else {
            self.normal_peak
                .ok_or("bind the reference dispersion stencil first")?
        };
        if !(peak * data[prefix].max(data[prefix + 1])).is_finite() {
            return Err("dispersion scaling overflow".into());
        }
        self.normal_peak = None;
        // SAFETY: n >= 2 leaves two doubles before the end-volume plane.
        // The concentration, mass and tentative fields follow both stages.
        unsafe {
            self.engine
                .write_fields(self.base - self.stage_width - 2 - prefix, data)?;
        }
        self.normal_peak = Some(peak);
        self.fixed = false;
        self.implicit_only = false;
        self.staged = true;
        Ok(())
    }

    pub fn stage(&mut self, data: &[f64]) -> Result<()> {
        self.normal_peak = None;
        self.pending = false;
        self.staged = false;
        let n = self.n;
        let dispersion = 10 * n + 2 * self.faces;
        let width = self.stage_width;
        if self.heat
            || self.mass == 0
            || !self.initialized
            || data.len() != 2 * width
            || data.iter().any(|v| !v.is_finite())
            || data[..n]
                .iter()
                .zip(&data[width..])
                .any(|(&a, &b)| a < 0. || b < 0.)
        {
            return Err("invalid transient stage or wet/dry transition".into());
        }
        self.fixed = false;
        self.implicit_only = false;
        for i in 0..n {
            if (data[i] == 0.) != (data[width + i] == 0.) {
                self.implicit_only = true;
                if self.linear.is_none() {
                    return Err("wet/dry transition requires an implicit plan".into());
                }
            }
        }
        // The active coefficients may change on a retry. Never overwrite
        // either accepted state plane while binding a new candidate.
        unsafe {
            self.engine.write_fields(dispersion, data)?;
        }
        self.staged = true;
        Ok(())
    }

    /// Backward Euler only needs the final water and dispersion planes.
    pub fn endpoint(&mut self, data: &[f64], fixed: bool) -> Result<()> {
        self.normal_peak = None;
        self.pending = false;
        self.staged = false;
        if self.heat
            || self.linear.is_none()
            || !self.initialized
            || data.len() != self.stage_width
            || data.iter().any(|v| !v.is_finite())
            || data[..self.n].iter().any(|&x| x < 0.)
        {
            return Err("invalid implicit endpoint".into());
        }
        unsafe {
            self.engine
                .write_fields(self.base - self.stage_width, data)?;
        }
        self.fixed = fixed;
        self.implicit_only = true;
        self.staged = true;
        Ok(())
    }

    pub fn forcing(&mut self, data: &[f64]) -> Result<()> {
        self.pending = false;
        self.staged = false;
        if self.heat
            || self.mass == 0
            || data.len() != 3 * self.n + 2 * self.faces
            || data.iter().any(|x| !x.is_finite())
            || data[..self.n].iter().any(|&x| x < 0.)
        {
            return Err("invalid interval forcing".into());
        }
        unsafe {
            self.engine.write_fields(self.n, &data[..3 * self.n])?;
            self.engine.write_fields(10 * self.n, &data[3 * self.n..])?;
        }
        Ok(())
    }

    pub fn inventory(&self) -> Result<Vec<f64>> {
        if !self.initialized || self.mass == 0 {
            return Err("no transient inventory".into());
        }
        unsafe { self.engine.read(self.mass + self.n * self.current, self.n) }
    }

    pub fn checkpoint(&mut self) -> Result<usize> {
        if !self.initialized || self.mass == 0 {
            return Err("no transient inventory".into());
        }
        let fields = self.inventory_fields();
        self.backups.save(&mut self.engine, &fields)
    }

    fn inventory_fields(&self) -> [(usize, usize); 2] {
        let offset = self.n * self.current;
        [(self.base + offset, self.n), (self.mass + offset, self.n)]
    }

    pub fn restore(&mut self, slot: usize, release: bool) -> Result<()> {
        if release {
            self.backups.release(slot)?;
        } else {
            self.backups
                .restore(&self.engine, slot, &self.inventory_fields())?;
            self.pending = false;
            self.staged = false;
            self.normal_peak = None;
        }
        Ok(())
    }

    fn params(&self) -> [i32; 32] {
        let mut p = [0; 32];
        p[0] = self.n as i32;
        p[1] = self.faces as i32;
        if self.mass != 0 {
            p[2] = (self.mass - self.base) as i32;
            p[11] = (self.base - self.stage_width) as i32;
            p[10] = p[11] + p[0];
            if self.normal_peak.is_some() {
                p[26] = (self.base - 2 * self.stage_width + self.n - 2) as i32;
            }
            p[16] = if self.heat {
                (9 * self.n + self.faces + 32) as i32
            } else {
                (10 * self.n) as i32
            };
            p[17] = (12 * self.n + 3 * self.faces) as i32;
            p[18] = (12 * self.n) as i32;
            if self.mass + 3 * self.n < self.engine.buffer_bytes[0] / 8 {
                p[20] = (self.mass + 3 * self.n) as i32;
                p[19] = p[20] + 1;
                p[21] = p[19] + p[0];
                p[22] = p[21] + p[0];
                p[23] = p[22] + p[0];
                p[24] = p[23] + p[0];
                p[25] = p[24] + p[0];
            }
        }
        if self.limiter.is_some() {
            p[28] = p[25] + 9 * self.n.div_ceil(256) as i32;
        }
        p[6] = (self.base + self.n * self.current) as i32;
        p[7] = (self.base + self.n * (1 - self.current)) as i32;
        p
    }
    pub fn trial(&mut self, dt: f64, muscl: bool) -> Result<[f64; REPORT]> {
        if self.heat || self.implicit_only {
            return Err("wet/dry transition requires backward Euler".into());
        }
        self.evaluate(dt, muscl, false)
    }

    pub fn heat_step(&mut self, fields: &[f64], budget: usize) -> Result<[f64; REPORT]> {
        self.pending = false;
        self.staged = false;
        self.uniform = fields.len() == 32;
        if !self.heat || !(self.uniform || fields.len() == 4 + 4 * self.faces + 7 * self.n) {
            return Err("invalid thermal forcing size".into());
        }
        let controls = if self.uniform {
            &fields[28..]
        } else {
            &fields[..4]
        };
        if controls[0] <= 0.
            || controls[1..].iter().any(|&x| x < 0.)
            || controls.iter().any(|x| !x.is_finite())
        {
            return Err("invalid heat step".into());
        }
        let offset = if self.uniform { 0 } else { 28 };
        unsafe {
            self.engine
                .write_fields(9 * self.n + self.faces + offset, fields)?;
        }
        self.staged = true;
        let result = self.implicit(1., 1.0e-11, 1.0e-11, budget);
        self.staged = false;
        result
    }

    pub fn implicit(
        &mut self,
        dt: f64,
        rtol: f64,
        atol: f64,
        budget: usize,
    ) -> Result<[f64; REPORT]> {
        self.pending = false;
        if !self.initialized
            || !self.staged
            || !dt.is_finite()
            || dt <= 0.
            || !rtol.is_finite()
            || !atol.is_finite()
            || rtol < 0.
            || atol < 0.
            || budget == 0
        {
            return Err("invalid implicit transport controls".into());
        }
        let linear = self.linear.as_ref().ok_or("implicit plan required")?;
        let mut p = self.params();
        for (i, value) in [(4, dt), (12, rtol), (14, atol)] {
            p[i] = value.to_bits() as i32;
            p[i + 1] = (value.to_bits() >> 32) as i32;
        }
        p[3] = i32::from(self.uniform);
        p[9] = i32::try_from(budget)?;
        p[31] = if self.heat { 2 } else { 1 };
        let mut stats = Stats::default();
        let start = std::time::Instant::now();
        let mut updates = 0;
        let mut iterations = 0.;
        // SAFETY: assembly and the matrix action use the same checked DIS
        // and CSR arrays. No trial writes an accepted inventory slot.
        unsafe {
            let mut cmd = match &self.assembly {
                Some(old) => self.engine.rerecord(old)?,
                None => self.engine.record()?,
            };
            if self.heat {
                cmd.launch("ht_bulk", p, p[0]);
                cmd.launch("ht_faces", p, p[1]);
                cmd.launch("ht_assemble", p, p[0]);
            } else {
                if self.normal_peak.is_some() {
                    cmd.launch("tr_scale", p, p[1]);
                }
                cmd.launch("tr_assemble", p, p[0]);
            }
            if let Some(options) = self.limiter {
                p[27] = i32::from(options.strongest);
                p[31] = 3;
                cmd.launch("tvd_limit", p, p[1]);
                cmd.launch("tvd_defect", Self::trial_params(p), p[0]);
            } else {
                cmd.launch("fv_residual", p, p[0]);
            }
            cmd.launch("fv_norm", p, 256);
            self.assembly = Some(cmd.finish(true)?);
            stats.run(&self.engine, self.assembly.as_ref().unwrap())?;
            if self.heat && stats.report[19] != 0. {
                return Ok(stats.report);
            }
            if let Some(options) = self.limiter {
                let goal = 1.0e-11_f64 * stats.report[1].max(1.);
                while stats.report[1] > goal {
                    let norm = stats.report[1];
                    if updates >= options.updates {
                        return Err(format!(
                            "TVD heat solve failed after {updates} updates, residual {norm} W"
                        )
                        .into());
                    }
                    stats.solve_recorded(&self.engine, linear, None, budget)?;
                    iterations += stats.report[7];
                    if stats.report[1] > stats.report[2] {
                        return Err(format!(
                            "TVD heat linear solve failed, residual {} W",
                            stats.report[1]
                        )
                        .into());
                    }
                    let mut factor = 1.0_f64;
                    let trials = &mut self.trials[self.current];
                    for backtrack in 0..12 {
                        if trials.len() == backtrack {
                            let mut trial = self.engine.record()?;
                            p[4] = factor.to_bits() as i32;
                            p[5] = (factor.to_bits() >> 32) as i32;
                            p[31] = 4;
                            trial.launch("tvd_trial", p, p[0]);
                            trial.launch("tvd_limit", p, p[1]);
                            trial.launch("tvd_defect", Self::trial_params(p), p[0]);
                            trial.launch("fv_norm", p, 256);
                            trials.push(trial.finish(true)?);
                        }
                        stats.run(&self.engine, &trials[backtrack])?;
                        if stats.report[1] <= goal
                            || stats.report[1] < norm * (1. - 1.0e-4_f64 * factor)
                        {
                            break;
                        }
                        if backtrack == 11 {
                            return Err(
                                format!("TVD heat line search failed, residual {norm} W").into()
                            );
                        }
                        factor *= 0.5;
                    }
                    updates += 1;
                }
                stats.report[2] = goal;
            } else if stats.report[1] > stats.report[2] {
                stats.solve_recorded(&self.engine, linear, None, budget)?;
                iterations = stats.report[7];
            }
        }
        let mut report = self.evaluate(dt, false, true)?;
        if self.engine.c.profile {
            eprintln!(
                "scalar dispatches={} submissions={} gpu_ns={} kernels_ns={:?}",
                stats.dispatches, stats.submits, stats.gpu_ns, stats.kernels
            );
        }
        report[11] = start.elapsed().as_secs_f64();
        report[12] += stats.gpu_ns * 1e-9;
        report[15] = iterations;
        report[18] = updates as f64;
        report[16] = stats.report[1];
        report[17] = stats.report[2];
        self.pending &= report[16] <= report[17];
        Ok(report)
    }

    // The trial increment lives in the third inventory slot. The Newton
    // direction is preserved across all backtracking evaluations.
    fn trial_params(mut p: crate::model::Params) -> crate::model::Params {
        p[23] = p[2] + p[6].max(p[7]) + p[0];
        p
    }

    fn evaluate(&mut self, dt: f64, muscl: bool, implicit: bool) -> Result<[f64; REPORT]> {
        self.pending = false;
        if !self.initialized || (self.mass != 0 && !self.staged) || !dt.is_finite() || dt <= 0. {
            return Err("invalid transport step".into());
        }
        let mut p = self.params();
        p[4] = dt.to_bits() as i32;
        p[5] = (dt.to_bits() >> 32) as i32;
        p[8] = i32::from(muscl);
        p[27] = i32::from(implicit);
        let mut report = [0.; REPORT];
        // SAFETY: all accesses use prepare's validated layout. Submissions
        // are fenced before changing a recording or exposing an endpoint.
        unsafe {
            let slot = self.current;
            if self.recorded[slot] != Some((dt, muscl, implicit, self.normal_peak.is_some())) {
                self.recorded[slot] = None;
                let mut cmd = match &self.commands[slot] {
                    Some(old) => self.engine.rerecord(old)?,
                    None => self.engine.record()?,
                };
                if self.heat {
                    cmd.launch("ht_budget", p, p[0]);
                    cmd.launch("ht_report", p, 256);
                } else {
                    for stage in i32::from(implicit)..2 {
                        p[3] = stage;
                        cmd.launch("tr_flux", p, p[1]);
                        if !implicit {
                            cmd.launch("tr_limit", p, p[0]);
                        }
                        cmd.launch("tr_update", p, p[0]);
                    }
                    cmd.launch("tr_report", p, 256);
                }
                let replay = cmd.finish(true)?;
                self.commands[slot] = Some(replay);
                self.recorded[slot] = Some((dt, muscl, implicit, self.normal_peak.is_some()));
            }
            let replay = self.commands[slot]
                .as_ref()
                .ok_or("missing transport replay")?;
            let time = self.engine.run(replay, &mut report)?;
            if self.heat {
                report[7..].fill(0.);
            } else {
                report[13] = report[11];
                report[14] = report[12];
            }
            report[11] = time.wall as f64 * 1e-9;
            report[12] = time.gpu.unwrap_or_default() * 1e-9;
        }
        self.pending = report[1..11].iter().copied().all(f64::is_finite)
            && (self.mass == 0 || (report[13].is_finite() && report[14].is_finite()));
        Ok(report)
    }
    pub fn accept(&mut self) -> Result<()> {
        if !self.pending {
            return Err("no valid transport candidate".into());
        }
        self.current = 1 - self.current;
        self.staged = self.fixed;
        self.pending = false;
        Ok(())
    }
    pub fn field(&self) -> Result<Vec<f64>> {
        if !self.initialized {
            return Err("transport requires reset".into());
        }
        unsafe { self.engine.read(self.base + self.n * self.current, self.n) }
    }
    pub fn sample(&mut self, cells: &[f64]) -> Result<Vec<f64>> {
        if self.heat
            || !self.initialized
            || cells.len() > self.n
            || cells
                .iter()
                .any(|&i| !i.is_finite() || i.fract() != 0. || i < 0. || i >= self.n as f64)
        {
            return Err("invalid sample rows".into());
        }
        let mut p = self.params();
        p[9] = cells.len() as i32;
        // Donor factors and face fluxes are dead between trials.
        unsafe {
            self.engine.write_fields(self.base + 3 * self.n, cells)?;
            let mut cmd = match &self.commands[2] {
                Some(old) => self.engine.rerecord(old)?,
                None => self.engine.record()?,
            };
            cmd.launch("tr_sample", p, p[9]);
            let replay = cmd.finish(false)?;
            self.engine.run(&replay, &mut [0.; REPORT])?;
            self.commands[2] = Some(replay);
            self.engine.read(self.base + 4 * self.n, cells.len())
        }
    }
}
