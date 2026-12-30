// SPDX-License-Identifier: AGPL-3.0-only
//! Conservative two-stage solute transport. Topology, forcing, dispersion
//! and accepted/trial buffers persist for the whole water interval.
use crate::{Engine, Replay, Result, REPORT};

pub struct Transport {
    engine: Engine,
    n: usize,
    faces: usize,
    base: usize,
    current: usize,
    mass: usize,
    stage_width: usize,
    staged: bool,
    backups: Vec<(ash::vk::Buffer, bool)>,
    pending: bool,
    initialized: bool,
    commands: [Option<Replay>; 3],
    recorded: [Option<(f64, bool)>; 2],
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
        Self::build(n, faces, terms, ids, data, pci, false)
    }

    pub fn prepare_transient(
        n: usize,
        faces: usize,
        terms: usize,
        ids: &[i32],
        data: &[f64],
        pci: &str,
    ) -> Result<Self> {
        Self::build(n, faces, terms, ids, data, pci, true)
    }

    fn build(
        n: usize,
        faces: usize,
        terms: usize,
        ids: &[i32],
        data: &[f64],
        pci: &str,
        transient: bool,
    ) -> Result<Self> {
        if !(1..=16_000_000).contains(&n)
            || !(n..=6 * n).contains(&faces)
            || terms > i32::MAX as usize
            || ids.len() != 12 * n + 4 * faces + 1 + terms
            || data.len() != 10 * n + 3 * faces + terms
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
        // Bind both water and dispersion stages in one contiguous upload.
        // The two endpoint fields replace the stationary dispersion block.
        let stage_width = n + faces + terms;
        let base = if transient {
            10 * n + 2 * faces + 2 * stage_width
        } else {
            data.len()
        };
        // Accepted and candidate swap by offset, then intermediate, donor
        // factors, oriented face fluxes and per-block signed accounts.
        let fields = base + 4 * n + faces;
        // Three mass slots mirror the concentration slots.
        let (mass, size) = if transient {
            let mass = fields + 22 * n.div_ceil(256);
            (mass, mass + 3 * n)
        } else {
            (0, fields + 20 * n.div_ceil(256))
        };
        // SAFETY: all offsets and indirect reads checked above. No command
        // uses more than the maximum of the face and cell counts.
        let engine = unsafe {
            let engine = Engine::explicit(pci, "tr_", size, ids, faces)?;
            engine.write_fields(0, data)?;
            engine
        };
        Ok(Self {
            engine,
            n,
            faces,
            base,
            current: 0,
            mass,
            stage_width,
            staged: false,
            backups: Vec::new(),
            pending: false,
            initialized: false,
            commands: [None, None, None],
            recorded: [None, None],
        })
    }

    pub fn device(&self) -> &str {
        &self.engine.c.name
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.engine.c.committed()
    }
    pub fn reset(&mut self, values: &[f64]) -> Result<()> {
        let count = if self.mass == 0 { self.n } else { 2 * self.n };
        if values.len() != count || values.iter().any(|&v| v < 0. || !v.is_finite()) {
            return Err("invalid concentration".into());
        }
        self.initialized = false;
        self.pending = false;
        self.current = 0;
        unsafe {
            self.engine.write_fields(self.base, &values[..self.n])?;
            if self.mass != 0 {
                self.engine.write_fields(self.mass, &values[self.n..])?;
            }
            self.staged = false;
        }
        self.initialized = true;
        Ok(())
    }
    pub fn stage(&mut self, data: &[f64]) -> Result<()> {
        self.pending = false;
        self.staged = false;
        let n = self.n;
        let dispersion = 10 * n + 2 * self.faces;
        let width = self.stage_width;
        if self.mass == 0
            || !self.initialized
            || data.len() != 2 * width
            || data.iter().any(|v| !v.is_finite())
            || data[..n]
                .iter()
                .zip(&data[width..])
                .any(|(&a, &b)| a < 0. || b < 0. || (a == 0.) != (b == 0.))
        {
            return Err("invalid transient stage or wet/dry transition".into());
        }
        // The active coefficients may change on a retry. Never overwrite
        // either accepted state plane while binding a new candidate.
        unsafe {
            self.engine.write_fields(dispersion, data)?;
        }
        self.staged = true;
        Ok(())
    }

    pub fn forcing(&mut self, data: &[f64]) -> Result<()> {
        self.pending = false;
        self.staged = false;
        if self.mass == 0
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
        let mut slot = self.backups.len();
        for (i, (_, used)) in self.backups.iter().enumerate() {
            if !used {
                slot = i;
                break;
            }
        }
        if slot == self.backups.len() {
            let buffer = unsafe { self.engine.c.allocate((16 * self.n) as u64, false)? };
            self.backups.push((buffer, false));
        }
        self.copy_state(slot, false)?;
        self.backups[slot].1 = true;
        Ok(slot)
    }

    fn copy_state(&self, slot: usize, restore: bool) -> Result<()> {
        let offset = self.n * self.current;
        unsafe {
            self.engine.checkpoint_pair(
                self.backups[slot].0,
                [self.base + offset, self.mass + offset],
                self.n,
                restore,
            )
        }
    }

    pub fn restore(&mut self, slot: usize, release: bool) -> Result<()> {
        if !matches!(self.backups.get(slot), Some((_, true))) {
            return Err("invalid inventory checkpoint".into());
        }
        if release {
            self.backups[slot].1 = false;
        } else {
            self.copy_state(slot, true)?;
            self.pending = false;
            self.staged = false;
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
        }
        p[6] = (self.base + self.n * self.current) as i32;
        p[7] = (self.base + self.n * (1 - self.current)) as i32;
        p
    }
    pub fn trial(&mut self, dt: f64, muscl: bool) -> Result<[f64; REPORT]> {
        self.pending = false;
        if !self.initialized || (self.mass != 0 && !self.staged) || !dt.is_finite() || dt <= 0. {
            return Err("invalid transport step".into());
        }
        let mut p = self.params();
        p[4] = dt.to_bits() as i32;
        p[5] = (dt.to_bits() >> 32) as i32;
        p[8] = i32::from(muscl);
        let mut report = [0.; REPORT];
        // SAFETY: all accesses use prepare's validated layout. Submissions
        // are fenced before changing a recording or exposing an endpoint.
        unsafe {
            let slot = self.current;
            if self.recorded[slot] != Some((dt, muscl)) {
                self.recorded[slot] = None;
                let mut cmd = match &self.commands[slot] {
                    Some(old) => self.engine.rerecord(old)?,
                    None => self.engine.record()?,
                };
                for stage in 0..2 {
                    p[3] = stage;
                    cmd.launch("tr_flux", p, p[1]);
                    cmd.launch("tr_limit", p, p[0]);
                    cmd.launch("tr_update", p, p[0]);
                }
                cmd.launch("tr_report", p, 256);
                let replay = cmd.finish(true)?;
                self.commands[slot] = Some(replay);
                self.recorded[slot] = Some((dt, muscl));
            }
            let replay = self.commands[slot]
                .as_ref()
                .ok_or("missing transport replay")?;
            let time = self.engine.run(replay, &mut report)?;
            report[13] = report[11];
            report[11] = time.wall as f64 * 1e-9;
            report[12] = time.gpu.unwrap_or_default() * 1e-9;
        }
        self.pending = report[1..11].iter().copied().all(f64::is_finite)
            && (self.mass == 0 || report[13].is_finite());
        Ok(report)
    }
    pub fn accept(&mut self) -> Result<()> {
        if !self.pending {
            return Err("no valid transport candidate".into());
        }
        self.current = 1 - self.current;
        self.staged = false;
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
        if !self.initialized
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
