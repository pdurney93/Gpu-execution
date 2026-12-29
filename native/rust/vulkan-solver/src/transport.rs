// SPDX-License-Identifier: AGPL-3.0-only
//! Conservative two-stage solute transport. Topology, forcing, dispersion
//! and accepted/trial buffers persist for the whole stationary water interval.
use crate::{Engine, Replay, Result, REPORT};

pub struct Transport {
    engine: Engine,
    n: usize,
    faces: usize,
    base: usize,
    current: usize,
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
        let base = data.len();
        // Accepted and candidate swap by offset, then intermediate, donor
        // factors, oriented face fluxes and per-block signed accounts.
        let size = base + 4 * n + faces + 20 * n.div_ceil(256);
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
        if values.len() != self.n || values.iter().any(|&v| v < 0. || !v.is_finite()) {
            return Err("invalid concentration".into());
        }
        self.initialized = false;
        self.pending = false;
        self.current = 0;
        unsafe {
            self.engine.write_fields(self.base, values)?;
        }
        self.initialized = true;
        Ok(())
    }
    fn params(&self) -> [i32; 32] {
        let mut p = [0; 32];
        p[0] = self.n as i32;
        p[1] = self.faces as i32;
        p[6] = (self.base + self.n * self.current) as i32;
        p[7] = (self.base + self.n * (1 - self.current)) as i32;
        p
    }
    pub fn trial(&mut self, dt: f64, muscl: bool) -> Result<[f64; REPORT]> {
        self.pending = false;
        if !self.initialized || !dt.is_finite() || dt <= 0. {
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
            report[11] = time.wall as f64 * 1e-9;
            report[12] = time.gpu.unwrap_or_default() * 1e-9;
        }
        self.pending = report[1..11].iter().copied().all(f64::is_finite);
        Ok(report)
    }
    pub fn accept(&mut self) -> Result<()> {
        if !self.pending {
            return Err("no valid transport candidate".into());
        }
        self.current = 1 - self.current;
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
