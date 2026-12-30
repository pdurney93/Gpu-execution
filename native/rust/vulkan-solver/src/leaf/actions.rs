// SPDX-License-Identifier: AGPL-3.0-only
//! Fixed-clock linear actions for the signed FV2 worker. Only the event
//! schedule, sparse samples and requested control planes cross the bus.
use super::*;
use std::collections::BTreeMap;
#[path = "../../../surface-cpu/src/linear/binomial.rs"]
mod binomial;

pub(super) fn workspace(
    ids: &mut Vec<i32>,
    fields: &mut usize,
    p: &mut Params,
    sizes: &[i32],
) -> Result<()> {
    let [steps, samples] = *sizes else {
        return Err("invalid local tape header".into());
    };
    if !(1..=1 << 24).contains(&steps) || !(1..=1 << 20).contains(&samples) {
        return Err("invalid local tape dimensions".into());
    }
    let (n, m, inside) = (p[0] as usize, p[1] as usize, p[2] as usize);
    // The transpose needs the reconstruction weights of both incidences.
    let mut first = vec![-1; inside];
    let mut opposite = vec![-1; m + inside];
    for (i, here) in ids[2 * n + 1..2 * n + 1 + m + inside].iter().enumerate() {
        let face = here.unsigned_abs() as usize - 1;
        if face < inside {
            let j = first[face];
            if j < 0 {
                first[face] = i as i32;
            } else {
                opposite[i] = j;
                opposite[j as usize] = i as i32;
            }
        }
    }
    ids.extend(opposite);
    p[26] = *fields as i32;
    *fields += 43 * n + 21 * m - inside;
    p[27] = *fields as i32;
    p[28] = steps;
    p[29] = samples;
    *fields += steps as usize + 2 * samples as usize;
    Ok(())
}

struct Window {
    stop: usize,
    codes: Vec<usize>,
    first: usize,
}
pub(super) struct Trajectory {
    root: usize,
    regions: Vec<(usize, usize)>,
    history: Checkpoints,
    samples: usize,
    windows: Vec<Window>,
    kinds: Vec<f64>,
    clear: Replay,
    inject: Replay,
    primal: [Replay; 2],
    tangent: [Replay; 2],
    reverse: Replay,
    steps: usize,
    syncs: usize,
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Pass {
    Primal,
    Tangent,
    Reverse,
}
const BATCH: usize = 8;

unsafe fn fixed(engine: &Engine, p: Params, pass: Pass, count: usize) -> Result<Replay> {
    let (n, m) = (p[0], p[1]);
    let mut cmd = engine.record()?;
    for _ in 0..count {
        // Use the original nonlinear kernels. Only clock selection and
        // the response to an inadmissible step change on fixed replay.
        cmd.launch("lf_ad_clock", p, 256);
        cmd.launch("lf_source", p, n);
        cmd.launch("lf_predict", p, n);
        cmd.launch("lf_face", p, m);
        cmd.launch("lf_ad_check", p, 256);
        cmd.launch("lf_donor", p, n);
        if pass != Pass::Primal {
            cmd.launch("lf_ad_raw", p, m);
        }
        cmd.launch("lf_accept", p, m);
        cmd.launch("lf_update", p, n);
        match pass {
            Pass::Tangent => {
                cmd.launch("lf_ad_start", p, n);
                cmd.launch("lf_ad_predict", p, n);
                cmd.launch("lf_ad_face", p, m);
                cmd.launch("lf_ad_limit", p, n);
                cmd.launch("lf_ad_accept", p, m);
                cmd.launch("lf_ad_update", p, n);
            }
            Pass::Reverse => {
                cmd.launch("lf_ad_pull_update", p, n);
                cmd.launch("lf_ad_pull_limit", p, n);
                cmd.launch("lf_ad_pull_face", p, m);
                cmd.launch("lf_ad_pull_predict", p, n);
                cmd.launch("lf_ad_pull_first", p, n);
            }
            Pass::Primal => {}
        }
        cmd.launch("lf_commit", p, n);
    }
    cmd.finish(true)
}

impl Leaf {
    pub fn sample_count(&self) -> usize {
        match &self.trajectory {
            Some(t) => t.samples,
            None => 0,
        }
    }

    fn control_offset(&self, j: usize) -> usize {
        match j {
            0..=2 => 16 + j * self.n,
            3 | 4 => 16 + (j + 8) * self.n,
            5 | 6 => 16 + (j + 15) * self.n,
            _ => 16 + 41 * self.n + 13 * self.m + self.interior,
        }
    }
    fn sample_offset(&self, code: usize) -> usize {
        if code < 7 * self.n {
            16 + code
        } else if code < 7 * self.n + self.m {
            16 + 41 * self.n + 11 * self.m + code - 7 * self.n
        } else {
            16 + 11 * self.n + code - 7 * self.n - self.m
        }
    }
    pub fn trajectory(
        &mut self,
        dt: &[f64],
        sizes: &[i32],
        codes: &[i32],
        mut limit: usize,
    ) -> Result<Vec<f64>> {
        let p = self.params;
        if !self.controls
            || !self.state
            || self.trajectory.is_some()
            || p[27] == 0
            || dt.is_empty()
            || dt.len() != sizes.len()
            || sizes.iter().any(|&s| s <= 0)
            || sizes.iter().map(|&v| v as usize).sum::<usize>() != codes.len()
            || codes.len() > p[29] as usize
            || codes
                .iter()
                .any(|&v| v < 0 || v as usize >= 8 * self.n + self.m)
            || limit == 0
            || limit > p[28] as usize
            || dt.iter().any(invalid_duration)
        {
            return Err("invalid local observation request".into());
        }
        let ext = self.m - self.interior;
        let mut regions = vec![
            (16, 7 * self.n),
            (self.control_offset(3), 2 * self.n),
            (self.control_offset(5), 2 * self.n),
        ];
        if ext > 0 {
            regions.push((self.control_offset(7), ext));
        }
        let root = self.checkpoints.save(&mut self.engine, &regions)?;
        let mut reply = vec![0.; 4 + dt.len() + codes.len()];
        let mut clock = Vec::new();
        let mut windows = Vec::new();
        let mut first = 0;
        for (i, &duration) in dt.iter().enumerate() {
            if limit == 0 {
                return Err("local step limit exceeded".into());
            }
            let init = if i == 0 {
                &self.initial
            } else {
                &self.continuation
            };
            let row = self.interval(
                init,
                duration,
                limit,
                false,
                false,
                0,
                false,
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Survey::default(),
            )?;
            let count = row[1] as usize;
            limit -= count;
            reply[0] += row[1];
            reply[1] += row[2];
            reply[2] += row[7];
            let next = first + sizes[i] as usize;
            let mut offsets = Vec::new();
            let mut addresses = Vec::new();
            for &v in &codes[first..next] {
                offsets.push(self.sample_offset(v as usize));
                addresses.push(v as usize);
            }
            let at = 4 + dt.len() + first;
            reply[at..at + offsets.len()].copy_from_slice(&self.engine.gather(&offsets)?);
            clock.extend(unsafe { self.engine.read(p[27] as usize, count)? });
            windows.push(Window {
                stop: clock.len(),
                codes: addresses,
                first,
            });
            reply[4 + i] = clock.len() as f64;
            first = next;
        }
        if clock.iter().any(invalid_duration) || reply.iter().any(invalid) {
            return Err("invalid signed-grid trajectory".into());
        }
        let e = &self.engine;
        unsafe {
            e.write_fields(p[27] as usize, &clock)?;
            let mut clear = e.record()?;
            clear.launch("lf_ad_clear", p, p[0]);
            let mut inject = e.record()?;
            inject.launch("lf_ad_seed", p, p[29]);
            let t = Trajectory {
                root,
                regions,
                history: Checkpoints::default(),
                samples: codes.len(),
                windows,
                kinds: if ext > 0 {
                    e.read(self.control_offset(7) - self.m, ext)?
                } else {
                    Vec::new()
                },
                clear: clear.finish(false)?,
                inject: inject.finish(false)?,
                primal: [
                    fixed(e, p, Pass::Primal, 1)?,
                    fixed(e, p, Pass::Primal, BATCH)?,
                ],
                tangent: [
                    fixed(e, p, Pass::Tangent, 1)?,
                    fixed(e, p, Pass::Tangent, BATCH)?,
                ],
                reverse: fixed(e, p, Pass::Reverse, 1)?,
                steps: 0,
                syncs: 0,
            };
            self.trajectory = Some(t);
        }
        reply[3] = self.allocated_bytes() as f64;
        reply.extend(clock);
        Ok(reply)
    }
    pub fn fixed_action(
        &mut self,
        controls: Vec<(usize, Vec<f64>)>,
        direction: Option<Vec<(usize, Vec<f64>)>>,
        seed: Option<Vec<f64>>,
        budget: usize,
    ) -> Result<Vec<f64>> {
        let mut t = self
            .trajectory
            .take()
            .ok_or("expected a recorded local trajectory")?;
        let result = t.action(self, controls, direction, seed, budget);
        self.trajectory = Some(t);
        result
    }
}

fn step_stop(window: &Window) -> usize {
    window.stop
}

impl Trajectory {
    fn bind(&mut self, l: &Leaf, fields: Vec<(usize, Vec<f64>)>, direction: bool) -> Result<()> {
        let base = l.params[26] as usize;
        for (j, v) in fields {
            if j > 7
                || v.len() != if j == 7 { l.m - l.interior } else { l.n }
                || v.iter().any(invalid)
            {
                return Err("invalid local control data".into());
            }
            let offset = if direction {
                if j < 3 {
                    base + j * l.n
                } else {
                    base + (j + 4) * l.n + l.m
                }
            } else {
                if matches!(j, 0 | 4 | 5 | 6) && v.iter().any(|&a| a < 0.) {
                    return Err("negative local input".into());
                }
                if j == 7
                    && v.iter()
                        .zip(&self.kinds)
                        .any(|(&x, &kind)| kind >= 4. && x <= 0.)
                {
                    return Err("invalid local boundary rate".into());
                }
                l.control_offset(j)
            };
            if !v.is_empty() {
                unsafe {
                    l.engine.write_fields(offset, &v)?;
                }
            }
        }
        Ok(())
    }
    fn reset(&mut self, l: &Leaf, index: usize) -> Result<()> {
        unsafe {
            l.engine.write_fields(12, &[index as f64])?;
            l.engine.run(&l.initial, &mut [0.; REPORT])?;
        }
        Ok(())
    }
    fn run(&mut self, l: &Leaf, mut count: usize, pass: Pass) -> Result<()> {
        let mut report = [0.; REPORT];
        while count > 0 {
            let batch = count >= BATCH && pass != Pass::Reverse;
            let cmd = match pass {
                Pass::Primal => &self.primal[batch as usize],
                Pass::Tangent => &self.tangent[batch as usize],
                Pass::Reverse => &self.reverse,
            };
            if let Err(e) = unsafe { l.engine.run(cmd, &mut report) } {
                if report[0] == 6. {
                    return Err("fixed replay exceeds the cell CFL limit".into());
                }
                if report[0] == 7. {
                    return Err("fixed replay exceeds the face CFL limit".into());
                }
                return Err(e);
            }
            let done = if batch { BATCH } else { 1 };
            self.steps += done;
            self.syncs += 1;
            count -= done;
        }
        Ok(())
    }
    fn inject(&self, l: &Leaf, stop: usize, weights: &[f64]) -> Result<()> {
        let Ok(slot) = self.windows.binary_search_by_key(&stop, step_stop) else {
            return Ok(());
        };
        let window = &self.windows[slot];
        let mut seeds = BTreeMap::new();
        for (j, &code) in window.codes.iter().enumerate() {
            *seeds.entry(code).or_insert(0.) += weights[window.first + j];
        }
        let mut pairs = Vec::with_capacity(2 * seeds.len());
        for (id, value) in seeds {
            pairs.extend([id as f64, value]);
        }
        unsafe {
            l.engine.write_fields(13, &[(pairs.len() / 2) as f64])?;
            l.engine
                .write_fields((l.params[27] + l.params[28]) as usize, &pairs)?;
            l.engine.run(&self.inject, &mut [0.; REPORT])?;
        }
        Ok(())
    }
    // The root includes the absolute trial state. Only conservative fields
    // enter another hydraulic step. Ledger seeds pass unchanged across it.
    fn pull(
        &mut self,
        l: &mut Leaf,
        root: usize,
        begin: usize,
        mut end: usize,
        budget: usize,
        seed: &[f64],
    ) -> Result<()> {
        let q = [(16, 3 * l.n)];
        while end > begin {
            if budget == 0 || end - begin == 1 {
                for stop in (begin + 1..=end).rev() {
                    self.history.restore(&l.engine, root, &q)?;
                    self.reset(l, begin)?;
                    self.run(l, stop - begin - 1, Pass::Primal)?;
                    self.inject(l, stop, seed)?;
                    self.run(l, 1, Pass::Reverse)?;
                }
                break;
            }
            let cut = begin + binomial::split(end - begin, budget);
            self.history.restore(&l.engine, root, &q)?;
            self.reset(l, begin)?;
            self.run(l, cut - begin, Pass::Primal)?;
            let slot = self.history.save(&mut l.engine, &q)?;
            let result = self.pull(l, slot, cut, end, budget - 1, seed);
            self.history.release(slot)?;
            result?;
            end = cut;
        }
        Ok(())
    }
    fn action(
        &mut self,
        l: &mut Leaf,
        controls: Vec<(usize, Vec<f64>)>,
        direction: Option<Vec<(usize, Vec<f64>)>>,
        seed: Option<Vec<f64>>,
        budget: usize,
    ) -> Result<Vec<f64>> {
        let start = Instant::now();
        let base = l.params[26] as usize;
        if budget > 32 || (seed.is_some() && direction.is_some()) {
            return Err("invalid signed-grid action".into());
        }
        self.syncs = 0;
        self.steps = 0;
        l.checkpoints.restore(&l.engine, self.root, &self.regions)?;
        self.bind(l, controls, false)?;
        let tangent = direction.is_some();
        if tangent || seed.is_some() {
            unsafe {
                l.engine.run(&self.clear, &mut [0.; REPORT])?;
            }
        }
        let mut reply = vec![0.; 3];
        if let Some(weights) = seed {
            if weights.len() != self.samples || weights.iter().any(invalid) {
                return Err("invalid reverse forcing".into());
            }
            let stop = self.windows.last().unwrap().stop;
            let root = self.history.save(&mut l.engine, &[(16, 3 * l.n)])?;
            let result = self.pull(l, root, 0, stop, budget, &weights);
            self.history.release(root)?;
            result?;
            unsafe {
                reply.extend(l.engine.read(base, 3 * l.n)?);
                reply.extend(
                    l.engine
                        .read(base + 7 * l.n + l.m, 4 * l.n + l.m - l.interior)?,
                );
            }
        } else {
            let pass = if let Some(fields) = direction {
                self.bind(l, fields, true)?;
                Pass::Tangent
            } else {
                Pass::Primal
            };
            self.reset(l, 0)?;
            let mut at = 0;
            for i in 0..self.windows.len() {
                let stop = self.windows[i].stop;
                self.run(l, stop - at, pass)?;
                let mut offsets = Vec::new();
                for &id in &self.windows[i].codes {
                    offsets.push(if tangent {
                        base + id
                    } else {
                        l.sample_offset(id)
                    });
                }
                reply.extend(l.engine.gather(&offsets)?);
                at = stop;
            }
        }
        reply[0] = self.steps as f64;
        reply[1] = start.elapsed().as_secs_f64();
        reply[2] = l.allocated_bytes() as f64;
        if reply.iter().any(invalid) {
            return Err("non-finite local derivative".into());
        }
        Ok(reply)
    }
}
