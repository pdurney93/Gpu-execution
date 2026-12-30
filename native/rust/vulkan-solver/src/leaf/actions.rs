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
    p[22] = i32::try_from(ids.len())?;
    ids.extend(opposite);
    if p[4] > 0 {
        p[23] = i32::try_from(*fields)?;
        *fields += 6 * m + 2 * p[4] as usize;
    }
    p[26] = *fields as i32;
    *fields += 43 * n + 21 * m - inside;
    p[27] = *fields as i32;
    p[28] = steps;
    p[29] = samples;
    // Three header words per time. The two words per sample store
    // (offset, result) on forward passes or (address, seed) on reverse.
    *fields += steps as usize + 5 * samples as usize;
    p[24] = crate::surface::retained_steps(24 * n, steps as usize)? as i32;
    p[25] = i32::try_from(*fields)?;
    *fields += 3 * n * p[24] as usize;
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
    // Forward cuts along the rightmost path of the existing replay tree.
    cuts: Vec<(usize, usize)>,
    cut_budget: usize,
    samples: usize,
    windows: Vec<Window>,
    kinds: Vec<f64>,
    clear: Replay,
    retained: Option<Vec<(usize, Vec<f64>)>>,
    primal: Vec<Vec<Replay>>,
    tangent: Vec<Vec<Replay>>,
    reverse: Vec<Vec<Replay>>,
    continuations: Vec<Replay>,
    pressure: [f64; 3],
    last: [f64; 2],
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

// Explicit runs can batch whole steps. Projected runs pause only at
// pressure residual checks. A continuation extends the same PCG solve
// without replaying the forcing, accumulating seeds or mutating the clock.
unsafe fn fixed(leaf: &Leaf, p: Params, pass: Pass) -> Result<Vec<Vec<Replay>>> {
    let mut runs = vec![sweep(leaf, p, pass, 1)?];
    if !leaf.projected {
        runs.push(sweep(leaf, p, pass, BATCH)?);
    }
    Ok(runs)
}

unsafe fn sweep(leaf: &Leaf, mut p: Params, pass: Pass, count: usize) -> Result<Vec<Replay>> {
    let engine = &leaf.engine;
    let mut commands = Vec::new();
    let mut load = p;
    load[30] = 3;
    let (n, m) = (p[0], p[1]);
    p[30] = if pass == Pass::Reverse { 2 } else { 1 };
    let mut cmd = engine.record()?;
    for _ in 0..count {
        // Use the original nonlinear kernels. Only clock selection and
        // the response to an inadmissible step change on fixed replay.
        if pass == Pass::Reverse {
            cmd.launch("lf_ad_rewind", p, n);
        }
        cmd.launch("lf_ad_clock", p, 256);
        cmd.launch("lf_source", p, n);
        cmd.launch("lf_predict", p, n);
        cmd.launch("lf_face", p, m);
        cmd.launch("lf_ad_check", p, 256);
        if leaf.projected {
            leaf.projection.record(&mut cmd, p);
            commands.push(cmd.finish(true)?);
            cmd = engine.record()?;
        }
        cmd.launch("lf_donor", p, n);
        if pass != Pass::Primal {
            cmd.launch("lf_ad_raw", p, m);
        }
        cmd.launch("lf_accept", p, m);
        match pass {
            Pass::Tangent => {
                cmd.launch("lf_ad_start", p, n);
                cmd.launch("lf_ad_predict", p, n);
                cmd.launch("lf_ad_face", p, m);
                if leaf.projected {
                    cmd.launch("lf_ad_gr_row", p, p[4]);
                    leaf.projection.record(&mut cmd, load);
                    commands.push(cmd.finish(true)?);
                    cmd = engine.record()?;
                    cmd.launch("lf_ad_gr_finish", p, m);
                }
                cmd.launch("lf_ad_limit", p, n);
                cmd.launch("lf_ad_accept", p, m);
                cmd.launch("lf_ad_update", p, n);
            }
            Pass::Reverse => {
                cmd.launch("lf_ad_seed", p, p[29]);
                cmd.launch("lf_ad_pull_update", p, n);
                cmd.launch("lf_ad_pull_limit", p, n);
                if leaf.projected {
                    cmd.launch("lf_ad_gr_seed", p, m);
                    cmd.launch("lf_ad_gr_row", p, p[4]);
                    leaf.projection.record(&mut cmd, load);
                    commands.push(cmd.finish(true)?);
                    cmd = engine.record()?;
                }
                cmd.launch("lf_ad_pull_face", p, m);
                cmd.launch("lf_ad_pull_predict", p, n);
                cmd.launch("lf_ad_pull_first", p, n);
            }
            Pass::Primal => cmd.launch("lf_update", p, n),
        }
        // Reverse still reduces the positivity and finite checks. The
        // next reverse step reads its own input from history.
        let width = if pass == Pass::Reverse { 256 } else { n };
        cmd.launch("lf_commit", p, width);
        if pass != Pass::Reverse {
            cmd.launch("lf_ad_seed", p, p[29]);
        }
    }
    commands.push(cmd.finish(true)?);
    Ok(commands)
}

impl Leaf {
    pub fn action_history(&self) -> i32 {
        if self.params[27] == 0 {
            0
        } else {
            self.params[24]
        }
    }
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
        let mut pressure = [0.0_f64; 3];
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
            unsafe {
                self.engine.write_fields(12, &[clock.len() as f64])?;
            }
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
            if self.projected {
                pressure[0] += row[9];
                pressure[1] += row[10];
                pressure[2] = pressure[2].max(row[11]);
            }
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
            let mut sweep = p;
            // Actions never use the subcycling layout. Reuse p.src for
            // the distance from the sample indices to the output plane.
            sweep[20] = codes.len() as i32;
            sweep[29] = *sizes.iter().max().unwrap();
            let mut continuations = Vec::new();
            if self.projected {
                for mode in [1, 3] {
                    let mut next = e.record()?;
                    let mut q = p;
                    q[30] = mode;
                    next.launch("lf_begin", q, 256);
                    self.projection.record(&mut next, q);
                    continuations.push(next.finish(true)?);
                }
            }
            let t = Trajectory {
                root,
                regions,
                history: Checkpoints::default(),
                cuts: Vec::new(),
                cut_budget: 0,
                samples: codes.len(),
                windows,
                kinds: if ext > 0 {
                    e.read(self.control_offset(7) - self.m, ext)?
                } else {
                    Vec::new()
                },
                clear: clear.finish(false)?,
                retained: Some(Vec::new()),
                primal: fixed(self, sweep, Pass::Primal)?,
                tangent: fixed(self, sweep, Pass::Tangent)?,
                reverse: fixed(self, sweep, Pass::Reverse)?,
                continuations,
                pressure: [0.; 3],
                last: [0.; 2],
                steps: 0,
                syncs: 0,
            };
            self.trajectory = Some(t);
        }
        reply[3] = self.allocated_bytes() as f64;
        reply.extend(clock);
        if self.projected {
            reply.extend(pressure);
        }
        Ok(reply)
    }
    pub fn fixed_action(
        &mut self,
        controls: Vec<(usize, Vec<f64>)>,
        direction: Option<Vec<(usize, Vec<f64>)>>,
        seed: Option<Vec<f64>>,
        budget: usize,
        mask: u8,
    ) -> Result<Vec<f64>> {
        let mut t = self
            .trajectory
            .take()
            .ok_or("expected a recorded local trajectory")?;
        let result = t.action(self, controls, direction, seed, budget, mask);
        let cleanup = if result.is_err() {
            t.retained = None;
            t.release_cuts()
        } else {
            Ok(())
        };
        self.trajectory = Some(t);
        cleanup?;
        result
    }
}

impl Trajectory {
    fn bind(&mut self, l: &Leaf, fields: &[(usize, Vec<f64>)], direction: bool) -> Result<()> {
        let base = l.params[26] as usize;
        for &(j, ref v) in fields {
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
                    l.engine.write_fields(offset, v)?;
                }
            }
        }
        Ok(())
    }
    fn reset(&mut self, l: &Leaf, index: usize) -> Result<()> {
        unsafe {
            self.last = [0.; 2];
            l.engine.write_fields(12, &[index as f64])?;
            l.engine.run(&l.initial, &mut [0.; REPORT])?;
        }
        Ok(())
    }
    fn run(&mut self, l: &Leaf, mut count: usize, pass: Pass) -> Result<()> {
        let mut report = [0.; REPORT];
        let phase = match pass {
            Pass::Primal => "leaf replay",
            Pass::Tangent => "leaf tangent",
            Pass::Reverse => "leaf reverse",
        };
        while count > 0 {
            let batch = !l.projected && count >= BATCH;
            let cmd = match pass {
                Pass::Primal => &self.primal[batch as usize],
                Pass::Tangent => &self.tangent[batch as usize],
                Pass::Reverse => &self.reverse[batch as usize],
            };
            for (i, segment) in cmd.iter().enumerate() {
                let mut current = segment;
                loop {
                    self.syncs += 1;
                    if let Err(e) = unsafe { l.run_kernels(current, &mut report, phase) } {
                        if report[0] == 6. {
                            return Err("fixed replay exceeds the cell CFL limit".into());
                        }
                        if report[0] == 7. {
                            return Err("fixed replay exceeds the face CFL limit".into());
                        }
                        return Err(e);
                    }
                    if report[6] == 0. {
                        break;
                    }
                    current = self
                        .continuations
                        .get(i)
                        .ok_or("unexpected pressure continuation")?;
                }
            }
            if l.projected {
                for (j, prev) in self.last.iter_mut().enumerate() {
                    self.pressure[j] += report[17 + j] - *prev;
                    *prev = report[17 + j];
                }
                self.pressure[2] = self.pressure[2].max(report[19]);
            }
            let done = if batch { BATCH } else { 1 };
            self.steps += done;
            count -= done;
        }
        Ok(())
    }
    // Share the sparse reverse table with fixed-clock sampling. One
    // upload and one contiguous read, including duplicate observations.
    fn stage_samples(&self, l: &Leaf, tangent: bool) -> Result<usize> {
        let start = (l.params[27] + l.params[28]) as usize;
        let mut table = Vec::with_capacity(3 * self.windows.len() + self.samples);
        table.resize(3 * self.windows.len(), 0.);
        for (i, window) in self.windows.iter().enumerate() {
            table[3 * i] = window.stop as f64;
            table[3 * i + 1] = table.len() as f64;
            table[3 * i + 2] = window.codes.len() as f64;
            for &code in &window.codes {
                let address = if tangent {
                    l.params[26] as usize + code
                } else {
                    l.sample_offset(code)
                };
                table.push(address as f64);
            }
        }
        unsafe {
            // Negative counts request gathering. During reverse replay
            // the count is positive and the primal must leave seeds alone.
            l.engine.write_fields(13, &[-(self.windows.len() as f64)])?;
            l.engine.write_fields(start, &table)?;
        }
        Ok(start + table.len())
    }

    // Send the complete sparse seed schedule once. Resolve duplicate
    // observations before scatter, avoiding atomics and per-step uploads.
    fn upload_seeds(&self, l: &Leaf, weights: &[f64]) -> Result<()> {
        let mut table = vec![0.; 3 * self.windows.len()];
        table.reserve(2 * self.samples);
        for (i, window) in self.windows.iter().enumerate() {
            let mut seeds = BTreeMap::new();
            for (j, &code) in window.codes.iter().enumerate() {
                *seeds.entry(code).or_insert(0.) += weights[window.first + j];
            }
            table[3 * i] = window.stop as f64;
            table[3 * i + 1] = table.len() as f64;
            table[3 * i + 2] = seeds.len() as f64;
            for (id, value) in seeds {
                table.extend([id as f64, value]);
            }
        }
        unsafe {
            l.engine.write_fields(13, &[self.windows.len() as f64])?;
            l.engine
                .write_fields((l.params[27] + l.params[28]) as usize, &table)?;
        }
        Ok(())
    }

    fn release_cuts(&mut self) -> Result<()> {
        while let Some((_, slot)) = self.cuts.pop() {
            self.history.release(slot)?;
        }
        Ok(())
    }

    fn split(begin: usize, end: usize, capacity: usize, budget: usize) -> Option<usize> {
        let blocks = (end - begin).div_ceil(capacity);
        if budget == 0 || blocks < 2 {
            None
        } else {
            Some(begin + capacity * binomial::split(blocks, budget))
        }
    }

    // Split in units of complete tape lengths. Each leaf of the replay
    // tree fills a circular history in one forward sweep and consumes it
    // backwards in bounded command buffers. Only q enters the next step.
    fn pull(
        &mut self,
        l: &mut Leaf,
        root: usize,
        begin: usize,
        mut end: usize,
        budget: usize,
    ) -> Result<()> {
        let q = [(16, 3 * l.n)];
        let capacity = l.params[24] as usize;
        while end > begin {
            self.history.restore(&l.engine, root, &q)?;
            self.reset(l, begin)?;
            if let Some(cut) = Self::split(begin, end, capacity, budget) {
                self.run(l, cut - begin, Pass::Primal)?;
                let slot = self.history.save(&mut l.engine, &q)?;
                let result = self.pull(l, slot, cut, end, budget - 1);
                self.history.release(slot)?;
                result?;
                end = cut;
            } else {
                self.run(l, end - begin, Pass::Primal)?;
                let count = capacity.min(end - begin);
                self.reset(l, end - 1)?;
                self.run(l, count, Pass::Reverse)?;
                end -= count;
            }
        }
        Ok(())
    }
    fn backward(
        &mut self,
        l: &mut Leaf,
        root: usize,
        stop: usize,
        prefix: usize,
        budget: usize,
    ) -> Result<()> {
        if prefix < stop {
            self.reset(l, stop - 1)?;
            self.run(l, stop - prefix, Pass::Reverse)?;
        }
        // Each completed suffix releases one slot to the earlier subtree.
        // The tail came from the tape. Its states need no extra slots.
        let mut end = prefix;
        while let Some((cut, slot)) = self.cuts.pop() {
            let free = budget - self.cuts.len() - 1;
            let result = self.pull(l, slot, cut, end, free);
            self.history.release(slot)?;
            result?;
            end = cut;
        }
        self.pull(l, root, 0, end, budget)
    }
    fn action(
        &mut self,
        l: &mut Leaf,
        controls: Vec<(usize, Vec<f64>)>,
        direction: Option<Vec<(usize, Vec<f64>)>>,
        seed: Option<Vec<f64>>,
        budget: usize,
        mask: u8,
    ) -> Result<Vec<f64>> {
        let start = Instant::now();
        let base = l.params[26] as usize;
        if mask == 0 || budget > 32 || (seed.is_some() && direction.is_some()) {
            return Err("invalid signed-grid action".into());
        }
        self.syncs = 0;
        self.pressure = [0.; 3];
        self.steps = 0;
        let matching = self.retained.take().as_ref() == Some(&controls);
        // The clock, geometry and base fields are immutable on this plan.
        // No partial field comparison or stale slot after a failed action.
        if seed.is_none() || !matching || budget != self.cut_budget {
            self.release_cuts()?;
        }
        l.checkpoints.restore(&l.engine, self.root, &self.regions)?;
        self.bind(l, &controls, false)?;
        let tangent = direction.is_some();
        if tangent || seed.is_some() {
            unsafe {
                l.engine.run(&self.clear, &mut [0.; REPORT])?;
            }
        }
        let mut reply = vec![0.; if l.projected { 8 } else { 5 }];
        let mut keep = true;
        if let Some(weights) = seed {
            if weights.len() != self.samples || weights.iter().any(invalid) {
                return Err("invalid reverse forcing".into());
            }
            let stop = self.windows.last().unwrap().stop;
            self.upload_seeds(l, &weights)?;
            let count = if matching {
                stop.min(l.params[24] as usize)
            } else {
                0
            };
            let prefix = stop - count;
            reply[4] = count as f64;
            keep = prefix == 0 || prefix == stop && stop <= l.params[24] as usize;
            if prefix == 0 {
                self.reset(l, stop - 1)?;
                self.run(l, count, Pass::Reverse)?;
            } else {
                let root = self.history.save(&mut l.engine, &[(16, 3 * l.n)])?;
                let result = self.backward(l, root, stop, prefix, budget);
                self.history.release(root)?;
                result?;
            }
            // Two contiguous banks. Coalesce neighbouring selected planes,
            // including the short external boundary tail of the second bank.
            for (first, end, origin) in [(0, 3, base), (3, 8, base + 7 * l.n + l.m)] {
                let mut j = first;
                while j < end {
                    if mask & (1 << j) == 0 {
                        j += 1;
                        continue;
                    }
                    let offset = origin + (j - first) * l.n;
                    let mut size = 0;
                    while j < end && mask & (1 << j) != 0 {
                        size += if j == 7 { l.m - l.interior } else { l.n };
                        j += 1;
                    }
                    if size > 0 {
                        reply.extend(unsafe { l.engine.read(offset, size)? });
                    }
                }
            }
        } else {
            let pass = if let Some(fields) = direction {
                self.bind(l, &fields, true)?;
                Pass::Tangent
            } else {
                Pass::Primal
            };
            let output = self.stage_samples(l, tangent)?;
            self.reset(l, 0)?;
            let stop = self.windows.last().unwrap().stop;
            let capacity = l.params[24] as usize;
            let prefix = stop.saturating_sub(capacity);
            self.cut_budget = if tangent { 0 } else { budget };
            let mut at = 0;
            while let Some(cut) =
                Self::split(at, prefix, capacity, self.cut_budget - self.cuts.len())
            {
                self.run(l, cut - at, pass)?;
                at = cut;
                let slot = self.history.save(&mut l.engine, &[(16, 3 * l.n)])?;
                self.cuts.push((cut, slot));
            }
            self.run(l, stop - at, pass)?;
            reply.extend(unsafe { l.engine.read(output, self.samples)? });
        }
        reply[0] = self.steps as f64;
        reply[1] = start.elapsed().as_secs_f64();
        reply[2] = l.allocated_bytes() as f64;
        reply[3] = self.syncs as f64;
        if l.projected {
            reply[5..8].copy_from_slice(&self.pressure);
        }
        if reply.iter().any(invalid) {
            return Err("non-finite local derivative".into());
        }
        if keep {
            self.retained = Some(controls);
        }
        Ok(reply)
    }
}
