// SPDX-License-Identifier: AGPL-3.0-only
//! Disjoint row segments with ordered reductions. Workers never scatter
//! across a chunk boundary. A face belongs to the cell on its positive side.
use crate::gravity::Gravity;
use crate::hancock::*;
use crate::model::*;
use rayon::prelude::*;
use std::time::Instant;
mod sweep;

#[derive(Default, Clone)]
pub(crate) struct Block {
    begin: usize,
    end: usize,
    wet: bool,
    pending_wet: bool,
    interior: bool,
    pub(crate) always: bool,
    rain: bool,
    needed: bool,
    retire: u8,
    pub run: bool,
    pub speed: [f64; 2],
    cells: usize,
    faces: usize,
    invalid: bool,
    limited: bool,
    scale: bool,
}

type Kernel<C, T> = fn(&C, usize, &mut [T], &mut Block);
type Work<'a, C, T> = (usize, ((&'a mut [T], &'a mut Block), (&'a C, Kernel<C, T>)));

fn visit<C, T>((i, ((out, block), (ctx, op))): Work<C, T>) {
    if block.run {
        op(
            ctx,
            i * BLOCK + block.begin,
            &mut out[block.begin..block.end],
            block,
        );
    }
}

pub(crate) fn pass<C: Sync, T: Send>(
    ctx: &C,
    out: &mut [T],
    blocks: &mut [Block],
    parallel: bool,
    op: Kernel<C, T>,
) {
    let count = blocks.len();
    if parallel {
        out.par_chunks_mut(BLOCK)
            .zip(blocks.par_iter_mut())
            .zip(rayon::iter::repeat_n((ctx, op), count))
            .enumerate()
            .with_min_len(4)
            .for_each(visit::<C, T>);
    } else {
        for (i, (slice, block)) in out.chunks_mut(BLOCK).zip(blocks).enumerate() {
            visit((i, ((slice, block), (ctx, op))));
        }
    }
}

#[derive(Default)]
pub struct Metrics {
    pub cells: u64,
    pub faces: u64,
    pub lists: f64,
    pub compact: u64,
    pub unit_donor_cells: u64,
    pub fused_budgets: u64,
    pub dense: u64,
    pub phases: [f64; 5],
    pub sweep_s: f64,
}

pub struct Engine {
    pub(crate) history: crate::linear::History,
    pub network: Option<crate::structures::Network>,
    pub grid: Grid,
    pub state: State,
    pub metrics: Metrics,
    pub gravity: Option<Gravity>,
    blocks: Vec<Block>,
    shock: Vec<u8>,
    pub(crate) first: Vec<First>,
    pub(crate) mid: Vec<Trace>,
    pub(crate) faces: Vec<[Face; 2]>,
    pub(crate) donor: Vec<f64>,
    pub(crate) pending: Vec<Water>,
    dense: bool,
    dense_span: usize,
    parallel: bool,
    pub failed: bool,
}

impl Engine {
    pub fn new(grid: Grid, state: State) -> Self {
        let n = grid.geo.len();
        let mut engine = Self {
            history: Default::default(),
            network: None,
            state,
            gravity: None,
            metrics: Metrics::default(),
            shock: vec![0; if grid.limiter == 0 { n } else { 0 }],
            grid,
            blocks: vec![Block::default(); n / BLOCK],
            first: vec![First::default(); n],
            mid: vec![Trace::default(); n],
            faces: vec![[Face::default(); 2]; n],
            donor: vec![1.; n],
            pending: vec![Water::default(); n],
            dense: false,
            dense_span: 0,
            parallel: false,
            failed: false,
        };
        engine.refresh();
        engine
    }

    pub fn allocated(&self) -> usize {
        use std::mem::size_of_val as bytes;
        let extra = self.gravity.as_ref().map_or(0, Gravity::bytes);
        let structures = match &self.network {
            Some(v) => v.bytes(&self.state.records),
            None => 0,
        };
        extra
            + structures
            + self.history.bytes()
            + self.state.curve_bytes()
            + bytes(self.grid.geo.as_slice())
            + bytes(self.state.controls.as_slice())
            + bytes(self.state.bed.as_slice())
            + 2 * bytes(self.state.water.as_slice())
            + bytes(self.state.hazard.as_slice())
            + bytes(self.blocks.as_slice())
            + self.shock.len()
            + bytes(self.first.as_slice())
            + bytes(self.mid.as_slice())
            + bytes(self.faces.as_slice())
            + bytes(self.donor.as_slice())
    }

    pub fn set_bed(&mut self, bed: std::sync::Arc<Vec<f64>>) {
        if std::sync::Arc::ptr_eq(&bed, &self.state.bed) {
            return;
        }
        let g = &mut self.grid;
        for (j, &value) in bed.iter().enumerate() {
            let k = g.at(j % g.nx, j / g.nx);
            g.geo[k].bed = value;
        }
        self.state.bed = bed;
    }

    pub fn restore(&mut self, checkpoint: &State) {
        self.set_bed(checkpoint.bed.clone());
        let state = &mut self.state;
        state.water.clone_from(&checkpoint.water);
        state.records.clone_from(&checkpoint.records);
        if let Some(network) = &mut self.network {
            network.bind(&state.records);
        }
        state.hazard.clone_from(&checkpoint.hazard);
        state.controls.clone_from(&checkpoint.controls);
        state.curves.clone_from(&checkpoint.curves);
        state.initial = checkpoint.initial;
        state.time = checkpoint.time;
        state.steps = checkpoint.steps;
        state.next = checkpoint.next;
        if self.grid.mode == Mode::Dense {
            // The mask and edge geometry are immutable. Every live cell
            // and every owned face is overwritten before any read.
            // Copy inactive history too, for the next ping-pong swap.
            self.pending.clone_from(&state.water);
        } else {
            self.refresh();
        }
    }

    // Only an input rebind or external restore needs a full scan.
    pub fn refresh(&mut self) {
        self.pending.clone_from(&self.state.water);
        self.first.fill(First::default());
        self.mid.fill(Trace::default());
        self.faces.fill([Face::default(); 2]);
        self.donor.fill(1.);
        self.blocks.fill(Block::default());
        for (k, g) in self.grid.geo.iter().enumerate() {
            let b = &mut self.blocks[k / BLOCK];
            let c = &self.state.controls[k];
            let w = &self.state.water[k];
            // Static mask spans must also own high-side external faces.
            // Retain arbitrary imported face history until cleared.
            if g.live
                || (k > 0 && self.grid.geo[k - 1].live)
                || (k >= self.grid.stride && self.grid.geo[k - self.grid.stride].live)
                || w.flux != [0.; 2]
            {
                if b.end == 0 {
                    b.begin = k % BLOCK;
                }
                b.end = k % BLOCK + 1;
            }
            b.wet |= w.q[0] > 0.;
            if w.flux != [0.; 2] {
                b.retire = 2;
            }
            b.always |= (g.live && c.rain > 0.) || g.kind.contains(&3);
            b.rain |= g.live && c.mult > 0.;
        }
        if let Some(network) = &self.network {
            network.mark(&mut self.blocks);
        }
        // Classify by static geometry, never by wetness. Each owned cell
        // and all four of its neighbours must be inside the live mask.
        let geo = &self.grid.geo;
        let stride = self.grid.stride;
        self.dense_span = 0;
        for (index, block) in self.blocks.iter_mut().enumerate() {
            self.dense_span += block.end - block.begin;
            block.interior = block.begin < block.end;
            for offset in block.begin..block.end {
                let k = index * BLOCK + offset;
                if !geo[k].live
                    || !geo[k - 1].live
                    || !geo[k + 1].live
                    || !geo[k - stride].live
                    || !geo[k + stride].live
                {
                    block.interior = false;
                    break;
                }
            }
        }
    }

    fn select(&mut self, trial: Trial) {
        let start = Instant::now();
        let raining = trial.rain != [0.; 2];
        let stride = self.grid.stride / BLOCK;
        let n = self.blocks.len();
        let mut active = 0;
        let eligible = self.dense_span;
        if self.grid.mode != Mode::Dense {
            for b in &mut self.blocks {
                b.needed = false;
            }
            for i in 0..n {
                let b = &self.blocks[i];
                let forced = b.always || (raining && b.rain);
                if !b.wet && !forced {
                    continue;
                }
                self.blocks[i].needed = true;
                if i >= stride {
                    self.blocks[i - stride].needed = true;
                }
                if i + stride < n {
                    self.blocks[i + stride].needed = true;
                }
                // Water moves through one face per accepted surface
                // update. Only a wet end cell can feed a different
                // horizontal segment. A forced segment always gets
                // both neighbours, since its source precedes the flux.
                if i > 0 && (forced || self.state.water[i * BLOCK].q[0] > 0.) {
                    self.blocks[i - 1].needed = true;
                }
                if i + 1 < n && (forced || self.state.water[(i + 1) * BLOCK - 1].q[0] > 0.) {
                    self.blocks[i + 1].needed = true;
                }
            }
            // Empty spans are skipped by both schedules. Compare actual
            // work on the geometry, excluding padding and inactive holes.
            for b in &self.blocks {
                let span = b.end - b.begin;
                if b.needed || b.retire > 0 {
                    active += span;
                }
            }
        }
        self.dense = match self.grid.mode {
            Mode::Dense => true,
            Mode::Compact => false,
            Mode::Auto => active * 100 >= eligible * if self.dense { 60 } else { 80 },
        };
        if self.dense {
            self.metrics.dense += 1;
        } else {
            self.metrics.compact += 1;
        }
        self.parallel = (if self.dense { eligible } else { active }) >= 2048
            && rayon::current_num_threads() > 1;
        for b in &mut self.blocks {
            b.run = b.end > 0 && (self.dense || b.needed || b.retire > 0);
            b.speed = [0.; 2];
            b.cells = 0;
            b.faces = 0;
            b.invalid = false;
        }
        self.metrics.lists += start.elapsed().as_secs_f64();
    }

    pub(crate) fn attempt(&mut self, trial: Trial) -> Result<f64> {
        self.select(trial);
        let grid = &self.grid;
        let blocks = &mut self.blocks;
        let parallel = self.parallel;
        let phase = Instant::now();
        pass(
            &(grid, &self.state, trial),
            &mut self.first,
            blocks,
            parallel,
            if self.gravity.is_some() {
                sources::<true>
            } else {
                sources::<false>
            },
        );
        self.metrics.phases[0] += phase.elapsed().as_secs_f64();
        let phase = Instant::now();
        let projection = match &mut self.gravity {
            Some(pressure) => pressure.screen(grid, &self.first, blocks),
            None => None,
        };
        // Three adjacent MC reconstructions share each two-cell
        // compression test. The irregular local substep uses direct tests.
        if !self.shock.is_empty() {
            pass(
                &(grid, self.first.as_slice()),
                &mut self.shock,
                blocks,
                parallel,
                shocks,
            );
        }
        let pipeline = projection.is_none()
            && self.dense
            && grid.ny >= 128
            && grid.nx >= 128
            && blocks.iter().all(unlimited);
        let predictor = (grid, self.first.as_slice(), trial, self.shock.as_slice());
        if !pipeline {
            pass(&predictor, &mut self.mid, blocks, parallel, predict);
        }
        self.metrics.phases[1] += phase.elapsed().as_secs_f64();
        let phase = Instant::now();
        if pipeline {
            sweep::run(
                predictor,
                &self.state,
                &self.donor,
                &mut self.mid,
                &mut self.faces,
                &mut self.pending,
                blocks,
            );
            self.metrics.sweep_s += phase.elapsed().as_secs_f64();
        } else if projection.is_none() {
            pass(
                &(grid, &self.state, self.mid.as_slice(), trial, 0),
                &mut self.faces,
                blocks,
                parallel,
                flux,
            );
        }
        let phase = if pipeline { Instant::now() } else { phase };
        let mut rate = [0.0_f64; 2];
        for b in blocks.iter() {
            rate[0] = rate[0].max(b.speed[0]);
            rate[1] = rate[1].max(b.speed[1]);
            self.metrics.cells += b.cells as u64;
            self.metrics.faces += b.faces as u64;
        }
        let signal = if grid.directional {
            rate[0] + rate[1]
        } else {
            2. * rate[0].max(rate[1])
        };
        let bound = if let (Some(pressure), Some(cap)) = (&mut self.gravity, projection) {
            self.metrics.faces += pressure.face_count(grid);
            pressure.project(
                grid,
                &self.state,
                &mut self.first,
                &mut self.mid,
                &mut self.faces,
                trial,
                cap,
                blocks,
                parallel,
            )
        } else if signal > 0. {
            grid.cfl / signal
        } else {
            1e100
        };
        if !signal.is_finite() || !bound.is_finite() || bound <= 0. || bound < grid.min_dt {
            return Err("invalid signal or CFL below minimum dt".into());
        }
        self.metrics.phases[2] += phase.elapsed().as_secs_f64();
        if trial.dt > bound {
            if pipeline {
                for block in blocks {
                    block.limited = false;
                }
            }
            return Ok(bound);
        }
        self.finish_trial(trial, bound, pipeline)
    }

    fn finish_trial(&mut self, trial: Trial, bound: f64, proposed: bool) -> Result<f64> {
        let grid = &self.grid;
        let blocks = &mut self.blocks;
        let parallel = self.parallel;
        // If the stored factors are all exactly one, test that condition
        // on the new fluxes while gathering them for the pending update.
        // Any draining donor discards the entire proposal. Re-evaluate
        // every affected face with both neighbours' true donor factors.
        let phase = Instant::now();
        if proposed || blocks.iter().all(unlimited) {
            if !proposed {
                let update = Update {
                    origin: 0,
                    grid,
                    state: &self.state,
                    first: &self.first,
                    mid: &self.mid,
                    faces: &self.faces,
                    donor: &self.donor,
                    trial,
                };
                pass(&update, &mut self.pending, blocks, parallel, propose);
                self.metrics.phases[4] += phase.elapsed().as_secs_f64();
            }
            if blocks.iter().all(unlimited) {
                self.metrics.fused_budgets += 1;
                for block in blocks.iter() {
                    self.metrics.unit_donor_cells += block.cells as u64;
                }
                return self.accept(bound, trial.dt);
            }
            for block in blocks.iter_mut() {
                block.invalid = false;
            }
        }
        let phase = Instant::now();
        pass(
            &(grid, self.first.as_slice(), self.faces.as_slice(), trial),
            &mut self.donor,
            blocks,
            parallel,
            budget,
        );
        // Skip four donor lookups and twelve multiplications only if
        // the entire strip and all possible donors have factor one.
        // This also resets the previous step's non-unit factors.
        let stride = grid.stride / BLOCK;
        for k in 0..blocks.len() {
            if !blocks[k].run {
                continue;
            }
            let scale = blocks[k].limited
                || (k > 0 && blocks[k - 1].limited)
                || (k + 1 < blocks.len() && blocks[k + 1].limited)
                || (k >= stride && blocks[k - stride].limited)
                || (k + stride < blocks.len() && blocks[k + stride].limited);
            blocks[k].scale = scale;
            if !scale {
                self.metrics.unit_donor_cells += blocks[k].cells as u64;
            }
        }
        self.metrics.phases[3] += phase.elapsed().as_secs_f64();
        let phase = Instant::now();
        let update = Update {
            origin: 0,
            grid,
            state: &self.state,
            first: &self.first,
            mid: &self.mid,
            faces: &self.faces,
            donor: &self.donor,
            trial,
        };
        pass(&update, &mut self.pending, blocks, parallel, advance);
        self.metrics.phases[4] += phase.elapsed().as_secs_f64();
        self.accept(bound, trial.dt)
    }

    pub(crate) fn unit_donors(&self) -> bool {
        self.blocks.iter().all(unlimited)
    }

    pub fn initial_hazard(&mut self) -> Result<()> {
        for (v, w) in self.state.hazard.iter_mut().zip(&self.state.water) {
            if !endpoint(v, w.q, self.grid.dry) {
                return Err("invalid initial hazard diagnostic".into());
            }
        }
        Ok(())
    }

    fn accept(&mut self, bound: f64, dt: f64) -> Result<f64> {
        if let Some(network) = &mut self.network {
            // Post-surface transfers run only on an admissible trial.
            // Replace temporary peak depths before sampling hazard.
            for b in &self.blocks {
                if b.invalid {
                    return Err("invalid pre-transfer hydraulic state".into());
                }
            }
            network.apply(
                &self.grid,
                &self.state.water,
                &mut self.pending,
                &mut self.state.records,
                dt,
            )?;
        }
        if !self.state.hazard.is_empty() {
            // This point is beyond all CFL and projection retry gates.
            // Failed physical checks invalidate the entire interval.
            pass(
                &(self.pending.as_slice(), self.grid.dry),
                &mut self.state.hazard,
                &mut self.blocks,
                self.parallel,
                record_hazard,
            );
        }
        for b in &self.blocks {
            if b.invalid {
                return Err("non-finite or negative hydraulic trial".into());
            }
        }
        for b in &mut self.blocks {
            if !b.run {
                continue;
            }
            b.wet = b.pending_wet;
            // Flush both ping-pong buffers on retirement.
            b.retire = if b.needed {
                2
            } else {
                b.retire.saturating_sub(1)
            };
        }
        std::mem::swap(&mut self.pending, &mut self.state.water);
        Ok(bound)
    }
}

fn endpoint(out: &mut [f64; 2], [h, x, y]: Q, dry: f64) -> bool {
    if h > dry {
        let unit = x.hypot(y);
        out[0] = out[0].max(unit / h);
        out[1] = out[1].max(unit);
    }
    out[0].is_finite() && out[1].is_finite()
}

fn record_hazard(
    &(water, dry): &(&[Water], f64),
    start: usize,
    out: &mut [[f64; 2]],
    block: &mut Block,
) {
    for (v, w) in out.iter_mut().zip(&water[start..]) {
        block.invalid |= !endpoint(v, w.q, dry);
    }
}

fn sources<const PROJECT: bool>(
    &(g, s, t): &(&Grid, &State, Trial),
    start: usize,
    out: &mut [First],
    b: &mut Block,
) {
    let mut capacity = Capacity::default();
    for (j, v) in out.iter_mut().enumerate() {
        let k = start + j;
        if !g.geo[k].live {
            continue;
        }
        let w = &s.water[k];
        let c = &s.controls[k];
        let (q, taken) = g.source(w.q, w.soil, c, t.rain[0], 0.5 * t.dt, &mut capacity);
        *v = First {
            q: g.drag(q, c.n, 0.5 * t.dt),
            inverse: if q[0] > g.dry { 1. / q[0] } else { 0. },
            taken,
        };
        if PROJECT {
            let velocity = (v.q[1].abs() + v.q[2].abs()) * v.inverse;
            b.speed[0] = b.speed[0].max(q[0]);
            b.speed[1] = if velocity * velocity > 0.25 * g.gravity * q[0] {
                f64::INFINITY
            } else {
                b.speed[1].max(velocity)
            };
        }
        b.cells += 1;
    }
}

fn shocks(&(g, f): &(&Grid, &[First]), start: usize, out: &mut [u8], _block: &mut Block) {
    #[cfg(target_arch = "x86_64")]
    if _block.interior && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 and OS support are checked. Interior spans have
        // valid neighbours on all four sides, including the last lane.
        return unsafe { reconstruct::shocks(g, f, start, out) };
    }
    scalar_shocks(g, f, start, out);
}

fn scalar_shocks(g: &Grid, f: &[First], start: usize, out: &mut [u8]) {
    for (j, bits) in out.iter_mut().enumerate() {
        let k = start + j;
        *bits = 0;
        if f[k].q[0] > g.dry {
            let x = g.shock(f, k - 1, k + 1, 0);
            let y = g.shock(f, k - g.stride, k + g.stride, 1);
            *bits = u8::from(x) | (u8::from(y) << 1);
        }
    }
}

type Predictor<'a> = (&'a Grid, &'a [First], Trial, &'a [u8]);

fn predict(ctx: &Predictor, start: usize, out: &mut [Trace], b: &mut Block) {
    // The projection screen has consumed the source-pass maxima.
    b.speed = [0.; 2];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: feature detection covers OS support for the YMM state.
        if b.interior && !ctx.0.graded && out.len() >= 4 {
            unsafe { reconstruct::block(ctx, start, out, b) }
        } else {
            unsafe { simd::block(ctx, start, out, b) }
        }
        return;
    }
    predict_block::<Portable>(ctx, start, out, b);
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::*;
    use std::arch::x86_64::*;

    // The four lanes are free surface, bed and the two velocities.
    // Keep the same branch at sign changes, with no reciprocal
    // approximations, fast-math or fused multiply-add instructions.
    struct Avx;

    impl Limiter for Avx {
        #[inline(always)]
        fn limit(dl: Slope, dr: Slope, mc: bool) -> Slope {
            // SAFETY: Avx is private to this module and used only by
            // block below. Each unaligned load/store covers four f64s.
            unsafe {
                let left = _mm256_loadu_pd(dl.as_ptr());
                let right = _mm256_loadu_pd(dr.as_ptr());
                let sign = _mm256_set1_pd(-0.);
                let zero = _mm256_setzero_pd();
                let opposite = _mm256_xor_pd(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(left, zero),
                    _mm256_cmp_pd::<_CMP_GT_OQ>(right, zero),
                );
                let magnitude =
                    _mm256_min_pd(_mm256_andnot_pd(sign, left), _mm256_andnot_pd(sign, right));
                let limited = if mc {
                    let mid = _mm256_andnot_pd(sign, _mm256_add_pd(left, right));
                    _mm256_min_pd(
                        _mm256_add_pd(magnitude, magnitude),
                        _mm256_mul_pd(_mm256_set1_pd(0.5), mid),
                    )
                } else {
                    magnitude
                };
                let signed = _mm256_or_pd(limited, _mm256_and_pd(sign, left));
                let mut result = [0.; 4];
                _mm256_storeu_pd(result.as_mut_ptr(), _mm256_andnot_pd(opposite, signed));
                result
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn block(ctx: &Predictor, start: usize, out: &mut [Trace], b: &mut Block) {
        predict_block::<Avx>(ctx, start, out, b);
    }
}

#[inline(always)]
fn predict_block<L: Limiter>(
    &(g, f, t, mask): &(&Grid, &[First], Trial, &[u8]),
    start: usize,
    out: &mut [Trace],
    b: &mut Block,
) {
    for (j, v) in out.iter_mut().enumerate() {
        let k = start + j;
        if f[k].q[0] > 0. {
            *v = g.predict::<L>(f, k, 0.5 * t.dt, &mut b.speed, mask);
        } else if v.mid[0] != 0. {
            *v = Trace::default();
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod contact;
#[cfg(target_arch = "x86_64")]
mod reconstruct;

fn flux(
    &(g, s, mid, t, origin): &(&Grid, &State, &[Trace], Trial, usize),
    start: usize,
    out: &mut [[Face; 2]],
    b: &mut Block,
) {
    if b.interior {
        b.faces += 2 * out.len();
        #[cfg(target_arch = "x86_64")]
        if !g.graded && !g.low_froude && out.len() >= 4 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 and OS YMM support checked. Each helper
            // operates on four-element arrays in this interior strip.
            unsafe { contact::block(g, mid, origin, start, out, &mut b.speed) }
            return;
        }
        for (j, v) in out.iter_mut().enumerate() {
            let k = start + j;
            v[0] = g.riemann::<true>(mid, origin, k, 0, 0., &mut b.speed[0]);
            v[1] = g.riemann::<true>(mid, origin, k, 1, 0., &mut b.speed[1]);
        }
        return;
    }
    for (j, v) in out.iter_mut().enumerate() {
        let k = start + j;
        for axis in 0..2 {
            let d = g.width(axis);
            if k < d || (!g.geo[k].live && !g.geo[k - d].live) {
                continue;
            }
            let stage = t.stage[axis].unwrap_or(s.controls[k].stage[axis]);
            v[axis] = g.riemann::<false>(mid, origin, k, axis, stage, &mut b.speed[axis]);
            b.faces += 1;
        }
    }
}

fn unlimited(block: &Block) -> bool {
    !block.limited
}

#[inline(always)]
fn outgoing(g: &Grid, faces: &[[Face; 2]], k: usize, dt: f64, origin: usize) -> f64 {
    let [dx, dy] = g.geo[k].size;
    let k = k - origin;
    let x = faces[k + 1][0].flux[0].max(0.) - faces[k][0].flux[0].min(0.);
    let y = faces[k + g.stride][1].flux[0].max(0.) - faces[k][1].flux[0].min(0.);
    dt * (x / dx + y / dy)
}

fn budget(
    &(g, first, faces, t): &(&Grid, &[First], &[[Face; 2]], Trial),
    start: usize,
    out: &mut [f64],
    block: &mut Block,
) {
    block.limited = false;
    for (j, factor) in out.iter_mut().enumerate() {
        let k = start + j;
        *factor = 1.;
        let h = first[k].q[0];
        if h == 0. {
            continue;
        }
        let loss = outgoing(g, faces, k, t.dt, 0);
        if loss >= h {
            block.limited = true;
            *factor = (1. - 2e-15) * h / loss;
        }
    }
}

struct Update<'a> {
    origin: usize,
    grid: &'a Grid,
    state: &'a State,
    first: &'a [First],
    mid: &'a [Trace],
    faces: &'a [[Face; 2]],
    donor: &'a [f64],
    trial: Trial,
}

impl Update<'_> {
    #[inline]
    fn limited<const SCALE: bool>(&self, k: usize, axis: usize) -> Q {
        let q = self.faces[k - self.origin][axis].flux;
        if !SCALE {
            return q;
        }
        let scale = self.donor[if q[0] > 0. {
            k - self.grid.width(axis)
        } else {
            k
        }];
        [scale * q[0], scale * q[1], scale * q[2]]
    }
}

fn advance(ctx: &Update, start: usize, out: &mut [Water], b: &mut Block) {
    match (b.interior, b.scale) {
        (true, false) => correct::<true, false, false>(ctx, start, out, b),
        (false, false) => correct::<false, false, false>(ctx, start, out, b),
        (true, true) => correct::<true, true, false>(ctx, start, out, b),
        (false, true) => correct::<false, true, false>(ctx, start, out, b),
    }
}

fn propose(ctx: &Update, start: usize, out: &mut [Water], b: &mut Block) {
    if b.interior {
        correct::<true, false, true>(ctx, start, out, b);
    } else {
        correct::<false, false, true>(ctx, start, out, b);
    }
}

fn correct<const INTERIOR: bool, const SCALE: bool, const CHECK: bool>(
    ctx: &Update,
    start: usize,
    out: &mut [Water],
    b: &mut Block,
) {
    let g = ctx.grid;
    let t = ctx.trial;
    b.pending_wet = false;
    let mut capacity = Capacity::default();
    for (j, w) in out.iter_mut().enumerate() {
        let k = start + j;
        let geom = &g.geo[k];
        *w = ctx.state.water[k];
        let mut q = ctx.first[k].q;
        if CHECK && q[0] != 0. && outgoing(g, ctx.faces, k, t.dt, ctx.origin) >= q[0] {
            b.limited = true;
            return;
        }
        for axis in 0..2 {
            let d = g.width(axis);
            let mut lo = ctx.limited::<SCALE>(k, axis);
            w.flux[axis] = lo[0];
            let span = t.dt * geom.size[1 - axis];
            w.volume[axis] += span * lo[0];
            if !INTERIOR && !geom.live {
                continue;
            }
            let mut hi = ctx.limited::<SCALE>(k + d, axis);
            if !INTERIOR && !g.geo[k - d].live {
                w.incoming += span * lo[0].max(0.);
                w.outgoing -= span * lo[0].min(0.);
            }
            if !INTERIOR && !g.geo[k + d].live {
                w.incoming -= span * hi[0].min(0.);
                w.outgoing += span * hi[0].max(0.);
            }
            lo[axis + 1] -= ctx.faces[k - ctx.origin][axis].pressure[1];
            hi[axis + 1] -= ctx.faces[k + d - ctx.origin][axis].pressure[0];
            let dt_dx = t.dt / geom.size[axis];
            for m in 0..3 {
                q[m] += dt_dx * (lo[m] - hi[m]);
            }
        }
        if !INTERIOR && !geom.live {
            continue;
        }
        let trace = &ctx.mid[k - ctx.origin];
        for axis in 0..2 {
            q[axis + 1] -=
                t.dt / geom.size[axis] * g.gravity * trace.mid[0] * trace.slopes[axis][0];
        }
        if q[0] < 0. || !finite(q) {
            b.invalid = true;
            continue;
        }
        let c = &ctx.state.controls[k];
        let half = 0.5 * t.dt;
        let first = ctx.first[k].taken;
        let mut routed;
        let loss = if g.routed && c.f0 == 0. && c.cond == 0. {
            // Carry demand left unsatisfied before the face update, only
            // for the constant contact sink (fv2_kernels.routed_sink_rate).
            routed = *c;
            routed.sink += (c.sink - first / half).max(0.);
            &routed
        } else {
            c
        };
        let (end, taken) = g.source(
            g.drag(q, c.n, half),
            w.soil + first,
            loss,
            t.rain[1],
            half,
            &mut capacity,
        );
        w.q = end;
        w.peak = w.peak.max(end[0]);
        w.soil += first + taken;
        w.added += t.dt * (c.rain + c.mult * (0.5 * (t.rain[0] + t.rain[1])));
        b.pending_wet |= end[0] > 0.;
        b.invalid |= !finite(end) || end[0] < 0.;
    }
}

impl Engine {
    pub fn check(&self) -> Result<[f64; 6]> {
        let [water, soil, rain, inflow, outflow] = self.grid.totals(&self.state.water);
        let exported = match &self.network {
            Some(net) => net.exported(&self.state.records),
            None => 0.,
        };
        let net = inflow - outflow - exported;
        let residual = water + soil - rain - net - self.state.initial;
        let scale = water.abs() + soil + rain + net.abs() + self.state.initial;
        if !scale.is_finite() || !residual.is_finite() || residual.abs() > 1e-10 * scale.max(1.) {
            return Err(format!("surface water balance failed: {residual}"));
        }
        Ok([water, soil, rain, inflow, outflow, residual])
    }

    pub fn run(
        &mut self,
        duration: f64,
        limit: usize,
        single: bool,
        clock: bool,
        fixed: &[f64],
        mut linear: Option<&mut crate::linear::Actions>,
    ) -> Result<Vec<f64>> {
        if self.failed {
            return Err("restore a checkpoint after a failed interval".into());
        }
        self.failed = true;
        self.metrics = Metrics::default();
        let start = self.state.time;
        let end = if fixed.is_empty() {
            start + duration
        } else {
            fixed[fixed.len() - 2] + fixed[fixed.len() - 1]
        };
        if !end.is_finite() || end <= start || limit == 0 {
            return Err("invalid surface interval".into());
        }
        let mut v = vec![0.0_f64; if self.gravity.is_some() { 96 } else { 86 }];
        if let Some(p) = &mut self.gravity {
            p.stats = Default::default();
        }
        v[4] = f64::INFINITY;
        let mut steps = 0;
        let mut proposal = self.state.next;
        let timer = Instant::now();
        while self.state.time < end && steps < limit {
            let time = self.state.time;
            let mut dt = (end - time).min(self.grid.max_dt);
            if proposal > 0. {
                dt = dt.min(proposal);
            }
            if !fixed.is_empty() {
                if fixed[2 * steps] != time {
                    return Err("surface replay clock mismatch".into());
                }
                dt = fixed[2 * steps + 1];
            }
            let trial = self.state.trial(dt)?;
            if !fixed.is_empty() && trial.dt != dt {
                return Err("surface replay crosses forcing knot".into());
            }
            let dt = trial.dt;
            let bound = self.attempt(trial)?;
            proposal = 0.95 * bound;
            let rule = self.grid.predictor;
            if rule == 2 || (rule == 1 && (dt > bound || bound > 1.2 * dt)) {
                let product = dt * bound;
                if product > 0. && product.is_finite() {
                    let safety = if rule == 2 || dt > bound { 0.90 } else { 0.95 };
                    proposal = safety * product.sqrt();
                }
            }
            if dt > bound {
                if !fixed.is_empty() {
                    return Err("surface replay exceeds midpoint CFL limit".into());
                }
                v[6] += 1.;
                continue;
            }
            // accept() has swapped the previous water into pending.
            self.history.accept(time, dt, &self.pending);
            if let Some(actions) = linear.as_deref_mut() {
                actions.tangent(self, time, trial)?;
            }
            self.state.time += dt;
            self.state.steps += 1;
            self.state.next = proposal;
            steps += 1;
            v[4] = v[4].min(dt);
            v[5] = v[5].max(dt);
            v[21] += dt * dt;
            let bin = (((dt.to_bits() >> 52) as i32) - 1023 + 32).clamp(0, 63);
            v[22 + bin as usize] += 1.;
            if clock {
                v.extend_from_slice(&[time, dt]);
            }
        }
        v[16] = timer.elapsed().as_secs_f64();
        if !single && self.state.time < end {
            return Err("surface step limit exceeded".into());
        }
        let audit = Instant::now();
        let [water, soil, rain, inflow, outflow, residual] = self.check()?;
        v[17] = audit.elapsed().as_secs_f64();
        v[1] = self.state.time - start;
        v[2] = self.state.time;
        v[3] = steps as f64;
        v[7] = inflow;
        v[8] = outflow;
        v[9] = self.state.steps as f64;
        v[11..16].copy_from_slice(&[water, soil, rain, inflow - outflow, residual]);
        v[18] = 1.;
        v[19] = -1.;
        v[20] = self.state.next;
        if let Some(p) = &self.gravity {
            v[86..96].copy_from_slice(&p.stats.report());
        }
        self.failed = false;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draining_donor_across_strip_boundary() {
        // Inject a candidate face rate after the CFL test. The receiver
        // belongs to the next strip and must see the same scaled volume.
        let stride = 3 * BLOCK;
        let n = 3 * stride;
        let mut grid = Grid {
            nx: 2 * BLOCK,
            ny: 1,
            stride,
            geo: vec![
                Geometry {
                    size: [1., 1.],
                    ..Geometry::default()
                };
                n
            ],
            gravity: 9.81,
            dry: 1e-8,
            cfl: 0.4,
            max_dt: 1.,
            min_dt: 0.,
            stage: Stage::Velocity,
            constant_free: false,
            low_froude: false,
            mixed: false,
            graded: false,
            routed: false,
            limiter: 1,
            directional: false,
            predictor: 0,
            mode: Mode::Dense,
        };
        let k = stride + BLOCK - 1;
        grid.geo[k].live = true;
        grid.geo[k + 1].live = true;
        let mut state = State {
            records: Default::default(),
            water: vec![Water::default(); n],
            hazard: Vec::new(),
            controls: vec![Control::default(); n].into(),
            bed: Default::default(),
            curves: Default::default(),
            initial: 1.,
            time: 0.,
            steps: 0,
            next: 0.5,
        };
        state.water[k].q[0] = 1.;
        let mut e = Engine::new(grid, state);
        let t = Trial {
            dt: 0.5,
            ..Trial::default()
        };
        e.select(t);
        e.first[k].q[0] = 1.;
        e.faces[k + 1][0].flux[0] = 4.;
        e.finish_trial(t, 0.5, false).unwrap();
        let moved = 1. - 2e-15;
        assert_eq!(e.state.water[k].q[0], 1. - moved);
        assert_eq!(e.state.water[k + 1].q[0], moved);
        assert_eq!(e.state.water[k + 1].volume[0], moved);
        assert_eq!(e.donor[k], 0.5 * moved);
        e.check().unwrap();
        e.faces[k + 1][0].flux[0] = -0.25;
        for _ in 0..2 {
            e.select(t);
            for i in [k, k + 1] {
                e.first[i].q = e.state.water[i].q;
            }
            e.finish_trial(t, 0.5, false).unwrap();
            assert_eq!(e.donor[k], 1.);
            e.check().unwrap();
        }
        assert_eq!(e.metrics.fused_budgets, 1);
        assert_eq!(e.state.water[k + 1].volume[0], moved - 0.25);
    }
}
