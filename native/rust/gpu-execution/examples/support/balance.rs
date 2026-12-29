// SPDX-License-Identifier: AGPL-3.0-only
//! Static diffusion example. The only initial data are the unshifted
//! stencil, its hierarchy, prescribed values, source and starting field.
//! Residuals use physical face differences, never the correction stencil.
use super::{cartesian, Limits, Result, Workspace};
use cubecl::prelude::*;
use gpu_execution::{Buffer, Device, PackedStencil, TwoColourCycle, TwoColourLevel};
use serde_json::json;
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

// As in TiledDot, order logical lanes explicitly on a 32-wide subgroup.
// The fallback uses shared memory for the same five additions.
#[cube]
fn lane(#[comptime] shuffle: bool) -> usize {
    if comptime!(shuffle) {
        PLANE_POS as usize * 32usize + UNIT_POS_PLANE as usize
    } else {
        UNIT_POS as usize
    }
}

#[cube]
fn combine(a: f64, b: f64, #[comptime] peak: bool) -> f64 {
    if comptime!(peak) {
        a.max(b)
    } else {
        a + b
    }
}

#[cube]
fn tree(term: f64, local: usize, #[comptime] shuffle: bool, #[comptime] peak: bool) -> f64 {
    let mut value = term;
    if comptime!(shuffle) {
        #[unroll]
        for power in 0u32..5u32 {
            value = combine(value, plane_shuffle_down(value, 16u32 >> power), peak);
        }
    } else {
        let mut scratch: Shared<[f64]> = Shared::new_slice(256usize);
        scratch[local] = term;
        #[unroll]
        for power in 0u32..5u32 {
            sync_cube();
            let step = 16usize >> power;
            if local % 32usize < step {
                value = combine(value, scratch[local + step], peak);
                scratch[local] = value;
            }
        }
        sync_cube();
    }
    value
}

#[cube]
fn emit(out: &mut [f64], local: usize, slot: usize, term: f64, #[comptime] shuffle: bool) {
    let value = tree(term, local, shuffle, false);
    if local % 32usize == 0usize {
        out[slot * out.len() / 7usize + CUBE_POS * 8usize + local / 32usize] = value;
    }
}

#[cube(launch)]
fn evaluate(
    inverse: &[i32],
    links: &[i32],
    fields: &[f64],
    inputs: &[f64],
    head: &[f64],
    rhs: &mut [f64],
    out: &mut [f64],
    negative_zero: f64,
    #[comptime] width: usize,
    #[comptime] shuffle: bool,
) {
    let local = lane(shuffle);
    let i = CUBE_POS * 256usize + local;
    let n = head.len();
    let mut flow = 0.0f64;
    let mut scaled = 0.0f64;
    let mut equivalent = 0.0f64;
    let mut gross = 0.0f64;
    let mut failed = 0.0f64;
    if i < n {
        let h = head[i];
        let q = inputs[i];
        let mut div = 0.0f64;
        let mut through = q.abs();
        gross = through;
        let mut anchor = 0.0f64;
        let mut roundoff = 0.0f64;
        #[unroll]
        for k in 0usize..width {
            let slot = k * n + i;
            let j = links[slot];
            let c = fields[slot];
            let mut other = 0.0f64;
            if j >= 0i32 {
                other = head[j as usize];
            } else if j < -1i32 {
                other = inputs[n + (-2i32 - j) as usize];
            }
            // Explicit rounding before addition, also for opposing fluxes.
            let flux = fma(c, h - other, negative_zero);
            div += flux;
            through += flux.abs();
            if j < 0i32 {
                gross += flux.abs();
                anchor += c;
            }
            if flux != 0.0f64 {
                roundoff += 2.220446049250313e-16f64 * (h.abs() + other.abs()) * c;
            }
        }
        flow = q - div;
        scaled = flow / fields[(width + 1usize) * n + i];
        if anchor > 0.0f64 || q != 0.0f64 || flow.abs() > 1.0e-12f64 {
            equivalent = scaled;
        }
        let mut allowance = (through * 1.0e-11f64).max(1.0e-12f64);
        if anchor > 0.0f64 {
            allowance = anchor * 1.0e-6f64;
        }
        let tolerance = allowance + roundoff;
        if !(flow.abs() <= tolerance
            && tolerance <= 1.7976931348623157e308f64
            && h.abs() < 1.0e20f64)
        {
            failed = 1.0f64;
        }
        rhs[inverse[i] as usize] = scaled;
    }
    emit(out, local, 0usize, scaled * scaled, shuffle);
    emit(out, local, 1usize, flow * flow, shuffle);
    emit(out, local, 2usize, equivalent * equivalent, shuffle);
    emit(out, local, 3usize, flow.abs(), shuffle);
    emit(out, local, 4usize, gross, shuffle);
    emit(out, local, 5usize, flow, shuffle);
    emit(out, local, 6usize, failed, shuffle);
}

#[cube(launch)]
fn correction(x: &[f64], out: &mut [f64], #[comptime] shuffle: bool) {
    let local = lane(shuffle);
    let i = CUBE_POS * 256usize + local;
    let mut term = 0.0f64;
    if i < x.len() {
        term = x[i].abs();
    }
    let peak = tree(term, local, shuffle, true);
    if local % 32usize == 0usize {
        out[i / 32usize] = peak;
    }
}

#[cube(launch)]
fn finish(
    partials: &[f64],
    metrics: &mut [f64],
    #[comptime] shuffle: bool,
    #[comptime] peak: bool,
) {
    let local = lane(shuffle);
    let len = partials.len() / 7usize;
    let mut leaders: Shared<[f64]> = Shared::new_slice(8usize);
    let mut k = local * 8usize;
    let mut sum = 0.0f64;
    while k < len {
        let base = CUBE_POS * len + k;
        let mut block = partials[base];
        #[unroll]
        for j in 1usize..8usize {
            block = combine(block, partials[base + j], peak);
        }
        sum = combine(sum, block, peak);
        k += 2048usize;
    }
    let total = tree(sum, local, shuffle, peak);
    if local % 32usize == 0usize {
        leaders[local / 32usize] = total;
    }
    sync_cube();
    if local == 0usize {
        let mut result = leaders[0usize];
        #[unroll]
        for j in 1usize..8usize {
            result = combine(result, leaders[j], peak);
        }
        metrics[CUBE_POS] = result;
    }
}

#[gpu_execution::kernel]
fn trial(i: usize, base: &[f64], delta: &[f64], out: &mut [f64], alpha: f64) {
    out[i] = base[i] + alpha * delta[i];
}

struct State {
    width: usize,
    inverse: Buffer<i32>,
    links: Buffer<i32>,
    inputs: Buffer<f64>,
    parts: Buffer<f64>,
    stats: Buffer<f64>,
    head: Buffer<f64>,
    candidate: Buffer<f64>,
    restart: usize,
    shuffle: bool,
}

struct Metrics {
    beta: f64,
    physical: f64,
    head: f64,
    relative: f64,
    balance: f64,
    failed: f64,
}

impl Metrics {
    fn accepted(&self) -> bool {
        self.failed == 0. && self.head <= 1e-6 && (self.physical <= 1e-12 || self.relative <= 1e-11)
    }
    fn merit(&self, previous: &Self) -> f64 {
        (self.physical / previous.physical.max(1e-12))
            .max(self.head / previous.head.max(1e-6))
            .powi(2)
    }
}

impl State {
    fn evaluate(&mut self, w: &mut Workspace, candidate: bool) -> Result<Metrics> {
        let d = w.rhs.device().clone();
        let client = &d.accelerator().ok_or("expected a Vulkan device")?.client;
        let n = w.rhs.len();
        let dim = CubeDim::new_1d(256);
        self.parts.invalidate();
        self.stats.invalidate();
        w.rhs.invalidate();
        let h = if candidate {
            &self.candidate
        } else {
            &self.head
        };
        evaluate::launch(
            client,
            CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
            dim,
            self.inverse.arg(),
            self.links.arg(),
            w.fields.arg(),
            self.inputs.arg(),
            h.arg(),
            w.rhs.arg(),
            self.parts.arg(),
            -0.0,
            self.width,
            self.shuffle,
        );
        d.submitted();
        finish::launch(
            client,
            CubeCount::Static(7, 1, 1),
            dim,
            self.parts.arg(),
            self.stats.arg(),
            self.shuffle,
            false,
        );
        d.submitted();
        let a = self.stats.read()?;
        for &x in &a {
            if !x.is_finite() {
                return Err("nonfinite physical metric".into());
            }
        }
        let relative = a[3] / a[4].max(f64::MIN_POSITIVE);
        if !relative.is_finite() {
            return Err("nonfinite relative imbalance".into());
        }
        Ok(Metrics {
            beta: a[0].sqrt(),
            physical: (a[1] / n as f64).sqrt(),
            head: (a[2] / n as f64).sqrt(),
            relative,
            balance: a[5],
            failed: a[6],
        })
    }
    fn peak(&mut self, w: &mut Workspace) -> Result<f64> {
        let d = w.x.device();
        let client = &d.accelerator().ok_or("expected a Vulkan device")?.client;
        let dim = CubeDim::new_1d(256);
        self.parts.invalidate();
        w.norm.invalidate();
        correction::launch(
            client,
            CubeCount::Static(w.x.len().div_ceil(256) as u32, 1, 1),
            dim,
            w.x.arg(),
            self.parts.arg(),
            self.shuffle,
        );
        d.submitted();
        finish::launch(
            client,
            CubeCount::Static(1, 1, 1),
            dim,
            self.parts.arg(),
            w.norm.arg(),
            self.shuffle,
            true,
        );
        d.submitted();
        let result = w.norm.read()?[0];
        if !result.is_finite() {
            return Err("invalid correction".into());
        }
        Ok(result)
    }

    fn solve(
        &mut self,
        w: &mut Workspace,
        batch: usize,
        replay: bool,
    ) -> Result<serde_json::Value> {
        let d = w.rhs.device().clone();
        let mut history = Vec::new();
        let mut old = self.evaluate(w, false)?;
        let mut linear_ns = 0;
        while !old.accepted() {
            if history.len() >= 2000 || old.beta == 0. {
                return Err("outer iteration limit or zero correction with failing balance".into());
            }
            let limits = Limits {
                restart: self.restart,
                budget: 2000,
                beta: old.beta,
                target: (0.01 * old.beta).max(f64::MIN_POSITIVE),
            };
            let start = Instant::now();
            let (iterations, norms) = w.solve(limits, replay, true, batch)?;
            linear_ns += start.elapsed().as_nanos();
            let peak = self.peak(w)?;
            let mut alpha = if peak > 50. { 50. / peak } else { 1. };
            let mut backtracks = 0;
            loop {
                trial(&d, w.x.len(), &self.head, &w.x, &mut self.candidate, alpha)?;
                let next = self.evaluate(w, true)?;
                if next.accepted() || next.merit(&old) < old.merit(&old) {
                    std::mem::swap(&mut self.head, &mut self.candidate);
                    old = next;
                    break;
                }
                backtracks += 1;
                if backtracks >= 20 {
                    return Err("line search failed".into());
                }
                alpha *= 0.5;
            }
            history.push(
                json!({"iterations":iterations,"true_norms":norms,"target":limits.target,
                                "alpha":alpha,"peak":peak,"backtracks":backtracks}),
            );
        }
        Ok(
            json!({"steps":history,"rms":old.physical,"relative":old.relative,"head_rms":old.head,
                  "local_failures":old.failed,"signed":old.balance,"linear_ns":linear_ns}),
        )
    }
}

pub(super) fn run(
    d: &Device,
    model: &str,
    repeat: usize,
    output: &str,
    restart: usize,
    batch: usize,
) -> Result<()> {
    let start = Instant::now();
    let mut s = cartesian::read(File::open(model)?)?;
    let setup_cpu_ns = start.elapsed().as_nanos();
    let n = s.order.len();
    if d.accelerator().is_none() {
        return Err("expected a Vulkan device".into());
    }
    let mut levels = Vec::new();
    let mut rows = Vec::new();
    for l in &s.levels {
        levels.push(TwoColourLevel {
            red: l.red,
            links: &l.links,
            weights: &l.weights,
            diagonal: &l.diagonal,
            children: &l.children,
            gain: 1.7,
        });
        rows.push(l.diagonal.len());
    }
    let plan = TwoColourCycle::new(d, &levels, 7)?;
    drop(levels);
    drop(s.levels);
    // Physical boundary conditions retain distinct indices. The
    // correction at every prescribed site is exactly zero.
    let links = d.upload(&s.links)?;
    for j in &mut s.links {
        *j = (*j).max(-2);
    }
    let op = PackedStencil::new(d, &s.order, &s.links)?;
    drop(s.links);
    let initial = d.upload(&s.initial)?;
    let inputs = d.upload(&s.inputs)?;
    let mut inverse = vec![0; n];
    for (i, &t) in s.order.iter().enumerate() {
        inverse[t as usize] = i as i32;
    }
    let mut w = Workspace::new(d, &s.order, &s.fields, op, plan, d.empty(n)?, restart)?;
    drop(s.fields);
    drop(s.inputs);
    drop(s.initial);
    let mut state = State {
        width: 6,
        inverse: d.upload(&inverse)?,
        links,
        inputs,
        parts: d.empty(7 * 8 * n.div_ceil(256))?,
        stats: d.empty(7)?,
        head: d.empty(n)?,
        candidate: d.empty(n)?,
        restart,
        shuffle: w.dot.uses_shuffle(),
    };
    d.synchronize()?;
    let setup_ns = start.elapsed().as_nanos();
    let mut record_ns = 0;
    let mut first = Vec::new();
    let mut samples = Vec::new();
    for round in 0..=repeat {
        for position in 0..2 {
            let replay = (round + position) % 2 == 1;
            if round == 0 && replay {
                let start = Instant::now();
                w.record(batch, restart)?;
                d.synchronize()?;
                record_ns = start.elapsed().as_nanos();
            }
            let start = Instant::now();
            state.head.copy_from(&initial, 0, 0, n)?;
            d.synchronize()?;
            let restore_ns = start.elapsed().as_nanos();
            w.launched = 0;
            w.replays = 0;
            w.replay_dispatches = 0;
            let before = d.stats();
            let start = Instant::now();
            let result = state.solve(&mut w, batch, replay)?;
            d.synchronize()?;
            let wall_ns = start.elapsed().as_nanos();
            let after = d.stats();
            let h = state.head.read()?;
            if first.is_empty() {
                first = h;
            } else if first
                .iter()
                .copied()
                .map(f64::to_bits)
                .ne(h.into_iter().map(f64::to_bits))
            {
                return Err("different final fields across identical starts".into());
            }
            samples.push(json!({"round":round,"position":position,"replay":replay,"replays":w.replays,
                "launched":w.launched,"wall_ns":wall_ns,"restore_ns":restore_ns,"result":result,
                "dispatches":after.dispatches-before.dispatches+w.replay_dispatches,
                "downloads":after.d2h_count-before.d2h_count,"download_bytes":after.d2h_bytes-before.d2h_bytes,
                "uploads":after.h2d_count-before.h2d_count,"allocations":after.allocations-before.allocations}));
        }
    }
    let mut writer = BufWriter::new(File::create(output)?);
    for &t in &s.order {
        writer.write_all(&first[t as usize].to_le_bytes())?;
    }
    writer.flush()?;
    println!(
        "{}",
        json!({"adapter":d.adapter(),"setup_ns":setup_ns,"record_ns":record_ns,"rows":n,
                         "levels":rows,"setup_cpu_ns":setup_cpu_ns,"restart":restart,"batch":batch,"peak_bytes":d.stats().peak_bytes,
                         "basis_columns":w.v.len(),"samples":samples})
    );
    Ok(())
}
