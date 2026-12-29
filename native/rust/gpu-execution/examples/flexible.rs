// SPDX-License-Identifier: AGPL-3.0-only
//! Solve a complete frozen FP64 equation with flexible GMRES. Rust
//! handles the small Hessenberg problem. Vectors, the hierarchy and all
//! products within a column stay on one device. No application dispatch.
#[cfg(feature = "vulkan")]
#[path = "support/balance.rs"]
mod balance;
#[cfg(feature = "vulkan")]
#[path = "support/cartesian.rs"]
mod cartesian;
#[path = "support/cycle.rs"]
mod cycle;
#[path = "support/stencil.rs"]
mod stencil;
mod support;
use gpu_execution::{kernel, reduction::TiledDot, Buffer, Device, PackedStencil, TwoColourCycle};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{BufReader, Read},
    time::Instant,
};
use support::{field, indices, Result};

#[kernel]
fn initialize(
    i: usize,
    order: &[i32],
    w: &[f64],
    #[gather(order)] scale: &[f64],
    v: &mut [f64],
    #[scatter(order)] b: &mut [f64],
    norm: f64,
) {
    let t = order[i] as usize;
    let q = w[i] / norm;
    v[i] = q;
    b[t] = q * scale[t];
}
// A batch may compute a few unused columns after a stopping event.
// Never divide by a zero norm on such lanes. The host still checks all
// accepted columns in order before consuming any correction.
#[kernel]
fn continue_basis(
    i: usize,
    order: &[i32],
    w: &[f64],
    #[gather(order)] scale: &[f64],
    v: &mut [f64],
    #[scatter(order)] b: &mut [f64],
    #[range_input(count)] products: &[f64],
    count: i32,
) {
    let t = order[i] as usize;
    let square = products[(count - 1) as usize];
    let mut q = 0.0f64;
    if square > 0.0f64 {
        q = w[i] / square.sqrt();
    }
    v[i] = q;
    b[t] = q * scale[t];
}

#[kernel]
fn add(i: usize, x: &mut [f64], z: &[f64], y: f64) {
    x[i] += z[i] * y;
}
// Keep the same ordered additions, but load and store the running
// correction only once per group. Never include speculative columns.
#[kernel]
fn add_four(
    i: usize,
    x: &mut [f64],
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    u: f64,
    v: f64,
    w: f64,
    y: f64,
) {
    let mut q = x[i];
    q += a[i] * u;
    q += b[i] * v;
    q += c[i] * w;
    q += d[i] * y;
    x[i] = q;
}
#[kernel]
fn residual(i: usize, rhs: &[f64], w: &mut [f64]) {
    w[i] = rhs[i] - w[i];
}

#[derive(Clone, Copy)]
struct Limits {
    restart: usize,
    budget: usize,
    beta: f64,
    target: f64,
}
struct Equation {
    limits: Limits,
    rhs: Vec<f64>,
    iterations: usize,
    restarts: usize,
    last: f64,
    correction: Vec<f64>,
}
impl Equation {
    fn read(file: File, n: usize) -> Result<Self> {
        let mut input = BufReader::new(file);
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        let dims = indices(&mut input, 3)?;
        if &magic != b"FP64FS01"
            || dims[0] as usize != n
            || !(1..=64).contains(&dims[1])
            || !(1..=100000).contains(&dims[2])
        {
            return Err("invalid linear header".into());
        }
        let start = field(&mut input, 2)?;
        let rhs = field(&mut input, n)?;
        let steps = indices(&mut input, 2)?;
        let last = field(&mut input, 1)?[0];
        let correction = field(&mut input, n)?;
        if input.read(&mut [0; 1])? != 0
            || start[1] <= 0.
            || start[0] <= start[1]
            || last < 0.
            || last > start[1]
            || !(1..=dims[2]).contains(&steps[0])
            || !(0..steps[0]).contains(&steps[1])
        {
            return Err("invalid linear reference or target".into());
        }
        Ok(Self {
            limits: Limits {
                restart: dims[1] as usize,
                budget: dims[2] as usize,
                beta: start[0],
                target: start[1],
            },
            rhs,
            iterations: steps[0] as usize,
            restarts: steps[1] as usize,
            last,
            correction,
        })
    }
}

// Capture fixed resident work. The first normalization in each batch,
// Hessenberg decisions, restart and true residual checks remain live.
#[cfg(feature = "vulkan")]
struct RecordedBatch {
    first: usize,
    count: usize,
    graph: cubecl::client::Graph,
    dispatches: usize,
}

#[cfg(feature = "vulkan")]
fn graph_error(e: impl std::fmt::Debug) -> String {
    format!("column recording or replay failed {e:?}")
}

struct Workspace {
    // Graphs must drop before any of their captured storage.
    #[cfg(feature = "vulkan")]
    recorded: Vec<RecordedBatch>,
    replays: usize,
    replay_dispatches: usize,
    op: PackedStencil,
    fields: Buffer<f64>,
    plan: TwoColourCycle,
    order: Buffer<i32>,
    scale: Buffer<f64>,
    rhs: Buffer<f64>,
    b: Buffer<f64>,
    w: Buffer<f64>,
    v: Vec<Buffer<f64>>,
    z: Vec<Buffer<f64>>,
    x: Buffer<f64>,
    dot: TiledDot,
    products: Buffer<f64>,
    norm: Buffer<f64>,
    pending: Buffer<f64>,
    launched: usize,
}
struct Block {
    columns: Vec<Vec<f64>>,
    rotations: Vec<(f64, f64)>,
    g: Vec<f64>,
}

impl Block {
    fn new(beta: f64) -> Self {
        Self {
            columns: Vec::new(),
            rotations: Vec::new(),
            g: vec![beta],
        }
    }
    // Two ordered modified Gram-Schmidt passes, then the squared norm.
    fn append(&mut self, products: &[f64]) -> Result<(f64, bool)> {
        let j = self.columns.len();
        let mut h = Vec::with_capacity(j + 1);
        let mut square = 0.;
        for k in 0..=j {
            let a = products[k] + products[k + j + 1];
            h.push(a);
            square += a * a;
        }
        let r = products[2 * (j + 1)].sqrt();
        if !r.is_finite() || !square.is_finite() {
            return Err("invalid projected norm".into());
        }
        let happy = r <= 1e-14 * square.sqrt().max(f64::MIN_POSITIVE);
        for (k, &(c, s)) in self.rotations.iter().enumerate() {
            let (a, b) = (h[k], h[k + 1]);
            h[k] = c * a + s * b;
            h[k + 1] = -s * a + c * b;
        }
        let a = h[j];
        let larger = a.abs().max(r);
        let ratio = a.abs().min(r) / larger;
        let den = larger * (1. + ratio * ratio).sqrt();
        if !den.is_finite() || den == 0. {
            return Err("singular Hessenberg column".into());
        }
        let (c, s) = (a / den, r / den);
        h[j] = den;
        self.rotations.push((c, s));
        self.columns.push(h);
        self.g.push(-s * self.g[j]);
        self.g[j] *= c;
        Ok((r, happy))
    }
    fn coefficients(mut self) -> Result<Vec<f64>> {
        self.g.pop();
        for i in (0..self.g.len()).rev() {
            let mut y = self.g[i];
            for j in i + 1..self.g.len() {
                y -= self.columns[j][i] * self.g[j];
            }
            self.g[i] = y / self.columns[i][i];
            if !self.g[i].is_finite() {
                return Err("invalid correction".into());
            }
        }
        Ok(self.g)
    }
}

impl Workspace {
    fn new(
        d: &Device,
        order: &[i32],
        fields: &[f64],
        op: PackedStencil,
        plan: TwoColourCycle,
        rhs: Buffer<f64>,
        restart: usize,
    ) -> Result<Self> {
        let n = order.len();
        let scale = &fields[fields.len() - n..];
        Ok(Workspace {
            #[cfg(feature = "vulkan")]
            recorded: Vec::new(),
            replays: 0,
            replay_dispatches: 0,
            op,
            fields: d.upload(fields)?,
            plan,
            order: d.upload(order)?,
            scale: d.upload(scale)?,
            rhs,
            b: d.empty(n)?,
            w: d.empty(n)?,
            v: Vec::new(),
            z: Vec::new(),
            x: d.empty(n)?,
            dot: TiledDot::new(d, n)?,
            products: d.zeros(2 * restart + 1)?,
            norm: d.empty(1)?,
            pending: d.zeros(4 * (2 * restart + 1))?,
            launched: 0,
        })
    }

    fn column(&mut self, j: usize) -> Result<()> {
        self.plan.apply(&self.b, &mut self.z[j])?;
        self.op.apply_dot(
            &self.fields,
            &self.z[j],
            &mut self.w,
            &self.v[0],
            &mut self.dot,
            &mut self.products,
        )?;
        self.dot
            .project_passes(&mut self.w, &self.v[..=j], 2, &mut self.products)?;
        Ok(())
    }

    fn reserve_columns(&mut self, end: usize) -> Result<()> {
        let d = self.rhs.device();
        while self.v.len() < end {
            self.v.push(d.empty(self.rhs.len())?);
            self.z.push(d.empty(self.rhs.len())?);
        }
        Ok(())
    }

    fn encode(&mut self, first: usize, count: usize) -> Result<()> {
        for k in 0..count {
            let j = first + k;
            if k > 0 {
                continue_basis(
                    self.rhs.device(),
                    self.rhs.len(),
                    &self.order,
                    &self.w,
                    &self.scale,
                    &mut self.v[j],
                    &mut self.b,
                    &self.products,
                    (2 * j + 1) as i32,
                )?;
            }
            self.column(j)?;
            if count > 1 {
                self.pending
                    .copy_from(&self.products, k * self.products.len(), 0, 2 * j + 3)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    fn record(&mut self, batch: usize, restart: usize) -> Result<()> {
        let device = self.rhs.device().clone();
        let client = &device
            .accelerator()
            .ok_or("expected an accelerator")?
            .client;
        if client.is_capturing() || !self.recorded.is_empty() {
            return Err("duplicate or nested capture".into());
        }
        for first in (0..self.v.len()).step_by(batch) {
            let count = batch.min(restart - first);
            self.reserve_columns(first + count)?;
            let before = device.stats();
            client.graph_prepare().map_err(graph_error)?;
            client.start_capture().map_err(graph_error)?;
            let result = self.encode(first, count);
            let capture = client.stop_capture();
            result?;
            let graph = capture.map_err(graph_error)?;
            let after = device.stats();
            if after.allocations != before.allocations
                || after.d2h_count != before.d2h_count
                || after.h2d_count != before.h2d_count
                || after.dispatches == before.dispatches
            {
                return Err("column must contain only resident dispatches".into());
            }
            self.recorded.push(RecordedBatch {
                first,
                count,
                graph,
                dispatches: after.dispatches - before.dispatches,
            });
        }
        Ok(())
    }

    fn run_batch(&mut self, first: usize, count: usize, replay: bool) -> Result<()> {
        self.launched += count;
        if !replay {
            return self.encode(first, count);
        }
        #[cfg(not(feature = "vulkan"))]
        return Err("replay requires the Vulkan feature".into());
        #[cfg(feature = "vulkan")]
        {
            // A remaining iteration budget may shorten the final batch.
            // Only exact recorded extents can use the fast path.
            let mut matching = None;
            for entry in &self.recorded {
                if entry.first == first && entry.count == count {
                    matching = Some(entry);
                    break;
                }
            }
            let Some(column) = matching else {
                return self.encode(first, count);
            };
            self.w.invalidate();
            self.products.invalidate();
            if count > 1 {
                self.b.invalidate();
                self.pending.invalidate();
            }
            for j in first..first + count {
                self.z[j].invalidate();
                if j > first {
                    self.v[j].invalidate();
                }
            }
            // SAFETY: this private workspace retains the immutable tables,
            // vectors and scratch for the full lifetime of every graph. No
            // binding is replaced. Capture, replay and blocking product reads
            // run in order on the same client, stream and thread.
            unsafe { column.graph.replay() }.map_err(graph_error)?;
            self.replays += 1;
            self.replay_dispatches += column.dispatches;
            Ok(())
        }
    }

    fn solve(
        &mut self,
        eq: Limits,
        replay: bool,
        fused: bool,
        batch: usize,
    ) -> Result<(usize, Vec<f64>)> {
        let d = &self.rhs.device().clone();
        let n = self.rhs.len();
        let mut iterations = 0;
        let mut beta = eq.beta;
        let mut estimate = eq.target;
        let mut norms = vec![beta];
        self.x.fill(0.)?;
        loop {
            let mut block = Block::new(beta);
            let mut length = beta;
            let mut estimated = false;
            let stride = self.products.len();
            'columns: for first in (0..eq.restart).step_by(batch) {
                let count = batch.min(eq.restart - first).min(eq.budget - iterations);
                if count == 0 {
                    return Err("Krylov budget exhausted".into());
                }
                self.reserve_columns(first + count)?;
                initialize(
                    d,
                    n,
                    &self.order,
                    if iterations == 0 { &self.rhs } else { &self.w },
                    &self.scale,
                    &mut self.v[first],
                    &mut self.b,
                    length,
                )?;
                self.run_batch(first, count, replay)?;
                let data = if count > 1 {
                    self.pending.read()?
                } else {
                    self.products.read()?
                };
                for (k, products) in data.chunks_exact(stride).take(count).enumerate() {
                    let (next, happy) = block.append(products)?;
                    length = next;
                    iterations += 1;
                    estimated = !happy && block.g[first + k + 1].abs() <= estimate;
                    if happy || estimated {
                        break 'columns;
                    }
                }
            }
            let y = block.coefficients()?;
            let mut j = 0;
            if batch == 4 {
                while j + 4 <= y.len() {
                    add_four(
                        d,
                        n,
                        &mut self.x,
                        &self.z[j],
                        &self.z[j + 1],
                        &self.z[j + 2],
                        &self.z[j + 3],
                        y[j],
                        y[j + 1],
                        y[j + 2],
                        y[j + 3],
                    )?;
                    j += 4;
                }
            }
            for k in j..y.len() {
                add(d, n, &mut self.x, &self.z[k], y[k])?;
            }
            if fused {
                self.op.residual_norm_squared(
                    &self.fields,
                    &self.x,
                    &mut self.w,
                    &self.rhs,
                    &mut self.dot,
                    &mut self.norm,
                )?;
            } else {
                self.op.apply(&self.fields, &self.x, &mut self.w)?;
                residual(d, n, &self.rhs, &mut self.w)?;
                self.dot.dot(&self.w, &self.w, &mut self.norm)?;
            }
            beta = self.norm.read()?[0].sqrt();
            if !beta.is_finite() {
                return Err("invalid true residual".into());
            }
            norms.push(beta);
            if beta <= eq.target {
                return Ok((iterations, norms));
            }
            if norms.len() >= 5 && beta >= 0.999 * norms[norms.len() - 5] {
                return Err("true residual stagnation".into());
            }
            if estimated {
                estimate *= 0.5;
            }
        }
    }
}

// Re-evaluate on the CPU independently of the accelerator and its
// reduction tree. Accumulate the squared residual in logical row order.
fn check(s: &stencil::Stencil, eq: &Equation, x: &[f64]) -> Result<(f64, f64)> {
    let n = x.len();
    let mut residual2 = 0.;
    let mut peak = 0.0f64;
    let mut difference = 0.0f64;
    for (i, &packed) in s.order.iter().enumerate() {
        let t = packed as usize;
        if !x[t].is_finite() {
            return Err("nonfinite correction".into());
        }
        peak = peak.max(eq.correction[t].abs());
        difference = difference.max((x[t] - eq.correction[t]).abs());
        let mut row = s.fields[s.width * n + t] * x[t];
        for k in 0..s.width {
            let slot = k * n + t;
            let j = s.links[slot];
            if j != -1 {
                let neighbour = if j >= 0 { x[j as usize] } else { 0. };
                row += s.fields[slot] * (x[t] - neighbour);
            }
        }
        let r = eq.rhs[i] - row / s.fields[(s.width + 1) * n + t];
        residual2 += r * r;
    }
    let norm = residual2.sqrt();
    if !norm.is_finite() || norm > eq.limits.target || peak == 0. || difference > peak * 1e-10 {
        return Err(format!(
            "independent residual {norm}, target {}, relative correction error {}",
            eq.limits.target,
            difference / peak
        )
        .into());
    }
    Ok((norm, difference / peak))
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let d = Device::open(args.next().ok_or("expected device")?.parse()?)?;
    let prefix = args.next().ok_or("expected fixture prefix")?;
    let repeat: usize = args.next().ok_or("expected count")?.parse()?;
    use gpu_execution::Target;
    let variant = args.next();
    #[cfg(feature = "vulkan")]
    if variant.as_deref() == Some("diffusion") {
        let output = args.next().ok_or("expected output file")?;
        let restart = args.next().as_deref().unwrap_or("24").parse()?;
        let batch = args.next().as_deref().unwrap_or("1").parse()?;
        if repeat == 0
            || !(1..=64).contains(&restart)
            || !matches!(batch, 1 | 2 | 4)
            || args.next().is_some()
        {
            return Err(
                "expected positive repeat count, restart 1 to 64 and batch 1, 2 or 4".into(),
            );
        }
        return balance::run(&d, &prefix, repeat, &output, restart, batch);
    }
    let paired = match variant.as_deref() {
        None => false,
        Some("replay" | "replay4")
            if cfg!(feature = "vulkan")
                && matches!(
                    d.target(),
                    Target::Vulkan | Target::VulkanIndex(_) | Target::Arc
                ) =>
        {
            true
        }
        Some("fused" | "batch2" | "batch4") => true,
        _ => return Err("expected replay or replay4 (Vulkan), fused, batch2 or batch4".into()),
    };
    if repeat == 0 || args.next().is_some() {
        return Err("expected device, fixture prefix and positive count".into());
    }
    let s = stencil::read(File::open(format!("{prefix}.ell"))?)?;
    let n = s.order.len();
    let eq = Equation::read(File::open(format!("{prefix}.fs"))?, n)?;
    let cycle = cycle::read(&d, File::open(format!("{prefix}.rb"))?)?;
    if cycle.rows[0] != n || s.x != cycle.expected {
        return Err("different stencil and hierarchy inputs".into());
    }
    let op = PackedStencil::new(&d, &s.order, &s.links)?;
    let scale = &s.fields[n * (s.width + 1)..];
    for (i, &packed) in s.order.iter().enumerate() {
        let t = packed as usize;
        let normalized = eq.rhs[i] / eq.limits.beta;
        if scale[t] <= 0.
            || (normalized - s.v[i]).abs() > 1e-13 * normalized.abs()
            || (s.v[i] * scale[t] - cycle.b[t]).abs() > 1e-13 * cycle.b[t].abs()
        {
            return Err(format!("inconsistent equation at {i}").into());
        }
    }
    let mut w = Workspace::new(
        &d,
        &s.order,
        &s.fields,
        op,
        cycle.plan,
        d.upload(&eq.rhs)?,
        eq.limits.restart,
    )?;
    w.dot.dot(&w.rhs, &w.rhs, &mut w.norm)?;
    if (w.norm.read()?[0].sqrt() - eq.limits.beta).abs() > eq.limits.beta * 1e-12 {
        return Err("wrong starting norm".into());
    }
    let mut samples = Vec::new();
    let mut first = Vec::new();
    #[cfg(feature = "vulkan")]
    let mut record_ns = 0;
    #[cfg(not(feature = "vulkan"))]
    let record_ns = 0;
    for round in 0..=repeat {
        for position in 0..=usize::from(paired) {
            let trial = paired && (round + position) % 2 == 1;
            let choice = if trial { variant.as_deref() } else { None };
            let replay = matches!(choice, Some("replay" | "replay4"));
            let fused = choice == Some("fused");
            let batch = match choice {
                Some("batch2") => 2,
                Some("batch4" | "replay4") => 4,
                _ => 1,
            };
            w.launched = 0;
            #[cfg(feature = "vulkan")]
            if round == 0 && replay {
                let record = Instant::now();
                w.record(batch, eq.limits.restart)?;
                d.synchronize()?;
                record_ns = record.elapsed().as_nanos();
            }
            w.replays = 0;
            w.replay_dispatches = 0;
            d.synchronize()?;
            let before = d.stats();
            let start = Instant::now();
            let (iterations, norms) = w.solve(eq.limits, replay, fused, batch)?;
            d.synchronize()?;
            let elapsed = start.elapsed().as_nanos();
            let after = d.stats();
            let x = w.x.read()?;
            let (verified, error) = check(&s, &eq, &x)?;
            if iterations != eq.iterations || norms.len() != eq.restarts + 2 {
                return Err(
                    format!("unexpected iterations {iterations}, history {norms:?}").into(),
                );
            }
            if first.is_empty() {
                first.extend(x.into_iter().map(f64::to_bits));
            } else if first.iter().copied().ne(x.into_iter().map(f64::to_bits)) {
                return Err("nonrepeatable correction".into());
            }
            if replay && w.replays == 0 {
                return Err("no recorded batch was replayed".into());
            }
            samples.push(json!({"round":round,"position":position,"trial":trial,"fused":fused,"batch":batch,"launched":w.launched,"replay":replay,"replays":w.replays,"wall_ns":elapsed,"true_norms":norms,"iterations":iterations,
            "verified_norm":verified,"relative_inf":error,"dispatches":after.dispatches-before.dispatches+w.replay_dispatches,
            "downloads":after.d2h_count-before.d2h_count,"download_bytes":after.d2h_bytes-before.d2h_bytes,
            "uploads":after.h2d_count-before.h2d_count,"allocations":after.allocations-before.allocations}));
        }
    }
    println!(
        "{}",
        json!({"adapter":d.adapter(),"record_ns":record_ns,"n":n,"restart":eq.limits.restart,"target":eq.limits.target,"budget":eq.limits.budget,
        "levels":cycle.rows,"basis_columns":w.v.len(),"peak_bytes":d.stats().peak_bytes,"samples":samples,
        "reference_norm":eq.last,"reference_product":s.product,"reference_rows":s.expected.len()})
    );
    Ok(())
}
