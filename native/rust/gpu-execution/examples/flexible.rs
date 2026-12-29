// SPDX-License-Identifier: AGPL-3.0-only
//! Solve a complete frozen FP64 equation with flexible GMRES. Rust
//! handles the small Hessenberg problem. Vectors, the hierarchy and all
//! products within a column stay on one device. No application dispatch.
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
#[kernel]
fn add(i: usize, x: &mut [f64], z: &[f64], y: f64) {
    x[i] += z[i] * y;
}
#[kernel]
fn residual(i: usize, rhs: &[f64], w: &mut [f64]) {
    w[i] = rhs[i] - w[i];
}

struct Equation {
    restart: usize,
    budget: usize,
    beta: f64,
    target: f64,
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
            restart: dims[1] as usize,
            budget: dims[2] as usize,
            beta: start[0],
            target: start[1],
            rhs,
            iterations: steps[0] as usize,
            restarts: steps[1] as usize,
            last,
            correction,
        })
    }
}

struct Workspace {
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
    fn solve(&mut self, eq: &Equation) -> Result<(usize, Vec<f64>)> {
        let d = self.rhs.device();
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
            for j in 0..eq.restart {
                if iterations >= eq.budget {
                    return Err("Krylov budget exhausted".into());
                }
                if self.v.len() == j {
                    self.v.push(d.empty(n)?);
                    self.z.push(d.empty(n)?);
                }
                initialize(
                    d,
                    n,
                    &self.order,
                    if iterations == 0 { &self.rhs } else { &self.w },
                    &self.scale,
                    &mut self.v[j],
                    &mut self.b,
                    length,
                )?;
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
                let (next, happy) = block.append(&self.products.read()?)?;
                length = next;
                iterations += 1;
                estimated = !happy && block.g[j + 1].abs() <= estimate;
                if happy || estimated {
                    break;
                }
            }
            for (j, y) in block.coefficients()?.into_iter().enumerate() {
                add(d, n, &mut self.x, &self.z[j], y)?;
            }
            self.op.apply(&self.fields, &self.x, &mut self.w)?;
            residual(d, n, &self.rhs, &mut self.w)?;
            self.dot.dot(&self.w, &self.w, &mut self.norm)?;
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
    if !norm.is_finite() || norm > eq.target || peak == 0. || difference > peak * 1e-10 {
        return Err(format!(
            "independent residual {norm}, target {}, relative correction error {}",
            eq.target,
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
        let normalized = eq.rhs[i] / eq.beta;
        if scale[t] <= 0.
            || (normalized - s.v[i]).abs() > 1e-13 * normalized.abs()
            || (s.v[i] * scale[t] - cycle.b[t]).abs() > 1e-13 * cycle.b[t].abs()
        {
            return Err(format!("inconsistent equation at {i}").into());
        }
    }
    let mut w = Workspace {
        op,
        fields: d.upload(&s.fields)?,
        plan: cycle.plan,
        order: d.upload(&s.order)?,
        scale: d.upload(scale)?,
        rhs: d.upload(&eq.rhs)?,
        b: d.empty(n)?,
        w: d.empty(n)?,
        v: Vec::new(),
        z: Vec::new(),
        x: d.empty(n)?,
        dot: TiledDot::new(&d, n)?,
        products: d.zeros(2 * eq.restart + 1)?,
        norm: d.empty(1)?,
    };
    w.dot.dot(&w.rhs, &w.rhs, &mut w.norm)?;
    if (w.norm.read()?[0].sqrt() - eq.beta).abs() > eq.beta * 1e-12 {
        return Err("wrong starting norm".into());
    }
    let mut samples = Vec::new();
    let mut first = Vec::new();
    for round in 0..=repeat {
        d.synchronize()?;
        let before = d.stats();
        let start = Instant::now();
        let (iterations, norms) = w.solve(&eq)?;
        d.synchronize()?;
        let elapsed = start.elapsed().as_nanos();
        let after = d.stats();
        let x = w.x.read()?;
        let (verified, error) = check(&s, &eq, &x)?;
        if iterations != eq.iterations || norms.len() != eq.restarts + 2 {
            return Err(format!("unexpected iterations {iterations}, history {norms:?}").into());
        }
        if round == 0 {
            first.extend(x.into_iter().map(f64::to_bits));
        } else if first.iter().copied().ne(x.into_iter().map(f64::to_bits)) {
            return Err("nonrepeatable correction".into());
        }
        samples.push(json!({"round":round,"wall_ns":elapsed,"true_norms":norms,"iterations":iterations,
            "verified_norm":verified,"relative_inf":error,"dispatches":after.dispatches-before.dispatches,
            "downloads":after.d2h_count-before.d2h_count,"download_bytes":after.d2h_bytes-before.d2h_bytes,
            "uploads":after.h2d_count-before.h2d_count,"allocations":after.allocations-before.allocations}));
    }
    println!(
        "{}",
        json!({"adapter":d.adapter(),"n":n,"restart":eq.restart,"target":eq.target,"budget":eq.budget,
        "levels":cycle.rows,"basis_columns":w.v.len(),"peak_bytes":d.stats().peak_bytes,"samples":samples,
        "reference_norm":eq.last,"reference_product":s.product,"reference_rows":s.expected.len()})
    );
    Ok(())
}
