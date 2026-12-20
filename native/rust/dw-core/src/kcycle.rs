// SPDX-License-Identifier: AGPL-3.0-only
//! FP64 2D geometric multigrid. The linear operator is frozen for one
//! inner solve only. The native Picard solver and classic kernel adapter
//! share the same stencils and buffers.
use crate::{Field, Result};
use rayon::prelude::*;

pub mod backend;
mod fcg;
pub mod unconfined;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleKind {
    K,
    V,
}

pub struct Grid {
    pub shape: [usize; 2],
    pub transmissivity: Field,
    pub active: Vec<i32>,
    pub fixed: Vec<i32>,
    pub ghb: Vec<i32>,
    pub factor: Field,
    pub values: Field,
    pub inverse: Field,
    pub storage: Option<Field>,
}

struct Operator {
    width: usize,
    east: Field,
    south: Field,
    diag: Field,
    free: Vec<bool>,
    regular: Vec<bool>,
    prescribed: Field,
    inv: Field,
}

struct Level {
    a: Operator,
    x: Field,
    rhs: Field,
    tmp: Field,
    first: Field,
}

struct Sweeps {
    kind: CycleKind,
    before: Field,
    after: Field,
    iterations: usize,
}

pub struct Cycle {
    levels: Vec<Level>,
    sweeps: Sweeps,
    p: Field,
    ap: Field,
}

// The logical order of each scalar reduction must be independent of
// the number of workers. Only pointwise operations use this partition.
fn each(out: &mut [f64], op: impl Fn(usize, &mut f64) + Sync) {
    if out.len() >= 32768
        && rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1
    {
        out.par_chunks_mut(8192)
            .enumerate()
            .for_each(|(block, row)| {
                for (j, value) in row.iter_mut().enumerate() {
                    op(block * 8192 + j, value);
                }
            });
    } else {
        for (j, value) in out.iter_mut().enumerate() {
            op(j, value);
        }
    }
}

#[derive(Clone, Copy)]
enum Action<'a> {
    Smooth(&'a [f64], f64),
    Residual(&'a [f64]),
    Product,
}

fn rows(out: &mut [f64], width: usize, op: impl Fn(usize, &mut [f64]) + Sync + Send) {
    if out.len() >= 32768
        && rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1
    {
        out.par_chunks_mut(width)
            .with_min_len((4096 / width).max(1))
            .enumerate()
            .for_each(|(j, row)| op(j, row));
    } else {
        for (j, row) in out.chunks_mut(width).enumerate() {
            op(j, row);
        }
    }
}

impl Operator {
    fn build(g: &mut Grid) -> Result<Self> {
        let [ny, nx] = g.shape;
        let n = nx.checked_mul(ny).ok_or("grid overflow")?;
        ensure!(
            n > 0
                && [
                    g.active.len(),
                    g.fixed.len(),
                    g.ghb.len(),
                    g.factor.len(),
                    g.transmissivity.len(),
                    g.inverse.len(),
                    g.values.len()
                ]
                .into_iter()
                .all(|len| len == n)
                && g.storage.as_ref().is_none_or(|s| s.len() == n),
            "inconsistent 2D operator fields"
        );
        let mut prescribed = std::mem::take(&mut g.values);
        let free: Vec<bool> = (0..n)
            .map(|i| {
                if g.active[i] == 0 {
                    prescribed[i] = 0.;
                }
                g.active[i] != 0 && g.fixed[i] == 0
            })
            .collect();
        let mut a = Self {
            regular: Vec::new(),
            width: nx,
            east: vec![0.; n],
            south: vec![0.; n],
            diag: vec![0.; n],
            free,
            prescribed,
            inv: std::mem::take(&mut g.inverse),
        };
        a.assemble(g);
        let (diag, free, east, south) = (&a.diag, &a.free, &a.east, &a.south);
        // For full interior rows all four neighbours are present. Checking
        // this once lets LLVM vectorize the row without masked loads.
        a.regular = (0..ny)
            .map(|j| {
                let start = j * nx;
                nx >= 8
                    && j > 0
                    && j + 1 < ny
                    && (start + 1..start + nx - 1).all(|i| {
                        free[i]
                            && diag[i] > 0.
                            && east[i] > 0.
                            && east[i - 1] > 0.
                            && south[i - nx] > 0.
                            && south[i] > 0.
                    })
            })
            .collect();
        Ok(a)
    }

    // Native iterations keep topology and buffers, never a previous
    // transmissivity, head-dependent storage coefficient or diagonal.
    fn assemble(&mut self, g: &Grid) {
        let nx = self.width;
        let n = self.diag.len();
        let t = &g.transmissivity;
        let face = |i: usize, j: usize| {
            if g.active[i] == 0 || g.active[j] == 0 || !(t[i] > 0. && t[j] > 0.) {
                return 0.;
            }
            let lo = t[i].min(t[j]);
            lo * (2. / (1. + lo / t[i].max(t[j])))
        };
        // A fixed head contributes to the neighbouring free equation.
        // Store each face once and reuse it from both sides of that face.
        let (east, south, diag) = (&mut self.east, &mut self.south, &mut self.diag);
        each(east, |i, e| {
            if i % nx + 1 < nx {
                *e = face(i, i + 1);
            }
        });
        each(south, |i, s| {
            if i < n - nx {
                *s = face(i, i + nx);
            }
        });
        each(diag, |i, d| {
            let west = if i > 0 { east[i - 1] } else { 0. };
            let north = if i >= nx { south[i - nx] } else { 0. };
            let gh = if g.ghb[i] != 0 && g.factor[i] > 0. {
                t[i] * g.factor[i]
            } else {
                0.
            };
            *d = east[i] + west + north + south[i] + gh;
            if let Some(s) = &g.storage {
                *d += s[i];
            }
        });
    }

    // Both the general path and the contiguous inner loop subtract in
    // east, west, north, south order. Only the outputs are partitioned.
    fn stencil(&self, x: &[f64], out: &mut [f64], action: Action<'_>) {
        let w = self.width;
        rows(out, w, |j, row| {
            let first = j * w;
            let point = |k: usize| {
                let i = first + k;
                if !self.free[i] {
                    return match action {
                        Action::Smooth(..) => self.prescribed[i],
                        _ => 0.,
                    };
                }
                let ax = self.apply(x, i);
                match action {
                    Action::Smooth(b, omega) => x[i] + omega * self.inv[i] * (b[i] - ax),
                    Action::Residual(b) => b[i] - ax,
                    Action::Product => ax,
                }
            };
            if !self.regular[j] {
                for (k, v) in row.iter_mut().enumerate() {
                    *v = point(k);
                }
                return;
            }
            row[0] = point(0);
            row[w - 1] = point(w - 1);
            let span = first + 1..first + w - 1;
            let dest = &mut row[1..w - 1];
            let d = &self.diag[span.clone()];
            let c = &x[span.clone()];
            let e = &self.east[span.clone()];
            let west = &self.east[first..first + w - 2];
            let north = &self.south[first - w + 1..first - 1];
            let s = &self.south[span.clone()];
            let xe = &x[first + 2..first + w];
            let xw = &x[first..first + w - 2];
            let xn = &x[first - w + 1..first - 1];
            let xs = &x[first + w + 1..first + 2 * w - 1];
            let ax = |i: usize| {
                d[i] * c[i] - e[i] * xe[i] - west[i] * xw[i] - north[i] * xn[i] - s[i] * xs[i]
            };
            match action {
                Action::Smooth(rhs, omega) => {
                    let inv = &self.inv[span.clone()];
                    let b = &rhs[span];
                    for i in 0..dest.len() {
                        dest[i] = c[i] + omega * inv[i] * (b[i] - ax(i));
                    }
                }
                Action::Residual(rhs) => {
                    let b = &rhs[span];
                    for i in 0..dest.len() {
                        dest[i] = b[i] - ax(i);
                    }
                }
                Action::Product => {
                    for i in 0..dest.len() {
                        dest[i] = ax(i);
                    }
                }
            }
        });
    }

    #[inline(always)]
    fn apply(&self, x: &[f64], i: usize) -> f64 {
        let d = self.diag[i];
        if d <= 0. {
            return x[i];
        }
        let mut y = d * x[i];
        // West of the first column is the zero east face of the previous
        // row. A positive face always has an in-bounds neighbour.
        if self.east[i] > 0. {
            y -= self.east[i] * x[i + 1];
        }
        if i > 0 && self.east[i - 1] > 0. {
            y -= self.east[i - 1] * x[i - 1];
        }
        let w = self.width;
        if i >= w && self.south[i - w] > 0. {
            y -= self.south[i - w] * x[i - w];
        }
        if self.south[i] > 0. {
            y -= self.south[i] * x[i + w];
        }
        y
    }
}

fn alpha(num: f64, den: f64) -> f64 {
    if num > 0. && den > 1e-30 {
        num / den
    } else {
        0.
    }
}

impl Level {
    fn smooth(&mut self, weights: &[f64]) {
        for &omega in weights {
            self.a
                .stencil(&self.x, &mut self.tmp, Action::Smooth(&self.rhs, omega));
            std::mem::swap(&mut self.tmp, &mut self.x);
        }
    }

    fn residual(&mut self) {
        self.a
            .stencil(&self.x, &mut self.tmp, Action::Residual(&self.rhs));
    }

    // Same fixed PCG iteration count, positivity guards and scalar sum
    // order as the coarsest Warp kernels. No unused residual-norm pass.
    fn coarse(&mut self, iterations: usize, p: &mut [f64], ap: &mut [f64]) {
        let a = &self.a;
        let r = &mut self.tmp;
        let n = p.len();
        let mut rho = 0.;
        for i in 0..n {
            if a.free[i] {
                p[i] = a.inv[i] * r[i];
                rho += r[i] * p[i];
            } else {
                p[i] = 0.;
            }
        }
        for _ in 0..iterations {
            a.stencil(p, ap, Action::Product);
            // p and Ap are both zero on inactive and prescribed rows.
            let pap = p.iter().zip(ap.iter()).fold(0., |sum, (v, y)| sum + v * y);
            let step = alpha(rho, pap);
            let mut next = 0.;
            for i in 0..n {
                if a.free[i] {
                    self.x[i] += step * p[i];
                    r[i] -= step * ap[i];
                    ap[i] = a.inv[i] * r[i];
                    next += r[i] * ap[i];
                }
            }
            let beta = if rho > 0. && next > 0. {
                next / rho
            } else {
                0.
            };
            rho = next;
            for i in 0..n {
                if a.free[i] {
                    p[i] = ap[i] + beta * p[i];
                }
            }
        }
    }

    fn restrict(&self, coarser: &mut Self) {
        let w = self.a.width;
        let cw = coarser.a.width;
        let r = &self.tmp;
        rows(&mut coarser.rhs, cw, |j, b| {
            let row = 2 * j;
            for (k, v) in b.iter_mut().enumerate() {
                let col = 2 * k;
                let mut total = 0.;
                let mut count = 0.;
                for y in row..row + 2 {
                    for x in col..col + 2 {
                        let i = y * w + x;
                        if x < w && i < r.len() && self.a.free[i] {
                            total += r[i];
                            count += 1.;
                        }
                    }
                }
                *v = if count > 0. { total / count } else { 0. };
            }
        });
    }

    // The finite-volume RHS is an integrated flow. Use P^T for the
    // V-cycle, including the repeated edge of the bilinear interpolant.
    // Dirichlet and inactive fine residuals have already been zeroed.
    fn restrict_v(&self, coarser: &mut Self) {
        let w = self.a.width;
        let h = self.tmp.len() / w;
        let cw = coarser.a.width;
        let ch = coarser.rhs.len() / cw;
        let r = &self.tmp;
        rows(&mut coarser.rhs, cw, |j, b| {
            let y = 2 * j;
            let point = |k: usize| {
                let x = 2 * k;
                let dot = |row: usize| {
                    let i = row * w + x;
                    let left = if x > 0 { 0.5 * r[i - 1] } else { 0. };
                    let right = if x + 1 >= w {
                        0.
                    } else if k + 1 == cw {
                        r[i + 1]
                    } else {
                        0.5 * r[i + 1]
                    };
                    left + r[i] + right
                };
                let above = if y > 0 { 0.5 * dot(y - 1) } else { 0. };
                let below = if y + 1 >= h {
                    0.
                } else if j + 1 == ch {
                    dot(y + 1)
                } else {
                    0.5 * dot(y + 1)
                };
                above + dot(y) + below
            };

            if j == 0 || j + 1 == ch || cw < 3 {
                for (k, v) in b.iter_mut().enumerate() {
                    *v = point(k);
                }
                return;
            }
            b[0] = point(0);
            b[cw - 1] = point(cw - 1);
            // No repeated edges in this span. Process the same three
            // horizontal taps in the same order as the boundary path.
            let prev = &r[(y - 1) * w..y * w];
            let mid = &r[y * w..(y + 1) * w];
            let next = &r[(y + 1) * w..(y + 2) * w];
            for (k, v) in b[1..cw - 1].iter_mut().enumerate() {
                let x = 2 * k + 2;
                let dot = |row: &[f64]| 0.5 * row[x - 1] + row[x] + 0.5 * row[x + 1];
                *v = 0.5 * dot(prev) + dot(mid) + 0.5 * dot(next);
            }
        });
    }

    fn correct(&mut self, coarser: &Self, kind: CycleKind) {
        let w = self.a.width;
        let cw = coarser.a.width;
        let c = if kind == CycleKind::V {
            &coarser.x
        } else {
            &coarser.first
        };
        let ch = c.len() / cw;
        rows(&mut self.x, w, |row, line| {
            let j = row / 2;
            let below = (j + 1).min(ch - 1);
            let fy = (row & 1) as f64 * 0.5;
            let point = |col: usize, x: &mut f64| {
                let i = row * w + col;
                if !self.a.free[i] {
                    *x = self.a.prescribed[i];
                    return;
                }
                let k = col / 2;
                let right = (k + 1).min(cw - 1);
                let fx = (col & 1) as f64 * 0.5;
                *x += (1. - fx) * (1. - fy) * c[j * cw + k]
                    + fx * (1. - fy) * c[j * cw + right]
                    + (1. - fx) * fy * c[below * cw + k]
                    + fx * fy * c[below * cw + right];
            };
            if !self.a.regular[row] {
                for (col, x) in line.iter_mut().enumerate() {
                    point(col, x);
                }
                return;
            }
            point(0, &mut line[0]);
            point(w - 1, &mut line[w - 1]);
            // Interpolate odd/even pairs. On even rows only one coarse
            // row contributes. Preserve the four-term sum order on odd rows.
            let top = &c[j * cw..(j + 1) * cw];
            let bottom = &c[below * cw..(below + 1) * cw];
            let (pairs, tail) = line[1..w - 1].as_chunks_mut::<2>();
            if row.is_multiple_of(2) {
                for (k, pair) in pairs.iter_mut().enumerate() {
                    pair[0] += 0.5 * top[k] + 0.5 * top[k + 1];
                    pair[1] += top[k + 1];
                }
            } else {
                for (k, pair) in pairs.iter_mut().enumerate() {
                    pair[0] +=
                        0.25 * top[k] + 0.25 * top[k + 1] + 0.25 * bottom[k] + 0.25 * bottom[k + 1];
                    pair[1] += 0.5 * top[k + 1] + 0.5 * bottom[k + 1];
                }
            }
            if let [x] = tail {
                point(w - 2, x);
            }
        });
    }

    fn combine(&mut self) {
        let a = &self.a;
        let (mut rho, mut pap) = (0., 0.);
        for i in 0..self.x.len() {
            if a.free[i] {
                rho += self.rhs[i] * self.x[i];
                pap += self.x[i] * a.apply(&self.x, i);
            }
        }
        let scale = alpha(rho, pap);
        each(&mut self.first, |i, y| {
            if a.free[i] {
                *y += scale * self.x[i];
            }
        });
    }
}

fn visit(levels: &mut [Level], sweeps: &Sweeps, p: &mut [f64], ap: &mut [f64], zero: bool) {
    let (fine, rest) = levels.split_first_mut().unwrap();
    if zero {
        // A zero correction has zero stencil product, including at
        // neighbours of fixed cells. Write the first sweep directly.
        if let Some((&omega, rest)) = sweeps.before.split_first() {
            let a = &fine.a;
            each(&mut fine.x, |i, x| {
                *x = if a.free[i] {
                    omega * a.inv[i] * fine.rhs[i]
                } else {
                    a.prescribed[i]
                };
            });
            fine.smooth(rest);
        } else {
            fine.x.fill(0.);
        }
    } else {
        fine.smooth(&sweeps.before);
    }
    fine.residual();
    if rest.is_empty() {
        fine.coarse(sweeps.iterations, p, ap);
        return;
    }
    match sweeps.kind {
        CycleKind::V => fine.restrict_v(&mut rest[0]),
        CycleKind::K => fine.restrict(&mut rest[0]),
    }
    visit(rest, sweeps, p, ap, true);
    if sweeps.kind == CycleKind::K {
        let c = &mut rest[0];
        c.residual();
        std::mem::swap(&mut c.x, &mut c.first);
        std::mem::swap(&mut c.rhs, &mut c.tmp);
        visit(rest, sweeps, p, ap, true);
        rest[0].combine();
    }
    fine.correct(&rest[0], sweeps.kind);
    fine.smooth(&sweeps.after);
}

impl Cycle {
    pub fn new(before: Vec<f32>, after: Vec<f32>, iterations: usize) -> Self {
        // The kernel's scalar omega argument has a float32 ABI even on
        // an FP64 grid. Widen once at entry to reproduce the actual weights.
        let widen = |v: Vec<f32>| v.into_iter().map(f64::from).collect();
        Self {
            levels: Vec::new(),
            p: Vec::new(),
            ap: Vec::new(),
            sweeps: Sweeps {
                kind: CycleKind::K,
                before: widen(before),
                after: widen(after),
                iterations,
            },
        }
    }

    pub fn push(&mut self, mut grid: Grid, state: Option<(Field, Field)>) -> Result<()> {
        self.push_level(&mut grid, state)
    }

    fn push_level(&mut self, grid: &mut Grid, state: Option<(Field, Field)>) -> Result<()> {
        if let Some(fine) = self.levels.last() {
            let nx = fine.a.width;
            let ny = fine.x.len() / nx;
            ensure!(
                grid.shape == [ny.div_ceil(2), nx.div_ceil(2)] && nx * ny > 1,
                "unexpected K-cycle coarsening"
            );
        }
        let a = Operator::build(grid)?;
        let n = a.diag.len();
        let first = self.levels.is_empty();
        ensure!(
            state.is_some() == first,
            "supply head and rhs only on the first level"
        );
        let (x, rhs) = state.unwrap_or_else(|| (vec![0.; n], vec![0.; n]));
        ensure!(
            x.len() == n && rhs.len() == n,
            "invalid K-cycle initial state"
        );
        self.levels.push(Level {
            a,
            x,
            rhs,
            tmp: vec![0.; n],
            first: if first || self.sweeps.kind == CycleKind::V {
                Vec::new()
            } else {
                vec![0.; n]
            },
        });
        Ok(())
    }

    // Both callers establish a finest level before exchanging any buffers.
    fn run(&mut self, count: usize, zero: bool) {
        let n = self.levels.last().unwrap().x.len();
        self.p.resize(n, 0.);
        self.ap.resize(n, 0.);
        for _ in 0..count {
            visit(
                &mut self.levels,
                &self.sweeps,
                &mut self.p,
                &mut self.ap,
                zero,
            );
        }
    }

    pub fn advance(&mut self, count: usize) -> Result<&[f64]> {
        ensure!(!self.levels.is_empty(), "K-cycle needs levels");
        self.run(count, false);
        Ok(&self.levels[0].x)
    }
}
