// SPDX-License-Identifier: AGPL-3.0-only
//! Free-row geometric multigrid. A coarse restraint is a sum of restraints,
//! never a subtraction of nearly equal face and diagonal terms.
use crate::Result;
use rayon::prelude::*;
const BLOCK: usize = 32768;

fn dot_part(a: &[f64], b: &[f64]) -> f64 {
    let mut t = [0.; 4];
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        for j in 0..4 {
            t[j] += x[j] * y[j];
        }
    }
    let i = a.len() / 4 * 4;
    t.iter().sum::<f64>() + a[i..].iter().zip(&b[i..]).map(|(x, y)| x * y).sum::<f64>()
}
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Fixed blocks and a fixed reduction order across thread counts.
    if a.len() >= BLOCK * 2 && rayon::current_num_threads() > 1 {
        a.par_chunks(BLOCK)
            .zip(b.par_chunks(BLOCK))
            .map(|(x, y)| dot_part(x, y))
            .collect::<Vec<_>>()
            .into_iter()
            .sum()
    } else {
        a.chunks(BLOCK)
            .zip(b.chunks(BLOCK))
            .map(|(x, y)| dot_part(x, y))
            .sum()
    }
}
// Modified Gram-Schmidt needs the updated residual before the next dot.
// Fuse them while retaining the same four lanes, tail and block order as
// dot(). The last projection computes the squared norm instead.
fn project(r: &mut [f64], alpha: f64, basis: &[f64], next: Option<&[f64]>) -> f64 {
    let part = |(block, values): (usize, &mut [f64])| {
        let start = block * BLOCK;
        let end = start + values.len();
        let v = &basis[start..end];
        let Some(next) = next else {
            for (x, &b) in values.iter_mut().zip(v) {
                *x -= alpha * b;
            }
            return dot_part(values, values);
        };
        let (x, xt) = values.as_chunks_mut::<4>();
        let (y, yt) = v.as_chunks::<4>();
        let (z, zt) = next[start..end].as_chunks::<4>();
        let mut sum = [0.; 4];
        for ((x, y), z) in x.iter_mut().zip(y).zip(z) {
            for j in 0..4 {
                x[j] -= alpha * y[j];
                sum[j] += z[j] * x[j];
            }
        }
        let tail = xt
            .iter_mut()
            .zip(yt)
            .zip(zt)
            .map(|((x, y), z)| {
                *x -= alpha * y;
                z * *x
            })
            .sum::<f64>();
        sum.iter().sum::<f64>() + tail
    };
    if r.len() >= 2 * BLOCK && rayon::current_num_threads() > 1 {
        r.par_chunks_mut(BLOCK)
            .enumerate()
            .map(part)
            .collect::<Vec<_>>()
            .into_iter()
            .sum()
    } else {
        r.chunks_mut(BLOCK).enumerate().map(part).sum()
    }
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

// Split the bipartite grid by colour once. A horizontal-only row occupies
// one 64-byte cache line. Indices address the opposite colour's slice.
#[derive(Clone)]
struct Stencil<const D: usize> {
    nb: [u32; D],
    w: [f64; D],
    diag: f64,
    inv: f64,
}
impl<const D: usize> Stencil<D> {
    const EMPTY: Self = Self {
        nb: [0; D],
        w: [0.; D],
        diag: 0.,
        inv: 0.,
    };

    // Write the two directed entries straight into the packed matrix.
    // Missing neighbours keep a zero weight and a local index of zero.
    fn edge(rows: &mut [Self], red: usize, i: usize, j: usize, d: usize, w: f64) {
        debug_assert!(d < D / 2 && (i < red) != (j < red));
        rows[i].nb[d] = (if j < red { j } else { j - red }) as u32;
        rows[i].w[d] += w;
        rows[j].nb[d + D / 2] = (if i < red { i } else { i - red }) as u32;
        rows[j].w[d + D / 2] += w;
    }

    fn coarsen(rows: &[Self], red: usize, parent: &[usize], coarse: &mut Level) {
        for (i, row) in rows.iter().enumerate() {
            // Positive directions count each undirected edge exactly once.
            let p = parent[i];
            let base = if i < red { red } else { 0 };
            for d in 0..D / 2 {
                if row.w[d] != 0. {
                    let q = parent[base + row.nb[d] as usize];
                    if p != q {
                        coarse.edge(p, q, d, row.w[d]);
                    }
                }
            }
        }
    }

    fn diagonal(rows: &mut [Self], anchors: &[f64], inverse: &mut [f64]) -> Result<()> {
        for ((r, &a), inv) in rows.iter_mut().zip(anchors).zip(inverse) {
            r.diag = a + r.w.iter().sum::<f64>();
            ensure!(
                r.diag > 0. && r.diag.is_finite(),
                "nonpositive multigrid diagonal"
            );
            r.inv = 1. / r.diag;
            *inv = r.inv;
        }
        Ok(())
    }

    #[inline(always)]
    fn sum(&self, x: &[f64]) -> f64 {
        let mut sum = 0.;
        for j in 0..D {
            sum += self.w[j] * x[self.nb[j] as usize];
        }
        sum
    }
}
enum Ops {
    Plane(Vec<Stencil<4>>),
    Volume(Vec<Stencil<6>>),
}
fn assign(x: &mut [f64], f: impl Fn(usize) -> f64 + Sync) {
    if x.len() >= BLOCK && rayon::current_num_threads() > 1 {
        x.par_iter_mut()
            .enumerate()
            .with_min_len(4096)
            .for_each(|(i, v)| *v = f(i));
    } else {
        for (i, v) in x.iter_mut().enumerate() {
            *v = f(i);
        }
    }
}
// Stream contiguous blocks for large vector updates. Each element keeps
// the same evaluation order, with no parallel reduction of the residual.
fn parallel_update(n: usize) -> bool {
    n >= 4 * BLOCK && rayon::current_num_threads() > 1
}
fn update(x: &mut [f64], f: impl Fn(usize, f64) -> f64 + Sync) {
    if parallel_update(x.len()) {
        x.par_chunks_mut(BLOCK).enumerate().for_each(|(p, chunk)| {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = f(p * BLOCK + i, *v);
            }
        });
    } else {
        for (i, v) in x.iter_mut().enumerate() {
            *v = f(i, *v);
        }
    }
}
fn relax<const D: usize>(x: &mut [f64], other: &[f64], b: &[f64], rows: &[Stencil<D>]) {
    if other.is_empty() {
        assign(x, |i| b[i] * rows[i].inv);
    } else {
        assign(x, |i| (b[i] + rows[i].sum(other)) * rows[i].inv);
    }
}
pub(crate) fn colour(p: usize, nx: usize, ny: usize) -> usize {
    (p % nx + p / nx % ny + p / (nx * ny)) & 1
}
// Vertical tridiagonal blocks in horizontal checkerboard order. Each
// half sweep is a block Gauss-Seidel update. Missing vertical faces
// split a column at the corresponding zero coefficient.
struct LineRow {
    i: usize,
    // Stencil neighbours are relative to the opposite 3-D colour.
    base: usize,
    inv: f64,
    below: f64,
}
struct Lines {
    rows: Vec<LineRow>,
    red: usize,
}
impl Lines {
    fn new(ids: &[usize], nx: usize, ny: usize, red3: usize) -> Self {
        let plane = nx * ny;
        let mut rows: Vec<_> = (0..ids.len())
            .map(|i| LineRow {
                i,
                base: if i < red3 && red3 < ids.len() {
                    red3
                } else {
                    0
                },
                inv: 0.,
                below: 0.,
            })
            .collect();
        let key = |i: usize| {
            let p = ids[i] % plane;
            ((p % nx + p / nx) % 2, p, ids[i] / plane)
        };
        rows.sort_unstable_by_key(|v| key(v.i));
        let red = rows.partition_point(|v| key(v.i).0 == 0);
        Self { rows, red }
    }
    fn factor(&mut self, rows: &[Stencil<6>]) -> Result<()> {
        // Thomas factorization. A zero upward weight resets the recurrence
        // across column boundaries and holes in the active mask.
        let mut above = 0.;
        for u in &mut self.rows {
            let r = &rows[u.i];
            let diag = r.diag - r.w[5] * above;
            ensure!(diag > 0. && diag.is_finite(), "nonpositive line diagonal");
            u.inv = 1. / diag;
            above = r.w[2] * u.inv;
            u.below = above;
        }
        Ok(())
    }
    #[inline]
    fn horizontal(x: &[f64], r: &Stencil<6>, base: usize) -> f64 {
        r.w[0] * x[base + r.nb[0] as usize]
            + r.w[1] * x[base + r.nb[1] as usize]
            + r.w[3] * x[base + r.nb[3] as usize]
            + r.w[4] * x[base + r.nb[4] as usize]
    }
    fn sweep(&self, rows: &[Stencil<6>], x: &mut [f64], b: &[f64], red: bool, zero: bool) {
        let line = if red {
            &self.rows[..self.red]
        } else {
            &self.rows[self.red..]
        };
        let mut last = 0.;
        for u in line {
            let r = &rows[u.i];
            let extra = if zero {
                0.
            } else {
                Self::horizontal(x, r, u.base)
            };
            last = (b[u.i] + extra + r.w[5] * last) * u.inv;
            x[u.i] = last;
        }
        last = 0.;
        for u in line.iter().rev() {
            last = x[u.i] + last * u.below;
            x[u.i] = last;
        }
    }
}
struct Level {
    anchors: Vec<f64>,
    parent: Vec<usize>,
    red: usize,
    x: Vec<f64>,
    coarse_rhs: Vec<f64>,
    red_residual: Vec<f64>,
    inverse: Vec<f64>,
    ops: Ops,
    lines: Option<Lines>,
}
impl Level {
    fn new(ids: &[usize], nx: usize, ny: usize, nz: usize) -> Self {
        let n = ids.len();
        let red = ids.partition_point(|&p| colour(p, nx, ny) == 0);
        let ops = if nz == 1 {
            Ops::Plane(Vec::with_capacity(n))
        } else {
            Ops::Volume(Vec::with_capacity(n))
        };
        Self {
            anchors: vec![],
            parent: vec![],
            red,
            x: vec![0.; n],
            coarse_rhs: vec![],
            red_residual: vec![],
            inverse: vec![0.; n],
            ops,
            lines: None,
        }
    }
    fn clear_edges(&mut self) {
        let n = self.x.len();
        match &mut self.ops {
            Ops::Plane(rows) => {
                rows.clear();
                rows.resize(n, Stencil::EMPTY);
            }
            Ops::Volume(rows) => {
                rows.clear();
                rows.resize(n, Stencil::EMPTY);
            }
        }
    }

    fn edge(&mut self, i: usize, j: usize, d: usize, w: f64) {
        match &mut self.ops {
            Ops::Plane(rows) => Stencil::edge(rows, self.red, i, j, d, w),
            Ops::Volume(rows) => Stencil::edge(rows, self.red, i, j, d, w),
        }
    }

    fn sweep(&mut self, b: &[f64], red: bool) {
        let (first, second) = self.x.split_at_mut(self.red);
        let (x, other, p) = if red {
            (first, second, 0)
        } else {
            (second, first, self.red)
        };
        match &self.ops {
            Ops::Plane(rows) => relax(x, other, &b[p..], &rows[p..]),
            Ops::Volume(rows) => relax(x, other, &b[p..], &rows[p..]),
        }
    }
    fn restrict<const D: usize>(
        coarse: &mut [f64],
        residual: &mut Vec<f64>,
        parent: &[usize],
        b: &[f64],
        red: &[f64],
        black: &[f64],
        rows: &[Stencil<D>],
    ) {
        coarse.fill(0.);
        if black.is_empty() {
            return;
        }
        // Black has just been overwritten. Only red has a residual.
        let value = |i: usize| b[i] - rows[i].diag * red[i] + rows[i].sum(black);
        if red.len() >= BLOCK && rayon::current_num_threads() > 1 {
            // Compute stencils independently, then accumulate in the original
            // order to preserve rounding even for partially active aggregates.
            residual.resize(red.len(), 0.);
            assign(residual, value);
            for (&p, &v) in parent.iter().zip(residual.iter()) {
                coarse[p] += v;
            }
        } else {
            for i in 0..red.len() {
                coarse[parent[i]] += value(i);
            }
        }
    }
    fn line_v(levels: &mut [Self], b: &[f64]) {
        let (lev, rest) = levels.split_first_mut().unwrap();
        let lines = lev.lines.as_ref().unwrap();
        let Ops::Volume(rows) = &lev.ops else {
            unreachable!()
        };
        let x = &mut lev.x;
        lines.sweep(rows, x, b, true, true);
        lines.sweep(rows, x, b, false, false);
        if !rest.is_empty() {
            let rhs = &mut lev.coarse_rhs;
            rhs.fill(0.);
            for u in &lines.rows[..lines.red] {
                let i = u.i;
                let r = &rows[i];
                // Red lines were solved exactly with zero black neighbours.
                rhs[lev.parent[i]] += Lines::horizontal(x, r, u.base);
            }
            Self::line_v(rest, rhs);
            for u in &lines.rows[..lines.red] {
                x[u.i] += 1.5 * rest[0].x[lev.parent[u.i]];
            }
            lines.sweep(rows, x, b, false, false);
        } else {
            for _ in 0..4 {
                lines.sweep(rows, x, b, true, false);
                lines.sweep(rows, x, b, false, false);
            }
        }
        lines.sweep(rows, x, b, true, false);
    }
    fn cycle(levels: &mut [Self], b: &[f64]) {
        let (lev, rest) = levels.split_first_mut().unwrap();
        assign(&mut lev.x[..lev.red], |i| b[i] * lev.inverse[i]);
        lev.sweep(b, false);
        if !rest.is_empty() {
            let (red, black) = lev.x.split_at(lev.red);
            match &lev.ops {
                Ops::Plane(rows) => Self::restrict(
                    &mut lev.coarse_rhs,
                    &mut lev.red_residual,
                    &lev.parent,
                    b,
                    red,
                    black,
                    rows,
                ),
                Ops::Volume(rows) => Self::restrict(
                    &mut lev.coarse_rhs,
                    &mut lev.red_residual,
                    &lev.parent,
                    b,
                    red,
                    black,
                    rows,
                ),
            }
            Self::cycle(rest, &lev.coarse_rhs);
            // The reverse sweep overwrites black entries before reading them.
            update(&mut lev.x[..lev.red], |i, v| {
                v + 1.7 * rest[0].x[lev.parent[i]]
            });
            lev.sweep(b, false);
        } else {
            for _ in 0..3 {
                lev.sweep(b, true);
                lev.sweep(b, false);
            }
        }
        lev.sweep(b, true);
    }
}

#[inline]
pub(crate) fn parent_cell(i: usize, nx: usize, ny: usize, cx: usize, cy: usize) -> usize {
    i % nx / 2 + cx * (i / nx % ny / 2 + cy * (i / (nx * ny) / 2))
}

pub(crate) struct Hierarchy {
    levels: Vec<Level>,
    // Fully saturated free-free edges only depend on the grid and K.
    // Keep fixed and pass-through contributions in face order for rounding.
    boundary: Vec<(usize, f64)>,
    ready: bool,
}
impl Hierarchy {
    pub fn new(ids: Vec<usize>, shape: [usize; 3]) -> Self {
        Self::build(ids, shape, false)
    }
    pub fn lines(&self) -> bool {
        self.levels[0].lines.is_some()
    }
    pub fn build(mut ids: Vec<usize>, [mut nz, mut ny, mut nx]: [usize; 3], lines: bool) -> Self {
        debug_assert!(!lines || nz > 1);
        let mut levels = vec![];
        loop {
            let mut lev = Level::new(&ids, nx, ny, nz);
            if lines {
                lev.lines = Some(Lines::new(&ids, nx, ny, lev.red));
            }
            if ids.len() < 128 || levels.len() >= 8 || (lines && nx == 1 && ny == 1) {
                levels.push(lev);
                break;
            }
            let (cx, cy, cz) = (
                nx.div_ceil(2),
                ny.div_ceil(2),
                if lines { nz } else { nz.div_ceil(2) },
            );
            let mut map = vec![usize::MAX; cx * cy * cz];
            lev.parent.reserve_exact(ids.len());
            let mut coarse = Vec::new();
            for i in ids.iter().copied() {
                // Keep complete vertical columns on every line-smoothed level.
                let p = if lines {
                    i % nx / 2 + cx * (i / nx % ny / 2 + cy * (i / (nx * ny)))
                } else {
                    parent_cell(i, nx, ny, cx, cy)
                };
                if map[p] == usize::MAX {
                    map[p] = coarse.len();
                    coarse.push(p);
                }
                lev.parent.push(p);
            }
            coarse.sort_by_key(|&p| colour(p, cx, cy));
            for (i, &p) in coarse.iter().enumerate() {
                map[p] = i;
            }
            for p in &mut lev.parent {
                *p = map[*p];
            }
            lev.coarse_rhs = vec![0.; coarse.len()];
            levels.push(lev);
            ids = coarse;
            (nx, ny, nz) = (cx, cy, cz);
        }
        Self {
            levels,
            boundary: vec![],
            ready: false,
        }
    }
    pub fn invalidate(&mut self) {
        self.ready = false;
    }
    pub fn prepare(
        &mut self,
        mut anchors: Vec<f64>,
        edges: impl Iterator<Item = (usize, usize, usize, f64, bool)>,
    ) -> Result<()> {
        let n = anchors.len();
        if !self.ready {
            self.boundary.clear();
            let fine = &mut self.levels[0];
            fine.clear_edges();
            for (i, j, axis, w, long) in edges {
                if !long && i < n && j < n {
                    fine.edge(i, j, axis, w);
                } else {
                    for p in [i, j] {
                        if p < n {
                            self.boundary.push((p, w));
                        }
                    }
                }
            }
            for k in 1..self.levels.len() {
                let (left, right) = self.levels.split_at_mut(k);
                let (f, c) = (&left[k - 1], &mut right[0]);
                c.clear_edges();
                match &f.ops {
                    Ops::Plane(rows) => Stencil::coarsen(rows, f.red, &f.parent, c),
                    Ops::Volume(rows) => Stencil::coarsen(rows, f.red, &f.parent, c),
                }
            }
        }
        for &(i, w) in &self.boundary {
            anchors[i] += w;
        }
        if self.ready && self.levels[0].anchors == anchors {
            return Ok(());
        }
        // On any diagonal failure even a rollback to the old anchors must
        // rebuild, since some levels may already have been refreshed.
        self.ready = false;
        self.levels[0].anchors = anchors;
        for k in 0..self.levels.len() {
            let (f, rest) = self.levels[k..].split_first_mut().unwrap();
            match &mut f.ops {
                Ops::Plane(rows) => Stencil::diagonal(rows, &f.anchors, &mut f.inverse)?,
                Ops::Volume(rows) => {
                    Stencil::diagonal(rows, &f.anchors, &mut f.inverse)?;
                    if let Some(lines) = f.lines.as_mut() {
                        lines.factor(rows)?;
                    }
                }
            }
            if let Some(c) = rest.first_mut() {
                c.anchors.resize(c.x.len(), 0.);
                c.anchors.fill(0.);
                for (&p, &a) in f.parent.iter().zip(&f.anchors) {
                    c.anchors[p] += a;
                }
            }
        }
        self.ready = true;
        Ok(())
    }
    // The finest RHS belongs to the Krylov solver. Borrow it directly
    // and let PCG consume the correction before the next hierarchy call.
    fn apply(&mut self, b: &[f64]) -> &[f64] {
        if self.lines() {
            Level::line_v(&mut self.levels, b);
        } else {
            Level::cycle(&mut self.levels, b);
        }
        &self.levels[0].x
    }

    fn multiply(&self, x: &[f64], out: &mut [f64]) {
        fn apply<const D: usize>(x: &[f64], other: &[f64], out: &mut [f64], rows: &[Stencil<D>]) {
            if other.is_empty() {
                assign(out, |i| rows[i].diag * x[i]);
            } else {
                assign(out, |i| rows[i].diag * x[i] - rows[i].sum(other));
            }
        }
        fn both<const D: usize>(x: &[f64], out: &mut [f64], red: usize, rows: &[Stencil<D>]) {
            let (r, b) = x.split_at(red);
            let (yr, yb) = out.split_at_mut(red);
            apply(r, b, yr, rows);
            apply(b, r, yb, &rows[red..]);
        }
        let first = &self.levels[0];
        match &first.ops {
            Ops::Plane(rows) => both(x, out, first.red, rows),
            Ops::Volume(rows) => both(x, out, first.red, rows),
        }
    }
    pub(crate) fn row_scale(&self) -> &[f64] {
        &self.levels[0].inverse
    }
    pub(crate) fn scaled(&self, r: &[f64]) -> f64 {
        r.iter()
            .zip(&self.levels[0].inverse)
            .map(|(v, k)| (v * k).powi(2))
            .sum::<f64>()
            .sqrt()
    }
    // A partial sum of squares can only increase. Stop scanning as soon
    // as the recurrence cannot pass. Acceptance still evaluates the full
    // true residual in scaled(), in the original serial order.
    fn small_residual(&self, r: &[f64], threshold: f64) -> bool {
        let mut sum: f64 = 0.;
        for (chunk, inv) in r.chunks(256).zip(self.levels[0].inverse.chunks(256)) {
            for (v, k) in chunk.iter().zip(inv) {
                sum += (v * k).powi(2);
            }
            if sum.sqrt() > threshold {
                return false;
            }
        }
        sum.sqrt() <= threshold
    }
    pub fn pcg(&mut self, b: &[f64], tol: f64, max: usize) -> Result<Solution> {
        let n = b.len();
        let mut x = vec![0.; n];
        let mut r = b.to_vec();
        let mut p = vec![0.; n];
        let mut a = vec![0.; n];
        let initial = self.scaled(b);
        ensure!(initial.is_finite(), "invalid initial residual");
        if initial == 0. {
            return Ok(Solution {
                x,
                it: 0,
                relative: 0.,
            });
        }
        let mut rho = 0.;
        for it in 1..=max {
            let z = self.apply(&r);
            let next = dot(&r, z);
            ensure!(
                next > 0. && next.is_finite(),
                "PCG nonpositive preconditioner"
            );
            if rho == 0. {
                p.copy_from_slice(z);
            } else {
                let beta = next / rho;
                update(&mut p, |i, v| z[i] + beta * v);
            }
            rho = next;
            self.multiply(&p, &mut a);
            let pap = dot(&p, &a);
            ensure!(pap > 0. && pap.is_finite(), "PCG lost positive curvature");
            let alpha = rho / pap;
            let step = |x: &mut [f64], p: &[f64], r: &mut [f64], a: &[f64]| {
                for (((x, p), r), a) in x.iter_mut().zip(p).zip(r).zip(a) {
                    *x += alpha * p;
                    *r -= alpha * a;
                }
            };
            if parallel_update(n) {
                (
                    x.par_chunks_mut(BLOCK),
                    p.par_chunks(BLOCK),
                    r.par_chunks_mut(BLOCK),
                    a.par_chunks(BLOCK),
                )
                    .into_par_iter()
                    .for_each(|(x, p, r, a)| step(x, p, r, a));
            } else {
                step(&mut x, &p, &mut r, &a);
            }
            if it == max || self.small_residual(&r, initial * tol) {
                self.multiply(&x, &mut a);
                for i in 0..n {
                    r[i] = b[i] - a[i];
                }
                let relative = self.scaled(&r) / initial;
                if relative <= tol {
                    return Ok(Solution { x, it, relative });
                }
                rho = 0.;
            }
        }
        Err("PCG failed true scaled residual".into())
    }
}

pub struct Solution {
    pub x: Vec<f64>,
    pub it: usize,
    pub relative: f64,
}

/// Flexible restarted GMRES with explicit right preconditioning, two-pass
/// modified Gram-Schmidt and a fresh residual at every restart.
pub(crate) fn fgmres(
    mg: &mut Hierarchy,
    b: &[f64],
    tol: f64,
    max: usize,
    restart: usize,
    action: impl Fn(&[f64], &mut [f64]),
) -> Result<Solution> {
    let n = b.len();
    let mut x = vec![0.; n];
    let mut r = b.to_vec();
    let mut it = 0;
    let initial = mg.scaled(b);
    ensure!(initial.is_finite(), "invalid scaled right hand side");
    if initial == 0. {
        return Ok(Solution {
            x,
            it,
            relative: 0.,
        });
    }
    let m = restart.min(max).min(n);
    // Retain only Krylov vectors actually reached. In particular short
    // solves no longer allocate two complete restart windows.
    let mut v = Vec::with_capacity(m);
    v.push(vec![0.; n]);
    let mut z: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut h = vec![vec![0.; m]; m + 1];
    let mut cs = vec![(0., 0.); m];
    let mut g = vec![0.; m + 1];
    let mut target = tol * norm(b);
    while it < max {
        g.fill(0.);
        g[0] = norm(&r);
        assign(&mut v[0], |i| r[i] / g[0]);
        let mut k = 0;
        for j in 0..m {
            // The next V-cycle overwrites both colours before use. Trade
            // buffers instead of copying the entire fine-grid correction.
            if j == z.len() {
                z.push(vec![0.; n]);
            }
            mg.apply(&v[j]);
            std::mem::swap(&mut z[j], &mut mg.levels[0].x);
            action(&z[j], &mut r);
            let mut alpha = dot(&v[0], &r);
            for pass in 0..2 {
                for a in 0..=j {
                    if pass == 0 {
                        h[a][j] = alpha;
                    } else {
                        h[a][j] += alpha;
                    }
                    let next = if a < j {
                        Some(v[a + 1].as_slice())
                    } else if pass == 0 {
                        Some(v[0].as_slice())
                    } else {
                        None
                    };
                    alpha = project(&mut r, alpha, &v[a], next);
                }
            }
            let beta = alpha.sqrt();
            h[j + 1][j] = beta;
            for a in 0..j {
                let (c, s) = cs[a];
                let (p, q) = (h[a][j], h[a + 1][j]);
                h[a][j] = c * p + s * q;
                h[a + 1][j] = c * q - s * p;
            }
            let mag = h[j][j].hypot(beta);
            ensure!(mag > 0. && mag.is_finite(), "singular Arnoldi system");
            let (c, s) = (h[j][j] / mag, beta / mag);
            cs[j] = (c, s);
            h[j][j] = mag;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            k = j + 1;
            it += 1;
            if g[j + 1].abs() <= target || beta == 0. || it == max {
                break;
            }
            if j + 1 < m {
                if v.len() == j + 1 {
                    v.push(vec![0.; n]);
                }
                assign(&mut v[j + 1], |i| r[i] / beta);
            }
        }
        for i in (0..k).rev() {
            let rest = (i + 1..k).map(|j| h[i][j] * g[j]).sum::<f64>();
            g[i] = (g[i] - rest) / h[i][i];
        }
        // Complete the triangular solve before streaming each output
        // block once. Every element retains reverse column order.
        let accumulate = |(p, dst): (usize, &mut [f64])| {
            let start = p * BLOCK;
            for i in (0..k).rev() {
                for (x, &v) in dst.iter_mut().zip(&z[i][start..]) {
                    *x += v * g[i];
                }
            }
        };
        if parallel_update(n) {
            x.par_chunks_mut(BLOCK).enumerate().for_each(accumulate);
        } else {
            x.chunks_mut(BLOCK).enumerate().for_each(accumulate);
        }
        action(&x, &mut r);
        update(&mut r, |i, v| b[i] - v);
        let relative = mg.scaled(&r) / initial;
        if relative <= tol {
            return Ok(Solution { x, it, relative });
        }
        // The Arnoldi estimate is unscaled. Once it has passed but the
        // true scaled check has failed, continuing to use the same estimate
        // threshold can force every restart to stop after a single vector.
        if g[k].abs() <= target {
            target = (norm(&r) * (tol / relative).min(0.5)).min(target * 0.5);
        }
    }
    Err("FGMRES failed true scaled residual".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn matrix(lev: &Level, x: &[f64]) -> Vec<f64> {
        fn product<const D: usize>(rows: &[Stencil<D>], red: usize, x: &[f64]) -> Vec<f64> {
            rows.iter()
                .enumerate()
                .map(|(i, row)| {
                    let other = if i < red { &x[red..] } else { &x[..red] };
                    row.diag * x[i] - if other.is_empty() { 0. } else { row.sum(other) }
                })
                .collect()
        }
        match &lev.ops {
            Ops::Plane(rows) => product(rows, lev.red, x),
            Ops::Volume(rows) => product(rows, lev.red, x),
        }
    }
    #[test]
    fn projected_dots_preserve_reduction_and_tail_order() {
        let field = |a| {
            (0..2 * BLOCK + 3)
                .map(|i| ((i * a) % 59) as f64 - 26.7)
                .collect::<Vec<_>>()
        };
        let (v, w, r) = (field(3), field(5), field(8));
        let alpha = 0.173;
        let expected: Vec<_> = r.iter().zip(&v).map(|(x, b)| x - alpha * b).collect();
        for workers in [1, 3] {
            let pool = crate::worker_pool(workers).unwrap();
            pool.install(|| {
                for next in [Some(w.as_slice()), None] {
                    let mut values = r.clone();
                    let value = project(&mut values, alpha, &v, next);
                    assert_eq!(
                        value.to_bits(),
                        dot(next.unwrap_or(&expected), &expected).to_bits()
                    );
                    assert!(values == expected);
                }
            });
        }
    }

    #[test]
    fn parallel_cycle_and_pcg_preserve_serial_rounding() {
        // Cross the parallel restriction threshold with a partial final block.
        let (nx, ny) = (513, 512);
        let n = nx * ny;
        let mut ids: Vec<_> = (0..n).collect();
        ids.sort_by_key(|&p| colour(p, nx, ny));
        let mut slot = vec![0; n];
        for (i, &p) in ids.iter().enumerate() {
            slot[p] = i;
        }
        let mut mg = Hierarchy::new(ids, [1, ny, nx]);
        let mut edges = Vec::new();
        for p in 0..n {
            if p % nx + 1 < nx {
                edges.push((slot[p], slot[p + 1], 0, 1., false));
            }
            if p + nx < n {
                edges.push((slot[p], slot[p + nx], 1, 0.7, false));
            }
        }
        mg.prepare(vec![20.; n], edges.into_iter()).unwrap();
        let rhs: Vec<_> = (0..n).map(|i| (i % 37) as f64 - 17.3).collect();
        let mut solve = |threads| {
            crate::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| mg.pcg(&rhs, 1e-9, 30).unwrap())
        };
        let serial = solve(1);
        let parallel = solve(2);
        assert!(serial.it > 1);
        assert!(!mg.levels[0].red_residual.is_empty());
        assert_eq!(serial.it, parallel.it);
        assert_eq!(serial.relative.to_bits(), parallel.relative.to_bits());
        for (x, y) in serial.x.iter().zip(&parallel.x) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn masked_galerkin_and_symmetric_positive_cycle() {
        for (nz, lines) in [(1, false), (3, false), (3, true)] {
            let (nx, ny) = (25, 27);
            let n = nx * ny * nz;
            let mut ids: Vec<_> = (0..n).filter(|&i| i % 13 != 2 && i % nx != 6).collect();
            ids.sort_by_key(|&i| colour(i, nx, ny));
            let mut slot = vec![usize::MAX; n];
            for (i, &p) in ids.iter().enumerate() {
                slot[p] = i;
            }
            let mut mg = Hierarchy::build(ids.clone(), [nz, ny, nx], lines);
            let size = ids.len();
            let anchors: Vec<_> = ids
                .iter()
                .map(|&i| 0.3 + ((i * 61) % 31) as f64 / 11.)
                .collect();
            let mut edges = vec![];
            for (i, &p) in ids.iter().enumerate() {
                for (d, step) in [1, nx, nx * ny].into_iter().enumerate() {
                    if (d == 0 && p % nx == nx - 1)
                        || (d == 1 && p / nx % ny == ny - 1)
                        || p + step >= n
                    {
                        continue;
                    }
                    let j = slot[p + step];
                    if j != usize::MAX {
                        let v = 0.2 + ((i * 73 + j * 41) % 83) as f64 / 30.;
                        edges.push((i, j, d, v, false));
                    }
                }
            }
            mg.prepare(anchors.clone(), edges.iter().copied()).unwrap();
            let x: Vec<_> = (0..size).map(|i| (i as f64).cos()).collect();
            let y: Vec<_> = (0..size).map(|i| (i as f64 * 2.6).sin()).collect();
            let mut expected: Vec<_> = x.iter().zip(anchors).map(|(x, a)| x * a).collect();
            for (i, j, _, v, _) in edges {
                let q = v * (x[i] - x[j]);
                expected[i] += q;
                expected[j] -= q;
            }
            let (mut u, mut v) = (vec![0.; size], vec![0.; size]);
            mg.multiply(&x, &mut u);
            for (a, b) in expected.iter().zip(&u) {
                assert!((a - b).abs() < 1e-12);
            }
            for pair in mg.levels.windows(2) {
                let (fine, coarse) = (&pair[0], &pair[1]);
                let len = coarse.x.len();
                let prolong: Vec<_> = fine.parent.iter().map(|&p| x[p]).collect();
                let mut ptap = vec![0.; len];
                for (&j, f) in fine.parent.iter().zip(matrix(fine, &prolong)) {
                    ptap[j] += f;
                }
                for (a, b) in matrix(coarse, &x[..len]).iter().zip(ptap) {
                    assert!((a - b).abs() < 1e-11);
                }
            }
            u.copy_from_slice(mg.apply(&x));
            v.copy_from_slice(mg.apply(&y));
            assert!(dot(&x, &u) > 0. && dot(&y, &v) > 0.);
            assert!((dot(&y, &u) - dot(&x, &v)).abs() < 1e-11);
        }
    }
}
