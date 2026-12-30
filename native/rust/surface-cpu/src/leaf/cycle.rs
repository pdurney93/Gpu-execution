// SPDX-License-Identifier: AGPL-3.0-only
//! FloodWarp _leaf_pressure.py and _surface_pressure.py. Aggregate
//! membership comes from the prepared local mesh. Only the coefficients
//! and right hand side change during an interval.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;
use std::collections::BTreeMap;

const OMEGA: f64 = 2. / 3.;

// A regular leaf row fits in four contiguous coefficients. Preserve
// incidence order and a general CSR row for split sides and aggregates.
// A zero coefficient only pads short rows and always reads x[i].
struct Stencil {
    other: [u32; 4],
    weight: [f64; 4],
}

struct Matrix {
    rows: Vec<Stencil>,
    area: Vec<f64>,
    offsets: Vec<usize>,
    links: Vec<(usize, usize)>,
    weight: Vec<f64>,
    inverse: Vec<f64>,
}

impl Matrix {
    fn new(area: Vec<f64>, edges: &[[usize; 2]]) -> Self {
        let n = area.len();
        let mut offsets = vec![0; n + 1];
        for &[a, b] in edges {
            offsets[a + 1] += 1;
            offsets[b + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut next = offsets.clone();
        let mut links = vec![(0, 0); edges.len() * 2];
        // Stable incidence order, left endpoints before right endpoints.
        for d in 0..2 {
            for (k, pair) in edges.iter().enumerate() {
                let i = pair[d];
                links[next[i]] = (pair[1 - d], k);
                next[i] += 1;
            }
        }
        let mut rows = Vec::with_capacity(n);
        // The wire format limits the finest graph to four million
        // cells. Every coarser graph has at most that many rows.
        for i in 0..n {
            let mut other = [i as u32; 4];
            let row = &links[offsets[i]..offsets[i + 1]];
            if row.len() <= other.len() {
                for (slot, &(j, _)) in other.iter_mut().zip(row) {
                    *slot = j as u32;
                }
            } else {
                other[0] = u32::MAX;
            }
            rows.push(Stencil {
                other,
                weight: [0.; 4],
            });
        }
        Self {
            rows,
            area,
            offsets,
            links,
            weight: vec![0.; edges.len()],
            inverse: vec![0.; n],
        }
    }

    #[inline]
    fn action(&self, x: &[f64], i: usize) -> f64 {
        let row = &self.rows[i];
        if row.other[0] == u32::MAX {
            return self.direct(x, i);
        }
        let xi = x[i];
        let mut value = self.area[i] * xi;
        for k in 0..4 {
            value += row.weight[k] * (xi - x[row.other[k] as usize]);
        }
        value
    }

    // Verify warm starts and convergence against the original incidences,
    // independently of the working representation used for PCG.
    fn direct(&self, x: &[f64], i: usize) -> f64 {
        let xi = x[i];
        let mut value = self.area[i] * xi;
        for &(j, k) in &self.links[self.offsets[i]..self.offsets[i + 1]] {
            value += self.weight[k] * (xi - x[j]);
        }
        value
    }

    fn refresh(&mut self) {
        for (i, v) in self.inverse.iter_mut().enumerate() {
            let mut d = self.area[i];
            let links = &self.links[self.offsets[i]..self.offsets[i + 1]];
            if links.len() <= 4 {
                for (weight, &(_, k)) in self.rows[i].weight.iter_mut().zip(links) {
                    *weight = self.weight[k];
                    d += *weight;
                }
            } else {
                for &(_, k) in links {
                    d += self.weight[k];
                }
            }
            *v = 1. / d;
        }
    }
}

// Partition the fine grid only. Transfer sums and PCG inner products
// stay in the original row order, independent of pool width.
const STRIP: usize = 2048;

type Range<'a> = (usize, &'a mut [f64]);
type Multiply<'a> = (&'a Matrix, &'a [f64]);

fn multiply(((j, out), (m, x)): (Range, Multiply)) {
    for (k, value) in out.iter_mut().enumerate() {
        *value = m.action(x, j * STRIP + k);
    }
}

fn smooth(((j, out), (m, w, rhs)): (Range, (&Matrix, &[f64], &[f64]))) {
    for (k, value) in out.iter_mut().enumerate() {
        let i = j * STRIP + k;
        let r = rhs[i] - m.action(w, i);
        *value = w[i] + OMEGA * m.inverse[i] * r;
    }
}

fn parallel_product(m: &Matrix, x: &[f64], out: &mut [f64]) {
    let n = out.len().div_ceil(STRIP);
    out.par_chunks_mut(STRIP)
        .enumerate()
        .zip(rayon::iter::repeat_n((m, x), n))
        .for_each(multiply);
}

struct Transfer {
    parent: Vec<usize>,
    edge: Vec<usize>,
    coarse: Box<Level>,
}

struct Level {
    matrix: Matrix,
    rhs: Vec<f64>,
    x: Vec<f64>,
    work: Vec<f64>,
    transfer: Option<Transfer>,
}

impl Level {
    fn build(area: Vec<f64>, edges: &[[usize; 2]], parents: &[Vec<usize>]) -> Result<Self> {
        let n = area.len();
        let transfer = if let Some((parent, tail)) = parents.split_first() {
            if parent.len() != n || parent.iter().copied().max().unwrap_or(n) >= n {
                return Err("invalid pressure parent".into());
            }
            let count = 1 + *parent.iter().max().ok_or("empty pressure level")?;
            let mut summed = vec![0.; count];
            for (i, &p) in parent.iter().enumerate() {
                summed[p] += area[i];
            }
            if summed.contains(&0.) {
                return Err("missing pressure aggregate".into());
            }
            let mut pairs = BTreeMap::new();
            let mut edge = vec![NONE; edges.len()];
            for (k, &[a, b]) in edges.iter().enumerate() {
                let (x, y) = (parent[a], parent[b]);
                if x != y {
                    let index = pairs.len();
                    edge[k] = *pairs.entry([x.min(y), x.max(y)]).or_insert(index);
                }
            }
            let mut coarse_edges = vec![[0, 0]; pairs.len()];
            for (pair, index) in pairs {
                coarse_edges[index] = pair;
            }
            let coarse = Box::new(Self::build(summed, &coarse_edges, tail)?);
            Some(Transfer {
                parent: parent.clone(),
                edge,
                coarse,
            })
        } else {
            None
        };
        Ok(Self {
            matrix: Matrix::new(area, edges),
            rhs: vec![0.; n],
            x: vec![0.; n],
            work: vec![0.; n],
            transfer,
        })
    }

    fn refresh(&mut self) {
        self.matrix.refresh();
        if let Some(t) = &mut self.transfer {
            let weights = &mut t.coarse.matrix.weight;
            weights.fill(0.);
            for (&target, &w) in t.edge.iter().zip(&self.matrix.weight) {
                if target != NONE {
                    weights[target] += w;
                }
            }
            t.coarse.refresh();
        }
    }

    fn apply(&mut self, parallel: bool) {
        let m = &self.matrix;
        if let Some(t) = &mut self.transfer {
            for i in 0..self.x.len() {
                self.x[i] = OMEGA * m.inverse[i] * self.rhs[i];
            }
            t.coarse.rhs.fill(0.);
            if parallel {
                parallel_product(m, &self.x, &mut self.work);
                for (i, &p) in t.parent.iter().enumerate() {
                    t.coarse.rhs[p] += self.rhs[i] - self.work[i];
                }
            } else {
                for (i, &p) in t.parent.iter().enumerate() {
                    t.coarse.rhs[p] += self.rhs[i] - m.action(&self.x, i);
                }
            }
            t.coarse.apply(false);
            for (i, &p) in t.parent.iter().enumerate() {
                self.work[i] = self.x[i] + t.coarse.x[p];
            }
            if parallel {
                let n = self.x.len().div_ceil(STRIP);
                let ctx = (m, self.work.as_slice(), self.rhs.as_slice());
                self.x.par_chunks_mut(STRIP)
                    .enumerate()
                    .zip(rayon::iter::repeat_n(ctx, n))
                    .for_each(smooth);
            } else {
                for i in 0..self.x.len() {
                    let residual = self.rhs[i] - m.action(&self.work, i);
                    self.x[i] = self.work[i] + OMEGA * m.inverse[i] * residual;
                }
            }
        } else {
            for i in 0..self.x.len() {
                self.x[i] = m.inverse[i] * self.rhs[i];
            }
        }
    }
}

pub struct Cycle {
    level: Level,
    pub b: Vec<f64>,
    pub delta: Vec<f64>,
    d: Vec<f64>,
    ad: Vec<f64>,
    absolute_sq: f64,
}

impl Cycle {
    pub fn new(area: Vec<f64>, edges: &[[usize; 2]], parents: &[Vec<usize>]) -> Result<Self> {
        let n = area.len();
        let minimum = area.iter().copied().fold(1., f64::min);
        Ok(Self {
            level: Level::build(area, edges, parents)?,
            b: vec![0.; n],
            delta: vec![0.; n],
            d: vec![0.; n],
            ad: vec![0.; n],
            absolute_sq: 1e-24 * n as f64 * minimum * minimum,
        })
    }

    pub fn system(&mut self) -> (&mut [f64], &mut [f64]) {
        (&mut self.level.matrix.weight, &mut self.b)
    }

    pub fn solve(&mut self, ratio: f64) -> Result<(usize, f64)> {
        let l = &mut self.level;
        let n = self.b.len();
        let mut norm = 0.;
        for (i, &b) in self.b.iter().enumerate() {
            l.rhs[i] = b;
            norm += b * b;
        }
        let tolerance = self.absolute_sq.max(1e-18 * norm);
        if !norm.is_finite() || tolerance <= 0. {
            return Err("invalid local pressure RHS".into());
        }
        // Only use the preceding inner step of the same outer trial.
        // Rebuild A and b first. Reject the guess unless its true squared
        // residual is at least four times smaller than that of zero.
        let mut retain = false;
        if norm > tolerance && ratio > 0. && ratio <= 2. {
            for x in &mut self.delta {
                *x *= ratio;
            }
            let mut trial = 0.;
            for i in 0..n {
                let r = self.b[i] - l.matrix.direct(&self.delta, i);
                l.rhs[i] = r;
                trial += r * r;
            }
            if trial < 0.25 * norm {
                retain = true;
                norm = trial;
            } else {
                l.rhs.copy_from_slice(&self.b);
            }
        }
        if !retain {
            self.delta.fill(0.);
        }
        let parallel = n >= 16384 && rayon::current_num_threads() > 1;
        let mut previous = 0.;
        let mut iterations = 0;
        if norm > tolerance {
            l.refresh();
        }
        while norm > tolerance && iterations < 200 {
            l.apply(parallel);
            let mut rho = 0.;
            for i in 0..n {
                rho += l.rhs[i] * l.x[i];
            }
            if !(rho > 0. && rho.is_finite()) {
                return Err("nonpositive local pressure residual product".into());
            }
            if iterations == 0 {
                self.d.copy_from_slice(&l.x);
            } else {
                let beta = rho / previous;
                for i in 0..n {
                    self.d[i] = l.x[i] + beta * self.d[i];
                }
            }
            previous = rho;
            let mut den = 0.;
            if parallel {
                parallel_product(&l.matrix, &self.d, &mut self.ad);
                for i in 0..n {
                    den += self.d[i] * self.ad[i];
                }
            } else {
                for i in 0..n {
                    self.ad[i] = l.matrix.action(&self.d, i);
                    den += self.d[i] * self.ad[i];
                }
            }
            if !(den > 0. && den.is_finite()) {
                return Err("invalid local pressure curvature".into());
            }
            let alpha = rho / den;
            norm = 0.;
            for i in 0..n {
                self.delta[i] += alpha * self.d[i];
                l.rhs[i] -= alpha * self.ad[i];
                norm += l.rhs[i] * l.rhs[i];
            }
            iterations += 1;
        }
        // Always verify the true residual in volume units.
        norm = 0.;
        for i in 0..n {
            let r = self.b[i] - l.matrix.direct(&self.delta, i);
            norm += r * r;
        }
        let fraction = norm / tolerance;
        if !fraction.is_finite() || fraction > 1.01 {
            return Err(format!("local pressure convergence failure {fraction}"));
        }
        Ok((iterations, fraction.sqrt()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_preserves_short_and_split_incidence_order() {
        let mut m = Matrix::new(
            vec![0.25; 7],
            &[
                [2, 0],
                [1, 0],
                [3, 0],
                [0, 4],
                [0, 5],
                [1, 2],
                [1, 3],
                [5, 1],
                [2, 4],
            ],
        );
        let x = [0.21, -0.4, 1.7, -1.1, 0.3, 0.05, 0.16];
        for scale in [0.07, 0., 5.2] {
            for (k, w) in m.weight.iter_mut().enumerate() {
                *w = scale * (k + 1) as f64;
            }
            m.refresh();
            for i in 0..x.len() {
                assert_eq!(m.action(&x, i), m.direct(&x, i));
            }
        }
    }

    #[test]
    fn warm_guess_rechecks_the_current_operator() {
        let mut cycle = Cycle::new(vec![1.; 3], &[[0, 1], [1, 2]], &[]).unwrap();
        let (weights, rhs) = cycle.system();
        weights.copy_from_slice(&[0.2, 0.45]);
        rhs.copy_from_slice(&[-0.06, 0.04, 0.02]);
        assert!(cycle.solve(0.).unwrap().0 > 0);
        let expected = cycle.delta.clone();
        assert_eq!(cycle.solve(1.).unwrap().0, 0);
        assert_eq!(cycle.delta, expected);
        let (weights, rhs) = cycle.system();
        weights.fill(0.);
        rhs.copy_from_slice(&[1., -1., 0.]);
        assert_eq!(cycle.solve(1.).unwrap().0, 1);
        assert_eq!(cycle.delta, [1., -1., 0.]);
        cycle.b.fill(0.);
        cycle.solve(1.).unwrap();
        assert_eq!(cycle.delta, [0.; 3]);
    }
}
