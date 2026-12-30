// SPDX-License-Identifier: AGPL-3.0-only
//! Symmetric I + weighted Laplacian on FloodWarp's pressure links.
//! Identity rows with zero RHS can be omitted. The physical raster size
//! sets the absolute tolerance even when the solve is packed.
use rayon::prelude::*;
use std::time::Instant;

#[derive(Default)]
pub struct Stats {
    pub steps: usize,
    pub iterations: usize,
    pub sweeps: usize,
    pub retries: usize,
    pub worst: f64,
    pub local: usize,
    pub local_cells: usize,
    pub max_local: usize,
    pub packed: usize,
    pub rows: usize,
    pub prepare_s: f64,
    pub solve_s: f64,
}

impl Stats {
    pub fn report(&self) -> [f64; 10] {
        [
            self.steps as f64,
            self.iterations as f64,
            self.sweeps as f64,
            self.retries as f64,
            self.worst,
            self.local as f64,
            self.local_cells as f64,
            self.max_local as f64,
            self.packed as f64,
            self.rows as f64,
        ]
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Layout {
    Dense,
    Packed,
    Auto,
}

#[derive(Clone, Copy)]
struct Row {
    neighbor: [u32; 4],
    weights: [f64; 4],
    inverse: f64,
    rhs: f64,
}

impl Row {
    #[inline]
    fn action(&self, x: &[f64], i: usize) -> f64 {
        let c = x[i];
        let mut a = c;
        for j in 0..4 {
            a += self.weights[j] * (c - x[self.neighbor[j] as usize]);
        }
        a
    }
}

struct Sweep<'a> {
    rows: &'a [Row],
    x: &'a [f64],
    extrapolate: f64,
}

impl Sweep<'_> {
    fn range(&self, start: usize, out: &mut [f64]) {
        for (row, old) in self.rows[start..].iter().zip(out) {
            let mut sum = 0.;
            for side in 0..4 {
                sum += row.weights[side] * self.x[row.neighbor[side] as usize];
            }
            let next = row.inverse * (row.rhs + sum);
            *old = next + self.extrapolate * (next - *old);
        }
    }
}

const GRAIN: usize = 2048;

fn sweep_chunk((i, (out, s)): (usize, (&mut [f64], &Sweep))) {
    s.range(i * GRAIN, out);
}

pub struct System {
    address: Vec<u32>,
    nodes: Vec<usize>,
    rows: Vec<Row>,
    x: Vec<f64>,
    work: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
    norm: f64,
    diagonal: f64,
    pub packed: bool,
    pub polynomial: bool,
}

impl System {
    pub fn new(n: usize, polynomial: bool) -> Self {
        Self {
            address: vec![0; n],
            nodes: Vec::with_capacity(n),
            rows: Vec::with_capacity(n),
            x: Vec::with_capacity(n),
            work: Vec::with_capacity(n),
            direction: Vec::with_capacity(n),
            product: Vec::with_capacity(n),
            norm: 0.,
            diagonal: 1.,
            packed: false,
            polynomial,
        }
    }

    pub fn bytes(&self) -> usize {
        self.address.len() * 4
            + self.nodes.capacity() * std::mem::size_of::<usize>()
            + self.rows.capacity() * std::mem::size_of::<Row>()
            + self.x.capacity() * 32
    }

    pub fn reset(&mut self, packed: bool) {
        self.norm = 0.;
        self.diagonal = 1.;
        self.nodes.clear();
        self.rows.clear();
        self.packed = packed;
    }

    pub fn add(&mut self, k: usize, weights: [f64; 4], rhs: f64) {
        if self.packed && weights == [0.; 4] && rhs == 0. {
            return;
        }
        let diagonal = 1. + weights[1] + weights[3] + weights[0] + weights[2];
        self.diagonal = self.diagonal.max(diagonal);
        self.norm += rhs * rhs;
        self.address[k] = self.nodes.len() as u32;
        self.nodes.push(k);
        self.rows.push(Row {
            neighbor: [0; 4],
            weights,
            inverse: 1. / diagonal,
            rhs,
        });
    }

    pub fn connect(&mut self, stride: usize) {
        for (&k, row) in self.nodes.iter().zip(&mut self.rows) {
            for (j, other) in [k - 1, k + 1, k - stride, k + stride]
                .into_iter()
                .enumerate()
            {
                // Omitted endpoints can only occur on zero-weight links.
                if row.weights[j] != 0. {
                    row.neighbor[j] = self.address[other];
                }
            }
        }
    }

    fn chebyshev(&mut self, degree: usize, radius: f64) {
        let n = self.rows.len();
        for (x, row) in self.x.iter_mut().zip(&self.rows) {
            *x = row.inverse * row.rhs;
        }
        self.work.fill(0.);
        let mut weight = 2.;
        for _ in 1..degree {
            weight = 1. / (1. - 0.25 * radius * radius * weight);
            let sweep = Sweep {
                rows: &self.rows,
                x: &self.x,
                extrapolate: weight - 1.,
            };
            if n >= 32768 && rayon::current_num_threads() > 1 {
                self.work
                    .par_chunks_mut(GRAIN)
                    .zip(rayon::iter::repeat_n(&sweep, n.div_ceil(GRAIN)))
                    .enumerate()
                    .for_each(sweep_chunk);
            } else {
                sweep.range(0, &mut self.work);
            }
            std::mem::swap(&mut self.work, &mut self.x);
        }
    }

    fn pcg(&mut self, tolerance: f64, stats: &mut Stats) {
        let n = self.rows.len();
        self.direction.resize(n, 0.);
        self.product.resize(n, 0.);
        let mut rho = 0.;
        for (i, row) in self.rows.iter().enumerate() {
            self.work[i] = row.rhs;
            self.direction[i] = row.rhs * row.inverse;
            rho += self.direction[i] * row.rhs;
        }
        for _ in 0..200 {
            let mut den = 0.;
            for (i, row) in self.rows.iter().enumerate() {
                self.product[i] = row.action(&self.direction, i);
                den += self.direction[i] * self.product[i];
            }
            if den <= 0. || !den.is_finite() {
                break;
            }
            let alpha = rho / den;
            let mut next = 0.;
            let mut rr = 0.;
            for (i, row) in self.rows.iter().enumerate() {
                self.x[i] += alpha * self.direction[i];
                self.work[i] -= alpha * self.product[i];
                let square = self.work[i] * self.work[i];
                rr += square;
                next += square * row.inverse;
            }
            stats.iterations += 1;
            if rr <= tolerance || !rr.is_finite() {
                break;
            }
            let beta = next / rho;
            for (i, row) in self.rows.iter().enumerate() {
                self.direction[i] = self.work[i] * row.inverse + beta * self.direction[i];
            }
            rho = next;
        }
    }

    pub fn solve(&mut self, full: usize, delta: &mut [f64], stats: &mut Stats) -> f64 {
        let start = Instant::now();
        let n = self.rows.len();
        let tolerance = (1e-24 * full as f64).max(1e-18 * self.norm);
        self.x.resize(n, 0.);
        self.work.resize(n, 0.);
        self.x.fill(0.);
        if self.norm > tolerance {
            if self.packed {
                stats.packed += 1;
                stats.rows += n;
            }
            let (degree, radius) = if self.diagonal <= 1. / 0.6 {
                (14, 0.4)
            } else if self.diagonal <= 1. / 0.21 {
                (32, 0.79)
            } else if self.diagonal <= 6.25 {
                (40, 0.84)
            } else {
                (0, 0.)
            };
            if degree > 0 && self.polynomial {
                self.chebyshev(degree, radius);
                stats.sweeps += degree;
            } else {
                // The global acceptance floor counts all raster cells. A
                // narrow packed solve must not spend the residual allowance
                // of the inactive floodplain on its few coupled rows.
                let stop = (1e-24 * n as f64).max(1e-18 * self.norm);
                self.pcg(stop, stats);
            }
        }
        let mut residual = 0.;
        for (i, row) in self.rows.iter().enumerate() {
            let r = row.rhs - row.action(&self.x, i);
            residual += r * r;
            delta[self.nodes[i]] = if row.inverse == 1. {
                row.rhs
            } else {
                self.x[i]
            };
        }
        stats.solve_s += start.elapsed().as_secs_f64();
        residual / tolerance
    }
}

impl System {
    pub fn fields(&self, grid: &crate::model::Grid, delta: &[f64]) -> Vec<f64> {
        let n = grid.nx * grid.ny;
        let mut result = vec![0.; 5 * n];
        result[2 * n..3 * n].fill(1.);
        for (&k, row) in self.nodes.iter().zip(&self.rows) {
            let i = (k / grid.stride - 1) * grid.nx + k % grid.stride - 1;
            result[i] = row.weights[1];
            result[n + i] = row.weights[3];
            result[2 * n + i] = row.inverse;
            result[3 * n + i] = row.rhs;
            result[4 * n + i] = delta[k];
        }
        result
    }

    // The accepted graph is fixed. Solving A^T uses the same symmetric
    // stencil. Omitted identity rows map their seeds through unchanged.
    pub fn action(
        &mut self,
        grid: &crate::model::Grid,
        delta: &[f64],
        inputs: &[f64],
        transpose: bool,
    ) -> crate::model::Result<Vec<f64>> {
        let n = grid.nx * grid.ny;
        let mut out = vec![0.; if transpose { 3 * n } else { n }];
        out[..n].copy_from_slice(&inputs[..n]);
        let mut scratch = vec![0.; grid.geo.len()];
        let mut saved = Vec::with_capacity(self.rows.len());
        let norm = self.norm;
        self.norm = 0.;
        for (&k, row) in self.nodes.iter().zip(&mut self.rows) {
            let i = (k / grid.stride - 1) * grid.nx + k % grid.stride - 1;
            let mut rhs = inputs[i];
            if !transpose {
                for axis in 0..2 {
                    let d = grid.width(axis);
                    let stride = if axis == 0 { 1 } else { grid.nx };
                    let offset = (axis + 1) * n + i;
                    if row.weights[2 * axis] != 0. {
                        rhs -= inputs[offset - stride] * (delta[k] - delta[k - d]);
                    }
                    if row.weights[2 * axis + 1] != 0. {
                        rhs -= inputs[offset] * (delta[k] - delta[k + d]);
                    }
                }
            }
            saved.push(row.rhs);
            row.rhs = rhs;
            self.norm += rhs * rhs;
        }
        let ratio = self.solve(n, &mut scratch, &mut Stats::default());
        self.norm = norm;
        for (row, rhs) in self.rows.iter_mut().zip(saved) {
            row.rhs = rhs;
        }
        if !ratio.is_finite() || ratio > 1.01 {
            return Err("pressure derivative did not converge".into());
        }
        for (&k, row) in self.nodes.iter().zip(&self.rows) {
            let i = (k / grid.stride - 1) * grid.nx + k % grid.stride - 1;
            out[i] = scratch[k];
            if transpose {
                for axis in 0..2 {
                    if row.weights[axis * 2 + 1] != 0. {
                        let b = k + grid.width(axis);
                        out[(axis + 1) * n + i] =
                            -(scratch[k] - scratch[b]) * (delta[k] - delta[b]);
                    }
                }
            }
        }
        if out.iter().any(nonfinite) {
            return Err("nonfinite pressure derivative".into());
        }
        out.push(ratio.sqrt());
        Ok(out)
    }
}

fn nonfinite(x: &f64) -> bool {
    !x.is_finite()
}
