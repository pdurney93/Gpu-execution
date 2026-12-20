// SPDX-License-Identifier: AGPL-3.0-only
//! Right-preconditioned, restarted FP64 GMRES for a general sparse system.
//! The caller supplies physical equations, including identity rows for fixed
//! cells. Repeated columns (e.g. distinct solute transfers) are intentional.
use crate::{linear::dot, Result};
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub struct System<'a> {
    pub offsets: &'a [i32],
    pub columns: &'a [i32],
    pub values: &'a [f64],
    pub rhs: &'a [f64],
    pub initial: &'a [f64],
}

#[derive(Clone, Copy)]
pub struct Controls {
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
    pub maximum_iterations: usize,
    pub restart: usize,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-10,
            absolute_tolerance: 1e-12,
            maximum_iterations: 300,
            restart: 30,
        }
    }
}

#[derive(Debug)]
pub struct Report {
    pub x: Vec<f64>,
    pub iterations: usize,
    pub initial_residual: f64,
    pub residual: f64,
}

/// The device never decides whether a physical solve is accepted.
pub trait SparseBackend {
    fn solve_sparse(&mut self, system: System<'_>, controls: Controls) -> Result<Report>;
}

/// Host execution of the same sparse algorithm for comparison and testing.
pub struct Cpu;

impl SparseBackend for Cpu {
    fn solve_sparse(&mut self, system: System<'_>, controls: Controls) -> Result<Report> {
        system.solve(controls)
    }
}

/// Only these operations depend on the vector storage. The device can
/// keep A, its diagonal inverse, x and the Arnoldi basis resident.
pub trait Workspace {
    type Vector;
    fn upload(&self, values: &[f64]) -> Self::Vector;
    fn download(&self, vector: &Self::Vector, values: &mut [f64]) -> Result<()>;
    /// Return A D^{-1} x.
    fn product(&self, x: &Self::Vector) -> Self::Vector;
    fn dot(&self, a: &Self::Vector, b: &Self::Vector) -> Result<f64>;
    fn scale(&self, x: &mut Self::Vector, alpha: f64);
    /// Add alpha times v to x, applying D^{-1} to v for solution updates.
    fn add(&self, x: &mut Self::Vector, v: &Self::Vector, alpha: f64, precondition: bool);
}

impl<'a> System<'a> {
    fn validate(self, c: Controls) -> Result<Vec<f64>> {
        let n = self.rhs.len();
        ensure!(
            n > 0
                && n <= i32::MAX as usize
                && self.initial.len() == n
                && self.offsets.len() == n + 1
                && self.offsets[0] == 0
                && self.columns.len() == self.values.len()
                && self.values.len() <= i32::MAX as usize
                && self.offsets[n] as usize == self.values.len()
                && self.offsets.windows(2).all(|w| w[0] <= w[1])
                && self.columns.iter().all(|&j| (j as usize) < n),
            "invalid CSR dimensions, offsets or columns"
        );
        ensure!(
            c.restart > 0
                && c.maximum_iterations > 0
                && c.absolute_tolerance.is_finite()
                && c.absolute_tolerance >= 0.
                && (0.0..1.0).contains(&c.relative_tolerance),
            "invalid GMRES controls"
        );
        ensure!(
            self.values
                .iter()
                .chain(self.rhs)
                .chain(self.initial)
                .all(|v| v.is_finite()),
            "non-finite CSR input"
        );
        let mut inverse = Vec::with_capacity(n);
        for i in 0..n {
            let d = self
                .row(i)
                .filter(|&j| self.columns[j] as usize == i)
                .map(|j| self.values[j])
                .sum::<f64>();
            ensure!(
                d.is_finite() && d.recip().is_finite(),
                "missing or singular CSR diagonal"
            );
            inverse.push(d.recip());
        }
        Ok(inverse)
    }

    fn row(self, i: usize) -> std::ops::Range<usize> {
        self.offsets[i] as usize..self.offsets[i + 1] as usize
    }

    fn residual(self, x: &[f64]) -> Result<(Vec<f64>, f64)> {
        let r = field(x.len(), |i| {
            self.rhs[i]
                - self
                    .row(i)
                    .map(|j| self.values[j] * x[self.columns[j] as usize])
                    .sum::<f64>()
        });
        let norm = dot(&r, &r).sqrt();
        ensure!(norm.is_finite(), "non-finite true GMRES residual");
        Ok((r, norm))
    }

    pub fn solve(self, controls: Controls) -> Result<Report> {
        self.solve_with(controls, |inverse| Ok(Host { a: self, inverse }))
    }

    /// Use one validated matrix and preconditioner for the entire solve.
    /// Only the small Hessenberg problem and convergence checks are host-only.
    pub fn solve_with<W: Workspace>(
        self,
        c: Controls,
        setup: impl FnOnce(Vec<f64>) -> Result<W>,
    ) -> Result<Report> {
        let inverse = self.validate(c)?;
        let mut x = self.initial.to_vec();
        let (mut r, initial) = self.residual(&x)?;
        let target = c.absolute_tolerance.max(c.relative_tolerance * initial);
        if initial <= target {
            return Ok(Report {
                x,
                iterations: 0,
                initial_residual: initial,
                residual: initial,
            });
        }
        let w = setup(inverse)?;
        let mut estimate = w.upload(&x);
        let mut norm = initial;
        let mut iterations = 0;
        let m = c.restart.min(c.maximum_iterations).min(x.len());
        while iterations < c.maximum_iterations {
            let mut basis = Vec::new();
            let mut column = Vec::<Vec<f64>>::new();
            let mut rotations = Vec::<(f64, f64)>::new();
            let mut g = vec![norm];
            let mut v = w.upload(&r);
            for j in 0..m {
                w.scale(&mut v, norm.recip());
                let mut next = w.product(&v);
                basis.push(v);
                let mut h = vec![0.; j + 2];
                // Twice-modified Gram-Schmidt for nearly dependent vectors.
                for _ in 0..2 {
                    for (i, b) in basis.iter().enumerate() {
                        let alpha = w.dot(b, &next)?;
                        ensure!(alpha.is_finite(), "non-finite GMRES projection");
                        w.add(&mut next, b, -alpha, false);
                        h[i] += alpha;
                    }
                }
                norm = w.dot(&next, &next)?.sqrt();
                for (i, &(cos, sin)) in rotations.iter().enumerate() {
                    let (a, b) = (h[i], h[i + 1]);
                    h[i] = cos * a + sin * b;
                    h[i + 1] = cos * b - sin * a;
                }
                let mag = h[j].hypot(norm);
                ensure!(mag.is_finite() && mag > 0., "GMRES Arnoldi breakdown");
                let (cos, sin) = (h[j] / mag, norm / mag);
                h[j] = mag;
                rotations.push((cos, sin));
                column.push(h);
                g.push(-sin * g[j]);
                g[j] *= cos;
                iterations += 1;
                if g[j + 1].abs() <= target || norm == 0. || iterations == c.maximum_iterations {
                    break;
                }
                v = next;
            }
            let k = basis.len();
            for i in (0..k).rev() {
                let tail = (i + 1..k).map(|j| column[j][i] * g[j]).sum::<f64>();
                g[i] = (g[i] - tail) / column[i][i];
                ensure!(g[i].is_finite(), "non-finite GMRES coefficient");
                w.add(&mut estimate, &basis[i], g[i], true);
            }
            w.download(&estimate, &mut x)?;
            (r, norm) = self.residual(&x)?;
            if norm <= target {
                return Ok(Report {
                    x,
                    iterations,
                    initial_residual: initial,
                    residual: norm,
                });
            }
        }
        Err(format!("GMRES did not converge in {iterations} iterations, true residual {norm:e} exceeds {target:e}"))
    }
}

fn field(n: usize, f: impl Fn(usize) -> f64 + Sync + Send) -> Vec<f64> {
    if n >= 65536 {
        (0..n).into_par_iter().with_min_len(4096).map(f).collect()
    } else {
        (0..n).map(f).collect()
    }
}

struct Host<'a> {
    a: System<'a>,
    inverse: Vec<f64>,
}

impl Workspace for Host<'_> {
    type Vector = Vec<f64>;
    fn upload(&self, values: &[f64]) -> Self::Vector {
        values.to_vec()
    }
    fn download(&self, v: &Self::Vector, out: &mut [f64]) -> Result<()> {
        out.copy_from_slice(v);
        Ok(())
    }
    fn product(&self, x: &Self::Vector) -> Self::Vector {
        field(x.len(), |i| {
            self.a
                .row(i)
                .map(|j| {
                    let col = self.a.columns[j] as usize;
                    self.a.values[j] * (x[col] * self.inverse[col])
                })
                .sum()
        })
    }
    fn dot(&self, a: &Self::Vector, b: &Self::Vector) -> Result<f64> {
        Ok(dot(a, b))
    }
    fn scale(&self, x: &mut Self::Vector, alpha: f64) {
        for v in x {
            *v *= alpha;
        }
    }
    fn add(&self, x: &mut Self::Vector, v: &Self::Vector, alpha: f64, precondition: bool) {
        for i in 0..x.len() {
            let base = if precondition {
                v[i] * self.inverse[i]
            } else {
                v[i]
            };
            x[i] += alpha * base;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> System<'static> {
        System {
            offsets: &[0, 3, 5, 7],
            columns: &[0, 1, 0, 1, 2, 2, 0],
            values: &[0.4, -0.5, 0.6, 2., -1., 4., -0.25],
            rhs: &[0., 1., 11.75],
            initial: &[0.25; 3],
        }
    }

    #[test]
    fn duplicate_entries_restarts_and_exact_guess() {
        let c = Controls {
            restart: 2,
            ..Default::default()
        };
        let report = example().solve(c).unwrap();
        assert!(
            report.iterations > 2
                && report.residual <= c.relative_tolerance * report.initial_residual
        );
        for (a, b) in report.x.iter().zip([1., 2., 3.]) {
            assert!((a - b).abs() < 1e-8);
        }
        assert_eq!(
            System {
                initial: &[1., 2., 3.],
                ..example()
            }
            .solve(c)
            .unwrap()
            .iterations,
            0
        );
        assert!(example()
            .solve(Controls {
                maximum_iterations: 1,
                ..c
            })
            .is_err());
    }

    #[test]
    fn reject_bad_indices_before_dispatch() {
        let bad = [
            System {
                offsets: &[0, -1, 5, 7],
                ..example()
            },
            System {
                offsets: &[0, 4, 3, 7],
                ..example()
            },
            System {
                columns: &[0, 1, 0, 1, 2, 2, -1],
                ..example()
            },
            System {
                columns: &[0, 1, 0, 1, 2, 2, 3],
                ..example()
            },
            System {
                columns: &[0, 1, 0, 1, 2, 0, 1],
                ..example()
            },
            System {
                rhs: &[1., 2., f64::NAN],
                ..example()
            },
        ];
        for s in bad {
            assert!(s
                .solve_with(Controls::default(), |_| -> Result<Host<'_>> {
                    panic!("invalid input reached the device")
                })
                .is_err());
        }
    }
}
