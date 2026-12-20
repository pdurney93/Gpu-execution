// SPDX-License-Identifier: AGPL-3.0-only
//! Flexible conjugate gradients with one multigrid visit per direction.
use super::{each, Action, Cycle, Field, Result};
use rayon::prelude::*;

#[derive(Default)]
pub(super) struct Krylov {
    x: Field,
    scratch: Field,
    zero: Field,
    p: Field,
    ap: Field,
    pap: f64,
}

// Set reduction boundaries by array index, independent of the team size.
// Collect in chunk order before doing the final (short) serial reduction.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let pair = |(u, v): (&[f64], &[f64])| u.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
    if x.len() < 32768 {
        return pair((x, y));
    }
    if rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 {
        x.par_chunks(8192)
            .zip(y.par_chunks(8192))
            .map(pair)
            .collect::<Vec<_>>()
            .into_iter()
            .sum()
    } else {
        x.chunks(8192).zip(y.chunks(8192)).map(pair).sum()
    }
}
// Curvature and the step numerator use the same direction. Stream it
// once, retaining exactly the block boundaries and sum order of dot().
fn products(p: &[f64], ap: &[f64], r: &[f64]) -> (f64, f64) {
    let part = |((p, ap), r): ((&[f64], &[f64]), &[f64])| {
        p.iter()
            .zip(ap)
            .zip(r)
            .fold((0., 0.), |(a, b), ((x, y), z)| (a + x * y, b + z * x))
    };
    let add = |(a, b), (c, d)| (a + c, b + d);
    if p.len() < 32768 {
        part(((p, ap), r))
    } else if rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 {
        p.par_chunks(8192)
            .zip(ap.par_chunks(8192))
            .zip(r.par_chunks(8192))
            .map(part)
            .collect::<Vec<_>>()
            .into_iter()
            .fold((0., 0.), add)
    } else {
        p.chunks(8192)
            .zip(ap.chunks(8192))
            .zip(r.chunks(8192))
            .map(part)
            .fold((0., 0.), add)
    }
}

impl Krylov {
    /// Rebuilding the frozen operator invalidates the previous direction.
    pub(super) fn restart(&mut self) {
        self.pap = 0.;
    }

    // Flexible conjugate gradients. Apply one multigrid cycle to the
    // homogeneous correction problem and orthogonalize against the previous
    // direction in the energy inner product. The preconditioner may vary.
    pub(super) fn advance(&mut self, cycle: &mut Cycle, count: usize) -> Result<()> {
        let n = cycle.levels[0].x.len();
        for v in [
            &mut self.x,
            &mut self.scratch,
            &mut self.zero,
            &mut self.p,
            &mut self.ap,
        ] {
            v.resize(n, 0.);
        }
        for k in 0..count {
            let l = &mut cycle.levels[0];
            if k > 0 {
                l.residual();
            }
            // l.tmp contains the true residual from the last convergence
            // check. Temporarily solve A z = r with zero boundary values.
            std::mem::swap(&mut l.rhs, &mut l.tmp);
            std::mem::swap(&mut self.scratch, &mut l.tmp);
            std::mem::swap(&mut self.x, &mut l.x);
            std::mem::swap(&mut self.zero, &mut l.a.prescribed);
            cycle.run(1, true);
            let l = &mut cycle.levels[0];
            std::mem::swap(&mut self.zero, &mut l.a.prescribed);
            std::mem::swap(&mut self.scratch, &mut l.tmp);
            std::mem::swap(&mut l.rhs, &mut l.tmp);
            std::mem::swap(&mut self.x, &mut l.x);
            // z is now in self.x. p = z - <z,Ap_old>/<p_old,Ap_old> p_old.
            if self.pap > 0. {
                let beta = -dot(&self.x, &self.ap) / self.pap;
                each(&mut self.p, |i, v| *v = self.x[i] + beta * *v);
            } else {
                std::mem::swap(&mut self.p, &mut self.x);
            }
            l.a.stencil(&self.p, &mut self.ap, Action::Product);
            let (pap, numerator) = products(&self.p, &self.ap, &l.tmp);
            self.pap = pap;
            if self.pap == 0. && l.tmp.iter().all(|&r| r == 0.) {
                continue;
            }
            ensure!(
                self.pap > 0. && self.pap.is_finite(),
                "invalid Krylov curvature"
            );
            let alpha = numerator / self.pap;
            ensure!(alpha.is_finite(), "invalid Krylov step");
            each(&mut l.x, |i, v| *v += alpha * self.p[i]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_products_keep_chunk_order() {
        for n in [31, 32767, 32768, 65539] {
            let field = |a| {
                (0..n)
                    .map(|i| ((i * a) % 41) as f64 - 17.61)
                    .collect::<Field>()
            };
            let (p, ap, r) = (field(3), field(5), field(13));
            let expected = (dot(&p, &ap), dot(&r, &p));
            for workers in [1, 3] {
                let pool = crate::worker_pool(workers).unwrap();
                assert_eq!(pool.install(|| products(&p, &ap, &r)), expected);
            }
        }
    }
}
