// SPDX-License-Identifier: AGPL-3.0-only
//! Matrix-free pressure iteration. The chunk boundaries and order of
//! reduction are independent of the pool size, including serial replay.
use super::*;

type Sum = [f64; 2];

struct Product<'a> {
    rows: &'a [Row],
    direction: &'a [f64],
}

type Action<'a> = (usize, ((&'a mut [f64], &'a mut Sum), &'a Product<'a>));

fn action((j, ((out, sum), ctx)): Action) {
    let start = j * GRAIN;
    let mut value = 0.;
    for (p, entry) in out.iter_mut().enumerate() {
        let i = start + p;
        *entry = ctx.rows[i].action(ctx.direction, i);
        value += ctx.direction[i] * *entry;
    }
    sum[0] = value;
}

struct Correction<'a> {
    inverse: &'a [f64],
    direction: &'a [f64],
    product: &'a [f64],
    alpha: f64,
}

type Update<'a> = (
    usize,
    (
        ((&'a mut [f64], &'a mut [f64]), &'a mut Sum),
        &'a Correction<'a>,
    ),
);

fn correct((j, (((x, r), sum), ctx)): Update) {
    let mut rr = 0.;
    let mut next = 0.;
    for (p, (u, v)) in x.iter_mut().zip(r).enumerate() {
        let i = j * GRAIN + p;
        *u += ctx.alpha * ctx.direction[i];
        *v -= ctx.alpha * ctx.product[i];
        let square = *v * *v;
        rr += square;
        next += square * ctx.inverse[i];
    }
    *sum = [rr, next];
}

type Direction<'a> = (usize, (&'a mut [f64], (&'a [f64], &'a [f64], f64)));

fn update((j, (out, (inverse, residual, beta))): Direction) {
    for (p, d) in out.iter_mut().enumerate() {
        let i = j * GRAIN + p;
        *d = residual[i] * inverse[i] + beta * *d;
    }
}

impl System {
    pub(super) fn pcg(&mut self, tolerance: f64, stats: &mut Stats) {
        let rows = &self.rows;
        let n = rows.len();
        let chunks = n.div_ceil(GRAIN);
        self.partial.resize(chunks, [0.; 2]);
        self.direction.resize(n, 0.);
        self.product.resize(n, 0.);
        let parallel = n >= 32768 && rayon::current_num_threads() > 1;
        let mut rho = 0.;
        for (i, &rhs) in self.rhs.iter().enumerate() {
            self.work[i] = rhs;
            self.direction[i] = rhs * self.inverse[i];
            rho += self.direction[i] * rhs;
        }
        for _ in 0..200 {
            let ctx = Product {
                rows,
                direction: &self.direction,
            };
            if parallel {
                self.product
                    .par_chunks_mut(GRAIN)
                    .zip(self.partial.par_iter_mut())
                    .zip(rayon::iter::repeat_n(&ctx, chunks))
                    .enumerate()
                    .for_each(action);
            } else {
                for (j, pair) in self
                    .product
                    .chunks_mut(GRAIN)
                    .zip(&mut self.partial)
                    .enumerate()
                {
                    action((j, (pair, &ctx)));
                }
            }
            let mut den = 0.;
            for v in &self.partial {
                den += v[0];
            }
            if den <= 0. || !den.is_finite() {
                break;
            }
            let correction = Correction {
                inverse: &self.inverse,
                direction: &self.direction,
                product: &self.product,
                alpha: rho / den,
            };
            if parallel {
                self.x
                    .par_chunks_mut(GRAIN)
                    .zip(self.work.par_chunks_mut(GRAIN))
                    .zip(self.partial.par_iter_mut())
                    .zip(rayon::iter::repeat_n(&correction, chunks))
                    .enumerate()
                    .for_each(correct);
            } else {
                let parts = self.x.chunks_mut(GRAIN).zip(self.work.chunks_mut(GRAIN));
                for (j, part) in parts.zip(&mut self.partial).enumerate() {
                    correct((j, (part, &correction)));
                }
            }
            stats.iterations += 1;
            let mut rr = 0.;
            let mut next = 0.;
            for v in &self.partial {
                rr += v[0];
                next += v[1];
            }
            if rr <= tolerance || !rr.is_finite() {
                break;
            }
            let inputs = (self.inverse.as_slice(), self.work.as_slice(), next / rho);
            if parallel {
                self.direction
                    .par_chunks_mut(GRAIN)
                    .zip(rayon::iter::repeat_n(inputs, chunks))
                    .enumerate()
                    .for_each(update);
            } else {
                for (j, part) in self.direction.chunks_mut(GRAIN).enumerate() {
                    update((j, (part, inputs)));
                }
            }
            rho = next;
        }
    }
}
