// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from FloodWarp hancock_pressure.py.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
//! Negative-face ownership matches explicit execution. The link for
//! (a,b) is stored at b together with the provisional mass flux.
use super::*;
use crate::execute::pass;
use rayon::prelude::*;

pub(super) struct Provisional<'a> {
    pub g: &'a Grid,
    pub state: &'a State,
    pub band: &'a Band,
    pub first: &'a [First],
    pub mid: &'a [Trace],
    pub trial: Trial,
    pub tau: f64,
}

type Pair<'a> = (&'a mut [[Face; 2]], &'a mut [[f64; 2]]);
type Chunk<'a> = (usize, ((Pair<'a>, &'a Block), &'a Provisional<'a>));

fn prepare((index, ((pair, block), ctx)): Chunk) -> f64 {
    if !block.run {
        return 0.;
    }
    let (g, f, mid, tau) = (ctx.g, ctx.first, ctx.mid, ctx.tau);
    let mut rate = 0.0_f64;
    for (j, (out, weights)) in pair.0.iter_mut().zip(pair.1).enumerate() {
        let b = index * BLOCK + j;
        *weights = [0.; 2];
        for axis in 0..2 {
            let d = g.width(axis);
            if b < d {
                continue;
            }
            let a = b - d;
            let (left, right) = (g.geo[a].live, g.geo[b].live);
            if (!left && !right) || ctx.band.contains(a) || ctx.band.contains(b) {
                continue;
            }
            if left && right && smooth(g, f, a, b) && mid[a].mid[0].min(mid[b].mid[0]) > g.dry {
                let h = 0.5 * (mid[a].mid[0] + mid[b].mid[0]);
                let scale = tau * g.gravity * h;
                let sa = mid[a].slopes[axis][0];
                let sb = mid[b].slopes[axis][0];
                let m = 0.5 * (mid[a].mid[axis + 1] + mid[b].mid[axis + 1])
                    + 0.5 * tau * g.gravity * (f[a].q[0] * sa + f[b].q[0] * sb);
                let eta = jump(g, f, a, b);
                let residual = eta - 0.5 * (sa + sb);
                weights[axis] = tau * scale;
                out[axis] = Face {
                    flux: [m - 0.5 * (m / h).abs() * residual - scale * eta, 0., 0.],
                    pressure: [0.; 2],
                };
            } else if left != right && g.geo[b].kind[axis] <= 1 {
                out[axis] = Face::default();
            } else {
                let stage = ctx.trial.stage[axis].unwrap_or(ctx.state.controls[b].stage[axis]);
                out[axis] = g.face(mid, b, axis, stage, &mut rate);
            }
        }
    }
    rate
}

fn zero() -> f64 {
    0.
}

impl Provisional<'_> {
    pub fn evaluate(
        &self,
        blocks: &[Block],
        parallel: bool,
        faces: &mut [[Face; 2]],
        links: &mut [[f64; 2]],
    ) -> f64 {
        if parallel {
            faces
                .par_chunks_mut(BLOCK)
                .zip(links.par_chunks_mut(BLOCK))
                .zip(blocks.par_iter())
                .zip(rayon::iter::repeat_n(self, blocks.len()))
                .enumerate()
                .with_min_len(4)
                .map(prepare)
                .reduce(zero, f64::max)
        } else {
            let mut speed = 0.0_f64;
            for (i, (pair, block)) in faces
                .chunks_mut(BLOCK)
                .zip(links.chunks_mut(BLOCK))
                .zip(blocks)
                .enumerate()
            {
                speed = speed.max(prepare((i, ((pair, block), self))));
            }
            speed
        }
    }
}

pub(super) struct Correction<'a> {
    pub g: &'a Grid,
    pub first: &'a [First],
    pub links: &'a [[f64; 2]],
    pub delta: &'a [f64],
    pub band: &'a Band,
    pub dx: f64,
    pub dt: f64,
}

impl Correction<'_> {
    fn velocity(&self, k: usize, mid: &Trace, bound: &mut f64) -> [f64; 2] {
        let (g, f, dx) = (self.g, self.first, self.dx);
        let h = f[k].q[0] + 0.5 * self.delta[k];
        let mut v = [0.; 2];
        if f[k].q[0] > g.dry && h > g.dry {
            for axis in 0..2 {
                let d = g.width(axis);
                let mut force = 0.;
                for a in [k, k - d] {
                    let link = self.links[a + d][axis];
                    if link != 0. {
                        force += link
                            * (jump(g, f, a, a + d) + 0.5 * (self.delta[a + d] - self.delta[a]));
                    }
                }
                let kick = 0.5 * self.dt * g.gravity * f[k].q[0] / dx;
                v[axis] =
                    (mid.mid[axis + 1] + kick * mid.slopes[axis][0] - force * dx / self.dt) / h;
            }
        }
        let speed = v[0].abs() + v[1].abs();
        if speed > 0. {
            *bound = bound.min(dx * g.cfl / speed);
        }
        if h < 0. || !(h + speed).is_finite() {
            *bound = bound.min(self.dt * 0.5);
        }
        v
    }

    pub fn update(
        &self,
        blocks: &mut [Block],
        parallel: bool,
        mid: &mut [Trace],
        velocity: &mut [[f64; 2]],
        faces: &mut [[Face; 2]],
        mut bound: f64,
    ) -> f64 {
        // A derivative plan preserves the provisional momentum. A forward
        // plan can reuse those two lanes for the corrected velocity.
        if velocity.is_empty() {
            pass(self, mid, blocks, parallel, overwrite);
        } else {
            pass(&(self, &*mid), velocity, blocks, parallel, retain);
        }
        for b in blocks.iter() {
            if b.run {
                bound = bound.min(b.speed[0]);
            }
        }
        if self.dt <= bound {
            pass(&(self, &*mid, &*velocity), faces, blocks, parallel, correct);
        }
        bound
    }
}

fn overwrite(ctx: &Correction, start: usize, out: &mut [Trace], block: &mut Block) {
    let mut bound = f64::INFINITY;
    for (j, cell) in out.iter_mut().enumerate() {
        let k = start + j;
        if ctx.g.geo[k].live && !ctx.band.contains(k) {
            let v = ctx.velocity(k, cell, &mut bound);
            cell.mid[1] = v[0];
            cell.mid[2] = v[1];
        }
    }
    block.speed[0] = bound;
}

fn retain(
    &(ctx, mid): &(&Correction, &[Trace]),
    start: usize,
    out: &mut [[f64; 2]],
    block: &mut Block,
) {
    let mut bound = f64::INFINITY;
    for (j, v) in out.iter_mut().enumerate() {
        let k = start + j;
        if ctx.g.geo[k].live && !ctx.band.contains(k) {
            *v = ctx.velocity(k, &mid[k], &mut bound);
        }
    }
    block.speed[0] = bound;
}

fn correct(
    &(ctx, mid, velocity): &(&Correction, &[Trace], &[[f64; 2]]),
    start: usize,
    out: &mut [[Face; 2]],
    _: &mut Block,
) {
    let (g, f, delta) = (ctx.g, ctx.first, ctx.delta);
    for (j, faces) in out.iter_mut().enumerate() {
        let b = start + j;
        if ctx.band.contains(b) {
            continue;
        }
        for axis in 0..2 {
            let d = g.width(axis);
            if b < d {
                continue;
            }
            let a = b - d;
            if ctx.band.contains(a) {
                continue;
            }
            let link = ctx.links[b][axis];
            if link == 0. {
                if g.geo[a].live != g.geo[b].live && g.geo[b].kind[axis] <= 1 {
                    let k = if g.geo[a].live { a } else { b };
                    let h = f[k].q[0] + 0.5 * delta[k];
                    faces[axis].flux[axis + 1] = 0.5 * g.gravity * h * h;
                    faces[axis].pressure = [0.5 * g.gravity * mid[k].mid[0] * mid[k].mid[0]; 2];
                }
                continue;
            }
            let diff = delta[b] - delta[a];
            let water = faces[axis].flux[0] - link * (ctx.dx / ctx.dt) * diff;
            let (donor, side) = if water >= 0. { (a, 0.5) } else { (b, -0.5) };
            let mut flux = [water, 0., 0.];
            for i in 1..3 {
                let speed = if velocity.is_empty() {
                    mid[donor].mid[i]
                } else {
                    velocity[donor][i - 1]
                };
                flux[i] = water * (speed + side * mid[donor].slopes[axis][i + 1]);
            }
            let left = f[a].q[0] + 0.5 * delta[a];
            let right = f[b].q[0] + 0.5 * delta[b];
            let p = 0.25 * g.gravity * (left * left + right * right);
            flux[axis + 1] += p;
            let ha = mid[a].mid[0] + 0.5 * mid[a].slopes[axis][0];
            let hb = mid[b].mid[0] - 0.5 * mid[b].slopes[axis][0];
            let force = 0.25 * g.gravity * (left + right) * (jump(g, f, a, b) + 0.5 * diff);
            faces[axis] = Face {
                flux,
                pressure: [
                    p - force + 0.5 * g.gravity * (ha - left) * (ha + left),
                    p + force + 0.5 * g.gravity * (hb - right) * (hb + right),
                ],
            };
        }
    }
}
