// SPDX-License-Identifier: AGPL-3.0-only
//! Split-source and drag linearizations on the accepted supply branches.
//! Adapted from FloodWarp and surface_linear.glsl by Patrick Durney.
use super::*;

fn drag<const N: usize>(g: &Grid, q: Vector<N>, n: Jet<N>, half: f64) -> Vector<N> {
    drag_law(g.gravity, g.dry, g.mixed, q, n, half)
}

pub(crate) fn drag_law<const N: usize>(
    gravity: f64,
    dry: f64,
    mixed: bool,
    mut q: Vector<N>,
    n: Jet<N>,
    half: f64,
) -> Vector<N> {
    let [h, x, y] = q;
    if h.x <= dry {
        return [h, Jet::constant(0.), Jet::constant(0.)];
    }
    if n.x == 0. || (x.x == 0. && y.x == 0.) {
        return q;
    }
    let power = if mixed && (8.881784197001252e-16..=1.125899906842624e15).contains(&h.x) {
        (h.x as f32).powf(7. / 3.) as f64
    } else {
        h.x.powf(7. / 3.)
    };
    // Mixed precision keeps the production power in the primal. Its
    // sensitivity uses the same smooth power law as the Warp reference.
    let p = h.unary(power, (7. / 3.) * power / h.x);
    let scale = Jet::constant(1.) + half * gravity * n * n * (x * x + y * y).sqrt() / p;
    q[1] = x / scale;
    q[2] = y / scale;
    q
}

fn exchange<const N: usize>(
    a: &mut Local<N>,
    s: &Step,
    i: usize,
    k: usize,
    q: Vector<N>,
    history: Jet<N>,
    second: bool,
    first: Jet<N>,
) -> (Vector<N>, Jet<N>) {
    let c = &s.engine.state.controls[k];
    let l = s.layout;
    let r = usize::from(second);
    let rain = a.input(l.field(6, i), c.rain);
    let multiplier = a.input(l.field(8, i), c.mult);
    let rate = s.rain[r].sample(a, s.trial.rain[r]);
    let half = s.trial.dt * 0.5;
    let added = half * (rain + multiplier * rate);
    let available = q[0] + added;
    let mut sink = a.input(l.field(7, i), c.sink);
    if second && s.engine.grid.routed && c.f0 == 0. && c.cond == 0. {
        sink = sink + (sink - first / half).positive();
    }
    let cond = a.input(l.field(11, i), c.cond);
    let mut loss = sink + cond;
    if c.f0 != c.cond && available.x > 0. {
        let f0 = a.input(l.field(9, i), c.f0);
        let fd = a.input(l.field(10, i), c.fd);
        let initial = (f0 - cond) * (-history / fd).exp();
        let mid = 0.5 * available.min(half * (loss + initial));
        loss = loss + initial * (-mid / fd).exp();
    }
    let taken = available.min(half * loss);
    let h = available - taken;
    let zero = Jet::constant(0.);
    if h.x <= s.engine.grid.dry || q[0].x == 0. {
        return ([h, zero, zero], taken);
    }
    if taken.x == 0. {
        return ([h, q[1], q[2]], taken);
    }
    let scale = if added.x <= 0. {
        h / q[0]
    } else {
        let delta = added - taken;
        let mut inv = Jet::constant(2.) / (q[0] + h);
        if delta.x.abs() > 1e-5 * q[0].x {
            let r = delta / (q[0] + h);
            if r.x.abs() < 0.01 {
                let rr = r * r;
                inv = inv
                    * (Jet::constant(1.)
                        + rr * (Jet::constant(1. / 3.) + rr * (Jet::constant(0.2) + rr / 7.)));
            } else {
                let ratio = h / q[0];
                inv = ratio.unary(ratio.x.ln(), 1. / ratio.x) / delta;
            }
        }
        (-taken * inv).exp()
    };
    ([h, q[1] * scale, q[2] * scale], taken)
}

pub fn start<const N: usize>(s: &Step, v: &mut [f64], i: usize, k: usize) {
    start_local(s, Local::<N>::new(v), i, k);
}

pub fn start_local<const N: usize>(s: &Step, mut a: Local<N>, i: usize, k: usize) {
    let l = s.layout;
    let e = s.engine;
    let w = e.pending[k];
    let mut q = [Jet::constant(0.); 3];
    for m in 0..3 {
        q[m] = a.input(l.field(m, i), w.q[m]);
    }
    let soil = a.input(l.field(3, i), w.soil);
    let rough = a.input(l.field(5, i), e.state.controls[k].n);
    let (wet, lost) = exchange(&mut a, s, i, k, q, soil, false, Jet::constant(0.));
    let [h, x, y] = drag(&e.grid, wet, rough, 0.5 * s.trial.dt);
    let b = l.work(k);
    a.output([b, b + 1, b + 2, b + 3], [h, x, y, lost]);
}

pub fn finish<const N: usize>(s: &Step, v: &mut [f64], i: usize, k: usize) {
    finish_local(s, Local::<N>::new(v), i, k);
}

pub fn finish_local<const N: usize>(s: &Step, mut a: Local<N>, i: usize, k: usize) {
    let e = s.engine;
    let l = s.layout;
    let b = l.work(k);
    let g = &e.grid;
    let mut q = [Jet::constant(0.); 3];
    for j in 0..3 {
        q[j] = a.input(b + j, e.first[k].q[j]);
    }
    // The 16 incident face inputs and three bed-source inputs only
    // affect the nonlinear second half through the corrected state.
    // For the transpose keep its three independent columns and scatter
    // their product analytically. The JVP still seeds every input.
    for axis in 0..2 {
        let d = g.width(axis);
        let mut sides = [[Jet::constant(0.); 3]; 2];
        for (side, face) in [k, k + d].into_iter().enumerate() {
            let origin = l.work(face);
            let f = e.faces[face][axis];
            let scale = if s.direct_flux {
                1.
            } else {
                let from = if f.flux[0] > 0. { face - d } else { face };
                e.donor[from]
            };
            for j in 0..3 {
                let value = f.flux[j] * scale;
                sides[side][j] = if N == 1 {
                    a.input(origin + LIMITED + 3 * axis + j, value)
                } else {
                    Jet::constant(value)
                };
            }
            let value = f.pressure[1 - side];
            let pressure = if N == 1 {
                a.input(origin + FACE + axis * 5 + 4 - side, value)
            } else {
                Jet::constant(value)
            };
            sides[side][axis + 1] = sides[side][axis + 1] - pressure;
        }
        let dt = s.trial.dt / g.geo[k].size[axis];
        for j in 0..3 {
            q[j] = q[j] + dt * (sides[0][j] - sides[1][j]);
        }
    }
    for axis in 0..2 {
        let mid = e.mid[k].mid[0];
        let slope = e.mid[k].slopes[axis][0];
        let factor = s.trial.dt / g.geo[k].size[axis] * g.gravity;
        if N == 1 {
            let h = a.input(b + MID, mid);
            let gradient = a.input(b + SX + axis * 4, slope);
            q[axis + 1] = q[axis + 1] - factor * h * gradient;
        } else {
            q[axis + 1].x -= factor * mid * slope;
        }
    }
    let first = a.input(b + 3, e.first[k].taken);
    let soil = a.input(l.field(3, i), e.pending[k].soil);
    let rough = a.input(l.field(5, i), e.state.controls[k].n);
    let wet = drag(&e.grid, q, rough, 0.5 * s.trial.dt);
    let ([h, x, y], lost) = exchange(&mut a, s, i, k, wet, soil + first, true, first);
    let ids = [i, l.field(1, i), l.field(2, i), l.field(3, i)];
    let result = [h, x, y, soil + (first + lost)];
    if N > 1 {
        let seed = a.state_seed(ids, &result);
        let mut height = 0.;
        for axis in 0..2 {
            let dt = s.trial.dt / g.geo[k].size[axis];
            let d = g.width(axis);
            for (side, face) in [k, k + d].into_iter().enumerate() {
                let origin = l.work(face);
                let flux = if s.direct_flux {
                    FACE + 5 * axis
                } else {
                    LIMITED + 3 * axis
                };
                let sign = if side == 0 { dt } else { -dt };
                for j in 0..3 {
                    a.accumulate(origin + flux + j, sign * seed[j]);
                }
                a.accumulate(origin + FACE + 5 * axis + 4 - side, -sign * seed[axis + 1]);
            }
            let force = -dt * g.gravity * seed[axis + 1];
            height += force * e.mid[k].slopes[axis][0];
            a.accumulate(b + SX + 4 * axis, force * e.mid[k].mid[0]);
        }
        a.accumulate(b + MID, height);
    }
    a.output(ids, result);
}
