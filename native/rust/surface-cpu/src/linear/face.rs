// SPDX-License-Identifier: AGPL-3.0-only
//! Hydrostatic traces and frozen-wave contact-HLL. Both actions use the
//! same tie choices at wet/dry, contact and one-way outlet branches.
use super::*;
use crate::model::Stage;
mod transpose;
pub(crate) use transpose::{contract, pull};

fn magnitude<const N: usize>(x: Jet<N>) -> Jet<N> {
    if x.x < 0. {
        -x
    } else if x.x > 0. {
        x
    } else {
        Jet::constant(0.)
    }
}

// Only accepted characteristic branches are visited on replay.
fn stage<const N: usize>(g: &Grid, inside: Vector<N>, h: Jet<N>, out: f64) -> Vector<N> {
    let zero = Jet::constant(0.);
    let [hi, u, v] = inside;
    if matches!(g.stage, Stage::Characteristic) {
        if hi.x <= g.dry {
            return [zero; 3];
        }
        let un = out * u;
        let ci = (g.gravity * hi).sqrt();
        if un.x >= ci.x {
            return inside;
        }
        let invariant = un + 2. * ci;
        let cb = (g.gravity * h).sqrt().max(invariant / 3.);
        let hb = cb * cb / g.gravity;
        let ub = invariant - 2. * cb;
        if hb.x <= g.dry {
            return [hb, zero, zero];
        }
        return [hb, out * ub, if ub.x >= 0. { v } else { zero }];
    }
    if h.x <= g.dry || hi.x <= g.dry {
        return [h, zero, zero];
    }
    if matches!(g.stage, Stage::Discharge) {
        return [h, hi * u / h, hi * v / h];
    }
    [h, u, v]
}

pub(crate) fn contact<const N: usize>(
    mut l: Vector<N>,
    mut r: Vector<N>,
    gravity: f64,
    dry: f64,
    low_froude: bool,
) -> [Jet<N>; 5] {
    let (hl, hr) = (l[0], r[0]);
    let zero = Jet::constant(0.);
    let (u, v) = if hl.x > dry {
        (l[1], l[2])
    } else {
        (zero, zero)
    };
    let (w, z) = if hr.x > dry {
        (r[1], r[2])
    } else {
        (zero, zero)
    };
    let cl = (gravity * hl).sqrt();
    let cr = (gravity * hr).sqrt();
    let (sl, sr) = if hl.x > dry && hr.x <= dry {
        (u - cl, u + 2. * cl)
    } else if hr.x > dry && hl.x <= dry {
        (w - 2. * cr, w + cr)
    } else {
        ((u - cl).min(w - cr), (u + cl).max(w + cr))
    };
    let (pl, pr) = (0.5 * gravity * hl * hl, 0.5 * gravity * hr * hr);
    for j in 1..3 {
        l[j] = hl * l[j];
        r[j] = hr * r[j];
    }
    let fl = [l[1], l[1] * u + pl, l[1] * v];
    let fr = [r[1], r[1] * w + pr, r[1] * z];
    let f = if sl.x >= 0. {
        fl
    } else if sr.x <= 0. {
        fr
    } else {
        let mut flux = [zero; 3];
        for j in 0..3 {
            flux[j] = (sr * fl[j] - sl * fr[j] + sl * sr * (r[j] - l[j])) / (sr - sl);
        }
        let dl = hl.x * (u.x - sl.x);
        let dr = hr.x * (sr.x - w.x);
        if dl + dr > 0. {
            flux[2] = flux[0] * if sr.x * dl + sl.x * dr >= 0. { v } else { z };
        }
        if low_froude && hl.x > dry && hr.x > dry {
            let one = Jet::constant(1.);
            let theta = (magnitude(u) / cl).max(magnitude(w) / cr).min(one);
            let penalty = -sl * sr / (sr - sl) * 0.5 * (hl + hr);
            flux[1] = flux[1] + (one - theta) * penalty * (w - u);
        }
        flux
    };
    [f[0], f[1], f[2], pl, pr]
}

struct Side<const N: usize> {
    q: Vector<N>,
    slope: [Jet<N>; 4],
    z: Jet<N>,
}

impl<const N: usize> Side<N> {
    fn read(a: &mut Local<N>, s: &Step, k: usize, axis: usize) -> Self {
        let e = s.engine;
        let m = &e.mid[k];
        let b = s.layout.work(k);
        let mut q = [Jet::constant(0.); 3];
        let mut slope = [Jet::constant(0.); 4];
        if m.mid[0] > 0. {
            for i in 0..3 {
                q[i] = a.input(b + MID + i, m.mid[i]);
            }
            for i in 0..4 {
                slope[i] = a.input(b + SX + 4 * axis + i, m.slopes[axis][i]);
            }
        }
        let z = a.input(s.layout.field(4, s.layout.cell(k)), e.grid.geo[k].bed);
        Self { q, slope, z }
    }

    fn cut(&self, axis: usize, side: f64, rise: Jet<N>, dry: f64) -> Vector<N> {
        let zero = Jet::constant(0.);
        let d = side * (self.slope[0] - self.slope[1]);
        let h = self.q[0] + d;
        let depth = (h - rise.positive()).positive();
        if h.x <= dry || self.q[0].x <= dry {
            return [depth, zero, zero];
        }
        let scale = side * (self.q[0] - d);
        let inv = Jet::constant(1.) / self.q[0];
        [
            depth,
            (self.q[1 + axis] + scale * self.slope[2 + axis]) * inv,
            (self.q[2 - axis] + scale * self.slope[3 - axis]) * inv,
        ]
    }
}

pub fn evaluate<const N: usize>(s: &Step, v: &mut [f64], k: usize, axis: usize) {
    evaluate_local(s, Local::<N>::new(v), k, axis);
}

pub fn evaluate_local<const N: usize>(s: &Step, mut a: Local<N>, k: usize, axis: usize) {
    let e = s.engine;
    let g = &e.grid;
    let j = k - g.width(axis);
    let (left, right) = (g.geo[j].live, g.geo[k].live);
    let kind = g.geo[k].kind[axis];
    let zero = Jet::constant(0.);
    let b = s.layout.work(k) + FACE + 5 * axis;
    let out = [b, b + 1, b + 2, b + 3, b + 4];
    if e.mid[j].mid[0] == 0. && e.mid[k].mid[0] == 0. && (kind != 3 || left == right) {
        a.output(out, [zero; 5]);
        return;
    }
    let (l, r);
    if left && right {
        let x = Side::read(&mut a, s, j, axis);
        let y = Side::read(&mut a, s, k, axis);
        let rise = (y.z - x.z) - 0.5 * (x.slope[1] + y.slope[1]);
        l = x.cut(axis, 0.5, rise, g.dry);
        r = y.cut(axis, -0.5, -rise, g.dry);
    } else {
        let sign = if left { 0.5 } else { -0.5 };
        let x = Side::read(&mut a, s, if left { j } else { k }, axis);
        let inside = x.cut(axis, sign, zero, g.dry);
        let mut ghost = inside;
        if kind <= 1 {
            ghost[1] = -ghost[1];
        }
        if kind == 3 {
            let level = if let Some(level) = s.trial.stage[axis] {
                s.stage[axis].sample(&mut a, level)
            } else {
                a.input(
                    s.layout.stage + s.layout.face(k, axis),
                    e.state.controls[k].stage[axis],
                )
            };
            ghost = stage(
                g,
                inside,
                (level - x.z - sign * x.slope[1]).positive(),
                2. * sign,
            );
        }
        (l, r) = if left {
            (inside, ghost)
        } else {
            (ghost, inside)
        };
    }
    let mut f = contact(l, r, g.gravity, g.dry, g.low_froude);
    if left != right {
        if kind <= 1 {
            f[0] = zero;
            f[2] = zero;
        } else if kind == 2 && (if left { f[0].x < 0. } else { f[0].x > 0. }) {
            f[0] = zero;
            f[1] = f[3 + usize::from(right)];
            f[2] = zero;
        }
    }
    if axis == 1 {
        f.swap(1, 2);
    }
    a.output(out, f);
}

pub fn donor<const N: usize>(s: &Step, v: &mut [f64], k: usize) {
    let mut a = Local::<N>::new(v);
    let e = s.engine;
    let b = s.layout.work(k);
    let mut theta = Jet::constant(1.);
    if e.donor[k] < 1. {
        let mut loss = Jet::constant(0.);
        for axis in 0..2 {
            let j = k + e.grid.width(axis);
            let hi = a.input(s.layout.work(j) + FACE + axis * 5, e.faces[j][axis].flux[0]);
            let lo = a.input(b + FACE + axis * 5, e.faces[k][axis].flux[0]);
            loss = loss + (hi.positive() + (-lo).positive()) / e.grid.geo[k].size[axis];
        }
        let h = a.input(b, e.first[k].q[0]);
        theta = (1. - 2e-15) * h / (s.trial.dt * loss);
    }
    a.output([b + DONOR], [theta]);
}

pub fn accept<const N: usize>(s: &Step, v: &mut [f64], k: usize, axis: usize) {
    let mut a = Local::<N>::new(v);
    let e = s.engine;
    let q = e.faces[k][axis].flux;
    let from = if q[0] > 0. { k - e.grid.width(axis) } else { k };
    let l = s.layout;
    let scale = if e.grid.geo[from].live {
        a.input(l.work(from) + DONOR, e.donor[from])
    } else {
        Jet::constant(1.)
    };
    let f = l.work(k) + FACE + 5 * axis;
    let mut flux = [Jet::constant(0.); 3];
    for j in 0..3 {
        flux[j] = scale * a.input(f + j, q[j]);
    }
    let b = l.work(k) + LIMITED + 3 * axis;
    let id = l.face(k, axis);
    let volume = a.input(l.volume + id, e.pending[k].volume[axis]);
    let total = volume + (s.trial.dt * e.grid.geo[k].size[1 - axis]) * flux[0];
    a.output(
        [b, b + 1, b + 2, l.flux + id, l.volume + id],
        [flux[0], flux[1], flux[2], flux[0], total],
    );
}
