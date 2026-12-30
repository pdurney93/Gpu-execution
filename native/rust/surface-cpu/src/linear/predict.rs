// SPDX-License-Identifier: AGPL-3.0-only
//! Differentiate the selected reconstruction stencil, including the
//! ratio coupling the bed and surface increments at the bed-slope cap.
use super::*;
mod transpose;
pub(crate) use transpose::{limited, pull};

type Four<const N: usize> = [Jet<N>; 4];

fn state<const N: usize>(map: &mut Local<N>, s: &Step, k: usize) -> Four<N> {
    let e = s.engine;
    let l = s.layout;
    let mut p = [Jet::constant(0.); 4];
    for j in 0..3 {
        p[j] = map.input(l.work(k) + j, e.first[k].q[j]);
    }
    p[3] = map.input(l.field(4, l.cell(k)), e.grid.geo[k].bed);
    p
}

fn difference<const N: usize>(
    a: Four<N>,
    b: Four<N>,
    g: &Grid,
    k: usize,
    l: usize,
    r: usize,
    axis: usize,
) -> Four<N> {
    let left = Jet::constant(1.) / a[0];
    let right = Jet::constant(1.) / b[0];
    let dz = b[3] - a[3];
    let mut d = [
        (b[0] - a[0]) + dz,
        dz,
        b[1] * right - a[1] * left,
        b[2] * right - a[2] * left,
    ];
    if g.graded {
        let ratio = 2. * g.geo[k].size[axis] / (g.geo[l].size[axis] + g.geo[r].size[axis]);
        for v in &mut d {
            *v = *v * ratio;
        }
    }
    d
}

fn slope<const N: usize>(
    map: &mut Local<N>,
    s: &Step,
    k: usize,
    p: Four<N>,
    axis: usize,
) -> Four<N> {
    let e = s.engine;
    let g = &e.grid;
    let flat = [Jet::constant(0.); 4];
    // A zero limited increment has zero tangent on the frozen branch,
    // including reversion to the first-order positivity trace.
    if e.mid[k].slopes[axis] == [0.; 4] {
        return flat;
    }
    let d = g.width(axis);
    let (lo, hi) = (k - d, k + d);
    let (left, right) = (g.geo[lo].live, g.geo[hi].live);
    let (mut a, b, shock);
    let f = &e.first;
    if left && right {
        a = difference(state(map, s, lo), p, g, k, lo, k, axis);
        b = difference(p, state(map, s, hi), g, k, k, hi, axis);
        shock = g.limiter == 0
            && (g.shock(f, lo, hi, axis)
                || g.shock(f, lo - d, k, axis)
                || g.shock(f, k, hi + d, axis));
    } else {
        let near = if left { lo } else { hi };
        let far = if left { lo - d } else { hi + d };
        let q = state(map, s, near);
        a = if left {
            difference(q, p, g, k, lo, k, axis)
        } else {
            difference(p, q, g, k, k, hi, axis)
        };
        a[2] = Jet::constant(0.);
        a[3] = Jet::constant(0.);
        if g.geo[far].live && f[far].q[0] > g.dry {
            let other = state(map, s, far);
            b = if left {
                difference(other, q, g, k, far, near, axis)
            } else {
                difference(q, other, g, k, near, far, axis)
            };
            shock = g.limiter == 0 && g.shock(f, k.min(far), k.max(far), axis);
        } else {
            b = a;
            shock = false;
        }
    }
    let mc = g.limiter != 2 && !shock;
    let mut result = flat;
    for j in 0..4 {
        if a[j].x * b[j].x <= 0. {
            continue;
        }
        let m = if a[j].x.abs() < b[j].x.abs() {
            a[j]
        } else {
            b[j]
        };
        result[j] = if !mc {
            m
        } else if 2. * m.x.abs() < 0.5 * (a[j].x + b[j].x).abs() {
            2. * m
        } else {
            0.5 * (a[j] + b[j])
        };
    }
    let bound = if a[1].x.abs() < b[1].x.abs() {
        a[1]
    } else {
        b[1]
    };
    if result[1].x.abs() > bound.x.abs() {
        result[0] = result[0] * (bound / result[1]);
        result[1] = bound;
    }
    result
}

pub fn evaluate<const N: usize>(s: &Step, v: &mut [f64], k: usize) {
    evaluate_local(s, Local::<N>::new(v), k);
}

pub fn evaluate_local<const N: usize>(s: &Step, mut map: Local<N>, k: usize) {
    let g = &s.engine.grid;
    let p = state(&mut map, s, k);
    let (h, m, n) = (p[0], p[1], p[2]);
    let x = slope(&mut map, s, k, p, 0);
    let y = slope(&mut map, s, k, p, 1);
    let mut q = [h, m, n];
    if h.x > g.dry {
        let half = -0.5 * s.trial.dt;
        let inv = Jet::constant(1.) / h;
        let (u, w) = (m * inv, n * inv);
        let [dx, dy] = g.geo[k].size;
        let dh = half
            * (u * ((x[0] - x[1]) / dx) + w * ((y[0] - y[1]) / dy) + h * (x[2] / dx + y[3] / dy));
        let du = half * (u * x[2] / dx + w * y[2] / dy + g.gravity * x[0] / dx);
        let dw = half * (u * x[3] / dx + w * y[3] / dy + g.gravity * y[0] / dy);
        q = [h + dh, m + (u * dh + h * du), n + (w * dh + h * dw)];
    }
    let b = s.layout.work(k) + MID;
    map.output(
        [
            b,
            b + 1,
            b + 2,
            b + 3,
            b + 4,
            b + 5,
            b + 6,
            b + 7,
            b + 8,
            b + 9,
            b + 10,
        ],
        [
            q[0], q[1], q[2], x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3],
        ],
    );
}
