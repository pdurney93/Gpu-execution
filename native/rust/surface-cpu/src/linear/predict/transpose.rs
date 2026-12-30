// SPDX-License-Identifier: AGPL-3.0-only
//! Reverse the uniform interior MUSCL-Hancock stencil by contraction.
//! See predict.rs for the independent tangent and the generic boundary map.
//! Adapted from FloodWarp by Lincoln Agritech Ltd and Patrick Durney.
use super::*;
use crate::hancock::{difference, First, Limiter, Portable, Slope};

// Each limited component depends on at most two scalar differences.
// The bed cap couples free-surface and bed components, so undo that
// operation before distributing any seeds to the two neighbours.
#[inline]
pub(crate) fn limited(a: Slope, b: Slope, mc: bool, mut seed: Slope) -> [Slope; 2] {
    let mut left = [0.; 4];
    let mut right = [0.; 4];
    let mut bound_seed = 0.;
    if mc {
        let raw = Portable::limit(a, b, true);
        let bound = if a[1].abs() < b[1].abs() { a[1] } else { b[1] };
        if raw[1].abs() > bound.abs() {
            let ratio = bound / raw[1];
            let change = seed[0] * raw[0];
            bound_seed = seed[1] + change / raw[1];
            seed[1] = -change * (ratio / raw[1]);
            seed[0] *= ratio;
        }
    }
    for t in 0..4 {
        if a[t] * b[t] <= 0. {
            continue;
        }
        let first = a[t].abs() < b[t].abs();
        let small = if first { a[t] } else { b[t] };
        let value = if !mc {
            seed[t]
        } else if 2. * small.abs() < 0.5 * (a[t] + b[t]).abs() {
            2. * seed[t]
        } else {
            left[t] = 0.5 * seed[t];
            right[t] = 0.5 * seed[t];
            continue;
        };
        if first {
            left[t] = value;
        } else {
            right[t] = value;
        }
    }
    if a[1].abs() < b[1].abs() {
        left[1] += bound_seed;
    } else {
        right[1] += bound_seed;
    }
    [left, right]
}

// Accumulate derivatives of h, z, u and v in the conserved basis.
#[inline]
fn scatter(map: &mut Local<20>, l: Layout, f: &First, k: usize, seed: Slope) {
    let at = l.work(k);
    let hu = seed[2] * f.inverse;
    let hv = seed[3] * f.inverse;
    let h = seed[0] - (hu * f.q[1] + hv * f.q[2]) * f.inverse;
    map.accumulate(at, h);
    map.accumulate(at + 1, hu);
    map.accumulate(at + 2, hv);
    map.accumulate(l.field(4, l.cell(k)), seed[1]);
}

#[inline]
fn slopes(map: &mut Local<20>, s: &Step, k: usize, axis: usize, seed: Slope, center: &mut Slope) {
    let e = s.engine;
    let g = &e.grid;
    let d = g.width(axis);
    let (lo, hi) = (k - d, k + d);
    let f = &e.first;
    let a = difference(f, &g.geo, lo, k);
    let b = difference(f, &g.geo, k, hi);
    let shock = g.limiter == 0
        && (g.shock(f, lo, hi, axis) || g.shock(f, lo - d, k, axis) || g.shock(f, k, hi + d, axis));
    let [mut low, mut high] = limited(a, b, g.limiter != 2 && !shock, seed);
    // Both the free surface and the bed increment contain the bed jump.
    low[1] += low[0];
    high[1] += high[0];
    for j in 0..4 {
        center[j] += low[j] - high[j];
        low[j] = -low[j];
    }
    scatter(map, s.layout, &f[lo], lo, low);
    scatter(map, s.layout, &f[hi], hi, high);
}

pub(crate) fn pull(s: &Step, mut map: Local<20>, k: usize) {
    let e = s.engine;
    let g = &e.grid;
    let [x, y] = e.mid[k].slopes;
    let use_x = x != [0.; 4];
    let use_y = y != [0.; 4];
    // One-sided and graded reconstructions retain the full local map.
    if g.graded
        || (use_x && (!g.geo[k - 1].live || !g.geo[k + 1].live))
        || (use_y && (!g.geo[k - g.stride].live || !g.geo[k + g.stride].live))
    {
        return evaluate_local(s, map, k);
    }
    let at = s.layout.work(k);
    let mut seed = map.consume::<11>(at + MID);
    let [dh0, dm, dn] = [seed[0], seed[1], seed[2]];
    if !use_x && !use_y {
        map.accumulate(at, dh0);
        map.accumulate(at + 1, dm);
        map.accumulate(at + 2, dn);
        return;
    }
    let f = &e.first[k];
    let [h, m, n] = f.q;
    let u = m * f.inverse;
    let v = n * f.inverse;
    let [dx, dy] = g.geo[k].size;
    let half = -0.5 * s.trial.dt;
    let hx = (x[0] - x[1]) / dx;
    let hy = (y[0] - y[1]) / dy;
    let div = x[2] / dx + y[3] / dy;
    let dh = half * (u * hx + v * hy + h * div);
    let du = half * (u * x[2] / dx + v * y[2] / dy + g.gravity * x[0] / dx);
    let dv = half * (u * x[3] / dx + v * y[3] / dy + g.gravity * y[0] / dy);
    let a = half * (dh0 + u * dm + v * dn);
    let b = half * h * dm;
    let c = half * h * dn;
    let mut center = [
        dh0 + dm * du + dn * dv + a * div,
        0.,
        dm * dh + a * hx + (b * x[2] + c * x[3]) / dx,
        dn * dh + a * hy + (b * y[2] + c * y[3]) / dy,
    ];
    if use_x {
        seed[3] += (a * u + b * g.gravity) / dx;
        seed[4] -= a * u / dx;
        seed[5] += (a * h + b * u) / dx;
        seed[6] += c * u / dx;
        slopes(
            &mut map,
            s,
            k,
            0,
            [seed[3], seed[4], seed[5], seed[6]],
            &mut center,
        );
    }
    if use_y {
        seed[7] += (a * v + c * g.gravity) / dy;
        seed[8] -= a * v / dy;
        seed[9] += b * v / dy;
        seed[10] += (a * h + c * v) / dy;
        slopes(
            &mut map,
            s,
            k,
            1,
            [seed[7], seed[8], seed[9], seed[10]],
            &mut center,
        );
    }
    scatter(&mut map, s.layout, f, k, center);
    map.accumulate(at + 1, dm);
    map.accumulate(at + 2, dn);
}

#[test]
fn transpose_matches_full_local_jacobians() {
    use crate::model::{Control, Geometry, Mode, Stage, BLOCK};
    let (nx, ny) = (29, 15);
    let n = (ny + 2) * BLOCK;
    let grid = Grid {
        nx,
        ny,
        stride: BLOCK,
        geo: vec![
            Geometry {
                size: [3., 1.4],
                ..Geometry::default()
            };
            n
        ],
        gravity: 9.81,
        dry: 0.0001,
        cfl: 0.4,
        max_dt: 1.,
        min_dt: 0.,
        stage: Stage::Velocity,
        constant_free: true,
        low_froude: false,
        mixed: false,
        graded: false,
        routed: false,
        limiter: 0,
        directional: false,
        predictor: 0,
        mode: Mode::Dense,
    };
    let state = State {
        records: Default::default(),
        water: vec![Water::default(); n],
        hazard: Vec::new(),
        controls: vec![Control::default(); n].into(),
        bed: Default::default(),
        curves: Default::default(),
        initial: 0.,
        time: 0.,
        steps: 0,
        next: 0.,
    };
    let l = Layout::new(&grid, &state);
    let mut e = Engine::new(grid, state);
    let mut input = vec![0.; l.work(n)];
    for i in 0..nx * ny {
        let k = e.grid.at(i % nx, i / nx);
        let t = 0.3 * i as f64;
        e.grid.geo[k].live = true;
        e.grid.geo[k].bed = 0.03 * t.sin() + 0.009 * (1.9 * t).cos();
        let h = if i % 71 == 0 {
            0.
        } else {
            0.2 + 0.12 * (1.7 * t).sin()
        };
        e.first[k].q = [h, h * (3.7 * t).cos(), h * 2.2 * (2.1 * t).sin()];
        e.first[k].inverse = if h > 0. { 1. / h } else { 0. };
        for m in MID..DONOR {
            input[l.work(k) + m] = (i as f64 + 0.35 * m as f64).cos();
        }
    }
    let trial = Trial {
        dt: 0.037,
        ..Trial::default()
    };
    for limiter in 0..3 {
        e.grid.limiter = limiter;
        for i in 0..nx * ny {
            let k = e.grid.at(i % nx, i / nx);
            e.mid[k] = e
                .grid
                .predict::<Portable>(&e.first, k, 0.5 * trial.dt, &mut [0.; 2], &[]);
        }
        let s = Step::new(&e, l, trial, 0.).unwrap();
        let mut direct = input.clone();
        let mut expected = input.clone();
        for i in 0..nx * ny {
            let k = e.grid.at(i % nx, i / nx);
            evaluate::<20>(&s, &mut expected, k);
            pull(&s, Local::new(&mut direct), k);
        }
        // Reuse these limited wet, dry and transcritical traces to
        // check both orientations of the face contraction independently.
        for axis in 0..2 {
            for i in 0..nx * ny {
                let k = e.grid.at(i % nx, i / nx);
                face::evaluate::<16>(&s, &mut expected, k, axis);
                face::pull(&s, Local::new(&mut direct), k, axis);
            }
        }
        for (&a, &b) in direct.iter().zip(&expected) {
            assert!(
                (a - b).abs() <= 2e-12 * (1. + b.abs()),
                "limiter {limiter}: {a} != {b}"
            );
        }
    }
}
