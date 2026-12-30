// SPDX-License-Identifier: AGPL-3.0-only
//! Pull an interior flux back to both midpoint states and the actual
//! subface offsets. The pressure source uses the uncut depth increment.
//! Adapted from FloodWarp by Lincoln Agritech Ltd and Patrick Durney.
use super::*;
use crate::leaf::math::{cut, delta, Slope as Increment};
use crate::linear::pull_contact;

#[inline]
fn side_gradient(
    h: f64,
    d: Increment,
    axis: usize,
    dry: f64,
    cut: Q,
    seed: Q,
    bed: f64,
    pressure: f64,
) -> (Q, Increment) {
    let change = d[0] - d[1];
    let mut dq = [seed[0] + pressure * d[0], 0., 0.];
    let mut dd = [0.; 4];
    let mut dh = seed[0] + 0.5 * pressure * d[0];
    if h > dry && h + change > dry {
        let inverse = 1. / h;
        dq[1 + axis] = inverse * seed[1];
        dq[2 - axis] = inverse * seed[2];
        let shift = dq[1] * d[2] + dq[2] * d[3];
        dq[0] += shift - inverse * (seed[1] * cut[1] + seed[2] * cut[2]);
        dh -= shift;
        dd[2] = (h - change) * dq[1];
        dd[3] = (h - change) * dq[2];
    }
    dd[0] = dh + pressure * (h + 0.5 * change);
    dd[1] = bed - dh;
    (dq, dd)
}

pub(super) fn pull(e: &Engine, l: Layout, k: usize, v: &mut [f64]) {
    let edge = &e.mesh.edges[k];
    let p = e.mesh.physics;
    let axis = edge.axis;
    let [a, b] = edge.ends;
    let [x, y, xx, yy] = edge.offset;
    let at = l.face(k);
    let mut seed = [0.; 5];
    seed.copy_from_slice(&v[at..at + 5]);
    v[at..at + 5].fill(0.);
    if axis == 1 {
        seed.swap(1, 2);
    }
    let (left, right) = (&e.mid[e.active.cell[a]], &e.mid[e.active.cell[b]]);
    let d = [delta(left, x, y), delta(right, xx, yy)];
    let rise = (e.mesh.sites[b].bed - e.mesh.sites[a].bed) + (d[1][1] - d[0][1]);
    let trace = [
        cut(left.q, d[0], rise, axis, p.dry),
        cut(right.q, d[1], -rise, axis, p.dry),
    ];
    let mut ds = pull_contact(trace[0], trace[1], p.gravity, p.dry, seed);
    for j in 0..2 {
        if trace[j][0] == 0. {
            ds[j][0] = 0.;
        }
    }
    let jump = if rise > 0. {
        -ds[0][0]
    } else if rise < 0. {
        ds[1][0]
    } else {
        0.
    };
    for j in 0..2 {
        let i = edge.ends[j];
        let dz = if j == 0 { -jump } else { jump };
        let (dq, dd) = side_gradient(
            e.mid[e.active.cell[i]].q[0],
            d[j],
            axis,
            p.dry,
            trace[j],
            ds[j],
            dz,
            -p.gravity * seed[3 + j],
        );
        v[l.param(i, 0)] += dz;
        let base = l.cell(i) + 4;
        for t in 0..3 {
            v[base + t] += dq[t];
        }
        for t in 0..4 {
            v[base + 3 + t] += edge.offset[2 * j] * dd[t];
            v[base + 7 + t] += edge.offset[2 * j + 1] * dd[t];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_cut_matches_local_jacobian() {
        let dry = 1e-4_f64;
        let seed = [1.25, -0.75, 0.15];
        let z = 0.35;
        let p = -4.2;
        for axis in 0..2 {
            for h in [0., dry, 2. * dry, 0.4] {
                for dz in [-0.02, 0., 0.03] {
                    for rise in [-0.1, 0., 0.4] {
                        let q = [h, -0.2 * h, 0.3 * h];
                        let d = [0.01, dz, 0.02, -0.06];
                        let mut storage = [0.; 7];
                        let mut map = Local::<7>::new(&mut storage);
                        let mut a = [Jet::constant(0.); 3];
                        let mut b = [Jet::constant(0.); 4];
                        for k in 0..3 {
                            a[k] = map.input(k, q[k]);
                        }
                        for k in 0..4 {
                            b[k] = map.input(3 + k, d[k]);
                        }
                        let f = super::super::cut(a, b, Jet::constant(rise), axis, dry);
                        let value = cut(q, d, rise, axis, dry);
                        let mut grad = seed;
                        if value[0] == 0. {
                            grad[0] = 0.;
                        }
                        let (dq, dd) = side_gradient(h, d, axis, dry, value, grad, z, p);
                        let mut obj = p * b[0] * (a[0] + 0.5 * (b[0] - b[1])) + z * b[1];
                        for k in 0..3 {
                            assert_eq!(f[k].x, value[k]);
                            obj = obj + seed[k] * f[k];
                        }
                        for (actual, expected) in dq.into_iter().chain(dd).zip(obj.d) {
                            assert!((actual - expected).abs() < 1e-12 * expected.abs().max(1.));
                        }
                    }
                }
            }
        }
    }
}
