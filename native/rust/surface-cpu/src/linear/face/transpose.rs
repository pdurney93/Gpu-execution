// SPDX-License-Identifier: AGPL-3.0-only
//! Contract the interior contact flux, then the hydrostatic cut. Boundaries
//! and low-Froude corrections retain the full local Jacobian in face.rs.
//! Adapted from FloodWarp by Lincoln Agritech Ltd and Patrick Durney.
use super::*;
use crate::hancock::Trace;
use crate::model::Q;

#[inline]
fn cut(t: &Trace, axis: usize, sign: f64, rise: f64, dry: f64) -> Q {
    let q = t.mid;
    let s = t.slopes[axis];
    let d = sign * (s[0] - s[1]);
    let original = q[0] + d;
    let depth = (original - rise.max(0.)).max(0.);
    if original <= dry || q[0] <= dry {
        return [depth, 0., 0.];
    }
    let shift = sign * (q[0] - d);
    let inv = 1. / q[0];
    [
        depth,
        (q[1 + axis] + shift * s[2 + axis]) * inv,
        (q[2 - axis] + shift * s[3 - axis]) * inv,
    ]
}

#[inline]
fn scatter(
    map: &mut Local<16>,
    step: &Step,
    k: usize,
    axis: usize,
    sign: f64,
    value: Q,
    seed: Q,
    jump: f64,
) {
    let t = &step.engine.mid[k];
    let l = step.layout;
    let h = t.mid[0];
    map.accumulate(l.field(4, l.cell(k)), -2. * sign * jump);
    if h <= 0. {
        return;
    }
    let s = t.slopes[axis];
    let d = sign * (s[0] - s[1]);
    let base = l.work(k);
    let slope = base + SX + 4 * axis;
    let mut dh = seed[0];
    let mut dd = seed[0];
    let dry = step.engine.grid.dry;
    if h + d > dry && h > dry {
        let inv = 1. / h;
        let du = inv * seed[1];
        let dv = inv * seed[2];
        let delta = sign * (du * s[2 + axis] + dv * s[3 - axis]);
        dh += delta - inv * (seed[1] * value[1] + seed[2] * value[2]);
        dd -= delta;
        map.accumulate(base + MID + 1 + axis, du);
        map.accumulate(base + MID + 2 - axis, dv);
        map.accumulate(slope + 2 + axis, sign * (h - d) * du);
        map.accumulate(slope + 3 - axis, sign * (h - d) * dv);
    }
    map.accumulate(base + MID, dh);
    map.accumulate(slope, sign * dd);
    map.accumulate(slope + 1, -sign * dd - 0.5 * jump);
}

// A cut may have positive depth below the dry threshold. Keep the raw
// velocities in the conserved state, but mask them in the wave estimates
// and the advective factors exactly as in contact().
#[inline]
pub(crate) fn contract(l: Q, r: Q, g: f64, dry: f64, mut seed: [f64; 5]) -> [Q; 2] {
    let (hl, hr) = (l[0], r[0]);
    let (wl, wr) = (hl > dry, hr > dry);
    let (u, v) = if wl { (l[1], l[2]) } else { (0., 0.) };
    let (w, z) = if wr { (r[1], r[2]) } else { (0., 0.) };
    let (cl, cr) = ((g * hl).sqrt(), (g * hr).sqrt());
    let (sl, sr) = if wl && !wr {
        (u - cl, u + 2. * cl)
    } else if wr && !wl {
        (w - 2. * cr, w + cr)
    } else {
        ((u - cl).min(w - cr), (u + cl).max(w + cr))
    };
    let a = [hl, hl * l[1], hl * l[2]];
    let b = [hr, hr * r[1], hr * r[2]];
    let fl = [a[1], a[1] * u + 0.5 * g * hl * hl, a[1] * v];
    let fr = [b[1], b[1] * w + 0.5 * g * hr * hr, b[1] * z];
    let (mut da, mut db) = ([0.; 3], [0.; 3]);
    let (mut df, mut dg) = ([0.; 3], [0.; 3]);
    let (mut x, mut y) = ([0.; 3], [0.; 3]);
    if sl >= 0. {
        df.copy_from_slice(&seed[..3]);
    } else if sr <= 0. {
        dg.copy_from_slice(&seed[..3]);
    } else {
        let denom = sr - sl;
        let dl = hl * (u - sl);
        let dr = hr * (sr - w);
        if dl + dr > 0. {
            let mass = (sr * fl[0] - sl * fr[0] + sl * sr * (hr - hl)) / denom;
            if sr * dl + sl * dr >= 0. {
                x[2] = seed[2] * mass;
                seed[0] += seed[2] * v;
            } else {
                y[2] = seed[2] * mass;
                seed[0] += seed[2] * z;
            }
            seed[2] = 0.;
        }
        let (mut left, mut right) = (0., 0.);
        for j in 0..3 {
            let jump = b[j] - a[j];
            let flux = (sr * fl[j] - sl * fr[j] + sl * sr * jump) / denom;
            let weight = seed[j] / denom;
            df[j] = sr * weight;
            dg[j] = -sl * weight;
            db[j] = sl * sr * weight;
            da[j] = -db[j];
            left += weight * (sr * jump - fr[j] + flux);
            right += weight * (fl[j] + sl * jump - flux);
        }
        let (mut dcl, mut dcr) = (0., 0.);
        if wl && !wr {
            x[1] = left + right;
            dcl = 2. * right - left;
        } else if wr && !wl {
            y[1] = left + right;
            dcr = right - 2. * left;
        } else {
            // Strict comparisons choose the right input on equality.
            if u - cl < w - cr {
                x[1] += left;
                dcl -= left;
            } else {
                y[1] += left;
                dcr -= left;
            }
            if u + cl > w + cr {
                x[1] += right;
                dcl += right;
            } else {
                y[1] += right;
                dcr += right;
            }
        }
        if cl > 0. {
            x[0] += dcl * (0.5 * g / cl);
        }
        if cr > 0. {
            y[0] += dcr * (0.5 * g / cr);
        }
    }
    da[1] += df[0] + u * df[1] + v * df[2];
    db[1] += dg[0] + w * dg[1] + z * dg[2];
    x[0] += da[0] + l[1] * da[1] + l[2] * da[2] + g * hl * (seed[3] + df[1]);
    y[0] += db[0] + r[1] * db[1] + r[2] * db[2] + g * hr * (seed[4] + dg[1]);
    for j in 1..3 {
        x[j] = hl * da[j] + if wl { x[j] + a[1] * df[j] } else { 0. };
        y[j] = hr * db[j] + if wr { y[j] + b[1] * dg[j] } else { 0. };
    }
    [x, y]
}

pub(crate) fn pull(s: &Step, mut map: Local<16>, k: usize, axis: usize) {
    let e = s.engine;
    let g = &e.grid;
    let j = k - g.width(axis);
    if !g.geo[j].live || !g.geo[k].live || g.low_froude {
        return evaluate_local(s, map, k, axis);
    }
    let mut seed = map.consume::<5>(s.layout.work(k) + FACE + 5 * axis);
    if axis == 1 {
        seed.swap(1, 2);
    }
    let (a, b) = (&e.mid[j], &e.mid[k]);
    if a.mid[0] == 0. && b.mid[0] == 0. {
        return;
    }
    let rise = (g.geo[k].bed - g.geo[j].bed) - 0.5 * (a.slopes[axis][1] + b.slopes[axis][1]);
    let left = cut(a, axis, 0.5, rise, g.dry);
    let right = cut(b, axis, -0.5, -rise, g.dry);
    let [mut dl, mut dr] = contract(left, right, g.gravity, g.dry, seed);
    if left[0] == 0. {
        dl[0] = 0.;
    }
    if right[0] == 0. {
        dr[0] = 0.;
    }
    let jump = if rise > 0. {
        -dl[0]
    } else if rise < 0. {
        dr[0]
    } else {
        0.
    };
    scatter(&mut map, s, j, axis, 0.5, left, dl, jump);
    scatter(&mut map, s, k, axis, -0.5, right, dr, jump);
}

#[test]
fn contract_matches_contact_ties_and_dry_traces() {
    let g = 9.81;
    let dry = 1e-5_f64;
    let seed = [0.2, -1., 0.41, 0.17, -0.51];
    for h in [0., dry * 0.25, dry, 0.3, 1.] {
        for r in [0., dry * 0.25, dry, 0.3, 1.] {
            for u in [-7., -0.15, 0., 0.15, 7.] {
                for w in [-8., -0.15, 0., 0.15, 7.] {
                    let left = [h, u, 0.72];
                    let right = [r, w, -0.34];
                    let mut v = [0.; 11];
                    v[6..].copy_from_slice(&seed);
                    let mut map = Local::<6>::new(&mut v);
                    let mut a = [Jet::constant(0.); 3];
                    let mut b = a;
                    for j in 0..3 {
                        a[j] = map.input(j, left[j]);
                        b[j] = map.input(3 + j, right[j]);
                    }
                    map.output([6, 7, 8, 9, 10], contact(a, b, g, dry, false));
                    let actual = contract(left, right, g, dry, seed);
                    for (&ex, &got) in v[..6].iter().zip(actual.as_flattened()) {
                        assert!(
                            (ex - got).abs() <= 1e-11 * (1. + ex.abs()),
                            "{left:?} {right:?} got {got} expected {ex}"
                        );
                    }
                }
            }
        }
    }
}
