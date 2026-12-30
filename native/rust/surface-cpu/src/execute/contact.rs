// SPDX-License-Identifier: AGPL-3.0-only
//! Four adjacent interior faces per vector, including hydrostatic cuts
//! and the dry-side contact-HLL signal speeds. See Grid::riemann.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;
use super::lanes::*;

#[inline(always)]
unsafe fn traces(mid: &[Trace], axis: usize) -> ([V; 4], [V; 4]) {
    let mut q = [zero(); 4];
    let mut slope = q;
    for j in 0..4 {
        let t = &mid[j];
        q[j] = pack(t.mid[0], t.mid[1], t.mid[2], t.inverse);
        slope[j] = load4(t.slopes[axis].as_ptr());
    }
    (columns(q), columns(slope))
}

#[inline(always)]
unsafe fn cut(axis: usize, mid: [V; 4], grad: [V; 4], side: V, rise: V, dry: V) -> [V; 3] {
    let zero = zero();
    let change = vmul(side, vsub(grad[0], grad[1]));
    let full = vadd(mid[0], change);
    let h = vmax(vsub(full, vmax(rise, zero)), zero);
    let original = vand(
        vgt(full, dry),
        vgt(mid[0], dry),
    );
    let shift = vmul(side, vsub(mid[0], change));
    let x = vmul(
        vadd(mid[1 + axis], vmul(shift, grad[2 + axis])),
        mid[3],
    );
    let y = vmul(
        vadd(mid[2 - axis], vmul(shift, grad[3 - axis])),
        mid[3],
    );
    [h, vand(original, x), vand(original, y)]
}

#[inline(always)]
unsafe fn through(fl: V, fr: V, left: V, right: V, sl: V, sr: V, span: V) -> V {
    let adv = vsub(vmul(sr, fl), vmul(sl, fr));
    let diff = vmul(vmul(sl, sr), vsub(right, left));
    vdiv(vadd(adv, diff), span)
}

#[inline(always)]
pub(super) unsafe fn abs(x: V) -> V {
    and_not(splat(-0.), x)
}

#[inline(always)]
unsafe fn interfaces<const AXIS: usize>(g: &Grid, a: &[Trace], b: &[Trace], dz: V) -> ([V; 5], V) {
    let (l, dl) = traces(a, AXIS);
    let (r, dr) = traces(b, AXIS);
    let half = splat(0.5);
    let dry = splat(g.dry);
    let zero = zero();
    let rise = vsub(dz, vmul(half, vadd(dl[1], dr[1])));
    let [hl, x, y] = cut(AXIS, l, dl, half, rise, dry);
    let [hr, s, t] = cut(
        AXIS,
        r,
        dr,
        splat(-0.5),
        vsub(zero, rise),
        dry,
    );
    // Retain momentum from before cutting for the HLL jump. The
    // characteristic velocities are zero below the wet threshold.
    let wet_l = vgt(hl, dry);
    let wet_r = vgt(hr, dry);
    let u = vand(x, wet_l);
    let v = vand(y, wet_l);
    let w = vand(s, wet_r);
    let z = vand(t, wet_r);
    let gravity = splat(g.gravity);
    let cl = vsqrt(vmul(gravity, hl));
    let cr = vsqrt(vmul(gravity, hr));
    let left_only = and_not(wet_r, wet_l);
    let right_only = and_not(wet_l, wet_r);
    let mut sl = vmin(vsub(u, cl), vsub(w, cr));
    let mut sr = vmax(vadd(u, cl), vadd(w, cr));
    sl = choose(sl, vsub(u, cl), left_only);
    sr = choose(sr, vadd(u, vadd(cl, cl)), left_only);
    sl = choose(sl, vsub(w, vadd(cr, cr)), right_only);
    sr = choose(sr, vadd(w, cr), right_only);
    let pl = vmul(vmul(splat(0.5 * g.gravity), hl), hl);
    let pr = vmul(vmul(splat(0.5 * g.gravity), hr), hr);
    let ql = vmul(x, hl);
    let qr = vmul(s, hr);
    let ml = vadd(vmul(ql, u), pl);
    let mr = vadd(vmul(qr, w), pr);
    let to_right = vge(sl, zero);
    let to_left = vle(sr, zero);
    let span = choose(
        vsub(sr, sl),
        splat(1.),
        vor(to_left, to_right),
    );
    let mass = through(ql, qr, hl, hr, sl, sr, span);
    let normal = through(ml, mr, ql, qr, sl, sr, span);
    let dl = vmul(hl, vsub(u, sl));
    let dr = vmul(hr, vsub(sr, w));
    let contact = vadd(vmul(sr, dl), vmul(sl, dr));
    let mut tangent = vmul(
        mass,
        choose(z, v, vge(contact, zero)),
    );
    let degenerate = vle(vadd(dl, dr), zero);
    let tl = vmul(ql, v);
    let tr = vmul(qr, z);
    if mask_bits(and_not(
        vor(to_left, to_right),
        degenerate,
    )) != 0
    {
        tangent = choose(
            tangent,
            through(
                tl,
                tr,
                vmul(y, hl),
                vmul(t, hr),
                sl,
                sr,
                span,
            ),
            degenerate,
        );
    }
    let mass = choose(choose(mass, qr, to_left), ql, to_right);
    let normal = choose(choose(normal, mr, to_left), ml, to_right);
    let tangent = choose(choose(tangent, tr, to_left), tl, to_right);
    let mut f = [mass, normal, tangent, pl, pr];
    if AXIS == 1 {
        f.swap(1, 2);
    }
    (f, vmax(abs(sl), abs(sr)))
}

#[inline(always)]
unsafe fn four<const AXIS: usize>(
    g: &Grid,
    mid: &[Trace],
    origin: usize,
    k: usize,
    dst: &mut [[Face; 2]],
    speed: &mut V,
) {
    let j = k - g.width(AXIS);
    let a = &g.geo[j..j + 4];
    let b = &g.geo[k..k + 4];
    let left = pack(a[0].bed, a[1].bed, a[2].bed, a[3].bed);
    let right = pack(b[0].bed, b[1].bed, b[2].bed, b[3].bed);
    let (f, wave) = interfaces::<AXIS>(
        g,
        &mid[j - origin..j - origin + 4],
        &mid[k - origin..k - origin + 4],
        vsub(right, left),
    );
    let mut finite = vle(wave, splat(f64::MAX));
    let mut out = [[0.; 4]; 5];
    for t in 0..5 {
        if t < 3 {
            finite = vand(
                finite,
                vle(abs(f[t]), splat(f64::MAX)),
            );
        }
        store4(out[t].as_mut_ptr(), f[t]);
    }
    *speed = vmax(
        *speed,
        choose(splat(f64::INFINITY), wave, finite),
    );
    for p in 0..4 {
        dst[p][AXIS] = Face {
            flux: [out[0][p], out[1][p], out[2][p]],
            pressure: [out[3][p], out[4][p]],
        };
    }
}

// Uniform grid only. Dividing the maximum wave speed by the common
// width preserves the ordered CFL bound. Handle any tail in Grid::riemann.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(super) unsafe fn block(
    g: &Grid,
    mid: &[Trace],
    origin: usize,
    start: usize,
    dst: &mut [[Face; 2]],
    speed: &mut [f64; 2],
) {
    let mut maxima = [zero(); 2];
    let length = dst.len();
    let mut groups = dst.chunks_exact_mut(4);
    for (i, out) in groups.by_ref().enumerate() {
        let k = start + 4 * i;
        four::<0>(g, mid, origin, k, out, &mut maxima[0]);
        four::<1>(g, mid, origin, k, out, &mut maxima[1]);
    }
    for axis in 0..2 {
        let mut lanes = [0.; 4];
        store4(lanes.as_mut_ptr(), maxima[axis]);
        let wave = lanes.into_iter().fold(0_f64, f64::max);
        speed[axis] = speed[axis].max(wave / g.geo[start].size[axis]);
    }
    let tail = groups.into_remainder();
    let first = start + length - tail.len();
    for (j, out) in tail.iter_mut().enumerate() {
        for axis in 0..2 {
            out[axis] = g.riemann::<true>(mid, origin, first + j, axis, 0., &mut speed[axis]);
        }
    }
}

#[cfg(test)]
pub(super) fn fixture() -> Grid {
    let stride = 2 * BLOCK;
    let n = 3 * stride;
    Grid {
        nx: stride - 2,
        ny: 1,
        stride,
        geo: vec![
            Geometry {
                live: true,
                size: [5., 2.3],
                ..Geometry::default()
            };
            n
        ],
        gravity: 9.80665,
        dry: 0.0001,
        cfl: 0.4,
        max_dt: 1.,
        min_dt: 0.,
        stage: Stage::Velocity,
        constant_free: false,
        low_froude: false,
        mixed: false,
        graded: false,
        routed: false,
        limiter: 1,
        directional: false,
        predictor: 0,
        mode: Mode::Dense,
    }
}

#[test]
fn cut_faces_match_scalar_across_wet_fronts() {
    if !lanes::available() {
        return;
    }
    let mut grid = fixture();
    let stride = grid.stride;
    let n = grid.geo.len();
    let mut mid = vec![Trace::default(); n];
    for (j, t) in mid.iter_mut().enumerate() {
        let x = j as f64;
        grid.geo[j].bed = 0.24 * (x * 1.654).cos();
        let h = match j % 11 {
            0 | 1 => 0.,
            2 => 0.0001,
            3 => 0.00011,
            4 => 0.00009,
            _ => 0.36 + 0.25 * (x * 0.93).sin(),
        };
        t.mid = [h, 5. * h * x.cos(), 2. * h * (x * 0.37).sin()];
        if h > grid.dry {
            t.inverse = 1. / h;
            t.slopes = [
                [0.08 * h, 0.02 * h, -0.03, 0.15],
                [-0.04 * h, 0.01 * h, 0.12, -0.2],
            ];
        }
    }
    let start = stride + 1;
    let mut out = vec![[Face::default(); 2]; stride - 3];
    let mut speed = [0., 0.];
    // SAFETY: feature detection above covers OS support.
    unsafe { block(&grid, &mid, 0, start, &mut out, &mut speed) };
    let mut maximum = [0., 0.];
    for (p, row) in out.iter().enumerate() {
        for axis in 0..2 {
            let f = grid.riemann::<true>(&mid, 0, start + p, axis, 0., &mut maximum[axis]);
            assert_eq!(row[axis].flux, f.flux, "face {p} axis {axis}");
            assert_eq!(row[axis].pressure, f.pressure);
        }
    }
    assert_eq!(maximum, speed);
}
