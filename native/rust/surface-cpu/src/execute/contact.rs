// SPDX-License-Identifier: AGPL-3.0-only
//! Four adjacent interior faces per vector, including hydrostatic cuts
//! and the dry-side contact-HLL signal speeds. See Grid::riemann.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;
use std::arch::x86_64::*;

type V = __m256d;

// These helpers are only called inside AVX2-dispatched kernels.
// Transposing four contiguous rows keeps the scalar trace storage intact.
#[inline(always)]
pub(super) unsafe fn columns([a, b, c, d]: [V; 4]) -> [V; 4] {
    let x = _mm256_unpacklo_pd(a, b);
    let y = _mm256_unpackhi_pd(a, b);
    let z = _mm256_unpacklo_pd(c, d);
    let w = _mm256_unpackhi_pd(c, d);
    [
        _mm256_permute2f128_pd::<0x20>(x, z),
        _mm256_permute2f128_pd::<0x20>(y, w),
        _mm256_permute2f128_pd::<0x31>(x, z),
        _mm256_permute2f128_pd::<0x31>(y, w),
    ]
}

#[inline(always)]
unsafe fn traces(mid: &[Trace], axis: usize) -> ([V; 4], [V; 4]) {
    let mut q = [_mm256_setzero_pd(); 4];
    let mut slope = q;
    for j in 0..4 {
        let t = &mid[j];
        q[j] = _mm256_setr_pd(t.mid[0], t.mid[1], t.mid[2], t.inverse);
        slope[j] = _mm256_loadu_pd(t.slopes[axis].as_ptr());
    }
    (columns(q), columns(slope))
}

#[inline(always)]
unsafe fn cut(axis: usize, mid: [V; 4], grad: [V; 4], side: V, rise: V, dry: V) -> [V; 3] {
    let zero = _mm256_setzero_pd();
    let change = _mm256_mul_pd(side, _mm256_sub_pd(grad[0], grad[1]));
    let full = _mm256_add_pd(mid[0], change);
    let h = _mm256_max_pd(_mm256_sub_pd(full, _mm256_max_pd(rise, zero)), zero);
    let original = _mm256_and_pd(
        _mm256_cmp_pd::<_CMP_GT_OQ>(full, dry),
        _mm256_cmp_pd::<_CMP_GT_OQ>(mid[0], dry),
    );
    let shift = _mm256_mul_pd(side, _mm256_sub_pd(mid[0], change));
    let x = _mm256_mul_pd(
        _mm256_add_pd(mid[1 + axis], _mm256_mul_pd(shift, grad[2 + axis])),
        mid[3],
    );
    let y = _mm256_mul_pd(
        _mm256_add_pd(mid[2 - axis], _mm256_mul_pd(shift, grad[3 - axis])),
        mid[3],
    );
    [h, _mm256_and_pd(original, x), _mm256_and_pd(original, y)]
}

#[inline(always)]
unsafe fn through(fl: V, fr: V, left: V, right: V, sl: V, sr: V, span: V) -> V {
    let adv = _mm256_sub_pd(_mm256_mul_pd(sr, fl), _mm256_mul_pd(sl, fr));
    let diff = _mm256_mul_pd(_mm256_mul_pd(sl, sr), _mm256_sub_pd(right, left));
    _mm256_div_pd(_mm256_add_pd(adv, diff), span)
}

#[inline(always)]
pub(super) unsafe fn abs(x: V) -> V {
    _mm256_andnot_pd(_mm256_set1_pd(-0.), x)
}

#[inline(always)]
unsafe fn interfaces<const AXIS: usize>(g: &Grid, a: &[Trace], b: &[Trace], dz: V) -> ([V; 5], V) {
    let (l, dl) = traces(a, AXIS);
    let (r, dr) = traces(b, AXIS);
    let half = _mm256_set1_pd(0.5);
    let dry = _mm256_set1_pd(g.dry);
    let zero = _mm256_setzero_pd();
    let rise = _mm256_sub_pd(dz, _mm256_mul_pd(half, _mm256_add_pd(dl[1], dr[1])));
    let [hl, x, y] = cut(AXIS, l, dl, half, rise, dry);
    let [hr, s, t] = cut(
        AXIS,
        r,
        dr,
        _mm256_set1_pd(-0.5),
        _mm256_sub_pd(zero, rise),
        dry,
    );
    // Retain momentum from before cutting for the HLL jump. The
    // characteristic velocities are zero below the wet threshold.
    let wet_l = _mm256_cmp_pd::<_CMP_GT_OQ>(hl, dry);
    let wet_r = _mm256_cmp_pd::<_CMP_GT_OQ>(hr, dry);
    let u = _mm256_and_pd(x, wet_l);
    let v = _mm256_and_pd(y, wet_l);
    let w = _mm256_and_pd(s, wet_r);
    let z = _mm256_and_pd(t, wet_r);
    let gravity = _mm256_set1_pd(g.gravity);
    let cl = _mm256_sqrt_pd(_mm256_mul_pd(gravity, hl));
    let cr = _mm256_sqrt_pd(_mm256_mul_pd(gravity, hr));
    let left_only = _mm256_andnot_pd(wet_r, wet_l);
    let right_only = _mm256_andnot_pd(wet_l, wet_r);
    let mut sl = _mm256_min_pd(_mm256_sub_pd(u, cl), _mm256_sub_pd(w, cr));
    let mut sr = _mm256_max_pd(_mm256_add_pd(u, cl), _mm256_add_pd(w, cr));
    sl = _mm256_blendv_pd(sl, _mm256_sub_pd(u, cl), left_only);
    sr = _mm256_blendv_pd(sr, _mm256_add_pd(u, _mm256_add_pd(cl, cl)), left_only);
    sl = _mm256_blendv_pd(sl, _mm256_sub_pd(w, _mm256_add_pd(cr, cr)), right_only);
    sr = _mm256_blendv_pd(sr, _mm256_add_pd(w, cr), right_only);
    let pl = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5 * g.gravity), hl), hl);
    let pr = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5 * g.gravity), hr), hr);
    let ql = _mm256_mul_pd(x, hl);
    let qr = _mm256_mul_pd(s, hr);
    let ml = _mm256_add_pd(_mm256_mul_pd(ql, u), pl);
    let mr = _mm256_add_pd(_mm256_mul_pd(qr, w), pr);
    let to_right = _mm256_cmp_pd::<_CMP_GE_OQ>(sl, zero);
    let to_left = _mm256_cmp_pd::<_CMP_LE_OQ>(sr, zero);
    let span = _mm256_blendv_pd(
        _mm256_sub_pd(sr, sl),
        _mm256_set1_pd(1.),
        _mm256_or_pd(to_left, to_right),
    );
    let mass = through(ql, qr, hl, hr, sl, sr, span);
    let normal = through(ml, mr, ql, qr, sl, sr, span);
    let dl = _mm256_mul_pd(hl, _mm256_sub_pd(u, sl));
    let dr = _mm256_mul_pd(hr, _mm256_sub_pd(sr, w));
    let contact = _mm256_add_pd(_mm256_mul_pd(sr, dl), _mm256_mul_pd(sl, dr));
    let mut tangent = _mm256_mul_pd(
        mass,
        _mm256_blendv_pd(z, v, _mm256_cmp_pd::<_CMP_GE_OQ>(contact, zero)),
    );
    let degenerate = _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_add_pd(dl, dr), zero);
    let tl = _mm256_mul_pd(ql, v);
    let tr = _mm256_mul_pd(qr, z);
    if _mm256_movemask_pd(_mm256_andnot_pd(
        _mm256_or_pd(to_left, to_right),
        degenerate,
    )) != 0
    {
        tangent = _mm256_blendv_pd(
            tangent,
            through(
                tl,
                tr,
                _mm256_mul_pd(y, hl),
                _mm256_mul_pd(t, hr),
                sl,
                sr,
                span,
            ),
            degenerate,
        );
    }
    let mass = _mm256_blendv_pd(_mm256_blendv_pd(mass, qr, to_left), ql, to_right);
    let normal = _mm256_blendv_pd(_mm256_blendv_pd(normal, mr, to_left), ml, to_right);
    let tangent = _mm256_blendv_pd(_mm256_blendv_pd(tangent, tr, to_left), tl, to_right);
    let mut f = [mass, normal, tangent, pl, pr];
    if AXIS == 1 {
        f.swap(1, 2);
    }
    (f, _mm256_max_pd(abs(sl), abs(sr)))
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
    let left = _mm256_setr_pd(a[0].bed, a[1].bed, a[2].bed, a[3].bed);
    let right = _mm256_setr_pd(b[0].bed, b[1].bed, b[2].bed, b[3].bed);
    let (f, wave) = interfaces::<AXIS>(
        g,
        &mid[j - origin..j - origin + 4],
        &mid[k - origin..k - origin + 4],
        _mm256_sub_pd(right, left),
    );
    let mut finite = _mm256_cmp_pd::<_CMP_LE_OQ>(wave, _mm256_set1_pd(f64::MAX));
    let mut out = [[0.; 4]; 5];
    for t in 0..5 {
        if t < 3 {
            finite = _mm256_and_pd(
                finite,
                _mm256_cmp_pd::<_CMP_LE_OQ>(abs(f[t]), _mm256_set1_pd(f64::MAX)),
            );
        }
        _mm256_storeu_pd(out[t].as_mut_ptr(), f[t]);
    }
    *speed = _mm256_max_pd(
        *speed,
        _mm256_blendv_pd(_mm256_set1_pd(f64::INFINITY), wave, finite),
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
#[target_feature(enable = "avx2")]
pub(super) unsafe fn block(
    g: &Grid,
    mid: &[Trace],
    origin: usize,
    start: usize,
    dst: &mut [[Face; 2]],
    speed: &mut [f64; 2],
) {
    let mut maxima = [_mm256_setzero_pd(); 2];
    let length = dst.len();
    let mut groups = dst.chunks_exact_mut(4);
    for (i, out) in groups.by_ref().enumerate() {
        let k = start + 4 * i;
        four::<0>(g, mid, origin, k, out, &mut maxima[0]);
        four::<1>(g, mid, origin, k, out, &mut maxima[1]);
    }
    for axis in 0..2 {
        let mut lanes = [0.; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), maxima[axis]);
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
    if !std::is_x86_feature_detected!("avx2") {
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
