// SPDX-License-Identifier: AGPL-3.0-only
//! Uniform interior MUSCL-Hancock prediction across adjacent cells.
//! Adapted from FloodWarp by Lincoln Agritech Ltd and Patrick Durney.
use super::contact::{abs, columns};
use super::*;
use std::arch::x86_64::*;
type V = __m256d;

// Each function is inlined into the feature-checked AVX2 entry point.
// Accesses through the four-element array in each Trace use unaligned
// vector stores. All reads use ordinary slice indexing.
#[inline(always)]
unsafe fn state(f: &[First], k: usize) -> [V; 4] {
    let mut rows = [_mm256_setzero_pd(); 4];
    for i in 0..4 {
        let a = f[k + i];
        rows[i] = _mm256_setr_pd(a.q[0], a.q[1], a.q[2], a.inverse);
    }
    columns(rows)
}

// Test four pairs of neighbours on the same axis. The central wet
// mask belongs to the stencil using the pair. Avoid the cubic Froude
// tests for uniform depth, dry sides and diverging velocities.
#[inline(always)]
unsafe fn shock_axis<const AXIS: usize>(g: &Grid, f: &[First], k: usize, wet: V) -> i32 {
    let stride = g.width(AXIS);
    let a = state(f, k - stride);
    let b = state(f, k + stride);
    let (l, r) = (a[0], b[0]);
    let (u, w) = (a[1 + AXIS], b[1 + AXIS]);
    let low = _mm256_min_pd(l, r);
    let depth = _mm256_cmp_pd::<_CMP_GT_OQ>(low, _mm256_set1_pd(g.dry));
    let steep = _mm256_cmp_pd::<_CMP_GT_OQ>(
        abs(_mm256_sub_pd(l, r)),
        _mm256_mul_pd(_mm256_set1_pd(0.04), low),
    );
    let converging = _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_mul_pd(u, r), _mm256_mul_pd(w, l));
    let possible = _mm256_and_pd(_mm256_and_pd(wet, depth), _mm256_and_pd(steep, converging));
    if _mm256_movemask_pd(possible) == 0 {
        return 0;
    }
    let gravity = _mm256_set1_pd(g.gravity);
    let fl = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(gravity, l), l), l);
    let fr = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(gravity, r), r), r);
    let lo = _mm256_set1_pd(0.64);
    let hi = _mm256_set1_pd(1.5625);
    let zero = _mm256_setzero_pd();
    let positive = _mm256_cmp_pd::<_CMP_GT_OQ>(u, zero);
    let negative = _mm256_cmp_pd::<_CMP_LT_OQ>(w, zero);
    let uu = _mm256_mul_pd(u, u);
    let ww = _mm256_mul_pd(w, w);
    let right = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(r, l), positive),
        _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(uu, _mm256_mul_pd(lo, fl)),
            _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_LE_OQ>(w, zero),
                _mm256_cmp_pd::<_CMP_LT_OQ>(ww, _mm256_mul_pd(hi, fr)),
            ),
        ),
    );
    let left = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(l, r), negative),
        _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(ww, _mm256_mul_pd(lo, fr)),
            _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(u, zero),
                _mm256_cmp_pd::<_CMP_LT_OQ>(uu, _mm256_mul_pd(hi, fl)),
            ),
        ),
    );
    _mm256_movemask_pd(_mm256_and_pd(possible, _mm256_or_pd(left, right)))
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn shocks(g: &Grid, f: &[First], start: usize, out: &mut [u8]) {
    let end = start + out.len();
    let mut groups = out.chunks_exact_mut(4);
    for (i, flags) in groups.by_ref().enumerate() {
        let k = start + 4 * i;
        let h = state(f, k)[0];
        let wet = _mm256_cmp_pd::<_CMP_GT_OQ>(h, _mm256_set1_pd(g.dry));
        if _mm256_movemask_pd(wet) == 0 {
            flags.fill(0);
            continue;
        }
        let x = shock_axis::<0>(g, f, k, wet);
        let y = shock_axis::<1>(g, f, k, wet);
        for j in 0..4 {
            flags[j] = (((x >> j) & 1) | (((y >> j) & 1) << 1)) as u8;
        }
    }
    let tail = groups.into_remainder();
    super::scalar_shocks(g, f, end - tail.len(), tail);
}

#[inline(always)]
unsafe fn bed(g: &Grid, k: usize) -> V {
    let a = &g.geo[k..k + 4];
    _mm256_setr_pd(a[0].bed, a[1].bed, a[2].bed, a[3].bed)
}

#[inline(always)]
unsafe fn limited(left: V, right: V, mc: V) -> V {
    let zero = _mm256_setzero_pd();
    let disagree = _mm256_xor_pd(
        _mm256_cmp_pd::<_CMP_GT_OQ>(left, zero),
        _mm256_cmp_pd::<_CMP_GT_OQ>(right, zero),
    );
    let m = _mm256_min_pd(abs(left), abs(right));
    let centered = _mm256_mul_pd(_mm256_set1_pd(0.5), abs(_mm256_add_pd(left, right)));
    let magnitude = _mm256_blendv_pd(m, _mm256_min_pd(_mm256_add_pd(m, m), centered), mc);
    let sign = _mm256_and_pd(left, _mm256_set1_pd(-0.));
    _mm256_andnot_pd(disagree, _mm256_or_pd(sign, magnitude))
}

#[inline(always)]
fn compression(mask: &[u8], k: usize) -> i32 {
    i32::from_le_bytes(mask[k..k + 4].try_into().unwrap())
}

#[inline(always)]
unsafe fn slopes<const AXIS: usize>(
    g: &Grid,
    f: &[First],
    mask: &[u8],
    k: usize,
    h: V,
    z: V,
    u: V,
    v: V,
) -> [V; 4] {
    let d = g.width(AXIS);
    let a = state(f, k - d);
    let b = state(f, k + d);
    let dry = _mm256_set1_pd(g.dry);
    let wet = _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_min_pd(a[0], b[0]), dry);
    if _mm256_movemask_pd(wet) == 0 {
        return [_mm256_setzero_pd(); 4];
    }
    let mc = match g.limiter {
        0 => {
            let code = compression(mask, k - d) | compression(mask, k) | compression(mask, k + d);
            let bits = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(code));
            let active = _mm256_and_si256(bits, _mm256_set1_epi64x(1 << AXIS));
            _mm256_castsi256_pd(_mm256_cmpeq_epi64(active, _mm256_setzero_si256()))
        }
        1 => _mm256_castsi256_pd(_mm256_set1_epi64x(-1)),
        _ => _mm256_setzero_pd(),
    };
    let l = _mm256_sub_pd(z, bed(g, k - d));
    let r = _mm256_sub_pd(bed(g, k + d), z);
    let mut dz = limited(l, r, mc);
    let mut surface = limited(
        _mm256_add_pd(_mm256_sub_pd(h, a[0]), l),
        _mm256_add_pd(_mm256_sub_pd(b[0], h), r),
        mc,
    );
    let bound = _mm256_min_pd(abs(l), abs(r));
    let steep = _mm256_cmp_pd::<_CMP_GT_OQ>(abs(dz), bound);
    if _mm256_movemask_pd(steep) != 0 {
        let one = _mm256_set1_pd(1.);
        let scale = _mm256_div_pd(
            _mm256_blendv_pd(one, bound, steep),
            _mm256_blendv_pd(one, abs(dz), steep),
        );
        surface = _mm256_mul_pd(surface, scale);
        dz = _mm256_mul_pd(dz, scale);
    }
    let du = limited(
        _mm256_sub_pd(u, _mm256_mul_pd(a[1], a[3])),
        _mm256_sub_pd(_mm256_mul_pd(b[1], b[3]), u),
        mc,
    );
    let dv = limited(
        _mm256_sub_pd(v, _mm256_mul_pd(a[2], a[3])),
        _mm256_sub_pd(_mm256_mul_pd(b[2], b[3]), v),
        mc,
    );
    let safe = _mm256_and_pd(
        wet,
        _mm256_cmp_pd::<_CMP_LT_OQ>(abs(_mm256_sub_pd(surface, dz)), _mm256_add_pd(h, h)),
    );
    [
        _mm256_and_pd(safe, surface),
        _mm256_and_pd(safe, dz),
        _mm256_and_pd(safe, du),
        _mm256_and_pd(safe, dv),
    ]
}

#[inline(always)]
unsafe fn momentum(u: V, v: V, dx: V, dy: V, gravity: V, grad: V, x: V, y: V, factor: V) -> V {
    let advection = _mm256_add_pd(
        _mm256_div_pd(_mm256_mul_pd(u, x), dx),
        _mm256_div_pd(_mm256_mul_pd(v, y), dy),
    );
    let force = _mm256_div_pd(_mm256_mul_pd(gravity, grad), factor);
    _mm256_add_pd(advection, force)
}

#[inline(always)]
unsafe fn four(&(g, f, t, mask): &Predictor, k: usize, out: &mut [Trace], maxima: &mut [V; 2]) {
    let [h, hu, hv, inv] = state(f, k);
    let dry = _mm256_set1_pd(g.dry);
    let wet = _mm256_cmp_pd::<_CMP_GT_OQ>(h, dry);
    if _mm256_movemask_pd(wet) == 0 {
        for (p, q) in out.iter_mut().enumerate() {
            *q = Trace {
                mid: f[k + p].q,
                ..Trace::default()
            };
        }
        return;
    }
    let dx = _mm256_set1_pd(g.geo[k].size[0]);
    let dy = _mm256_set1_pd(g.geo[k].size[1]);
    let u = _mm256_mul_pd(hu, inv);
    let v = _mm256_mul_pd(hv, inv);
    let gravity = _mm256_set1_pd(g.gravity);
    let c = _mm256_sqrt_pd(_mm256_mul_pd(gravity, h));
    let z = bed(g, k);
    let x = slopes::<0>(g, f, mask, k, h, z, u, v);
    let y = slopes::<1>(g, f, mask, k, h, z, u, v);
    let hx = _mm256_sub_pd(x[0], x[1]);
    let hy = _mm256_sub_pd(y[0], y[1]);
    let factor = _mm256_set1_pd(-0.5 * t.dt);
    let divergence = _mm256_add_pd(_mm256_div_pd(x[2], dx), _mm256_div_pd(y[3], dy));
    let transport = _mm256_add_pd(
        _mm256_mul_pd(u, _mm256_div_pd(hx, dx)),
        _mm256_mul_pd(v, _mm256_div_pd(hy, dy)),
    );
    let dh = _mm256_mul_pd(
        factor,
        _mm256_add_pd(transport, _mm256_mul_pd(h, divergence)),
    );
    let du = _mm256_mul_pd(
        factor,
        momentum(u, v, dx, dy, gravity, x[0], x[2], y[2], dx),
    );
    let dv = _mm256_mul_pd(
        factor,
        momentum(u, v, dx, dy, gravity, y[0], x[3], y[3], dy),
    );
    let depth = _mm256_add_pd(h, dh);
    let mx = _mm256_add_pd(
        hu,
        _mm256_add_pd(_mm256_mul_pd(u, dh), _mm256_mul_pd(h, du)),
    );
    let my = _mm256_add_pd(
        hv,
        _mm256_add_pd(_mm256_mul_pd(v, dh), _mm256_mul_pd(h, dv)),
    );
    let limit = _mm256_set1_pd(f64::MAX);
    let valid = _mm256_and_pd(
        _mm256_cmp_pd::<_CMP_LE_OQ>(abs(depth), limit),
        _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_LE_OQ>(abs(mx), limit),
            _mm256_cmp_pd::<_CMP_LE_OQ>(abs(my), limit),
        ),
    );
    let bad = _mm256_andnot_pd(valid, wet);
    let max_x = _mm256_blendv_pd(
        _mm256_and_pd(wet, _mm256_add_pd(abs(u), c)),
        _mm256_set1_pd(f64::INFINITY),
        bad,
    );
    maxima[0] = _mm256_max_pd(maxima[0], max_x);
    maxima[1] = _mm256_max_pd(maxima[1], _mm256_and_pd(wet, _mm256_add_pd(abs(v), c)));
    let threshold = _mm256_add_pd(
        dry,
        _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_max_pd(abs(hx), abs(hy))),
    );
    let keep = _mm256_and_pd(wet, _mm256_cmp_pd::<_CMP_GT_OQ>(depth, threshold));
    let one = _mm256_set1_pd(1.);
    let r = _mm256_div_pd(one, _mm256_blendv_pd(one, depth, keep));
    let values = columns([
        _mm256_blendv_pd(h, depth, keep),
        _mm256_blendv_pd(hu, mx, keep),
        _mm256_blendv_pd(hv, my, keep),
        _mm256_blendv_pd(inv, r, keep),
    ]);
    for (axis, mut slope) in [x, y].into_iter().enumerate() {
        for value in &mut slope {
            *value = _mm256_and_pd(*value, keep);
        }
        for (row, dst) in columns(slope).into_iter().zip(out.iter_mut()) {
            _mm256_storeu_pd(dst.slopes[axis].as_mut_ptr(), row);
        }
    }
    for (row, dst) in values.into_iter().zip(out) {
        let mut cols = [0.; 4];
        _mm256_storeu_pd(cols.as_mut_ptr(), row);
        dst.mid.copy_from_slice(&cols[..3]);
        dst.inverse = cols[3];
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn block(ctx: &Predictor, start: usize, dst: &mut [Trace], b: &mut Block) {
    let length = dst.len();
    let mut groups = dst.chunks_exact_mut(4);
    let mut maxima = [_mm256_setzero_pd(); 2];
    for (j, out) in groups.by_ref().enumerate() {
        four(ctx, start + 4 * j, out, &mut maxima);
    }
    for axis in 0..2 {
        let mut lanes = [0.; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), maxima[axis]);
        b.speed[axis] = lanes.into_iter().fold(0_f64, f64::max) / ctx.0.geo[start].size[axis];
    }
    let tail = groups.into_remainder();
    predict_block::<Portable>(ctx, start + length - tail.len(), tail, b);
}

#[test]
fn match_scalar_limiter_and_midpoint() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut grid = super::contact::fixture();
    let n = grid.geo.len();
    let mut first = vec![First::default(); n];
    let mut mask = vec![0u8; n];
    for (i, value) in first.iter_mut().enumerate() {
        let x = i as f64;
        grid.geo[i].bed = (0.15 * x).cos() + 0.05 * (x * 1.7).sin();
        let h = match i % 23 {
            1..=4 => 0.,
            5 => grid.dry,
            6 => 0.05,
            _ => 0.4 + 0.32 * (0.21 * x).sin(),
        };
        value.q = [h, h * (x * 0.4).cos(), 2.5 * h * (x * 0.3).sin()];
        value.inverse = if h > grid.dry { 1. / h } else { 0. };
        if i % 13 == 4 {
            mask[i] = 1;
        }
        if i % 17 == 6 {
            mask[i] = 2;
        }
    }
    let start = grid.stride + 1;
    let mut out = vec![Trace::default(); grid.stride - 3];
    let mut reference = vec![0; out.len()];
    let mut flags = vec![255; out.len()];
    super::scalar_shocks(&grid, &first, start, &mut reference);
    // SAFETY: checked AVX2 above. Compare full groups and the scalar tail.
    unsafe { shocks(&grid, &first, start, &mut flags) };
    assert_eq!(flags, reference);
    for limiter in 0..=2 {
        grid.limiter = limiter;
        for dt in [0.05, 0.4, 1.] {
            let t = Trial {
                dt,
                rain: [0.; 2],
                stage: [None; 2],
            };
            let mut b = Block::default();
            let ctx = (&grid, &first[..], t, &mask[..]);
            // SAFETY: checked AVX2 and YMM support above.
            unsafe { block(&ctx, start, &mut out, &mut b) };
            let mut speed = [0.; 2];
            for (j, v) in out.iter().enumerate() {
                let expected =
                    grid.predict::<Portable>(&first, start + j, 0.5 * dt, &mut speed, &mask);
                assert_eq!(v.mid, expected.mid, "cell {j} limiter {limiter}");
                assert_eq!(v.slopes, expected.slopes);
                assert_eq!(v.inverse, expected.inverse);
            }
            assert_eq!(b.speed, speed);
        }
    }
}
