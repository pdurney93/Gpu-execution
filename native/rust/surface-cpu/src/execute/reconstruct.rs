// SPDX-License-Identifier: AGPL-3.0-only
//! Uniform interior MUSCL-Hancock prediction across adjacent cells.
//! Adapted from FloodWarp by Lincoln Agritech Ltd and Patrick Durney.
use super::contact::abs;
use super::lanes::*;
use super::*;

// Kept private so the limiter can only be instantiated below after
// checking the instruction set in the enclosing dispatch.
struct VectorLimiter;
impl Limiter for VectorLimiter {
    #[inline(always)]
    fn limit(dl: Slope, dr: Slope, mc: bool) -> Slope {
        // SAFETY: the two inputs and result each contain four doubles.
        unsafe {
            let rule = if mc { all_bits() } else { zero() };
            let result = limited(load4(dl.as_ptr()), load4(dr.as_ptr()), rule);
            let mut out = [0.; 4];
            store4(out.as_mut_ptr(), result);
            out
        }
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(super) unsafe fn boundary(ctx: &Predictor, start: usize, out: &mut [Trace], b: &mut Block) {
    predict_block::<VectorLimiter>(ctx, start, out, b);
}

// Each function is inlined into the feature-checked vector entry point.
// Accesses through the four-element array in each Trace use unaligned
// vector stores. All reads use ordinary slice indexing.
#[inline(always)]
unsafe fn state(f: &[First], k: usize) -> [V; 4] {
    let mut rows = [zero(); 4];
    for i in 0..4 {
        let a = f[k + i];
        rows[i] = pack(a.q[0], a.q[1], a.q[2], a.inverse);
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
    let low = vmin(l, r);
    let depth = vgt(low, splat(g.dry));
    let steep = vgt(
        abs(vsub(l, r)),
        vmul(splat(0.04), low),
    );
    let converging = vgt(vmul(u, r), vmul(w, l));
    let possible = vand(vand(wet, depth), vand(steep, converging));
    if mask_bits(possible) == 0 {
        return 0;
    }
    let gravity = splat(g.gravity);
    let fl = vmul(vmul(vmul(gravity, l), l), l);
    let fr = vmul(vmul(vmul(gravity, r), r), r);
    let lo = splat(0.64);
    let hi = splat(1.5625);
    let zero = zero();
    let positive = vgt(u, zero);
    let negative = vlt(w, zero);
    let uu = vmul(u, u);
    let ww = vmul(w, w);
    let right = vand(
        vand(vgt(r, l), positive),
        vand(
            vgt(uu, vmul(lo, fl)),
            vor(
                vle(w, zero),
                vlt(ww, vmul(hi, fr)),
            ),
        ),
    );
    let left = vand(
        vand(vgt(l, r), negative),
        vand(
            vgt(ww, vmul(lo, fr)),
            vor(
                vge(u, zero),
                vlt(uu, vmul(hi, fl)),
            ),
        ),
    );
    mask_bits(vand(possible, vor(left, right)))
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(super) unsafe fn shocks(g: &Grid, f: &[First], start: usize, out: &mut [u8]) {
    let end = start + out.len();
    let mut groups = out.chunks_exact_mut(4);
    for (i, flags) in groups.by_ref().enumerate() {
        let k = start + 4 * i;
        let h = state(f, k)[0];
        let wet = vgt(h, splat(g.dry));
        if mask_bits(wet) == 0 {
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
    pack(a[0].bed, a[1].bed, a[2].bed, a[3].bed)
}

#[inline(always)]
unsafe fn limited(left: V, right: V, mc: V) -> V {
    let zero = zero();
    let disagree = vxor(
        vgt(left, zero),
        vgt(right, zero),
    );
    let m = vmin(abs(left), abs(right));
    let centered = vmul(splat(0.5), abs(vadd(left, right)));
    let magnitude = choose(m, vmin(vadd(m, m), centered), mc);
    let sign = vand(left, splat(-0.));
    and_not(disagree, vor(sign, magnitude))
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
    let dry = splat(g.dry);
    let wet = vgt(vmin(a[0], b[0]), dry);
    if mask_bits(wet) == 0 {
        return [zero(); 4];
    }
    let mc = match g.limiter {
        0 => {
            let code = compression(mask, k - d) | compression(mask, k) | compression(mask, k + d);
            smooth(code, AXIS)
        }
        1 => all_bits(),
        _ => zero(),
    };
    let l = vsub(z, bed(g, k - d));
    let r = vsub(bed(g, k + d), z);
    let mut dz = limited(l, r, mc);
    let mut surface = limited(
        vadd(vsub(h, a[0]), l),
        vadd(vsub(b[0], h), r),
        mc,
    );
    let bound = vmin(abs(l), abs(r));
    let steep = vgt(abs(dz), bound);
    if mask_bits(steep) != 0 {
        let one = splat(1.);
        let scale = vdiv(
            choose(one, bound, steep),
            choose(one, abs(dz), steep),
        );
        surface = vmul(surface, scale);
        dz = vmul(dz, scale);
    }
    let du = limited(
        vsub(u, vmul(a[1], a[3])),
        vsub(vmul(b[1], b[3]), u),
        mc,
    );
    let dv = limited(
        vsub(v, vmul(a[2], a[3])),
        vsub(vmul(b[2], b[3]), v),
        mc,
    );
    let safe = vand(
        wet,
        vlt(abs(vsub(surface, dz)), vadd(h, h)),
    );
    [
        vand(safe, surface),
        vand(safe, dz),
        vand(safe, du),
        vand(safe, dv),
    ]
}

#[inline(always)]
unsafe fn momentum(u: V, v: V, dx: V, dy: V, gravity: V, grad: V, x: V, y: V, factor: V) -> V {
    let advection = vadd(
        vdiv(vmul(u, x), dx),
        vdiv(vmul(v, y), dy),
    );
    let force = vdiv(vmul(gravity, grad), factor);
    vadd(advection, force)
}

#[inline(always)]
unsafe fn four(&(g, f, t, mask): &Predictor, k: usize, out: &mut [Trace], maxima: &mut [V; 2]) {
    let [h, hu, hv, inv] = state(f, k);
    let dry = splat(g.dry);
    let wet = vgt(h, dry);
    if mask_bits(wet) == 0 {
        for (p, q) in out.iter_mut().enumerate() {
            *q = Trace {
                mid: f[k + p].q,
                ..Trace::default()
            };
        }
        return;
    }
    let dx = splat(g.geo[k].size[0]);
    let dy = splat(g.geo[k].size[1]);
    let u = vmul(hu, inv);
    let v = vmul(hv, inv);
    let gravity = splat(g.gravity);
    let c = vsqrt(vmul(gravity, h));
    let z = bed(g, k);
    let x = slopes::<0>(g, f, mask, k, h, z, u, v);
    let y = slopes::<1>(g, f, mask, k, h, z, u, v);
    let hx = vsub(x[0], x[1]);
    let hy = vsub(y[0], y[1]);
    let factor = splat(-0.5 * t.dt);
    let divergence = vadd(vdiv(x[2], dx), vdiv(y[3], dy));
    let transport = vadd(
        vmul(u, vdiv(hx, dx)),
        vmul(v, vdiv(hy, dy)),
    );
    let dh = vmul(
        factor,
        vadd(transport, vmul(h, divergence)),
    );
    let du = vmul(
        factor,
        momentum(u, v, dx, dy, gravity, x[0], x[2], y[2], dx),
    );
    let dv = vmul(
        factor,
        momentum(u, v, dx, dy, gravity, y[0], x[3], y[3], dy),
    );
    let depth = vadd(h, dh);
    let mx = vadd(
        hu,
        vadd(vmul(u, dh), vmul(h, du)),
    );
    let my = vadd(
        hv,
        vadd(vmul(v, dh), vmul(h, dv)),
    );
    let limit = splat(f64::MAX);
    let valid = vand(
        vle(abs(depth), limit),
        vand(
            vle(abs(mx), limit),
            vle(abs(my), limit),
        ),
    );
    let bad = and_not(valid, wet);
    let max_x = choose(
        vand(wet, vadd(abs(u), c)),
        splat(f64::INFINITY),
        bad,
    );
    maxima[0] = vmax(maxima[0], max_x);
    maxima[1] = vmax(maxima[1], vand(wet, vadd(abs(v), c)));
    let threshold = vadd(
        dry,
        vmul(splat(0.5), vmax(abs(hx), abs(hy))),
    );
    let keep = vand(wet, vgt(depth, threshold));
    let one = splat(1.);
    let r = vdiv(one, choose(one, depth, keep));
    let values = columns([
        choose(h, depth, keep),
        choose(hu, mx, keep),
        choose(hv, my, keep),
        choose(inv, r, keep),
    ]);
    for (axis, mut slope) in [x, y].into_iter().enumerate() {
        for value in &mut slope {
            *value = vand(*value, keep);
        }
        for (row, dst) in columns(slope).into_iter().zip(out.iter_mut()) {
            store4(dst.slopes[axis].as_mut_ptr(), row);
        }
    }
    for (row, dst) in values.into_iter().zip(out) {
        let mut cols = [0.; 4];
        store4(cols.as_mut_ptr(), row);
        dst.mid.copy_from_slice(&cols[..3]);
        dst.inverse = cols[3];
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(super) unsafe fn block(ctx: &Predictor, start: usize, dst: &mut [Trace], b: &mut Block) {
    let length = dst.len();
    let mut groups = dst.chunks_exact_mut(4);
    let mut maxima = [zero(); 2];
    for (j, out) in groups.by_ref().enumerate() {
        four(ctx, start + 4 * j, out, &mut maxima);
    }
    for axis in 0..2 {
        let mut lanes = [0.; 4];
        store4(lanes.as_mut_ptr(), maxima[axis]);
        b.speed[axis] = lanes.into_iter().fold(0_f64, f64::max) / ctx.0.geo[start].size[axis];
    }
    let tail = groups.into_remainder();
    predict_block::<Portable>(ctx, start + length - tail.len(), tail, b);
}

#[test]
fn match_scalar_limiter_and_midpoint() {
    if !lanes::available() {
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
    // SAFETY: checked vector support above. Compare full groups and the scalar tail.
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
            // SAFETY: checked vector support above.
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
