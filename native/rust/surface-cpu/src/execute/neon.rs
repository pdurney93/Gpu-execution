// SPDX-License-Identifier: AGPL-3.0-only
//! A four-cell stencil occupies a pair of NEON registers. Keep the
//! operation order of the common predictor and contact solver. Masks
//! have all bits set in each matching lane and zero elsewhere.
use std::arch::aarch64::*;
pub(super) type V = [float64x2_t; 2];

#[inline]
pub(super) fn available() -> bool {
    cfg!(target_endian = "little") && std::arch::is_aarch64_feature_detected!("neon")
}

// Each caller is inside a NEON target-feature entry point.
#[inline(always)]
pub(super) unsafe fn load4(src: *const f64) -> V {
    [vld1q_f64(src), vld1q_f64(src.add(2))]
}

#[inline(always)]
pub(super) unsafe fn store4(dst: *mut f64, x: V) {
    vst1q_f64(dst, x[0]);
    vst1q_f64(dst.add(2), x[1]);
}

#[inline(always)]
pub(super) unsafe fn pack(a: f64, b: f64, c: f64, d: f64) -> V {
    load4([a, b, c, d].as_ptr())
}

#[inline(always)]
pub(super) unsafe fn splat(value: f64) -> V {
    [vdupq_n_f64(value); 2]
}

#[inline(always)]
pub(super) unsafe fn zero() -> V {
    splat(0.)
}

#[inline(always)]
pub(super) unsafe fn all_bits() -> V {
    [vreinterpretq_f64_u64(vdupq_n_u64(u64::MAX)); 2]
}

#[inline(always)]
pub(super) unsafe fn columns([a, b, c, d]: [V; 4]) -> [V; 4] {
    [
        [vzip1q_f64(a[0], b[0]), vzip1q_f64(c[0], d[0])],
        [vzip2q_f64(a[0], b[0]), vzip2q_f64(c[0], d[0])],
        [vzip1q_f64(a[1], b[1]), vzip1q_f64(c[1], d[1])],
        [vzip2q_f64(a[1], b[1]), vzip2q_f64(c[1], d[1])],
    ]
}

macro_rules! arithmetic {
    ($name:ident, $op:ident) => {
        #[inline(always)]
        pub(super) unsafe fn $name(x: V, y: V) -> V {
            [$op(x[0], y[0]), $op(x[1], y[1])]
        }
    };
}

arithmetic!(vadd, vaddq_f64);
arithmetic!(vsub, vsubq_f64);
arithmetic!(vmul, vmulq_f64);
arithmetic!(vdiv, vdivq_f64);
arithmetic!(vmax, vmaxq_f64);
arithmetic!(vmin, vminq_f64);

#[inline(always)]
pub(super) unsafe fn vsqrt(x: V) -> V {
    [vsqrtq_f64(x[0]), vsqrtq_f64(x[1])]
}

macro_rules! compare {
    ($name:ident, $op:ident) => {
        #[inline(always)]
        pub(super) unsafe fn $name(x: V, y: V) -> V {
            [
                vreinterpretq_f64_u64($op(x[0], y[0])),
                vreinterpretq_f64_u64($op(x[1], y[1])),
            ]
        }
    };
}

compare!(vgt, vcgtq_f64);
compare!(vge, vcgeq_f64);
compare!(vlt, vcltq_f64);
compare!(vle, vcleq_f64);

macro_rules! bits {
    ($name:ident, $op:ident) => {
        #[inline(always)]
        pub(super) unsafe fn $name(x: V, y: V) -> V {
            let mut result = zero();
            for i in 0..2 {
                let a = vreinterpretq_u64_f64(x[i]);
                let b = vreinterpretq_u64_f64(y[i]);
                result[i] = vreinterpretq_f64_u64($op(a, b));
            }
            result
        }
    };
}

bits!(vand, vandq_u64);
bits!(vor, vorrq_u64);
bits!(vxor, veorq_u64);
bits!(clear, vbicq_u64);

#[inline(always)]
pub(super) unsafe fn and_not(mask: V, x: V) -> V {
    clear(x, mask)
}

#[inline(always)]
pub(super) unsafe fn choose(no: V, yes: V, mask: V) -> V {
    [
        vbslq_f64(vreinterpretq_u64_f64(mask[0]), yes[0], no[0]),
        vbslq_f64(vreinterpretq_u64_f64(mask[1]), yes[1], no[1]),
    ]
}

#[inline(always)]
pub(super) unsafe fn mask_bits(mask: V) -> i32 {
    let lo = vreinterpretq_u64_f64(mask[0]);
    let hi = vreinterpretq_u64_f64(mask[1]);
    let selector = vld1q_u64([1, 2].as_ptr());
    let merged = vorrq_u64(
        vandq_u64(lo, selector),
        vandq_u64(hi, vshlq_n_u64::<2>(selector)),
    );
    vaddvq_u64(merged) as i32
}

#[inline(always)]
pub(super) unsafe fn smooth(code: i32, axis: usize) -> V {
    let cells = vdup_n_u32(code as u32);
    let low = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(cells)));
    let flags = vmovl_u16(low);
    let bit = vdupq_n_u64(1 << axis);
    let mut masks = zero();
    for (i, pair) in [vget_low_u32(flags), vget_high_u32(flags)]
        .into_iter()
        .enumerate()
    {
        let set = vandq_u64(vmovl_u32(pair), bit);
        masks[i] = vreinterpretq_f64_u64(vceqq_u64(set, vdupq_n_u64(0)));
    }
    masks
}
