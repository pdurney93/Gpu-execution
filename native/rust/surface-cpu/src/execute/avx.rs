// SPDX-License-Identifier: AGPL-3.0-only
//! Four double precision lanes on x86-64. All operations are inlined
//! inside AVX2 entry points after the operating system support check.
use std::arch::x86_64::*;
pub(super) type V = __m256d;

pub(super) use std::arch::x86_64::{
    _mm256_add_pd as vadd,
    _mm256_sub_pd as vsub,
    _mm256_mul_pd as vmul,
    _mm256_div_pd as vdiv,
    _mm256_sqrt_pd as vsqrt,
    _mm256_set1_pd as splat,
    _mm256_setzero_pd as zero,
    _mm256_setr_pd as pack,
    _mm256_and_pd as vand,
    _mm256_andnot_pd as and_not,
    _mm256_or_pd as vor,
    _mm256_xor_pd as vxor,
    _mm256_movemask_pd as mask_bits,
    _mm256_blendv_pd as choose,
    _mm256_min_pd as vmin,
    _mm256_max_pd as vmax,
    _mm256_loadu_pd as load4,
    _mm256_storeu_pd as store4,
};

#[inline]
pub(super) fn available() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[inline(always)]
pub(super) unsafe fn all_bits() -> V {
    _mm256_castsi256_pd(_mm256_set1_epi64x(-1))
}

#[inline(always)]
pub(super) unsafe fn smooth(code: i32, axis: usize) -> V {
    let bits = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(code));
    let active = _mm256_and_si256(bits, _mm256_set1_epi64x(1 << axis));
    _mm256_castsi256_pd(_mm256_cmpeq_epi64(active, _mm256_setzero_si256()))
}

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
pub(super) unsafe fn vgt(left: V, right: V) -> V {
    _mm256_cmp_pd::<_CMP_GT_OQ>(left, right)
}

#[inline(always)]
pub(super) unsafe fn vge(left: V, right: V) -> V {
    _mm256_cmp_pd::<_CMP_GE_OQ>(left, right)
}

#[inline(always)]
pub(super) unsafe fn vlt(left: V, right: V) -> V {
    _mm256_cmp_pd::<_CMP_LT_OQ>(left, right)
}

#[inline(always)]
pub(super) unsafe fn vle(left: V, right: V) -> V {
    _mm256_cmp_pd::<_CMP_LE_OQ>(left, right)
}
