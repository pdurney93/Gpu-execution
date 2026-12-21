// SPDX-License-Identifier: AGPL-3.0-only
//! Portable numerical operations for imported kernels.
//! GLSL.std.450 Exp, Log and Pow take 16/32-bit operands. Use ordinary
//! host libm on the CPU and a fully FP64 range reduction on the device.
//! CubeCL resolves the expansion module in the type namespace.
// Warp 1.17 returns INT_MIN for abs(INT_MIN). Rust's ordinary .abs()
// would panic in debug mode and wrapping behaviour differs by profile.
#[inline]
pub fn abs_i32(x: i32) -> i32 {
    x.wrapping_abs()
}

#[inline]
pub fn acos64(x: f64) -> f64 {
    // Warp 1.17 native/builtin.h uses fmin(fmax(x, -1), 1), including
    // fmax's numeric result for a single NaN. Rust clamp preserves NaN.
    x.max(-1.0).min(1.0).acos()
}
#[inline]
pub fn log64(x: f64) -> f64 {
    x.ln()
}
#[inline]
pub fn log2_64(x: f64) -> f64 {
    x.log2()
}
#[inline]
pub fn exp64(x: f64) -> f64 {
    x.exp()
}
#[inline]
pub fn sin64(x: f64) -> f64 {
    x.sin()
}
#[inline]
pub fn pow32(x: f32, y: f32) -> f32 {
    x.powf(y)
}
#[inline]
pub fn pow32_rounded(x: f32, y: f32) -> f32 {
    pow32(x, y)
}
#[inline]
pub fn pow64(x: f64, y: f64) -> f64 {
    x.powf(y)
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
#[allow(clippy::approx_constant)]
mod expanded {
    use cubecl::prelude::*;

    #[cube]
    pub fn abs_i32(x: i32) -> i32 {
        let mut result = x;
        if x < 0i32 && x != i32::MIN {
            result = -x;
        }
        result
    }

    // Half-angle reduction avoids subtracting nearly equal angles
    // near x = 1. After a second reduction about pi/4, |t| <= sqrt(2)-1.
    // The first omitted term of atan(t) is at most |t|^45 / 45.
    #[cube]
    pub fn acos64(x: f64) -> f64 {
        let a = x.abs();
        // Outside the domain, including NaN, match Warp CPU endpoints.
        let mut result = 3.141592653589793f64;
        if x > 1.0f64 {
            result = 0.0f64;
        }
        if a <= 1.0f64 {
            let mut t = ((1.0f64 - a) / (1.0f64 + a)).sqrt();
            let mut offset = 0.0f64;
            if t > 0.41421356237309505f64 {
                t = (t - 1.0f64) / (t + 1.0f64);
                offset = 0.7853981633974483f64;
            }
            let s = t * t;
            let mut p = 0.0f64;
            for i in 0..21 {
                p = 1.0f64 / (43.0f64 - 2.0f64 * (i as f64)) - s * p;
            }
            result = 2.0f64 * (offset + (t - t * s * p));
            if x < 0.0f64 {
                result = 3.141592653589793f64 - result;
            }
        }
        result
    }

    // Scale by exact powers of two. Bound the loops even with a non-IEEE
    // implementation of denormals or a nonfinite input.
    #[cube]
    pub fn normal_log(x: f64, base_two: bool) -> f64 {
        let mut result = x;
        if x == 0.0f64 {
            result = f64::NEG_INFINITY;
        } else if x < 0.0f64 {
            result = f64::NAN;
        } else if x > 0.0f64 && x <= 1.7976931348623157e308f64 {
            let mut m = x;
            let mut e = 0.0f64;
            while m >= 65536.0f64 {
                m *= 0.0000152587890625f64;
                e += 16.0f64;
            }
            while m < 0.0000152587890625f64 && e > -1088.0f64 {
                m *= 65536.0f64;
                e -= 16.0f64;
            }
            while m > 1.4142135623730951f64 {
                m *= 0.5f64;
                e += 1.0f64;
            }
            while m < 0.7071067811865476f64 && e > -1088.0f64 {
                m *= 2.0f64;
                e -= 1.0f64;
            }
            // log(m) = 2 atanh((m-1)/(m+1)). |t| <= 0.171573.
            let f = m - 1.0f64;
            let t = f / (m + 1.0f64);
            let tt = t * t;
            let mut p = 0.0f64;
            for i in 0..11 {
                p = 1.0f64 / (23.0f64 - 2.0f64 * (i as f64)) + tt * p;
            }
            // 2t = f - h + t*h with h=f²/2. Correct the exactly
            // representable f by the smaller remainder. Rounding the
            // quotient directly to 2t loses low bits near one.
            let h = 0.5f64 * f * f;
            let r = f - (h - t * (h + 2.0f64 * tt * p));
            if base_two {
                result = e + r * 1.4426950408889634f64;
            } else {
                result = e * 0.6931471803691238f64 + (r + e * 1.9082149292705877e-10f64);
            }
        }
        result
    }

    #[cube]
    pub fn log64(x: f64) -> f64 {
        normal_log(x, false)
    }
    #[cube]
    pub fn log2_64(x: f64) -> f64 {
        normal_log(x, true)
    }

    #[cube]
    pub fn exp64(x: f64) -> f64 {
        let mut result = x;
        if x > 709.782712893384f64 {
            result = f64::INFINITY;
        } else if x < -745.1332191019411f64 {
            result = 0.0f64;
        } else if !x.is_nan() {
            let n = (x * 1.4426950408889634f64 + 0.5f64).floor();
            // Split ln(2) leaves enough zero mantissa bits for n*hi to be exact.
            // Observe the high remainder before applying the low product.
            // Mesa can merge both products even with explicit FMA calls.
            let mut hi = x - n * 0.6931471803691238f64;
            if hi < 0.0f64 {
                hi = -hi.abs();
            }
            let r = hi - n * 1.9082149292705877e-10f64;
            let mut p = 1.0f64;
            for i in 0..14 {
                p = 1.0f64 + r * p / (14.0f64 - i as f64);
            }
            let mut unit = 2.0f64;
            if n < 0.0f64 {
                unit = 0.5f64;
            }
            let mut count = n.abs() as i32;
            // Keep the final squaring representable. Multiplying two
            // constant factors of 2^512 is folded to infinity by some drivers.
            while count >= 1024i32 {
                p *= unit;
                count -= 1i32;
            }
            while count > 0i32 {
                if count % 2i32 != 0i32 {
                    p *= unit;
                }
                count /= 2i32;
                if count > 0i32 {
                    unit *= unit;
                }
            }
            result = p;
        }
        result
    }

    #[cube]
    pub fn sin64(x: f64) -> f64 {
        let turns = (x / 6.283185307179586f64 + 0.5f64).floor();
        let mut r = x - turns * 6.283185307179586f64;
        if r > 1.5707963267948966f64 {
            r = 3.141592653589793f64 - r;
        } else if r < -1.5707963267948966f64 {
            r = -3.141592653589793f64 - r;
        }
        let square = r * r;
        let mut term = r;
        let mut result = r;
        for i in 1..10 {
            let k = i as f64;
            term = -term * square / ((2.0f64 * k) * (2.0f64 * k + 1.0f64));
            result = result + term;
        }
        result
    }

    #[cube]
    pub fn pow64(x: f64, y: f64) -> f64 {
        let a = x.abs();
        let mut result = x;
        if !result.is_nan() {
            result = f64::NAN;
        }
        if y == 0.0f64 || x == 1.0f64 {
            result = 1.0f64;
        } else if !x.is_nan() && !y.is_nan() {
            let integer = y == y.floor();
            let odd = integer && (0.5f64 * y).floor() != 0.5f64 * y;
            if y.abs() == f64::INFINITY {
                if a == 1.0f64 {
                    result = 1.0f64;
                } else if (a > 1.0f64 && y > 0.0f64) || (a < 1.0f64 && y < 0.0f64) {
                    result = f64::INFINITY;
                } else {
                    result = 0.0f64;
                }
            } else if a == 0.0f64 || a == f64::INFINITY {
                if (a == 0.0f64 && y > 0.0f64) || (a != 0.0f64 && y < 0.0f64) {
                    result = 0.0f64;
                } else {
                    result = f64::INFINITY;
                }
                if odd && (x < 0.0f64 || 1.0f64 / x < 0.0f64) {
                    result = -result;
                }
            } else if x > 0.0f64 || integer {
                if y == 1.0f64 {
                    result = a;
                } else if y == 2.0f64 {
                    result = a * a;
                } else if y == -1.0f64 {
                    result = 1.0f64 / a;
                } else if y == 0.5f64 {
                    result = a.sqrt();
                } else {
                    result = exp64(y * log64(a));
                }
                if x < 0.0f64 && odd {
                    result = -result;
                }
            }
        }
        result
    }

    // GLSL Pow is undefined for negative bases and for zero raised to
    // a nonpositive exponent. Handle those cases before calling it.
    #[cube]
    pub fn pow32(x: f32, y: f32) -> f32 {
        let magnitude = x.abs();
        let mut result = x;
        if !result.is_nan() {
            result = f32::NAN;
        }
        if y == 0.0f32 || x == 1.0f32 {
            result = 1.0f32;
        } else if !x.is_nan() && !y.is_nan() {
            if y.abs() == f32::INFINITY {
                if magnitude == 1.0f32 {
                    result = 1.0f32;
                } else if (magnitude > 1.0f32 && y > 0.0f32) || (magnitude < 1.0f32 && y < 0.0f32) {
                    result = f32::INFINITY;
                } else {
                    result = 0.0f32;
                }
            } else {
                let integer = y == y.floor();
                let half = 0.5f32 * y;
                let odd = integer && half != half.floor();
                if magnitude == 0.0f32 || magnitude == f32::INFINITY {
                    if (magnitude == 0.0f32 && y > 0.0f32)
                        || (magnitude == f32::INFINITY && y < 0.0f32)
                    {
                        result = 0.0f32;
                    } else {
                        result = f32::INFINITY;
                    }
                } else if x > 0.0f32 || integer {
                    result = magnitude.powf(y);
                }
                if odd && (x < 0.0f32 || (x == 0.0f32 && 1.0f32 / x < 0.0f32)) {
                    result = -result;
                }
            }
        }
        result
    }

    // A wider consumer can retain every bit of device powf error.
    // Inputs and output are still binary32. Use the existing binary64
    // approximation internally only for an explicit widening context.
    #[cube]
    pub fn pow32_rounded(x: f32, y: f32) -> f32 {
        let mut value = pow64(x as f64, y as f64) as f32;
        if value.is_nan() {
            value = f32::NAN;
        }
        value
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod acos64 {
    pub use super::expanded::acos64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod log64 {
    pub use super::expanded::log64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod log2_64 {
    pub use super::expanded::log2_64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod exp64 {
    pub use super::expanded::exp64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod sin64 {
    pub use super::expanded::sin64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod pow32 {
    pub use super::expanded::pow32::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod pow32_rounded {
    pub use super::expanded::pow32_rounded::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod pow64 {
    pub use super::expanded::pow64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod abs_i32 {
    pub use super::expanded::abs_i32::*;
}
