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
pub fn add_u64(x: u64, y: u64) -> u64 {
    x.wrapping_add(y)
}

#[inline]
pub fn sub_u64(x: u64, y: u64) -> u64 {
    x.wrapping_sub(y)
}

#[inline]
pub fn mul_u64(x: u64, y: u64) -> u64 {
    x.wrapping_mul(y)
}

#[inline]
pub fn atan64(x: f64) -> f64 {
    x.atan()
}
#[inline]
pub fn tan64(x: f64) -> f64 {
    x.tan()
}
#[inline]
pub fn tanh64(x: f64) -> f64 {
    x.tanh()
}
#[inline]
pub fn cbrt64(x: f64) -> f64 {
    x.cbrt()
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
pub fn cos64(x: f64) -> f64 {
    x.cos()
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
    pub fn add_u64(x: u64, y: u64) -> u64 {
        x + y
    }

    #[cube]
    pub fn sub_u64(x: u64, y: u64) -> u64 {
        x - y
    }

    #[cube]
    pub fn mul_u64(x: u64, y: u64) -> u64 {
        x * y
    }

    #[cube]
    pub fn abs_i32(x: i32) -> i32 {
        let mut result = x;
        if x < 0i32 && x != i32::MIN {
            result = -x;
        }
        result
    }

    #[cube]
    pub fn atan64(x: f64) -> f64 {
        let mut t = x.abs();
        let reciprocal = t > 1.0f64;
        if reciprocal {
            t = 1.0f64 / t;
        }
        let mut offset = 0.0f64;
        if t > 0.41421356237309505f64 {
            t = (t - 1.0f64) / (t + 1.0f64);
            offset = 0.7853981633974483f64;
        }
        let square = t * t;
        let mut p = 0.0f64;
        for i in 0..21 {
            p = 1.0f64 / (43.0f64 - 2.0f64 * (i as f64)) - square * p;
        }
        let mut result = offset + (t - t * square * p);
        if reciprocal {
            result = 1.5707963267948966f64 - result;
        }
        if x < 0.0f64 {
            result = -result;
        } else if x == 0.0f64 {
            result = x;
        }
        result
    }

    #[cube]
    pub fn tanh64(x: f64) -> f64 {
        let a = x.abs();
        let mut result = x;
        if a > 20.0f64 {
            result = 1.0f64;
        } else if a > 0.25f64 {
            let e = exp64(-2.0f64 * a);
            result = (1.0f64 - e) / (1.0f64 + e);
        } else if a > 0.0f64 {
            // expm1(2a) without subtractive cancellation near zero.
            let mut term = 2.0f64 * a;
            let mut delta = term;
            for i in 2..17 {
                term *= 2.0f64 * a / (i as f64);
                delta += term;
            }
            result = delta / (delta + 2.0f64);
        }
        if x < 0.0f64 {
            result = -result;
        }
        result
    }

    #[cube]
    pub fn cbrt64(x: f64) -> f64 {
        let a = x.abs();
        let mut result = x;
        if a > 0.0f64 && a < f64::INFINITY {
            // One Newton correction also removes amplified logarithm error
            // at extreme exponents. The cube root squared stays in range.
            let guess = exp64(log64(a) / 3.0f64);
            result = guess + (a / (guess * guess) - guess) / 3.0f64;
            if x < 0.0f64 {
                result = -result;
            }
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

    // Base 2^20 digits of 2/pi, preceded by four zeros for the
    // integer digit and the three lower limbs of the significand.
    // digit k (1-based) = floor(2/pi * 2^(20*k)) mod 2^20.
    const DIGITS: [u32; 63] = [
        0, 0, 0, 0, 667544, 224846, 278866, 654375, 359711, 341213, 789942, 169369, 246841, 16894,
        333370, 777915, 808475, 468078, 238628, 905952, 25746, 977417, 858401, 851485, 963019,
        76199, 257672, 144885, 191412, 296169, 640770, 439391, 517139, 627158, 235573, 211444,
        641093, 1018813, 1020547, 729080, 622589, 918936, 65266, 987531, 368806, 860013, 223212,
        993227, 39796, 1001023, 420325, 1042989, 479867, 706539, 941847, 736519, 237432, 676498,
        960191, 745393, 129237, 854102, 13060,
    ];

    #[cube]
    pub fn sin64(x: f64) -> f64 {
        trig64(x, false, false)
    }

    #[cube]
    pub fn cos64(x: f64) -> f64 {
        trig64(x, false, true)
    }

    #[cube]
    pub fn tan64(x: f64) -> f64 {
        trig64(x, true, false)
    }

    #[cube]
    pub fn trig64(x: f64, tangent: bool, cosine: bool) -> f64 {
        let mut r = x.abs();
        let mut quadrant = 0i32;
        if r >= 1.0f64 && r < f64::INFINITY {
            // Payne-Hanek reduction. Normalize exactly by powers of two.
            // Four limbs cover all 53 significant bits even when the
            // leading limb is 1. Exponent <= 51 for finite binary64.
            let mut table = Array::<f64>::new(63usize);
            #[unroll]
            for i in 0..63usize {
                table[i] = comptime!(DIGITS[i] as f64);
            }
            let base = 1048576.0f64;
            let mut exponent = 0usize;
            while r >= base {
                r /= base;
                exponent += 1usize;
            }
            let a = r.floor();
            r = (r - a) * base;
            let b = r.floor();
            r = (r - b) * base;
            let c = r.floor();
            let d = (r - c) * base;
            // Only the units digit and seven fractional digits matter.
            // Each dot product plus carry is an exact integer below 2^43.
            // Balanced digits preserve tiny residuals near multiples of pi.
            let mut carry = 0.0f64;
            let mut fraction = 0.0f64;
            for j in 0..8usize {
                let k = exponent + 10usize - j;
                let sum = carry
                    + a * table[k]
                    + b * table[k - 1usize]
                    + c * table[k - 2usize]
                    + d * table[k - 3usize];
                carry = (sum / base + 0.5f64).floor();
                let digit = sum - carry * base;
                if j == 7usize {
                    quadrant = (digit as i32) & 3i32;
                } else {
                    fraction = (digit + fraction) / base;
                }
            }
            r = fraction * 1.5707963267948966f64;
        }
        // Rotate the reduced quadrant exactly, even for very large angles.
        if cosine {
            quadrant = (quadrant + 1i32) & 3i32;
        }
        let mut result = x;
        if x.abs() == f64::INFINITY {
            result = f64::NAN;
        } else if cosine || x.abs() > 0.00000001f64 {
            let mut offset = 1.0f64;
            let mut term = r;
            if (quadrant & 1i32) != 0i32 {
                offset = 0.0f64;
                term = 1.0f64;
            }
            let square = r * r;
            result = term;
            for i in 1..11 {
                let k = 2.0f64 * (i as f64);
                term = -term * square / (k * (k - 1.0f64 + 2.0f64 * offset));
                result += term;
            }
            if result > 1.0f64 {
                result = 1.0f64;
            }
            if tangent {
                // Use the same reduced argument for both functions. Forming
                // sin(x + pi/2) would lose the residual near a pole.
                let mut other = 1.0f64;
                if offset == 0.0f64 {
                    other = r;
                }
                let mut denominator = other;
                for i in 1..11 {
                    let k = 2.0f64 * (i as f64);
                    other = -other * square / (k * (k + 1.0f64 - 2.0f64 * offset));
                    denominator += other;
                }
                result /= denominator;
                if offset == 0.0f64 {
                    result = -result;
                }
            } else if quadrant >= 2i32 {
                result = -result;
            }
            if !cosine && x < 0.0f64 {
                result = -result;
            }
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
pub mod atan64 {
    pub use super::expanded::atan64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod tan64 {
    pub use super::expanded::tan64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod tanh64 {
    pub use super::expanded::tanh64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod cbrt64 {
    pub use super::expanded::cbrt64::*;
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
pub mod cos64 {
    pub use super::expanded::cos64::*;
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
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod add_u64 {
    pub use super::expanded::add_u64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod sub_u64 {
    pub use super::expanded::sub_u64::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod mul_u64 {
    pub use super::expanded::mul_u64::*;
}
