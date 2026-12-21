// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Modified from NVIDIA Warp v1.17.0, warp/native/{rand,noise}.h (Apache-2.0).
// Rust/CubeCL forward operations with explicit modulo-2^32 integer arithmetic.
// See native/third_party_licenses/NVIDIA-Warp-Apache-2.0.txt.
//! Warp-compatible seed initialization and FP32 lattice gradient noise.

// Shader integer operations wrap. Make this explicit in Rust debug builds.
#[inline]
fn add(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

#[inline]
fn mul(a: u32, b: u32) -> u32 {
    a.wrapping_mul(b)
}

// Keep the order of FP32 operations identical in Rust and CubeCL.
macro_rules! noise_functions {
    ($attribute:meta) => {
        // PCG hash from Jarzynski and Olano, JCGT 9(3), 2020.
        #[$attribute]
        pub fn pcg(state: u32) -> u32 {
            let b = add(mul(state, 747796405u32), 2891336453u32);
            let c = mul((b >> ((b >> 28u32) + 4u32)) ^ b, 277803737u32);
            (c >> 22u32) ^ c
        }

        #[$attribute]
        pub fn rand_init(seed: i32) -> u32 {
            pcg(seed as u32)
        }

        #[$attribute]
        pub fn rand_init_offset(seed: i32, offset: i32) -> u32 {
            pcg(add(seed as u32, pcg(offset as u32)))
        }

        #[$attribute]
        pub fn uniform(bits: u32) -> f32 {
            ((bits >> 8u32) as f32) * (1.0f32 / 16777216.0f32)
        }

        #[$attribute]
        pub fn normal(first: u32, second: u32) -> f32 {
            let radius = (-2.0f32 * (uniform(first) + 5.96e-8f32).ln()).sqrt();
            radius * (6.2831855f32 * uniform(second)).cos()
        }

        #[$attribute]
        fn interpolate(a: f32, b: f32, t: f32) -> f32 {
            let weight = t * t * t * (t * (t * 6.0f32 - 15.0f32) + 10.0f32);
            (b - a) * weight + a
        }

        #[$attribute]
        // Preserve the two's-complement index of negative lattice cells.
        // A shader may fold a float -> i32 -> u32 cast into float -> u32.
        fn cell(x: f32) -> u32 {
            let floor = x.floor();
            let mut index = floor.abs() as u32;
            if floor < 0.0f32 {
                index = add(index ^ 0xffffffffu32, 1u32);
            }
            index
        }

        #[$attribute]
        fn gradient1(seed: u32, x: u32) -> f32 {
            let index = add(mul(x, 73856093u32), seed);
            2.0f32 * uniform(pcg(index)) - 1.0f32
        }

        #[$attribute]
        pub fn noise1(seed: u32, x: f32) -> f32 {
            let ix = cell(x);
            let dx = x - x.floor();
            let left = dx * gradient1(seed, ix);
            let right = (dx - 1.0f32) * gradient1(seed, add(ix, 1u32));
            interpolate(left, right, dx)
        }

        #[$attribute]
        fn dot2(seed: u32, x: u32, y: u32, dx: f32, dy: f32) -> f32 {
            // The addition binds more tightly than XOR in the upstream C++.
            let index = mul(x, 73856093u32) ^ add(mul(y, 19349663u32), seed);
            let first = pcg(index);
            let gx = uniform(first) - 0.5f32;
            let gy = uniform(pcg(first)) - 0.5f32;
            let len = (gx * gx + gy * gy).sqrt();
            let mut result = 0.0f32;
            if len > 0.0f32 {
                result = dx * (gx / len) + dy * (gy / len);
            }
            result
        }

        #[$attribute]
        pub fn noise2(seed: u32, x: f32, y: f32) -> f32 {
            let ix = cell(x);
            let iy = cell(y);
            let dx = x - x.floor();
            let dy = y - y.floor();
            let next_x = add(ix, 1u32);
            let next_y = add(iy, 1u32);
            let a = dot2(seed, ix, iy, dx, dy);
            let b = dot2(seed, next_x, iy, dx - 1.0f32, dy);
            let c = dot2(seed, ix, next_y, dx, dy - 1.0f32);
            let d = dot2(seed, next_x, next_y, dx - 1.0f32, dy - 1.0f32);
            interpolate(interpolate(a, b, dx), interpolate(c, d, dx), dy)
        }
    };
}

noise_functions!(inline);

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod expanded {
    use cubecl::prelude::*;

    #[cube]
    fn add(a: u32, b: u32) -> u32 {
        a + b
    }

    #[cube]
    fn mul(a: u32, b: u32) -> u32 {
        a * b
    }

    noise_functions!(cube);
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod rand_init {
    pub use super::expanded::rand_init::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod rand_init_offset {
    pub use super::expanded::rand_init_offset::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod noise1 {
    pub use super::expanded::noise1::*;
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod noise2 {
    pub use super::expanded::noise2::*;
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod pcg {
    pub use super::expanded::pcg::*;
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod uniform {
    pub use super::expanded::uniform::*;
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod normal {
    pub use super::expanded::normal::*;
}
