// SPDX-License-Identifier: AGPL-3.0-only
//! Optional fusion of the last two passes of a scalar sum. One output
//! lane can evaluate up to four partial sums in registers, consuming
//! them in precisely the same order as the original second pass.
use crate::{
    tuning::{Family, Precision},
    Buffer, Element,
};
use cubecl::prelude::*;
use std::any::TypeId;

#[cube]
fn finish<F: Float>(input: &[F]) -> F {
    let stride = (input.len() + 31usize) / 32usize;
    let mut sum = input[0usize];
    for row in 0..stride {
        let mut partial = input[row];
        for col in 1..32 {
            let index = row + col as usize * stride;
            if index < input.len() {
                partial += input[index];
            }
        }
        if row == 0usize {
            sum = partial;
        } else {
            sum += partial;
        }
    }
    sum
}

#[cube(launch)]
fn scalar<F: Float>(input: &[F], out: &mut [F], slot: u32) {
    out[slot as usize] = finish(input) + out[slot as usize];
}

#[cube(launch)]
fn paired<F: Float>(x: &[F], y: &[F], a: &mut [F], b: &mut [F]) {
    a[0usize] = finish(x) + a[0usize];
    b[0usize] = finish(y) + b[0usize];
}

// Callers have already checked session, output bounds, and, for paired
// sums, equal input extents. The indirect grid is never overridden.
pub(super) fn submit<T: Element>(
    input: &Buffer<T>,
    out: &mut Buffer<T>,
    slot: usize,
    other: Option<(&Buffer<T>, &mut Buffer<T>)>,
) -> bool {
    if !(33..=128).contains(&input.len()) || slot > u32::MAX as usize {
        return false;
    }
    let d = input.device();
    let Some(gpu) = d.accelerator() else {
        return false;
    };
    let precision = if TypeId::of::<T>() == TypeId::of::<f32>() {
        Precision::F32
    } else if TypeId::of::<T>() == TypeId::of::<f64>() {
        Precision::F64
    } else {
        return false;
    };
    let family = if other.is_some() {
        Family::PairTail
    } else {
        Family::SumTail
    };
    if !d.fuse_tail(family, precision) {
        return false;
    }
    out.invalidate();
    let count = CubeCount::Static(1, 1, 1);
    let dim = CubeDim::new_1d(1);
    macro_rules! launch {
        ($ty:ty) => {
            if let Some((y, b)) = other {
                b.invalidate();
                paired::launch::<$ty>(
                    &gpu.client,
                    count,
                    dim,
                    input.arg(),
                    y.arg(),
                    out.arg(),
                    b.arg(),
                );
            } else {
                scalar::launch::<$ty>(&gpu.client, count, dim, input.arg(), out.arg(), slot as u32);
            }
        };
    }
    if precision == Precision::F32 {
        launch!(f32);
    } else {
        launch!(f64);
    }
    d.submitted();
    true
}
