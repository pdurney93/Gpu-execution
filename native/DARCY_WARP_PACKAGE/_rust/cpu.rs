// SPDX-License-Identifier: AGPL-3.0-or-later
//! CPU primitives for DarcyWarp kernels. Read-modify-write operations
//! return the old value. Shared updates follow logical lane order.
#![allow(non_snake_case, unused, unused_parens, non_camel_case_types)]

use std::mem::{offset_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};

// The generated module asserts this layout against the pinned Warp C ABI.
// Never borrow a whole array as &mut [T]: slices and in-place operands can
// overlap. Bounds are checked against the logical shape even in release.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Array<T: Copy> {
    data: *mut T,
    grad: usize,
    shape: [i32; 4],
    strides: [i32; 4],
    ndim: u16,
    flags: u16,
}

impl<T: Copy> Array<T> {
    #[inline(always)]
    fn ptr<const N: usize>(self, index: [i32; N]) -> *mut T {
        assert_eq!(self.ndim as usize, N);
        let mut offset = 0isize;
        for (axis, i) in index.into_iter().enumerate() {
            assert!(i >= 0 && i < self.shape[axis], "array index out of range");
            offset += (i as isize) * (self.strides[axis] as isize);
        }
        assert!(!self.data.is_null());
        self.data.wrapping_byte_offset(offset)
    }

    #[inline(always)]
    fn get<const N: usize>(self, index: [i32; N]) -> T {
        // SAFETY: The host verifies the dtype, keeps CPU buffers alive, and
        // holds the GIL for the duration of this synchronous call. Parallel launches check
        // disjointness before sharing any raw array data.
        // Warp supplies byte strides and valid storage for in-bounds indices.
        unsafe { self.ptr(index).read_unaligned() }
    }

    #[inline(always)]
    fn set<const N: usize>(self, index: [i32; N], value: T) {
        // SAFETY: same as get(). No reference is retained between accesses.
        unsafe { self.ptr(index).write_unaligned(value) }
    }

    #[inline(always)]
    fn update<const N: usize>(self, index: [i32; N], op: impl FnOnce(T) -> T) -> T {
        let old = self.get(index);
        self.set(index, op(old));
        old
    }
}

fn indices(start: i32, end: i32, step: i32) -> impl Iterator<Item = i32> {
    assert_ne!(step, 0);
    std::iter::successors(Some(start), move |i| i.checked_add(step)).take_while(move |i| {
        if step > 0 {
            *i < end
        } else {
            *i > end
        }
    })
}

#[inline(always)]
fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    let mut total = 0.0;
    for i in 0..N {
        total += a[i] * b[i];
    }
    total
}

// Warp CPU tiles have one lane. Threads in a 2D or 3D launch are
// row-major, with the rightmost dimension varying fastest.
fn launch(shape: &[i32; 4], mut kernel: impl FnMut([i32; 4])) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    for l in 0..shape[3] {
                        kernel([i, j, k, l]);
                    }
                }
            }
        }
    }))
    .is_err() as i32
}

thread_local! {
    static FAILED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[no_mangle]
pub extern "C" fn dw_failed() -> bool {
    FAILED.with(|f| f.replace(false))
}
