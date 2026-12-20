// SPDX-License-Identifier: AGPL-3.0-only
//! Pairwise reductions over resident buffers. Every level uses disjoint
//! writes. The final value is combined with the initial accumulator, as
//! required by scalar Warp atomics. No floating atomic extension is needed.
use crate::{kernel, Buffer, Element, Result};

#[derive(Clone, Copy, Debug)]
pub enum Reduce {
    Sum,
    Min,
    Max,
}

pub trait Reducible: Element {
    fn pairwise(
        input: &Buffer<Self>,
        output: &mut Buffer<Self>,
        count: usize,
        op: Reduce,
    ) -> Result<()>;
    fn accumulate(input: &Buffer<Self>, output: &mut Buffer<Self>, op: Reduce) -> Result<()>;
}

macro_rules! impl_reduce {
    ($ty:ident,$step:ident,$finish:ident) => {
        #[kernel]
        fn $step(i: usize, input: &[$ty], output: &mut [$ty], count: u32, mode: u32) {
            let j = i * 2;
            let a = input[j];
            if j + 1 < count as usize {
                let b = input[j + 1];
                if mode == 0u32 {
                    output[i] = a + b;
                } else if mode == 1u32 {
                    output[i] = a.min(b);
                } else {
                    output[i] = a.max(b);
                }
            } else {
                output[i] = a;
            }
        }
        #[kernel]
        fn $finish(i: usize, input: &[$ty], output: &mut [$ty], mode: u32) {
            let a = output[i];
            let b = input[i];
            if mode == 0u32 {
                output[i] = a + b;
            } else if mode == 1u32 {
                output[i] = a.min(b);
            } else {
                output[i] = a.max(b);
            }
        }
        impl Reducible for $ty {
            fn pairwise(
                input: &Buffer<Self>,
                output: &mut Buffer<Self>,
                count: usize,
                op: Reduce,
            ) -> Result<()> {
                if count == 0 || count > input.len() {
                    return Err("invalid reduction extent".into());
                }
                $step(
                    input.device(),
                    count.div_ceil(2),
                    input,
                    output,
                    count as u32,
                    op as u32,
                )
            }
            fn accumulate(
                input: &Buffer<Self>,
                output: &mut Buffer<Self>,
                op: Reduce,
            ) -> Result<()> {
                $finish(input.device(), 1, input, output, op as u32)
            }
        }
    };
}

impl_reduce!(f64, pairs_f64, finish_f64);
impl_reduce!(f32, pairs_f32, finish_f32);
impl_reduce!(i32, pairs_i32, finish_i32);
impl_reduce!(u32, pairs_u32, finish_u32);

impl<T: Reducible> Buffer<T> {
    /// Fold a vector into an existing one-element accumulator on this device.
    pub fn reduce_into(&self, out: &mut Buffer<T>, op: Reduce) -> Result<()> {
        out.check(self.device(), 1, true, "reduction accumulator")?;
        let mut count = self.len();
        if count == 1 {
            return T::accumulate(self, out, op);
        }
        let mut a = self.device().zeros(count.div_ceil(2))?;
        T::pairwise(self, &mut a, count, op)?;
        count = count.div_ceil(2);
        if count > 1 {
            let mut b = self.device().zeros(count.div_ceil(2))?;
            while count > 1 {
                T::pairwise(&a, &mut b, count, op)?;
                count = count.div_ceil(2);
                std::mem::swap(&mut a, &mut b);
            }
        }
        T::accumulate(&a, out, op)
    }
}
