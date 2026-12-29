// SPDX-License-Identifier: AGPL-3.0-only
//! A fixed, coalesced 32-way tree with one output per lane. Each pass
//! accesses contiguous rows at a common stride. No floating-point atomics,
//! subgroup size assumptions, host staging or workgroup barriers are needed.
//! CubeCL 0.11's SPIR-V backend has a known shared-pointer lowering issue.
use crate::{kernel, Buffer, Element, Result};
pub(crate) mod projection;
#[cfg(feature = "vulkan")]
#[doc(hidden)]
pub use projection::gpu::lane as tile_lane;
pub use projection::TiledDot;
mod striped;
pub use striped::{check_striped_dots, try_striped_dots};
#[cfg(feature = "vulkan")]
mod tail;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Reduce {
    Sum,
    Min,
    Max,
    BitOr,
}

pub trait Reducible: Element {
    const INTEGER: bool;
    fn pass(
        input: &Buffer<Self>,
        output: &mut Buffer<Self>,
        op: Reduce,
        accumulator: Option<usize>,
    ) -> Result<()>;
}

macro_rules! impl_reduce {
    ($ty:ident,$step:ident,$integer:literal,$or:tt)=>{
        #[kernel]
        #[launch_family(Reduction)]
        fn $step(i:usize,input:&[$ty],out:&mut [$ty],mode:u32,final_pass:u32,slot:u32) {
            let mut stride=out.len();
            if final_pass!=0u32 {stride=1usize;}
            let mut value=input[i];
            for j in 1..32 {
                let pos=i+(j as usize)*stride;
                if pos<input.len() {
                    let b=input[pos];
                    if mode==0u32 {value+=b;}
                    else if mode==1u32 {value=value.min(b);}
                    else if mode==2u32 {value=value.max(b);}
                    else {value $or b;}
                }
            }
            if final_pass!=0u32 {
                let a=out[slot as usize];
                if mode==0u32 {value+=a;}
                else if mode==1u32 {value=a.min(value);}
                else if mode==2u32 {value=a.max(value);}
                else {value $or a;}
                out[slot as usize]=value;
            }else{out[i]=value;}
        }
        impl Reducible for $ty {
            const INTEGER:bool=$integer;
            fn pass(input:&Buffer<Self>,output:&mut Buffer<Self>,op:Reduce,accumulator:Option<usize>)->Result<()> {
                if op==Reduce::BitOr && !$integer {return Err("bitwise OR requires integers".into());}
                let n=if let Some(slot)=accumulator {
                    if slot >= output.len() || slot > u32::MAX as usize || input.len()>32 {
                        return Err("invalid reduction final pass".into());
                    }
                    1
                } else {
                    if output.len()!=input.len().div_ceil(32) {
                        return Err("invalid reduction intermediate length".into());
                    }
                    output.len()
                };
                $step(input.device(),n,input,output,op as u32,accumulator.is_some() as u32,accumulator.unwrap_or_default() as u32)
            }
        }
    };
}
// The fourth mode is unreachable for floats, rejected before dispatch.
impl_reduce!(f64,blocks_f64,false,+=);
impl_reduce!(f32,blocks_f32,false,+=);
impl_reduce!(i64,blocks_i64,true,|=);
impl_reduce!(u64,blocks_u64,true,|=);
impl_reduce!(i32,blocks_i32,true,|=);
impl_reduce!(u32,blocks_u32,true,|=);

impl<T: Reducible> Buffer<T> {
    /// Combine a vector with the existing scalar. Empty inputs leave it intact.
    pub fn reduce_into(&self, out: &mut Buffer<T>, op: Reduce) -> Result<()> {
        out.check(self.device(), 1, true, "reduction accumulator")?;
        self.reduce_at(out, 0, op)
    }

    /// Combine with one existing accumulator in a device-resident array.
    /// All other entries retain their prior values.
    pub fn reduce_at(&self, out: &mut Buffer<T>, slot: usize, op: Reduce) -> Result<()> {
        crate::Device::check_target(self.device().target())?;
        if slot >= out.len() {
            return Err("accumulator index out of bounds".into());
        }
        out.check(self.device(), 1, false, "reduction accumulator")?;
        if op == Reduce::BitOr && !T::INTEGER {
            return Err("bitwise OR requires integers".into());
        }
        if self.is_empty() {
            return Ok(());
        }
        if self.len() <= 32 {
            return T::pass(self, out, op, Some(slot));
        }
        #[cfg(feature = "vulkan")]
        if op == Reduce::Sum && tail::submit(self, out, slot, None) {
            return Ok(());
        }
        let mut reduced = self.device().scratch_empty(self.len().div_ceil(32))?;
        T::pass(self, &mut reduced, op, None)?;
        reduced.reduce_at(out, slot, op)
    }
}

// Carry two independent sums through the same grid, keeping the same
// operand order as two passes of blocks_f32 or blocks_f64. Separate
// writable bindings avoid any cross-channel aliasing.
macro_rules! paired_sums {
    ($ty:ident, $step:ident) => {
        #[kernel]
        #[launch_family(Reduction)]
        fn $step(i: usize, x: &[$ty], y: &[$ty], a: &mut [$ty], b: &mut [$ty], last: u32) {
            let mut stride = a.len();
            if last != 0u32 {
                stride = 1usize;
            }
            let mut left = x[i];
            let mut right = y[i];
            for j in 1..32 {
                let pos = i + (j as usize) * stride;
                if pos < x.len() {
                    left += x[pos];
                    right += y[pos];
                }
            }
            if last != 0u32 {
                left += a[0usize];
                right += b[0usize];
            }
            a[i] = left;
            b[i] = right;
        }

        impl Buffer<$ty> {
            /// Reference only. Add one contribution per logical worker in
            /// increasing input order, starting with the existing accumulator.
            /// This deliberately retains the rounding of each addition.
            pub fn sum_in_order_at(&self, out: &mut Self, slot: usize) -> Result<()> {
                let device = self.device();
                if device.target() != crate::Target::Cpu {
                    return Err("input-order reference sums require a CPU device".into());
                }
                if slot >= out.len() {
                    return Err("accumulator index out of bounds".into());
                }
                out.check(device, 1, false, "reference sum accumulator")?;
                if !self.is_empty() {
                    let mut value = out.host()[slot];
                    for &term in self.host() {
                        value += term;
                    }
                    out.host_mut()[slot] = value;
                    device.submitted();
                }
                Ok(())
            }

            /// Add two equal-length inputs to slot zero of distinct accumulators.
            pub fn sum_pair(&self, other: &Self, a: &mut Self, b: &mut Self) -> Result<()> {
                let device = self.device();
                other.check(device, self.len(), true, "second sum input")?;
                a.check(device, 1, false, "first accumulator")?;
                b.check(device, 1, false, "second accumulator")?;
                if self.is_empty() {
                    return Ok(());
                }
                // CPU dispatch is a local loop. Reuse one set of scratch
                // buffers there instead of keeping two partials live.
                if device.target() == crate::Target::Cpu {
                    self.reduce_at(a, 0, Reduce::Sum)?;
                    return other.reduce_at(b, 0, Reduce::Sum);
                }
                if self.len() <= 32 {
                    return $step(device, 1, self, other, a, b, 1);
                }
                #[cfg(feature = "vulkan")]
                if tail::submit(self, a, 0, Some((other, b))) {
                    return Ok(());
                }
                let n = self.len().div_ceil(32);
                let mut left = device.scratch_empty(n)?;
                let mut right = device.scratch_empty(n)?;
                $step(device, n, self, other, &mut left, &mut right, 0)?;
                left.sum_pair(&right, a, b)
            }
        }
    };
}

paired_sums!(f64, sum_pair_f64);
paired_sums!(f32, sum_pair_f32);
