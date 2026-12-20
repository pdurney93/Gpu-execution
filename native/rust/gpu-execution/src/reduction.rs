// SPDX-License-Identifier: AGPL-3.0-only
//! A fixed, coalesced 32-way tree with one output per lane. Each pass
//! accesses contiguous rows at a common stride. No floating-point atomics,
//! subgroup size assumptions, host staging or workgroup barriers are needed.
//! CubeCL 0.11's SPIR-V backend has a known shared-pointer lowering issue.
use crate::{kernel, Buffer, Element, Result};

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
        final_pass: bool,
    ) -> Result<()>;
}

macro_rules! impl_reduce {
    ($ty:ident,$step:ident,$integer:literal,$or:tt)=>{
        #[kernel]
        fn $step(i:usize,input:&[$ty],out:&mut [$ty],mode:u32,final_pass:u32) {
            let stride=out.len();
            let mut value=input[i];
            for j in 1..32 {
                let pos=i+(j as usize)*stride;
                if pos<input.len() {
                    let b=input[pos];
                    if mode==0u32 {value+=b;}
                    else if mode==1u32 {value=value.min(b);}
                    else if mode==2u32 {value=value.max(b);}
                    else {value=value $or b;}
                }
            }
            if final_pass!=0u32 {
                let a=out[i];
                if mode==0u32 {value+=a;}
                else if mode==1u32 {value=a.min(value);}
                else if mode==2u32 {value=a.max(value);}
                else {value=a $or value;}
            }
            out[i]=value;
        }
        impl Reducible for $ty {
            const INTEGER:bool=$integer;
            fn pass(input:&Buffer<Self>,output:&mut Buffer<Self>,op:Reduce,final_pass:bool)->Result<()> {
                $step(input.device(),output.len(),input,output,op as u32,final_pass as u32)
            }
        }
    };
}
// The fourth mode is unreachable for floats, rejected before dispatch.
impl_reduce!(f64,blocks_f64,false,+);
impl_reduce!(f32,blocks_f32,false,+);
impl_reduce!(i32,blocks_i32,true,|);
impl_reduce!(u32,blocks_u32,true,|);

impl<T: Reducible> Buffer<T> {
    /// Combine a vector with the existing scalar. Empty inputs leave it intact.
    pub fn reduce_into(&self, out: &mut Buffer<T>, op: Reduce) -> Result<()> {
        out.check(self.device(), 1, true, "reduction accumulator")?;
        if op == Reduce::BitOr && !T::INTEGER {
            return Err("bitwise OR requires integers".into());
        }
        if self.is_empty() {
            return Ok(());
        }
        if self.len() <= 32 {
            return T::pass(self, out, op, true);
        }
        let mut reduced = self.device().scratch_empty(self.len().div_ceil(32))?;
        T::pass(self, &mut reduced, op, false)?;
        reduced.reduce_into(out, op)
    }
}
