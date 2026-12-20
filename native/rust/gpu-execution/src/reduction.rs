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
        accumulator: Option<usize>,
    ) -> Result<()>;
}

macro_rules! impl_reduce {
    ($ty:ident,$step:ident,$integer:literal,$or:tt)=>{
        #[kernel]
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
        let mut reduced = self.device().scratch_empty(self.len().div_ceil(32))?;
        T::pass(self, &mut reduced, op, None)?;
        reduced.reduce_at(out, slot, op)
    }
}
