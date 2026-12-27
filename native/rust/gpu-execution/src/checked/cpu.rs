// SPDX-License-Identifier: AGPL-3.0-only
//! Host basic blocks share the interpreter's register layout, ownership
//! protocol and transactional storage. Only the importer emits blocks.
use super::machine::{self, cpu::Atomic};

pub type Kernel = fn(&mut CpuWorker<'_>, &mut [f64]) -> i32;

#[doc(hidden)]
pub struct CpuWorker<'a> {
    pub(super) worker: usize,
    pub(super) owner: i32,
    pub(super) code: &'a [u32],
    pub(super) table: &'a [u32],
    pub(super) input: &'a [&'a [f64]],
    pub(super) staged: &'a mut [f64],
    pub(super) tags: &'a mut [Atomic<i32>],
    pub(super) packet: usize,
    pub(super) queued: usize,
    pub(super) remaining: u32,
}
impl CpuWorker<'_> {
    #[inline]
    pub fn tid(&self) -> f64 {
        self.worker as f64
    }
    #[inline]
    pub fn literal(&self, slot: usize) -> f64 {
        self.input[0][slot]
    }
    #[inline]
    pub fn extent(&self, offset: usize) -> f64 {
        self.table[offset] as f64
    }
    #[inline]
    pub fn read(&mut self, base: usize, index: f64) -> Result<f64, i32> {
        let [value] = self.read_record(base, index)?;
        Ok(value)
    }
    #[inline]
    pub fn write(&mut self, base: usize, index: f64, value: f64) -> i32 {
        self.write_record(base, index, [value])
    }
    // A sequence of consecutive scalar accesses starts with a checked
    // integer position. The first out-of-range lane is at most len, which
    // fits i32 for every verified binding. Keep claims and conversions
    // separate for every element in mutable storage.
    #[inline]
    fn record<const N: usize>(&self, base: usize, index: f64) -> Result<usize, i32> {
        let len = self.table[base + 1] as usize;
        if !(index >= 0. && index < len as f64 && index == index.floor()) {
            return Err(2);
        }
        let first = index as usize;
        if N > len - first {
            return Err(2);
        }
        Ok(first)
    }
    #[inline]
    pub fn read_record<const N: usize>(
        &mut self,
        base: usize,
        index: f64,
    ) -> Result<[f64; N], i32> {
        let first = self.record::<N>(base, index)?;
        let mut values = [0.; N];
        let kind = self.table[base + 3];
        if kind == 0 {
            let input = self.input[self.table[base] as usize];
            values.copy_from_slice(&input[first..first + N]);
        } else {
            let start = self.table[base + 2] as usize + first;
            if kind == 2 {
                for (lane, value) in values.iter_mut().enumerate() {
                    *value = self.tags[start+lane] as f64;
                }
                return Ok(values);
            }
            if kind != super::STAGED_INPUT {
                for at in start..start + N {
                    let error = machine::cpu::claim_read(self.tags, at, self.owner);
                    if error != 0 {
                        return Err(error);
                    }
                }
            }
            values.copy_from_slice(&self.staged[start..start + N]);
        }
        Ok(values)
    }
    #[inline]
    pub fn write_record<const N: usize>(
        &mut self,
        base: usize,
        index: f64,
        values: [f64; N],
    ) -> i32 {
        let Ok(first) = self.record::<N>(base, index) else {
            return 2;
        };
        let start = self.table[base + 2] as usize + first;
        for (lane, value) in values.into_iter().enumerate() {
            if self.table[base+3] == 2 {
                if value != value as i32 as f64 { return 6; }
                self.tags[start+lane] = value as i32;
                continue;
            }
            let error = machine::cpu::checked_store(
                self.tags,
                start + lane,
                self.owner,
                self.table[base + 7],
                value,
                self.staged,
            );
            if error != 0 {
                return error;
            }
        }
        0
    }

    // Stay within one tick. At a packet boundary the interpreter
    // suspends immediately after the last contribution, even mid-block.
    #[inline]
    pub fn reserve(&mut self, instructions: u32, reductions: usize) -> bool {
        if instructions > self.remaining || reductions >= execution_ir::PACKET - self.queued {
            return false;
        }
        self.remaining -= instructions;
        true
    }
    fn run(&mut self, regs: &mut [f64], budget: u32) -> i32 {
        machine::run(
            0,
            self.worker,
            self.owner,
            1,
            self.packet,
            self.code,
            self.table,
            self.input,
            self.staged,
            regs,
            self.tags,
            budget,
            self.queued,
            true,
            true,
            true,
        )
    }
    // Keep the generic evaluator for atomics, unusual casts and uncommon math.
    pub fn step(&mut self, regs: &mut [f64], at: u32) -> i32 {
        regs[0] = at as f64;
        let status = self.run(regs, 1);
        if self.packet != 0 {
            self.queued = regs[self.packet] as usize;
        }
        status
    }
    pub(super) fn interpret(&mut self, regs: &mut [f64]) -> i32 {
        self.run(regs, self.remaining)
    }
    // A previous tick can stop between any two instructions. Execute
    // through the next branch, whose two successors both begin blocks.
    // This keeps long loops in compiled code after the first suspension.
    pub fn reenter(&mut self, regs: &mut [f64], at: u32) -> Result<u32, i32> {
        use execution_ir::{op::*, WORDS};
        let mut span = 0;
        for inst in &self.code.as_chunks::<WORDS>().0[at as usize..] {
            span += 1;
            if matches!(inst[0], END | JUMP | BRANCH_ZERO) || span == self.remaining {
                break;
            }
        }
        regs[0] = at as f64;
        let status = self.run(regs, span);
        if self.packet != 0 {
            self.queued = regs[self.packet] as usize;
        }
        if status != 1 || self.queued == execution_ir::PACKET {
            return Err(status);
        }
        self.remaining -= span;
        Ok(regs[0] as u32)
    }
    pub fn resume(&mut self, regs: &mut [f64], at: u32) -> i32 {
        regs[0] = at as f64;
        self.interpret(regs)
    }
    #[inline]
    pub fn finish(&self, regs: &mut [f64]) -> i32 {
        regs[0] = -1.;
        if self.packet != 0 {
            regs[self.packet] = self.queued as f64;
        }
        0
    }
}
