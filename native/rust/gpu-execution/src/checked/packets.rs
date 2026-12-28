// SPDX-License-Identifier: AGPL-3.0-only
//! Portable floating-point and 64-bit integer reductions without native atomics.
//! Workers record bounded packets. A second dispatch owns each destination
//! exclusively. Large packets normally use a stable scatter index and a
//! segmented tree. FP32 sums round each update in lane and slot order.
use super::Job;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub(super) struct DevicePacket<'a> {
    pub device: &'a crate::Device,
    pub registers: &'a crate::Buffer<f64>,
    pub tags: &'a crate::Buffer<i32>,
    pub staged: &'a mut crate::Buffer<f64>,
    pub staged_len: usize,
    pub packet: usize,
    pub active: usize,
}
impl Job<'_> {
    pub(super) fn flush_lane(&mut self, lane: usize) {
        let tags = self.tags.host();
        let regs = self.registers.host();
        let staged = self.staged.host_mut();
        for slot in 0..regs[self.packet + lane] as usize {
            let base = self.packet + lane + (1 + 2 * slot) * self.active;
            let dest = regs[base] as usize;
            let v = regs[base + self.active];
            let acc = &mut staged[dest];
            *acc = match tags[dest] {
                execution_ir::MAX_I64 => {
                    if (v.to_bits() as i64) > (acc.to_bits() as i64) { v } else { *acc }
                }
                execution_ir::SUM_WORD => f64::from_bits(acc.to_bits().wrapping_add(v.to_bits())),
                execution_ir::SUM32 => (*acc as f32 + v as f32) as f64,
                execution_ir::MINIMUM => acc.min(v),
                execution_ir::MAXIMUM | execution_ir::GROUP_MAX => acc.max(v),
                _ => *acc + v,
            };
        }
    }
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod gpu {
    use super::Job;
    use crate::{accelerator::count, Result, LANES};
    use cubecl::prelude::*;

    #[cube]
    fn combine(#[comptime] wide: bool, mode: i32, old: f64, value: f64) -> f64 {
        let mut out = 0.0f64;
        if mode == execution_ir::SUM_WORD {
            if wide {
                out = f64::from_bits(old.to_bits() + value.to_bits());
            }
        } else if mode == execution_ir::MAX_I64 {
            if wide {
                out = old;
                if (value.to_bits() as i64) > (old.to_bits() as i64) {
                    out = value;
                }
            }
        } else if mode == execution_ir::SUM32 {
            out = (old as f32 + value as f32) as f64;
        } else if mode == execution_ir::MINIMUM {
            out = old.min(value);
        } else if mode == execution_ir::MAXIMUM || mode == execution_ir::GROUP_MAX {
            out = old.max(value);
        } else {
            out = old + value;
        }
        out
    }
    #[cube]
    fn destination(regs: &[f64], i: usize, base: usize, n: usize, width: usize) -> i32 {
        let lane = i / width;
        let slot = i % width;
        let mut dest = 0i32;
        if slot < regs[base + lane] as usize {
            dest = regs[base + lane + (slot * 2usize + 1usize) * n] as i32 + 1i32;
        }
        dest - 1i32
    }
    #[cube]
    fn contribution(regs: &[f64], i: usize, base: usize, n: usize, width: usize) -> f64 {
        let lane = i / width;
        let slot = i % width;
        regs[base + lane + (slot * 2usize + 2usize) * n]
    }
    // The checked interpreter has validated every destination. With just one
    // staged cell, a stable group would contain exactly the occupied slots
    // below. The general FP32 fold already replays them on a single lane.
    #[cube(launch)]
    fn scalar_sum32(regs: &[f64], staged: &mut [f64], base: u32, n: u32) {
        let mut total = staged[0usize] as f32;
        for lane in 0usize..n as usize {
            let start = base as usize + lane;
            let slots = regs[start] as usize;
            for slot in 0usize..slots {
                let value = regs[start + (2usize + 2usize * slot) * n as usize];
                total += value as f32;
            }
        }
        staged[0usize] = total as f64;
    }

    // Bound the quadratic key search to two 128-lane workgroups.
    // Only the first claimant for each key touches its staged cell.
    // Avoid building a sorted inverse map or reading its counts on host.
    const DIRECT_LIMIT: usize = 256;
    #[cube(launch)]
    fn small(#[comptime] wide: bool, regs: &[f64], tags: &[i32], staged: &mut [f64], base: u32, n: u32, width: u32) {
        let i = ABSOLUTE_POS;
        let size = (n * width) as usize;
        if i < size {
            let key = destination(regs, i, base as usize, n as usize, width as usize);
            if key >= 0i32 {
                let mut first = true;
                for j in 0usize..i {
                    if destination(regs, j, base as usize, n as usize, width as usize) == key {
                        first = false;
                    }
                }
                if first {
                    let dst = key as usize;
                    let mode = tags[dst];
                    let mut acc = staged[dst];
                    let mut block = 0.0f64;
                    let mut members = 0u32;
                    for j in i..size {
                        if destination(regs, j, base as usize, n as usize, width as usize) == key {
                            let value =
                                contribution(regs, j, base as usize, n as usize, width as usize);
                            if size <= 32usize || mode == execution_ir::SUM32 {
                                // Preserve the original tiny-packet left fold.
                                acc = combine(wide, mode, acc, value);
                            } else {
                                // Match fold's stable 32-way tree, including
                                // the position of the prior staged value.
                                if (members & 31u32) == 0u32 {
                                    if members == 32u32 {
                                        acc = block;
                                    } else if members > 32u32 {
                                        acc = combine(wide, mode, acc, block);
                                    }
                                    block = value;
                                } else {
                                    block = combine(wide, mode, block, value);
                                }
                                members += 1u32;
                            }
                        }
                    }
                    if size > 32usize && mode != execution_ir::SUM32 {
                        if members > 32u32 {
                            block = combine(wide, mode, acc, block);
                        }
                        acc = combine(wide, mode, staged[dst], block);
                    }
                    staged[dst] = acc;
                }
            }
        }
    }
    #[cube(launch)]
    fn keys(regs: &[f64], out: &mut [i32], base: u32, n: u32, width: u32) {
        let i = ABSOLUTE_POS;
        if i < (n * width) as usize {
            out[i] = destination(regs, i, base as usize, n as usize, width as usize);
        }
    }
    // Each active offset belongs to just one row. Its local index
    // determines the unique leader for each 32-way subgroup. The next
    // round may only read partials produced in the previous dispatch.
    #[cube(launch)]
    // CubeCL lowers integer remainder but has no is_multiple_of intrinsic.
    #[allow(
        unused_assignments,
        clippy::too_many_arguments,
        clippy::manual_is_multiple_of
    )]
    fn fold(
        #[comptime] wide: bool,
        regs: &[f64],
        tags: &[i32],
        dest: &[i32],
        rows: &[i32],
        members: &[i32],
        partials: &mut [f64],
        staged: &mut [f64],
        base: u32,
        n: u32,
        width: u32,
        active: u32,
        step: u32,
    ) {
        let i = ABSOLUTE_POS;
        if i < active as usize {
            let key = dest[members[i] as usize] as usize;
            let first = rows[key] as usize;
            let end = rows[key + 1usize] as usize;
            let stride = step as usize;
            let span = stride * 32usize;
            // One leader per FP32 key replays all updates in stable order.
            // Partial sums would round before adding the original destination.
            if tags[key] == execution_ir::SUM32 {
                if i == first && step == 1u32 {
                    let mut total = staged[key] as f32;
                    for pos in first..end {
                        let value = contribution(regs, members[pos] as usize, base as usize,
                                                 n as usize, width as usize);
                        total += value as f32;
                    }
                    staged[key] = total as f64;
                }
            } else if (i - first) % span == 0usize && (step == 1u32 || end - first > stride) {
                let mode = tags[key];
                let mut acc = 0.0f64;
                let mut j = i;
                let mut k = 0u32;
                while j < end && k < 32u32 {
                    let mut value = 0.0f64;
                    if step == 1u32 {
                        value = contribution(
                            regs,
                            members[j] as usize,
                            base as usize,
                            n as usize,
                            width as usize,
                        );
                    } else {
                        value = partials[j];
                    }
                    if k == 0u32 {
                        acc = value;
                    } else {
                        acc = combine(wide, mode, acc, value);
                    }
                    j += stride;
                    k += 1u32;
                }
                if end - first <= span {
                    staged[key] = combine(wide, mode, staged[key], acc);
                } else {
                    partials[i] = acc;
                }
            }
        }
    }
    impl Job<'_> {
        pub(in crate::checked) fn flush_device(&mut self, width: usize, wide: bool) -> Result<()> {
            let single_float = self.staged_len == 1 && self.active * width <= 32_768
                && self.code.as_chunks::<{ execution_ir::WORDS }>().0.iter().all(|inst| {
                    !execution_ir::packet_atomic(inst[0])
                        || (inst[0] == execution_ir::op::F_ATOMIC_ADD
                            && self.table[inst[2] as usize * execution_ir::HEADER + 7] == 1)
                });
            super::DevicePacket {
                device: self.device, registers: self.registers, tags: self.tags, staged: self.staged,
                staged_len: self.staged_len, packet: self.packet, active: self.active,
            }.flush(width, wide, single_float)
        }
    }
    impl super::DevicePacket<'_> {
        pub(in crate::checked) fn flush(&mut self, width: usize, wide: bool, single_float: bool) -> Result<()> {
            let d = self.device;
            let gpu = d.accelerator().ok_or("expected accelerator")?;
            if width > execution_ir::PACKET {
                return Err("invalid atomic packet width".into());
            }
            let size = width * self.active;
            let lanes = CubeDim::new_1d(LANES);
            let base = self.packet as u32;
            let n = self.active as u32;
            let width = width as u32;
            if size <= DIRECT_LIMIT {
                small::launch(
                    &gpu.client,
                    count(size),
                    lanes,
                    wide,
                    self.registers.arg(),
                    self.tags.arg(),
                    self.staged.arg(),
                    base,
                    n,
                    width,
                );
                d.submitted();
                return Ok(());
            }
            // Bound the serial scan even for sparse packets. Check the live
            // headers after alias resolution, since the same verified program
            // can be launched with either FP32 or FP64 storage.
            if self.staged_len == 1
                && size <= 32_768
                && single_float
            {
                scalar_sum32::launch(
                    &gpu.client,
                    count(1),
                    CubeDim::new_1d(1),
                    self.registers.arg(),
                    self.staged.arg(),
                    base,
                    n,
                );
                d.submitted();
                return Ok(());
            }
            let dest = d.scratch_empty::<i32>(size)?;
            keys::launch(
                &gpu.client,
                count(size),
                lanes,
                self.registers.arg(),
                dest.arg(),
                base,
                n,
                width,
            );
            d.submitted();
            let groups = dest.grouped_rows(None, size, self.staged_len, true)?;
            let active = groups.active();
            if active == 0 {
                return Err("empty reduction packet".into());
            }
            let scratch = d.scratch_empty::<f64>(active)?;
            let mut step = 1usize;
            loop {
                fold::launch(
                    &gpu.client,
                    count(active),
                    lanes,
                    wide,
                    self.registers.arg(),
                    self.tags.arg(),
                    dest.arg(),
                    groups.offsets().arg(),
                    groups.members().arg(),
                    scratch.arg(),
                    self.staged.arg(),
                    base,
                    n,
                    width,
                    active as u32,
                    step as u32,
                );
                d.submitted();
                step *= 32;
                if step >= groups.widest() {
                    break;
                }
            }
            Ok(())
        }
    }
}
