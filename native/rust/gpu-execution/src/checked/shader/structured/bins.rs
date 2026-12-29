// SPDX-License-Identifier: AGPL-3.0-only
//! Stable FP64 sums and extrema for a short vector of metrics. Compact
//! only occupied entries to preserve the interpreter's 32-way folds.
use super::*;
use crate::{accelerator::count, LANES};

// One scan covers all bins in destination-major order. The saved
// occupancy word lets every lane find its exact position in parallel.
#[cube(launch)]
fn count_bins(packet: &[f64], counts: &mut [i32], masks: &mut [u32], n: u32, runs: u32) {
    let i = ABSOLUTE_POS;
    if i < counts.len() {
        let mut mask = 0u32;
        if i < masks.len() {
            let bit = 1u32 << (i / runs as usize) as u32;
            let first = i % runs as usize * 32usize;
            for j in first..(first + 32usize).min(n as usize) {
                if packet[j] as u32 & bit != 0u32 {
                    mask |= 1u32 << (j - first) as u32;
                }
            }
            masks[i] = mask;
        }
        // The final zero gives us the end offset of the last bin.
        counts[i] = mask.count_ones() as i32;
    }
}

#[cube(launch)]
fn compact(packet: &[f64], masks: &[u32], starts: &[i32], values: &mut [f64], n: u32, runs: u32) {
    let i = ABSOLUTE_POS / 32usize;
    if i < masks.len() {
        let lane = ABSOLUTE_POS % 32usize;
        let bit = 1u32 << lane as u32;
        let mask = masks[i];
        if mask & bit != 0u32 {
            let offset = starts[i] as usize + (mask & (bit - 1u32)).count_ones() as usize;
            let bin = i / runs as usize;
            let first = i % runs as usize * 32usize;
            values[offset] = packet[(bin + 1usize) * n as usize + first + lane];
        }
    }
}

// Mixed extrema already carry an exact destination and slot number.
// Count and compact the same consecutive lane runs in two passes.
// Each nonempty run emits terms in (lane, slot) order, including ties.
#[cube(launch)]
fn stream_bins(
    packet: &[f64],
    counts: &mut [i32],
    starts: &[i32],
    values: &mut [f64],
    tags: &[Atomic<i32>],
    base: u32,
    n: u32,
    runs: u32,
    #[comptime] emit: bool,
    #[comptime] sparse: bool,
) {
    let i = ABSOLUTE_POS;
    if i < counts.len() {
        let mut offset = 0usize;
        let mut work = i + 1usize < counts.len();
        if comptime!(emit) {
            offset = starts[i] as usize;
            work = work && counts[i] > 0i32;
        }
        if comptime!(sparse && !emit) {
            // Only the successful generation of a term can leave a
            // reduction token. Other accesses do not populate this bin.
            if work {
                let tag = tags[base as usize + i / runs as usize].load();
                work = tag == execution_ir::SUM
                    || tag == execution_ir::MAXIMUM
                    || tag == execution_ir::MINIMUM;
            }
        }
        if work {
            let key = base as usize + i / runs as usize;
            let first = i % runs as usize * 32usize;
            for lane in first..(first + 32usize).min(n as usize) {
                for slot in 0..packet[lane] as usize {
                    let pos = lane + (1usize + 2usize * slot) * n as usize;
                    if packet[pos] as usize == key {
                        if comptime!(emit) {
                            values[offset] = packet[pos + n as usize];
                        }
                        offset += 1usize;
                    }
                }
            }
        }
        if comptime!(!emit) {
            counts[i] = offset as i32;
        }
    }
}

#[cube]
fn combine(x: f64, y: f64, mode: i32) -> f64 {
    if mode == execution_ir::MAXIMUM {
        x.max(y)
    } else if mode == execution_ir::MINIMUM {
        x.min(y)
    } else {
        x + y
    }
}

#[cube(launch)]
fn fold(
    #[comptime] operation: i32,
    starts: &[i32],
    values: &mut [f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    report: &mut [Atomic<i32>],
    base: u32,
    runs: u32,
    groups: u32,
    stride: u32,
    n: u32,
) {
    let i = ABSOLUTE_POS;
    if i < ((starts.len() - 1usize) / runs as usize) * groups as usize {
        let bin = i / groups as usize;
        let start = starts[bin * runs as usize] as usize;
        let end = starts[(bin + 1usize) * runs as usize] as usize;
        let span = 32usize * stride as usize;
        let first = start + (i % groups as usize) * span;
        if first < end && (stride == 1u32 || end - start > stride as usize) {
            let mut total = values[first];
            let dest = base as usize + bin;
            let mode = if comptime!(operation == EXTREMA) {
                tags[dest].load()
            } else {
                operation.runtime()
            };
            let tiny = n <= 32u32 && n * report[1].load() as u32 <= 32u32;
            if tiny {
                total = combine(staged[dest], total, mode);
            }
            let mut j = first + stride as usize;
            while j < end.min(first + span) {
                total = combine(total, values[j], mode);
                j += stride as usize;
            }
            if end - start <= span {
                // Only the final leader publishes this cell. Mixed extrema
                // already claimed it during generation of the packets.
                let prior = tags[dest].fetch_max(mode);
                if prior != crate::checked::machine::UNTOUCHED && prior != mode {
                    report[0].fetch_max(5i32);
                } else if tiny {
                    staged[dest] = total;
                } else {
                    staged[dest] = combine(staged[dest], total, mode);
                }
            } else {
                values[first] = total;
            }
        }
    }
}

// One workgroup covers exactly two levels of the evaluator's tree. Lanes
// fold consecutive runs. The leader combines their heads in lane order.
// Neither level pads a short group with a floating-point identity.
#[cube(launch)]
fn paired_fold(
    #[comptime] operation: i32,
    starts: &[i32],
    values: &mut [f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    report: &mut [Atomic<i32>],
    base: u32,
    runs: u32,
    groups: u32,
    stride: u32,
) {
    let mut heads: Shared<[f64]> = Shared::new_slice(32usize);
    let bin = CUBE_POS / groups as usize;
    let begin = starts[bin * runs as usize] as usize;
    let end = starts[(bin + 1usize) * runs as usize] as usize;
    let step = stride as usize;
    let span = 1024usize * step;
    let group = begin + (CUBE_POS % groups as usize) * span;
    let active = group < end && (step == 1usize || end - begin > step);
    let dest = base as usize + bin;
    let mode = if comptime!(operation == EXTREMA) {
        tags[dest].load()
    } else {
        operation.runtime()
    };
    let lane = UNIT_POS as usize;
    let first = group + lane * 32usize * step;
    if active && first < end {
        let mut total = values[first];
        let mut j = first + step;
        while j < end.min(first + 32usize * step) {
            total = combine(total, values[j], mode);
            j += step;
        }
        heads[lane] = total;
    }
    sync_cube();
    if active && lane == 0usize {
        let mut total = heads[0usize];
        let mut i = 1usize;
        while i < 32usize && group + i * 32usize * step < end {
            total = combine(total, heads[i], mode);
            i += 1usize;
        }
        if end - begin <= span {
            let prior = tags[dest].fetch_max(mode);
            if prior != crate::checked::machine::UNTOUCHED && prior != mode {
                report[0].fetch_max(5i32);
            } else {
                staged[dest] = combine(staged[dest], total, mode);
            }
        } else {
            values[group] = total;
        }
    }
}

pub(super) fn reduce(
    packet: &Buffer<f64>,
    staged: &mut Buffer<f64>,
    tags: &mut Buffer<i32>,
    report: &mut Buffer<i32>,
    header: &[u32],
    n: usize,
    mode: i32,
) -> Result<()> {
    // Each exact 1-D grid must fit even for the widest stream.
    // The software Vulkan compiler crashes on shared-memory folds.
    let paired = matches!(
        packet.device().target(),
        crate::Target::Vulkan | crate::Target::VulkanIndex(_) | crate::Target::Arc
    ) && n > 32
        && (n * execution_ir::PACKET).div_ceil(1024) <= 65535 / 32
        && std::env::var("GPU_EXECUTION_REDUCER").as_deref() == Ok("paired");
    let base = header[2];
    let stream = mode == EXTREMA;
    let bins = if stream {
        header[1] as usize
    } else {
        BINS.min(header[1] as usize)
    };
    let d = packet.device();
    let gpu = d.accelerator().ok_or("expected accelerator")?;
    let lanes = CubeDim::new_1d(LANES);
    let runs = n.div_ceil(32);
    let size = runs * bins;
    let counts = d.scratch_empty::<i32>(size + 1)?;
    let mut starts = d.scratch_empty(size + 1)?;
    let capacity = if stream {
        n * execution_ir::PACKET
    } else {
        n * bins.min(execution_ir::PACKET)
    };
    debug_assert!(capacity <= i32::MAX as usize);
    let values = d.scratch_empty::<f64>(capacity)?;
    if stream {
        for emit in [false, true] {
            stream_bins::launch(
                &gpu.client,
                count(size + 1),
                lanes,
                packet.arg(),
                counts.arg(),
                starts.arg(),
                values.arg(),
                tags.arg(),
                base,
                n as u32,
                runs as u32,
                emit,
                paired,
            );
            d.submitted();
            if !emit {
                counts.scan_occupancy(&mut starts)?;
            }
        }
    } else {
        let masks = d.scratch_empty::<u32>(size)?;
        count_bins::launch(
            &gpu.client,
            count(size + 1),
            lanes,
            packet.arg(),
            counts.arg(),
            masks.arg(),
            n as u32,
            runs as u32,
        );
        d.submitted();
        // Popcounts are nonnegative. Even a failed trial can set at most
        // PACKET distinct bits per lane, bounded by the checked bank size.
        counts.scan_occupancy(&mut starts)?;
        compact::launch(
            &gpu.client,
            count(size * 32),
            lanes,
            packet.arg(),
            masks.arg(),
            starts.arg(),
            values.arg(),
            n as u32,
            runs as u32,
        );
        d.submitted();
    }
    let mut stride = 1usize;
    let terms = if stream { capacity } else { n };
    if paired {
        crate::checked::expansion::note("paired_reduction");
        loop {
            let groups = terms.div_ceil(stride * 1024);
            paired_fold::launch(
                &gpu.client,
                CubeCount::Static((groups * bins) as u32, 1, 1),
                CubeDim::new_1d(32),
                mode,
                starts.arg(),
                values.arg(),
                staged.arg(),
                tags.arg(),
                report.arg(),
                base,
                runs as u32,
                groups as u32,
                stride as u32,
            );
            d.submitted();
            if groups == 1 {
                return Ok(());
            }
            stride *= 1024;
        }
    }
    loop {
        let groups = terms.div_ceil(stride * 32);
        fold::launch(
            &gpu.client,
            count(groups * bins),
            lanes,
            mode,
            starts.arg(),
            values.arg(),
            staged.arg(),
            tags.arg(),
            report.arg(),
            base,
            runs as u32,
            groups as u32,
            stride as u32,
            n as u32,
        );
        d.submitted();
        if groups == 1 {
            return Ok(());
        }
        stride *= 32;
    }
}
