// SPDX-License-Identifier: AGPL-3.0-only
//! Stable FP64 sums and maxima for a short vector of metrics. Each lane contributes
//! at most once per bin. Compact only occupied entries: inserting zeros
//! would change the boundaries of the interpreter's 32-way folds.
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

#[cube]
fn combine(x: f64, y: f64, #[comptime] mode: i32) -> f64 {
    if comptime!(mode == execution_ir::MAXIMUM) {
        x.max(y)
    } else {
        x + y
    }
}

#[cube(launch)]
fn fold(
    #[comptime] mode: i32,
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
                // Only the final leader claims this cell. The producer
                // dispatch has finished, including all ordinary accesses.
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

pub(super) fn reduce(
    packet: &Buffer<f64>,
    staged: &mut Buffer<f64>,
    tags: &mut Buffer<i32>,
    report: &mut Buffer<i32>,
    header: &[u32],
    n: usize,
    mode: i32,
) -> Result<()> {
    let base = header[2];
    let bins = BINS.min(header[1] as usize);
    let d = packet.device();
    let gpu = d.accelerator().ok_or("expected accelerator")?;
    let lanes = CubeDim::new_1d(LANES);
    let runs = n.div_ceil(32);
    let size = runs * bins;
    let masks = d.scratch_empty::<u32>(size)?;
    let counts = d.scratch_empty::<i32>(size + 1)?;
    let mut starts = d.scratch_empty(size + 1)?;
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
    let capacity = n * bins.min(execution_ir::PACKET);
    debug_assert!(capacity <= i32::MAX as usize);
    counts.scan_occupancy(&mut starts)?;
    let values = d.scratch_empty::<f64>(capacity)?;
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
    let mut stride = 1usize;
    loop {
        let groups = n.div_ceil(stride * 32);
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
