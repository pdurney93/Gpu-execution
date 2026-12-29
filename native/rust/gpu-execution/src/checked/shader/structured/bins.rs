// SPDX-License-Identifier: AGPL-3.0-only
//! Stable FP64 sums and extrema for a short vector of metrics. Compact
//! only occupied entries to preserve the interpreter's 32-way folds.
mod segmented;
use super::*;
use crate::{accelerator::count, LANES};

// Batch independent windows using only the masked columns the checked
// writer can address. Keep the 32 MiB upper bound and the evaluator's
// per-window tree. Powers of two divide the existing eight-window check.
pub(super) fn batch(width: usize, n: usize, bins: usize) -> usize {
    let limit = super::super::super::BANK_SLOTS / (1 + bins);
    if 4 * width <= limit && n > 3 * width {
        4
    } else if 2 * width <= limit && n > width {
        2
    } else {
        1
    }
}

// One scan covers all bins in destination-major order. The saved
// occupancy word lets every lane find its exact position in parallel.
#[cube(launch)]
fn count_bins(
    packet: &[f64],
    counts: &mut [i32],
    masks: &mut [u32],
    n: u32,
    runs: u32,
    width: u32,
    bins: u32,
    #[comptime] batched: bool,
) {
    let i = ABSOLUTE_POS;
    if i < counts.len() {
        let mut mask = 0u32;
        if i < masks.len() {
            let mut bin = i / runs as usize;
            let mut first = i % runs as usize * 32usize;
            let mut end = n as usize;
            if comptime!(batched) {
                let start = bin / bins as usize * width as usize;
                first += start;
                end = end.min(start + width as usize);
                bin %= bins as usize;
            }
            let bit = 1u32 << bin as u32;
            for j in first..(first + 32usize).min(end) {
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
fn compact(
    packet: &[f64],
    masks: &[u32],
    starts: &[i32],
    values: &mut [f64],
    n: u32,
    runs: u32,
    width: u32,
    bins: u32,
    #[comptime] batched: bool,
) {
    let i = ABSOLUTE_POS / 32usize;
    if i < masks.len() {
        let lane = ABSOLUTE_POS % 32usize;
        let bit = 1u32 << lane as u32;
        let mask = masks[i];
        if mask & bit != 0u32 {
            let offset = starts[i] as usize + (mask & (bit - 1u32)).count_ones() as usize;
            let mut bin = i / runs as usize;
            let mut first = i % runs as usize * 32usize;
            if comptime!(batched) {
                first += bin / bins as usize * width as usize;
                bin %= bins as usize;
            }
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
    #[comptime] batched: bool,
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
            if !comptime!(batched) && end - start <= span {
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

// One owner appends nonempty roots to the existing destination in
// window order. No FP identity is introduced for empty rows or bins.
#[cube(launch)]
fn publish(
    #[comptime] operation: i32,
    starts: &[i32],
    values: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    report: &mut [Atomic<i32>],
    base: u32,
    runs: u32,
    bins: u32,
    windows: u32,
    #[comptime] segmented: bool,
) {
    let bin = ABSOLUTE_POS;
    if bin < bins as usize {
        let dest = base as usize + bin;
        let mut any = false;
        let mut acc = staged[dest];
        for window in 0usize..windows as usize {
            let i = (window * bins as usize + bin) * runs as usize;
            let mut first = i;
            let mut end = i + starts[i + runs as usize - 1usize] as usize;
            if !comptime!(segmented) {
                first = starts[i] as usize;
                end = starts[i + runs as usize] as usize;
            }
            if first < end {
                acc = combine(acc, values[first], operation.runtime());
                any = true;
            }
        }
        if any {
            let prior = tags[dest].fetch_max(operation.runtime());
            if prior != crate::checked::machine::UNTOUCHED && prior != operation.runtime() {
                report[0].fetch_max(5i32);
            } else {
                staged[dest] = acc;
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
    width: usize,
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
    let windows = n.div_ceil(width);
    let batched = windows > 1;
    let runs = n.min(width).div_ceil(32);
    let size = runs * bins * windows;
    if batched {
        debug_assert!(!stream && !paired && width > 32 && (n % width == 0 || n % width > 32));
        crate::checked::expansion::note("batched_windows");
    }
    let counts = d.scratch_empty::<i32>(size + 1)?;
    // A smaller final window uses the evaluator's existing tiny-packet
    // rules. Retain those rules and all mixed-destination schedules.
    let segmented = !stream
        && n > 32
        && runs <= 2048
        && matches!(
            d.target(),
            crate::Target::Vulkan | crate::Target::VulkanIndex(_) | crate::Target::Arc
        )
        && std::env::var("GPU_EXECUTION_REDUCER").as_deref() == Ok("segmented");
    let mut starts = d.scratch_empty(size + 1)?;
    let capacity = if stream {
        n * execution_ir::PACKET
    } else {
        n * bins.min(execution_ir::PACKET)
    };
    debug_assert!(capacity <= i32::MAX as usize);
    let values = d.scratch_empty::<f64>(if segmented { size } else { capacity })?;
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
            width as u32,
            bins as u32,
            batched,
        );
        d.submitted();
        if segmented {
            crate::checked::expansion::note("segmented_windows");
            let rows = CubeCount::Static((windows * bins) as u32, 1, 1);
            segmented::prefix::launch(
                &gpu.client,
                rows.clone(),
                CubeDim::new_1d(128),
                masks.arg(),
                starts.arg(),
                runs as u32,
            );
            d.submitted();
            segmented::roots::launch(
                &gpu.client,
                count(size),
                lanes,
                packet.arg(),
                masks.arg(),
                starts.arg(),
                values.arg(),
                n as u32,
                runs as u32,
                width as u32,
                bins as u32,
                mode,
            );
            d.submitted();
            segmented::finish::launch(
                &gpu.client,
                rows,
                CubeDim::new_1d(64),
                starts.arg(),
                values.arg(),
                runs as u32,
                mode,
            );
            d.submitted();
            publish::launch(
                &gpu.client,
                count(bins),
                lanes,
                mode,
                starts.arg(),
                values.arg(),
                staged.arg(),
                tags.arg(),
                report.arg(),
                base,
                runs as u32,
                bins as u32,
                windows as u32,
                true,
            );
            d.submitted();
            return Ok(());
        }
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
            width as u32,
            bins as u32,
            batched,
        );
        d.submitted();
    }
    let mut stride = 1usize;
    let terms = if stream { capacity } else { n.min(width) };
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
            count(groups * bins * windows),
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
            batched,
        );
        d.submitted();
        if groups == 1 {
            if batched {
                publish::launch(
                    &gpu.client,
                    count(bins),
                    lanes,
                    mode,
                    starts.arg(),
                    values.arg(),
                    staged.arg(),
                    tags.arg(),
                    report.arg(),
                    base,
                    runs as u32,
                    bins as u32,
                    windows as u32,
                    false,
                );
                d.submitted();
            }
            return Ok(());
        }
        stride *= 32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::{expansion, take_compiled_path, Binding, CompiledPath, Program};

    #[test]
    fn windows_use_bounded_columns() {
        let bank = crate::checked::BANK_SLOTS;
        assert_eq!(batch(bank / 82, 592515, 16), 4);
        assert_eq!(batch(bank / 26, 592515, 16), 1);
        assert_eq!(batch(bank / 26, 400000, 2), 2);
        for width in [35, 209, 51150, 120019, bank / 19] {
            for bins in 1..=BINS {
                assert!(width * batch(width, 1_000_000, bins) * (bins + 1) <= bank);
            }
        }
    }

    // Place a store before the conditional scatter. The last window
    // can invalidate both writes even after earlier bins have completed.
    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn ordered_window_roots_and_late_rollback() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [STORE, 1, 2, 0],
            [LOAD, 2, 1, 0],
            [LITERAL, 3, 0, 0],
            [GE, 4, 2, 3],
            [BRANCH_ZERO, 8, 4, 0],
            [F_ATOMIC_ADD, 1, 3, 2],
            [END, 0, 0, 0],
        ];
        let window = 16200;
        let width = packet_window(window);
        assert_ne!(width % 32, 0);
        for n in [width * 2 + 33, width * 4, width * 7 + 31, width * 9 + 1] {
            let mut data = Vec::new();
            let mut keys = Vec::new();
            for i in 0..n {
                data.push([1e18, 1., -1e18, 2., -7., -0., 1.25][i % 7]);
                keys.push(if i % 11 == 0 {
                    -1
                } else if i / width % 2 == 0 {
                    0
                } else {
                    (i % 3) as i32
                });
            }
            let values = device.upload(&data)?;
            let mut expected = Vec::new();
            for (compiled, bad) in [(false, false), (true, false), (true, true)] {
                if bad {
                    keys[n - 1] = 3;
                }
                let indexes = device.upload(&keys)?;
                let prior = [7.0f64, -0., -4.];
                let mut result = device.upload(&prior)?;
                let mut copy = device.upload(&vec![99.; n])?;
                let kernel = Program::new(5, code.as_flattened(), &[0.])
                    .with_window_registers(window)
                    .with_structured_shader(compiled);
                take_compiled_path();
                expansion::begin(&device);
                let status = kernel.execute(
                    &device,
                    n,
                    &mut [
                        Binding::Input(&values, 1, 1),
                        Binding::Input(&indexes, 1, 1),
                        Binding::Update(&mut copy, 1, 1),
                        Binding::Update(&mut result, 1, 1),
                    ],
                );
                let stats = expansion::finish(&device);
                let bits: Vec<_> = result.read()?.into_iter().map(f64::to_bits).collect();
                if bad {
                    assert!(status.is_err());
                    assert_eq!(bits, prior.map(f64::to_bits));
                    assert_eq!(copy.read()?, vec![99.; n]);
                } else {
                    status?;
                    assert_eq!(copy.read()?, data);
                    if compiled {
                        assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
                        assert_eq!(bits, expected);
                        if std::env::var("GPU_EXECUTION_REDUCER").as_deref() == Ok("windows") {
                            assert!(stats.contains_key("batched_windows"));
                        } else if std::env::var("GPU_EXECUTION_REDUCER").as_deref()
                            == Ok("segmented")
                        {
                            assert!(stats.contains_key("segmented_windows"));
                        }
                    } else {
                        expected = bits;
                    }
                }
            }
        }
        Ok(())
    }
}
