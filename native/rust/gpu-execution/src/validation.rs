// SPDX-License-Identifier: AGPL-3.0-only
//! Device-side map validation. The only readback is one u32 carrying
//! either the exclusive upper bound or an error outside the i32 domain.
//! Ownership is recorded in a bitset, one bit per possible destination.
use crate::{accelerator::count, Buffer, Device, Result, LANES};
use cubecl::prelude::*;
use std::sync::atomic::Ordering::Relaxed;

#[cube(launch)]
fn indices(
    rows: &[i32],
    bits: &mut [Atomic<u32>],
    report: &mut [Atomic<u32>],
    n: u32,
    limit: u32,
    #[comptime] unique: bool,
    #[comptime] signed: bool,
) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let value = rows[i];
        if value >= 0i32 {
            let row = value as u32;
            if row < limit {
                if unique {
                    let mask = 1u32 << (row % 32u32);
                    let prior = bits[(row / 32u32) as usize].fetch_or(mask);
                    if prior & mask != 0u32 {
                        report[0].fetch_max(4294967294u32);
                    }
                }
                report[0].fetch_max(row + 1u32);
            } else {
                report[0].fetch_max(4294967295u32);
            }
        } else if !signed {
            report[0].fetch_max(4294967295u32);
        }
    }
}

// The exclusive upper bound fits one word even for the value 255.
#[cube(launch)]
fn lanes(values: &[u8], report: &mut [Atomic<u32>], len: u32) {
    let i = ABSOLUTE_POS;
    if i < len as usize {
        report[0].fetch_max((values[i] as u32) + 1u32);
    }
}
pub(super) fn lane_end(values: &Buffer<u8>) -> Result<usize> {
    if values.is_empty() {
        return Ok(0);
    }
    let d = values.device();
    d.require(false, 2)?;
    let gpu = d.accelerator().ok_or("expected an accelerator")?;
    let report = d.scratch(1, 0u32)?;
    lanes::launch(
        &gpu.client,
        count(values.len()),
        CubeDim::new_1d(LANES),
        values.arg(),
        report.arg(),
        values.len() as u32,
    );
    dispatched(d, 1, 1);
    Ok(report.read()?[0] as usize)
}

// Signed one-based connectivity. Zero and INT_MIN have no usable index.
#[cube(launch)]
fn magnitudes(values: &[i32], report: &mut [Atomic<u32>], len: u32) {
    let i = ABSOLUTE_POS;
    if i < len as usize {
        let value = values[i];
        if value > 0i32 {
            report[0].fetch_max(value as u32);
        } else if value != 0i32 && value >= -2147483647i32 {
            report[0].fetch_max((-value) as u32);
        } else {
            report[0].fetch_max(4294967295u32);
        }
    }
}
pub(super) fn max_magnitude(values: &Buffer<i32>) -> Result<usize> {
    if values.is_empty() {
        return Ok(0);
    }
    let d = values.device();
    d.require(false, 2)?;
    let gpu = d.accelerator().ok_or("expected an accelerator")?;
    let report = d.scratch(1, 0u32)?;
    magnitudes::launch(
        &gpu.client,
        count(values.len()),
        CubeDim::new_1d(LANES),
        values.arg(),
        report.arg(),
        values.len() as u32,
    );
    dispatched(d, 1, 1);
    match report.read()?[0] {
        u32::MAX => Err("invalid signed one-based index".into()),
        max => Ok(max as usize),
    }
}

// A second dispatch sees every bit set by the first. In-place colours
// may reference their own rows but never another writer in the launch.
#[cube(launch)]
fn edges(
    rows: &[i32],
    adjacent: &[i32],
    bits: &[u32],
    report: &mut [Atomic<u32>],
    n: u32,
    limit: u32,
    width: u32,
    #[comptime] optional: bool,
) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let row = rows[i] as u32;
        if row < limit {
            for col in 0u32..width {
                let link = adjacent[(row * width + col) as usize];
                if !optional || link >= 0i32 {
                    let next = link as u32;
                    if next >= limit {
                        report[0].fetch_max(4294967295u32);
                    } else if row != next {
                        let mask = 1u32 << (next % 32u32);
                        if bits[(next / 32u32) as usize] & mask != 0u32 {
                            report[0].fetch_max(4294967293u32);
                        }
                    }
                }
            }
        }
    }
}

#[cube(launch)]
fn offsets(values: &[i32], report: &mut [Atomic<u32>], groups: u32) {
    let i = ABSOLUTE_POS;
    if i <= groups as usize {
        let value = values[i];
        if i == 0usize {
            if value != 0i32 {
                report[0].fetch_max(4294967295u32);
            }
        } else if value < values[i - 1usize] {
            report[0].fetch_max(4294967294u32);
        }
        if i == groups as usize && value >= 0i32 {
            report[0].fetch_max(value as u32);
        }
    }
}
fn dispatched(d: &Device, kernels: usize, fills: usize) {
    d.0.metrics.dispatches.fetch_add(kernels, Relaxed);
    d.0.metrics
        .validation_dispatches
        .fetch_add(kernels + fills, Relaxed);
}
pub(super) fn check(
    rows: &Buffer<i32>,
    n: usize,
    limit: usize,
    unique: bool,
    signed: bool,
) -> Result<usize> {
    inspect(rows, n, limit, unique, signed, None)
}
pub(super) fn independent(
    rows: &Buffer<i32>,
    n: usize,
    limit: usize,
    links: &Buffer<i32>,
    width: usize,
    optional: bool,
) -> Result<usize> {
    inspect(rows, n, limit, true, false, Some((links, width, optional)))
}
fn inspect(
    rows: &Buffer<i32>,
    n: usize,
    limit: usize,
    unique: bool,
    signed: bool,
    adjacency: Option<(&Buffer<i32>, usize, bool)>,
) -> Result<usize> {
    if n == 0 {
        return Ok(0);
    }
    if limit > i32::MAX as usize {
        return Err("row limit exceeds int32".into());
    }
    let d = rows.device();
    d.require(false, if adjacency.is_some() { 4 } else { 3 })?;
    let gpu = d.accelerator().ok_or("expected an accelerator")?;
    let report = d.scratch(1, 0u32)?;
    let size = if unique { limit.div_ceil(32).max(1) } else { 1 };
    let bits = d.scratch(size, 0u32)?;
    indices::launch(
        &gpu.client,
        count(n),
        CubeDim::new_1d(LANES),
        rows.arg(),
        bits.arg(),
        report.arg(),
        n as u32,
        limit as u32,
        unique,
        signed,
    );
    if let Some((adj, width, optional)) = adjacency {
        edges::launch(
            &gpu.client,
            count(n),
            CubeDim::new_1d(LANES),
            rows.arg(),
            adj.arg(),
            bits.arg(),
            report.arg(),
            n as u32,
            limit as u32,
            width as u32,
            optional,
        );
        dispatched(d, 2, 2);
    } else {
        dispatched(d, 1, 2);
    }
    match report.read()?[0] {
        4294967295 => Err(format!("packed row outside [0, {limit})")),
        4294967294 => Err("conflicting scatter writes".into()),
        4294967293 => Err("in-place update reads a different writer".into()),
        bound => Ok(bound as usize),
    }
}
pub(super) fn segment_end(values: &Buffer<i32>, groups: usize) -> Result<usize> {
    let d = values.device();
    d.require(false, 2)?;
    let gpu = d.accelerator().ok_or("expected an accelerator")?;
    let report = d.scratch(1, 0u32)?;
    offsets::launch(
        &gpu.client,
        count(groups + 1),
        CubeDim::new_1d(LANES),
        values.arg(),
        report.arg(),
        groups as u32,
    );
    dispatched(d, 1, 1);
    match report.read()?[0] {
        4294967295 => Err("segment offsets must start at zero".into()),
        4294967294 => Err("segment offsets must be nondecreasing".into()),
        end => Ok(end as usize),
    }
}
