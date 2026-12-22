// SPDX-License-Identifier: AGPL-3.0-only
//! Stable inverse mapping for scatter kernels. Rows own disjoint contiguous
//! ranges of invocation IDs. Every range is in original launch order,
//! regardless of the order in which device integer atomics were issued.
use crate::{Buffer, Result};
use std::sync::Arc;

pub struct GroupedRows {
    selector: Option<Arc<()>>,
    signed: bool,
    offsets: Buffer<i32>,
    members: Buffer<i32>,
    active: usize,
    widest: usize,
}

impl GroupedRows {
    pub fn offsets(&self) -> &Buffer<i32> {
        &self.offsets
    }
    /// Only the first active() entries are valid. Remaining IDs represent
    /// skipped invocations and are never referenced through offsets.
    pub fn members(&self) -> &Buffer<i32> {
        &self.members
    }
    pub fn active(&self) -> usize {
        self.active
    }
    pub fn widest(&self) -> usize {
        self.widest
    }
    pub fn groups(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Prove that one +1 update per selected invocation cannot wrap.
    pub fn check_increments(&self, counts: &Buffer<i32>) -> Result<()> {
        let d = self.offsets.device();
        counts.check(d, self.groups(), true, "group counters")?;
        if self.active == 0 {
            return Ok(());
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(gpu) = d.accelerator() {
            return accelerated::check_counts(gpu, self, counts);
        }
        for (&base, range) in counts.host().iter().zip(self.offsets.host().windows(2)) {
            if base > i32::MAX - (range[1] - range[0]) {
                return Err("group counter overflow".into());
            }
        }
        Ok(())
    }

    fn matches(&self, selector: &Option<Arc<()>>, n: usize, rows: usize, signed: bool) -> bool {
        if self.members.len() != n || self.signed != signed || self.groups() != rows {
            return false;
        }
        match (&self.selector, selector) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Buffer<i32> {
    /// Group the first n direct or selected row IDs. Negative keys can
    /// optionally denote excluded invocations. Out-of-range inputs fail
    /// before the reverse index becomes visible. Cache against both buffers.
    pub fn grouped_rows(
        &self,
        selector: Option<&Self>,
        n: usize,
        groups: usize,
        signed: bool,
    ) -> Result<Arc<GroupedRows>> {
        let d = self.device();
        crate::Device::check_target(d.target())?;
        if n >= i32::MAX as usize || groups >= i32::MAX as usize {
            return Err("scatter dimensions exceed int32".into());
        }
        let version = if let Some(rows) = selector {
            if std::ptr::eq(self, rows) {
                return Err("row selector cannot be its own destination map".into());
            }
            rows.validate_indices(d, n, self.len(), false)?;
            let mut stamp = rows.index_cache.lock().map_err(lock_error)?;
            if stamp.identity.is_none() {
                stamp.identity = Some(Arc::new(()));
            }
            stamp.identity.clone()
        } else {
            self.check(d, n, false, "scatter keys")?;
            None
        };
        {
            let cache = self.index_cache.lock().map_err(lock_error)?;
            if let Some(index) = &cache.grouped {
                if index.matches(&version, n, groups, signed) {
                    return Ok(index.clone());
                }
            }
        }
        let mut index = GroupedRows {
            selector: version,
            signed,
            // These leases stay live until the final index owner drops.
            // Only backing storage returns to the pool. Reinitialize the
            // inactive tail and offsets even for empty or all-masked maps.
            offsets: d.scratch(groups + 1, 0i32)?,
            members: d.scratch(n, 0i32)?,
            active: 0,
            widest: 0,
        };
        if n > 0 {
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            if let Some(gpu) = d.accelerator() {
                accelerated::build(gpu, self, selector, &mut index)?;
            } else {
                host_build(self, selector, &mut index)?;
            }
            #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
            host_build(self, selector, &mut index)?;
        }
        let result = Arc::new(index);
        self.index_cache.lock().map_err(lock_error)?.grouped = Some(result.clone());
        Ok(result)
    }
}

fn lock_error<T>(_: std::sync::PoisonError<T>) -> String {
    "scatter cache unavailable".into()
}
fn key(keys: &Buffer<i32>, selector: Option<&Buffer<i32>>, i: usize) -> i32 {
    let at = if let Some(rows) = selector {
        rows.host()[i] as usize
    } else {
        i
    };
    keys.host()[at]
}
fn host_build(
    keys: &Buffer<i32>,
    selector: Option<&Buffer<i32>>,
    index: &mut GroupedRows,
) -> Result<()> {
    let n = index.members.len();
    let groups = index.groups();
    let starts = index.offsets.host_mut();
    for i in 0..n {
        let row = key(keys, selector, i);
        if row < 0 && index.signed {
            continue;
        }
        if row as usize >= groups {
            return Err("scatter key out of bounds".into());
        }
        starts[row as usize + 1] += 1;
    }
    for row in 0..groups {
        index.widest = index.widest.max(starts[row + 1] as usize);
        starts[row + 1] += starts[row];
    }
    index.active = starts[groups] as usize;
    let mut cursor = starts[..groups].to_vec();
    let ids = index.members.host_mut();
    for i in 0..n {
        let row = key(keys, selector, i);
        if row >= 0 {
            let at = &mut cursor[row as usize];
            ids[*at as usize] = i as i32;
            *at += 1;
        }
    }
    Ok(())
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod accelerated {
    use super::GroupedRows;
    use crate::{
        accelerator::{count, Accelerator},
        Buffer, Result, LANES,
    };
    use cubecl::prelude::*;

    #[cube(launch)]
    fn overflow(counts: &[i32], offsets: &[i32], error: &mut [Atomic<i32>], n: u32) {
        let row = ABSOLUTE_POS;
        if row < n as usize {
            let size = offsets[row + 1usize] - offsets[row];
            if counts[row] > 2147483647i32 - size {
                error[0].fetch_max(1i32);
            }
        }
    }
    pub(super) fn check_counts(
        gpu: &Accelerator,
        index: &GroupedRows,
        counts: &Buffer<i32>,
    ) -> Result<()> {
        let d = counts.device();
        d.require(false, 3)?;
        let error = d.scratch(1, 0i32)?;
        overflow::launch(
            &gpu.client,
            count(index.groups()),
            CubeDim::new_1d(LANES),
            counts.arg(),
            index.offsets.arg(),
            error.arg(),
            index.groups() as u32,
        );
        d.submitted();
        if error.read()?[0] != 0 {
            return Err("group counter overflow".into());
        }
        Ok(())
    }

    #[cube(launch)]
    fn histogram(
        keys: &[i32],
        selector: &[i32],
        counts: &mut [Atomic<i32>],
        tickets: &mut [i32],
        report: &mut [Atomic<i32>],
        groups: i32,
        n: u32,
        #[comptime] indirect: bool,
        #[comptime] signed: bool,
    ) {
        let i = ABSOLUTE_POS;
        if i < n as usize {
            let mut at = i;
            if indirect {
                at = selector[i] as usize;
            }
            let row = keys[at];
            if row >= 0i32 && row < groups {
                let ticket = counts[row as usize].fetch_add(1i32);
                tickets[i] = ticket;
                report[0].fetch_max(ticket + 1i32);
            } else if row >= 0i32 || !signed {
                report[0].fetch_max(2147483647i32);
            }
        }
    }

    #[cube(launch)]
    fn bucket(
        keys: &[i32],
        selector: &[i32],
        starts: &[i32],
        tickets: &[i32],
        ids: &mut [i32],
        n: u32,
        #[comptime] indirect: bool,
    ) {
        let i = ABSOLUTE_POS;
        if i < n as usize {
            let mut at = i;
            if indirect {
                at = selector[i] as usize;
            }
            let row = keys[at];
            if row >= 0i32 {
                let pos = starts[row as usize] + tickets[i];
                ids[pos as usize] = i as i32;
            }
        }
    }

    // First rank groups of up to 32 IDs, then merge adjacent sorted runs
    // by binary search in the opposite half. No lane scans a whole hot bin.
    #[cube(launch)]
    fn rank_runs(
        keys: &[i32],
        selector: &[i32],
        starts: &[i32],
        ids: &[i32],
        out: &mut [i32],
        n: u32,
        width: u32,
        #[comptime] indirect: bool,
        #[comptime] first: bool,
    ) {
        let i = ABSOLUTE_POS;
        if i < n as usize {
            let id = ids[i];
            let mut at = id as usize;
            if indirect {
                at = selector[at] as usize;
            }
            let row = keys[at] as usize;
            let begin = starts[row] as u32;
            let end = starts[row + 1usize] as u32;
            let local = i as u32 - begin;
            let lane = local % width;
            let start = i as u32 - lane;
            let mut dest = start;
            if first {
                let limit = u32::min(start + width, end);
                for j in start..limit {
                    if ids[j as usize] < id {
                        dest += 1u32;
                    }
                }
            } else {
                let mut other = start + width;
                if (local / width) & 1u32 != 0u32 {
                    other = start - width;
                    dest = other;
                }
                let mut lo = other;
                let mut hi = u32::min(other + width, end);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2u32;
                    if ids[mid as usize] < id {
                        lo = mid + 1u32;
                    } else {
                        hi = mid;
                    }
                }
                dest += lane + lo - other;
            }
            out[dest as usize] = id;
        }
    }
    pub(super) fn build(
        gpu: &Accelerator,
        keys: &Buffer<i32>,
        selector: Option<&Buffer<i32>>,
        index: &mut GroupedRows,
    ) -> Result<()> {
        let d = keys.device();
        d.require(false, 5)?;
        let n = index.members.len();
        let group_count = index.groups();
        let lanes = CubeDim::new_1d(LANES);
        let indirect = selector.is_some();
        let rows = selector.unwrap_or(keys);
        let counts = d.scratch(group_count + 1, 0i32)?;
        let report = d.scratch(1, 0i32)?;
        let mut tickets = d.scratch(n, 0i32)?;
        histogram::launch(
            &gpu.client,
            count(n),
            lanes,
            keys.arg(),
            rows.arg(),
            counts.arg(),
            tickets.arg(),
            report.arg(),
            group_count as i32,
            n as u32,
            indirect,
            index.signed,
        );
        d.submitted();
        let max = report.read()?[0];
        if max == i32::MAX {
            return Err("scatter key out of bounds".into());
        }
        index.widest = max as usize;
        if max == 0 {
            return Ok(());
        }
        index.active = counts.exclusive_scan(&mut index.offsets, 0)? as usize;
        bucket::launch(
            &gpu.client,
            count(n),
            lanes,
            keys.arg(),
            rows.arg(),
            index.offsets.arg(),
            tickets.arg(),
            index.members.arg(),
            n as u32,
            indirect,
        );
        d.submitted();
        if max == 1 {
            return Ok(());
        }
        let mut width = 32;
        let mut first = true;
        while first || width < index.widest {
            rank_runs::launch(
                &gpu.client,
                count(index.active),
                lanes,
                keys.arg(),
                rows.arg(),
                index.offsets.arg(),
                index.members.arg(),
                tickets.arg(),
                index.active as u32,
                width as u32,
                indirect,
                first,
            );
            d.submitted();
            std::mem::swap(&mut tickets, &mut index.members);
            if !first {
                width *= 2;
            }
            first = false;
        }
        Ok(())
    }
}
