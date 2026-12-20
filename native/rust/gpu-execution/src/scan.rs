// SPDX-License-Identifier: AGPL-3.0-only
//! Hierarchical INT32 scans and reservations. Each lane handles at most
//! 32 values. Inter-dispatch ordering replaces inter-group synchronization.
//! Validate the root total before publishing any externally visible writes.
use crate::{kernel, Buffer, Result};
const BLOCK: usize = 32;

#[kernel]
fn totals(i: usize, values: &[i32], sums: &mut [i32], mask: u32) {
    let mut acc = 0i32;
    for j in 0..32 {
        let at = i * 32usize + j as usize;
        if at < values.len() {
            let mut v = values[at];
            if mask != 0u32 && v != 0i32 {
                v = 1i32;
            }
            // A negative summary is a sticky error. Test before adding,
            // including on debug CPU builds with overflow checks enabled.
            if acc >= 0i32 {
                if v < 0i32 || v > 2147483647i32 - acc {
                    acc = -1i32;
                } else {
                    acc += v;
                }
            }
        }
    }
    sums[i] = acc;
}

#[kernel]
fn expand(i: usize, values: &[i32], parents: &[i32], out: &mut [i32]) {
    let mut acc = parents[i];
    for j in 0..32 {
        let at = i * 32usize + j as usize;
        if at < values.len() {
            out[at] = acc;
            acc += values[at];
        }
    }
}

fn root(sum: i32, base: i32) -> Result<i32> {
    if base < 0 || sum < 0 {
        return Err("negative count or int32 scan overflow".into());
    }
    base.checked_add(sum)
        .ok_or("int32 reservation overflow".into())
}

fn summaries(input: &Buffer<i32>, mask: bool) -> Result<Buffer<i32>> {
    let d = input.device();
    let groups = input.len().div_ceil(BLOCK);
    let mut result = d.scratch_empty(groups)?;
    totals(d, groups, input, &mut result, u32::from(mask))?;
    Ok(result)
}

fn offsets(input: &Buffer<i32>, base: i32, mask: bool) -> Result<(Buffer<i32>, i32)> {
    let sums = summaries(input, mask)?;
    let d = input.device();
    if sums.len() == 1 {
        let end = root(sums.read()?[0], base)?;
        return Ok((d.scratch(1, base)?, end));
    }
    let mut starts = d.scratch_empty(sums.len())?;
    let end = sums.exclusive_scan(&mut starts, base)?;
    Ok((starts, end))
}

impl Buffer<i32> {
    /// Write base plus the exclusive prefix of non-negative counts.
    /// Return the exclusive end. A negative count or overflow leaves out intact.
    pub fn exclusive_scan(&self, out: &mut Self, base: i32) -> Result<i32> {
        out.check(self.device(), self.len(), true, "scan output")?;
        if self.is_empty() {
            return root(0, base);
        }
        let (starts, end) = offsets(self, base, false)?;
        expand(self.device(), starts.len(), self, &starts, out)?;
        Ok(end)
    }

    /// Append selected indices in ascending order, leaving the rest of out
    /// untouched. Any nonzero flag selects one index. Return the new count.
    pub fn compact_indices(&self, out: &mut Self, base: i32) -> Result<i32> {
        out.check(self.device(), 0, false, "compact output")?;
        if base < 0 || base as usize > out.len() {
            return Err("invalid initial compact count".into());
        }
        if self.is_empty() {
            return Ok(base);
        }
        let (starts, end) = offsets(self, base, true)?;
        if end as usize > out.len() {
            return Err("compact output capacity exceeded".into());
        }
        if end == base {
            return Ok(end);
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(gpu) = self.device().accelerator() {
            self.device().require(false, 3)?;
            out.invalidate();
            accelerated::place(gpu, self, &starts, out);
            self.device().submitted();
            return Ok(end);
        }
        let _ = starts;
        let mut next = base as usize;
        let dst = out.host_mut();
        for (i, &flag) in self.host().iter().enumerate() {
            if flag != 0 {
                dst[next] = i as i32;
                next += 1;
            }
        }
        Ok(end)
    }

    /// Atomically reserve a non-negative number of slots per input.
    /// Each prior value names a disjoint interval of the requested length.
    /// Accelerator scheduling is unspecified. Use exclusive_scan for stability.
    pub fn reserve_add(&self, counter: &mut Self, prior: &mut Self, limit: i32) -> Result<()> {
        let d = self.device();
        counter.check(d, 1, true, "reservation counter")?;
        prior.check(d, self.len(), true, "reservation prior values")?;
        let base = counter.read()?[0];
        if base < 0 || base > limit {
            return Err("invalid initial reservation count".into());
        }
        if self.is_empty() {
            return Ok(());
        }
        let mut level = summaries(self, false)?;
        while level.len() > 1 {
            level = summaries(&level, false)?;
        }
        if root(level.read()?[0], base)? > limit {
            return Err("reservation capacity exceeded".into());
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(gpu) = d.accelerator() {
            d.require(false, 3)?;
            counter.invalidate();
            prior.invalidate();
            accelerated::reserve(gpu, self, counter, prior);
            d.submitted();
            return Ok(());
        }
        let count = &mut counter.host_mut()[0];
        for (slot, &size) in prior.host_mut().iter_mut().zip(self.host()) {
            *slot = *count;
            *count += size;
        }
        Ok(())
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod accelerated {
    use crate::{
        accelerator::{count, Accelerator},
        Buffer, LANES,
    };
    use cubecl::prelude::*;

    // CubeCL evaluates both operands of a Boolean AND. Guard the tail load.
    #[allow(clippy::collapsible_if)]
    #[cube(launch)]
    fn compact(flags: &[i32], starts: &[i32], out: &mut [i32], n: u32) {
        let i = ABSOLUTE_POS;
        if i < starts.len() {
            let mut next = starts[i];
            for j in 0..32 {
                let at = i * 32usize + j as usize;
                if at < n as usize {
                    if flags[at] != 0i32 {
                        out[next as usize] = at as i32;
                        next += 1i32;
                    }
                }
            }
        }
    }
    pub(super) fn place(
        gpu: &Accelerator,
        input: &Buffer<i32>,
        starts: &Buffer<i32>,
        out: &Buffer<i32>,
    ) {
        compact::launch(
            &gpu.client,
            count(starts.len()),
            CubeDim::new_1d(LANES),
            input.arg(),
            starts.arg(),
            out.arg(),
            input.len() as u32,
        );
    }

    #[cube(launch)]
    fn claim(sizes: &[i32], counter: &mut [Atomic<i32>], prior: &mut [i32], n: u32) {
        let i = ABSOLUTE_POS;
        if i < n as usize {
            prior[i] = counter[0].fetch_add(sizes[i]);
        }
    }
    pub(super) fn reserve(
        gpu: &Accelerator,
        input: &Buffer<i32>,
        counter: &Buffer<i32>,
        prior: &Buffer<i32>,
    ) {
        claim::launch(
            &gpu.client,
            count(input.len()),
            CubeDim::new_1d(LANES),
            input.arg(),
            counter.arg(),
            prior.arg(),
            input.len() as u32,
        );
    }
}
