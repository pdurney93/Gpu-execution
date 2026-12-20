// SPDX-License-Identifier: AGPL-3.0-only
//! Conditional Vulkan dispatch counts. Compute every required true/false
//! grid before submitting either branch so a write to the condition during
//! a branch cannot affect which later commands in that branch execute.
use super::{Buffer, Device, Element, Result, Storage, Target};
use crate::accelerator::count;
use cubecl::prelude::*;
use std::{
    any::TypeId,
    collections::BTreeMap,
    sync::{atomic::Ordering::Relaxed, Arc},
};

pub(super) struct Grids(BTreeMap<usize, Buffer<u32>>);

#[cube(launch)]
fn prepare(predicate: &[u32], yes: &mut [u32], no: &mut [u32], x: u32, y: u32) {
    let on = predicate[0] != 0u32;
    if on {
        yes[0] = x;
        no[0] = 0u32;
    } else {
        yes[0] = 0u32;
        no[0] = x;
    }
    yes[1] = y;
    yes[2] = 1u32;
    no[1] = y;
    no[2] = 1u32;
}

impl Device {
    /// Produce two session aliases for invoking prevalidated, direct
    /// kernels with launch sizes in `sizes`. Only the dispatch grid is
    /// conditional. Buffer operations and host code are unconditional.
    #[doc(hidden)]
    pub fn indirect_branches<T: Element>(
        &self,
        test: &Buffer<T>,
        sizes: &[usize],
    ) -> Result<(Self, Self)> {
        if !matches!(
            self.target(),
            Target::Vulkan | Target::VulkanSoftware | Target::VulkanIndex(_) | Target::Arc
        ) || self.1.is_some()
        {
            return Err("indirect branches require a plain Vulkan session".into());
        }
        if TypeId::of::<T>() != TypeId::of::<u32>() && TypeId::of::<T>() != TypeId::of::<i32>() {
            return Err("expected an int32 or uint32 condition".into());
        }
        test.check(self, 1, true, "indirect predicate")?;
        self.require(false, 3)?;
        let gpu = self.accelerator().ok_or("no Vulkan accelerator")?;
        let mut yes = BTreeMap::new();
        let mut no = BTreeMap::new();
        for &n in sizes {
            if n == 0 || n > i32::MAX as usize {
                return Err("invalid indirect extent".into());
            }
            if yes.contains_key(&n) {
                continue;
            }
            let CubeCount::Static(x, y, 1) = count(n) else {
                return Err("invalid grid".into());
            };
            let take = self.scratch_empty(3)?;
            let skip = self.scratch_empty(3)?;
            // Signed and unsigned conditions share the same 32-bit
            // representation for the only comparison required here, !=0.
            prepare::launch(
                &gpu.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                test.arg(),
                take.arg(),
                skip.arg(),
                x,
                y,
            );
            self.0.metrics.dispatches.fetch_add(1, Relaxed);
            self.0.metrics.predicate_dispatches.fetch_add(1, Relaxed);
            yes.insert(n, take);
            no.insert(n, skip);
        }
        Ok((
            Self(self.0.clone(), Some(Arc::new(Grids(yes)))),
            Self(self.0.clone(), Some(Arc::new(Grids(no)))),
        ))
    }

    #[doc(hidden)]
    pub fn dispatch_count(&self, n: usize) -> Result<CubeCount> {
        if let Some(map) = &self.1 {
            let buffer = map.0.get(&n).ok_or("unprepared indirect launch size")?;
            let Storage::Gpu(grid) = &buffer.storage else {
                return Err("indirect grid must be device resident".into());
            };
            return Ok(CubeCount::Dynamic(grid.handle().binding()));
        }
        Ok(count(n))
    }
}
