// SPDX-License-Identifier: AGPL-3.0-only
//! Prepare every grid from one predicate snapshot before either branch.
//! Subsequent writes to the condition cannot change the remaining commands.
use super::{Buffer, Device, Element, Result, Storage, Target};
use crate::{accelerator::count, memory::Resident, LANES};
use cubecl::prelude::*;
use std::{
    any::TypeId,
    collections::BTreeMap,
    sync::{atomic::Ordering::Relaxed, Arc},
};

pub(super) struct Grids {
    offsets: Arc<BTreeMap<usize, u64>>,
    words: Buffer<u32>,
}

#[cube]
fn write_grid(on: bool, yes: &mut [u32], no: &mut [u32], base: usize, x: u32, y: u32) {
    if on {
        yes[base] = x;
        no[base] = 0u32;
    } else {
        yes[base] = 0u32;
        no[base] = x;
    }
    yes[base + 1usize] = y;
    yes[base + 2usize] = 1u32;
    no[base + 1usize] = y;
    no[base + 2usize] = 1u32;
}

#[cube(launch)]
fn prepare(predicate: &[u32], yes: &mut [u32], no: &mut [u32], x: u32, y: u32) {
    write_grid(predicate[0] != 0u32, yes, no, 0usize, x, y);
}

#[cube(launch)]
fn prepare_many(predicate: &[u32], yes: &mut [u32], no: &mut [u32], shapes: &[u32]) {
    let i = ABSOLUTE_POS;
    if i < shapes.len() / 2usize {
        write_grid(
            predicate[0] != 0u32,
            yes,
            no,
            3usize * i,
            shapes[i * 2usize],
            shapes[i * 2usize + 1usize],
        );
    }
}

enum Shapes {
    One(u32, u32),
    Many(Resident<u32>),
}

/// Resident Vulkan indirect grids. Each update refreshes both arms on
/// the original session. Finish submitting them before the next update,
/// including commands submitted through clones of the returned devices.
pub struct IndirectPlan {
    yes: Device,
    no: Device,
    shapes: Shapes,
}
impl IndirectPlan {
    #[cfg(feature = "vulkan")]
    pub(crate) fn count(&self, n: usize) -> Result<CubeCount> {
        self.yes.dispatch_count(n)
    }

    pub fn update<T: Element>(&mut self, test: &Buffer<T>) -> Result<(&Device, &Device)> {
        self.encode(test)?;
        self.yes.0.metrics.dispatches.fetch_add(1, Relaxed);
        self.yes
            .0
            .metrics
            .predicate_dispatches
            .fetch_add(1, Relaxed);
        Ok((&self.yes, &self.no))
    }

    // Recording this launch does not run it. Count the dispatch only when
    // the recording is submitted, just like its dependent indirect grids.
    pub(crate) fn encode<T: Element>(&mut self, test: &Buffer<T>) -> Result<()> {
        if TypeId::of::<T>() != TypeId::of::<u32>() && TypeId::of::<T>() != TypeId::of::<i32>() {
            return Err("expected an int32 or uint32 condition".into());
        }
        test.check(&self.yes, 1, true, "indirect predicate")?;
        let gpu = self.yes.accelerator().ok_or("no Vulkan accelerator")?;
        // These buffers are exclusively allocated by indirect_plan. The
        // shared 32-bit representation also handles a negative i32 flag.
        let take = self.yes.1.as_ref().unwrap().words.arg();
        let skip = self.no.1.as_ref().unwrap().words.arg();
        match &self.shapes {
            Shapes::One(x, y) => prepare::launch(
                &gpu.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                test.arg(),
                take,
                skip,
                *x,
                *y,
            ),
            Shapes::Many(values) => prepare_many::launch(
                &gpu.client,
                count(values.len() / 2),
                CubeDim::new_1d(LANES),
                test.arg(),
                take,
                skip,
                values.arg(),
            ),
        }
        Ok(())
    }
}

impl Device {
    /// Allocate reusable indirect counts for direct, prevalidated kernels.
    /// Buffer operations and host code remain unconditional.
    pub fn indirect_plan(&self, sizes: &[usize]) -> Result<IndirectPlan> {
        if !matches!(
            self.target(),
            Target::VulkanSoftware | Target::Vulkan | Target::VulkanIndex(_) | Target::Arc
        ) || self.1.is_some()
        {
            return Err("indirect branches require a plain Vulkan session".into());
        }
        let mut offsets = BTreeMap::new();
        let mut values = Vec::new();
        for &n in sizes {
            if n == 0 || n > i32::MAX as usize {
                return Err("invalid indirect extent".into());
            }
            if offsets.contains_key(&n) {
                continue;
            }
            let CubeCount::Static(x, y, 1) = count(n) else {
                return Err("invalid grid".into());
            };
            let index = offsets.len();
            if index >= i32::MAX as usize / 3 {
                return Err("too many indirect grids".into());
            }
            offsets.insert(n, index as u64 * 12);
            values.extend([x, y]);
        }
        let shapes = match values.as_slice() {
            [] => return Err("expected at least one indirect extent".into()),
            [x, y] => {
                self.require(false, 3)?;
                Shapes::One(*x, *y)
            }
            _ => {
                self.require(false, 4)?;
                Shapes::Many(self.resident(&values)?)
            }
        };
        let offsets = Arc::new(offsets);
        Ok(IndirectPlan {
            yes: self.with_grids(&offsets)?,
            no: self.with_grids(&offsets)?,
            shapes,
        })
    }
    fn with_grids(&self, offsets: &Arc<BTreeMap<usize, u64>>) -> Result<Self> {
        let grids = Grids {
            words: self.scratch_empty(3 * offsets.len())?,
            offsets: offsets.clone(),
        };
        Ok(Self(self.0.clone(), Some(Arc::new(grids))))
    }
    #[doc(hidden)]
    pub fn indirect_branches<T: Element>(
        &self,
        test: &Buffer<T>,
        sizes: &[usize],
    ) -> Result<(Self, Self)> {
        let mut plan = self.indirect_plan(sizes)?;
        plan.update(test)?;
        Ok((plan.yes, plan.no))
    }
    #[doc(hidden)]
    pub fn dispatch_count(&self, n: usize) -> Result<CubeCount> {
        if let Some(grids) = &self.1 {
            let &offset = grids
                .offsets
                .get(&n)
                .ok_or("unprepared indirect launch size")?;
            let Storage::Gpu(grid) = &grids.words.storage else {
                return Err("indirect grid must be device resident".into());
            };
            // Exactly three u32 words per dispatch. The offset comes from
            // this allocation's immutable set of validated extents.
            let end = grids.words.len() as u64 * 4 - offset - 12;
            return Ok(CubeCount::Dynamic(
                grid.handle().offset_start(offset).offset_end(end).binding(),
            ));
        }
        Ok(count(n))
    }
}
