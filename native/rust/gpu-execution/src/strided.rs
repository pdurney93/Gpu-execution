// SPDX-License-Identifier: AGPL-3.0-only
//! Checked gather and scatter of a rectangular view. All offsets and
//! strides in the public constructor are in records, including for vectors.
use super::{Buffer, Element, Result, Storage};
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct StridedLayout {
    pub(crate) offset: usize,
    pub(crate) lanes: usize,
    pub(crate) dims: [usize; 3],
    pub(crate) steps: [usize; 3],
    pub(crate) count: usize,
    end: usize,
}
impl StridedLayout {
    pub fn new(shape: &[usize], strides: &[usize], start: usize, lanes: usize) -> Result<Self> {
        let offset = start.checked_mul(lanes).ok_or("view start overflow")?;
        Self::at_scalar_offset(shape, strides, offset, lanes)
    }

    /// Record strides with a scalar start allow a vector view of a slice
    /// beginning partway through the backing array's first record.
    pub fn at_scalar_offset(
        shape: &[usize],
        strides: &[usize],
        offset: usize,
        lanes: usize,
    ) -> Result<Self> {
        if shape.len() != strides.len()
            || !(1..=3).contains(&shape.len())
            || !(1..=execution_ir::MAX_RECORD_WIDTH).contains(&lanes)
        {
            return Err("invalid view rank, strides or record width".into());
        }
        let mut dims = [1; 3];
        let mut steps = [0; 3];
        let mut count = lanes;
        let mut order = [(0, 1); 3];
        for (axis, (&dim, &stride)) in shape.iter().zip(strides).enumerate() {
            count = count.checked_mul(dim).ok_or("view size overflow")?;
            let step = stride.checked_mul(lanes).ok_or("view stride overflow")?;
            if dim > i32::MAX as usize || step > u32::MAX as usize {
                return Err("view index exceeds device range".into());
            }
            dims[axis] = dim;
            steps[axis] = step;
            order[axis] = (step, dim);
        }
        let mut span = 0;
        if count != 0 {
            // Increasing stride must always jump over the entire group
            // covered by smaller strides. This proves scatter injectivity.
            order.sort_unstable();
            span = lanes;
            for (step, dim) in order {
                if dim < 2 {
                    continue;
                }
                if step < span {
                    return Err("overlapping view elements".into());
                }
                let distance = (dim - 1).checked_mul(step).ok_or("view extent overflow")?;
                span = span.checked_add(distance).ok_or("view extent overflow")?;
            }
        }
        let end = offset.checked_add(span).ok_or("view address overflow")?;
        if end > u32::MAX as usize {
            return Err("view exceeds device addressing".into());
        }
        Ok(Self {
            offset,
            lanes,
            dims,
            steps,
            count,
            end,
        })
    }
    fn index(&self, i: usize) -> usize {
        let mut item = i / self.lanes;
        let mut addr = self.offset + i % self.lanes;
        for axis in (0..3).rev() {
            addr += item % self.dims[axis] * self.steps[axis];
            item /= self.dims[axis];
        }
        addr
    }
}
impl<T: Element> Buffer<T> {
    /// Copy a rectangular region from or into a contiguous staging buffer.
    /// On accelerators this is one kernel, including for unaligned windows.
    pub fn copy_strided(
        &mut self,
        source: &Self,
        layout: StridedLayout,
        scatter: bool,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.owner.0, &source.owner.0) {
            return Err("different device sessions".into());
        }
        if layout.count == 0 {
            return Ok(());
        }
        let (packed, strided) = if scatter {
            (source.len, self.len)
        } else {
            (self.len, source.len)
        };
        if layout.count != packed || layout.end > strided {
            return Err("strided copy exceeds a buffer".into());
        }
        self.invalidate();
        match (&mut self.storage, &source.storage) {
            (Storage::Cpu(dst), Storage::Cpu(src)) => {
                if scatter {
                    for (i, &v) in src.iter().enumerate() {
                        dst[layout.index(i)] = v;
                    }
                } else {
                    for (i, v) in dst.iter_mut().enumerate() {
                        *v = src[layout.index(i)];
                    }
                }
            }
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            (Storage::Gpu(dst), Storage::Gpu(src)) => {
                use std::sync::atomic::Ordering::Relaxed;
                self.owner.require(false, 2)?;
                T::dispatch_strided(
                    self.owner.accelerator().unwrap(),
                    dst.arg(),
                    src.arg(),
                    layout,
                    scatter,
                );
                let stats = &self.owner.0.metrics;
                stats.dispatches.fetch_add(1, Relaxed);
                stats.d2d_count.fetch_add(1, Relaxed);
                stats
                    .d2d_bytes
                    .fetch_add(layout.count * size_of::<T>(), Relaxed);
            }
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            _ => unreachable!(),
        }
        Ok(())
    }
}
