// SPDX-License-Identifier: AGPL-3.0-only
//! Typed device primitives. A scratch lease never shares its storage with
//! a live buffer. Only the underlying storage is cached, never a Device Arc.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod resident;
use super::{Buffer, Device, Element, Result, Storage};
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub(crate) use resident::Resident;
use std::{
    any::Any,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
};

macro_rules! counters {
    ($($field:ident),*) => {
        /// Logical buffer bytes, excluding driver internals, JIT memory and scalar bindings.
        #[derive(Debug,Clone,Copy,Default,PartialEq,Eq)]
        #[cfg_attr(feature="vulkan",derive(serde::Serialize))]
        pub struct DeviceStats { $(pub $field:usize,)* }
        #[derive(Default)]
        pub(super) struct Counters { $(pub(super) $field:AtomicUsize,)* }
        impl Device {
            pub fn stats(&self)->DeviceStats {
                DeviceStats { $($field:self.0.metrics.$field.load(Relaxed),)* }
            }
        }
    };
}
counters!(
    allocations,
    allocated_bytes,
    peak_bytes,
    scratch_hits,
    h2d_count,
    h2d_bytes,
    d2h_count,
    d2h_bytes,
    paired_readbacks,
    d2d_count,
    d2d_bytes,
    dispatches,
    validation_dispatches,
    indirect_submissions,
    predicate_dispatches,
    replay_hits,
    replay_misses,
    replay_evictions,
    replay_unsupported_binding,
    replay_dynamic_access,
    replay_scatter_fallback,
    resident_hits,
    resident_misses,
    parameter_lookup_ns,
    parameter_upload_ns,
    proof_lookup_ns,
    checked_shader_ns,
    graph_record_ns,
    graph_submit_ns,
    graph_binding_ns,
    synchronizations
);

thread_local! {
    static TIMING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Device {
    /// Enable host-side timers on the calling thread. These intervals
    /// include any blocking inside the measured call. No extra waits.
    pub fn time_execution(enabled: bool) {
        TIMING.set(enabled);
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub(crate) struct Timer<'a>(&'a AtomicUsize, std::time::Instant);

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
impl Drop for Timer<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.elapsed().as_nanos() as usize, Relaxed);
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub(crate) fn time_host(counter: &AtomicUsize) -> Option<Timer<'_>> {
    if TIMING.get() {
        Some(Timer(counter, std::time::Instant::now()))
    } else {
        None
    }
}

pub(super) struct Limits {
    bytes: Result<usize>,
    pub(super) window: Result<usize>,
}

impl Limits {
    pub(super) fn read() -> Self {
        fn mib(name: &str) -> Result<usize> {
            let Some(value) = std::env::var_os(name) else {
                return Ok(usize::MAX);
            };
            value
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .and_then(|n| n.checked_mul(1 << 20))
                .filter(|&n| n != 0)
                .ok_or_else(|| format!("{name} must be a positive number of MiB"))
        }
        Self {
            bytes: mib("GPU_EXECUTION_MEMORY_MIB"),
            window: mib("GPU_EXECUTION_WINDOW_MIB"),
        }
    }
}

// Covers both a fallible host allocation and an unwinding driver allocation.
struct Reservation<'a>(&'a Counters, usize);
impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.0.allocated_bytes.fetch_sub(self.1, Relaxed);
    }
}

impl Counters {
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    pub(super) fn upload(&self, bytes: usize) {
        self.h2d_count.fetch_add(1, Relaxed);
        self.h2d_bytes.fetch_add(bytes, Relaxed);
    }
}

struct Entry {
    bytes: usize,
    storage: Box<dyn Any + Send + Sync>,
}
pub(super) struct Pool {
    cached: Vec<Entry>,
    total: usize,
    bytes: usize,
    entries: usize,
}
/// A batched queue solve can interleave over 170 immutable images,
/// shape tables and workspaces. The byte limit remains independent.
pub const DEFAULT_SCRATCH_ENTRIES: usize = 256;

impl Default for Pool {
    fn default() -> Self {
        Self {
            cached: Vec::new(),
            total: 0,
            bytes: 256 * 1024 * 1024,
            entries: DEFAULT_SCRATCH_ENTRIES,
        }
    }
}
impl Pool {
    fn admit(&mut self, bytes: usize, counters: &Counters) -> bool {
        if self.entries == 0 || bytes == 0 || bytes > self.bytes {
            return false;
        }
        self.evict_to(self.bytes - bytes, self.entries - 1, counters);
        true
    }
    // Releasing a large lease should not flush every small resident
    // table before reaching the next workspace. Prefer the oldest
    // entry that covers the shortfall, or the largest if none can.
    fn victim(&self, shortfall: usize) -> usize {
        let mut largest = 0;
        for (index, entry) in self.cached.iter().enumerate() {
            if entry.bytes >= shortfall {
                return index;
            }
            if entry.bytes > self.cached[largest].bytes {
                largest = index;
            }
        }
        largest
    }
    fn evict_to(&mut self, bytes: usize, entries: usize, counters: &Counters) {
        let before = self.total;
        while self.total > bytes || self.cached.len() > entries {
            let index = if self.cached.len() > entries {
                0
            } else {
                self.victim(self.total - bytes)
            };
            self.total -= self.cached.remove(index).bytes;
        }
        if self.total < before {
            counters
                .allocated_bytes
                .fetch_sub(before - self.total, Relaxed);
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchStats {
    pub limit_bytes: usize,
    pub limit_entries: usize,
    pub cached_bytes: usize,
    pub cached_entries: usize,
}
fn unavailable<T>(_: std::sync::PoisonError<T>) -> String {
    "scratch pool unavailable".into()
}

fn host_storage<T: Element>(len: usize) -> Result<Storage<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|e| e.to_string())?;
    values.resize(len, T::default());
    Ok(Storage::Cpu(values))
}

impl Device {
    /// Change the session's scratch retention limits. Live buffers keep
    /// their leases. A zero limit disables caching and evicts idle buffers.
    pub fn configure_scratch(&self, bytes: usize, entries: usize) -> Result<()> {
        let mut pool = self.0.pool.lock().map_err(unavailable)?;
        pool.bytes = bytes;
        pool.entries = entries;
        pool.evict_to(bytes, entries, &self.0.metrics);
        Ok(())
    }
    pub fn scratch_stats(&self) -> Result<ScratchStats> {
        let pool = self.0.pool.lock().map_err(unavailable)?;
        Ok(ScratchStats {
            limit_bytes: pool.bytes,
            limit_entries: pool.entries,
            cached_bytes: pool.total,
            cached_entries: pool.cached.len(),
        })
    }
    /// Allocate ordinary transfer storage without selecting a CPU execution
    /// device. Session checks still reject dispatch and numerical operations.
    pub fn host_staging<T: Element>(len: usize) -> Result<Buffer<T>> {
        if len > u32::MAX as usize / size_of::<T>() {
            return Err("staging buffer exceeds 32-bit byte addressing".into());
        }
        Self::cpu().allocate(len, || host_storage(len))
    }

    /// Allocate without a host upload. CPU storage is safely default-initialized.
    /// Overwrite all elements before reading device storage.
    pub fn empty<T: Element>(&self, len: usize) -> Result<Buffer<T>> {
        self.validate_len::<T>(len)?;
        self.allocate(len, || {
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            if let Some(gpu) = self.accelerator() {
                return Ok(Storage::Gpu(super::accelerator::RawBuffer::new(
                    &gpu.client,
                    len.max(1),
                )));
            }
            host_storage(len)
        })
    }

    pub(super) fn allocate<T: Element>(
        &self,
        len: usize,
        make: impl FnOnce() -> Result<Storage<T>>,
    ) -> Result<Buffer<T>> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or("allocation size overflow")?;
        let limit = *self.0.limits.bytes.as_ref().map_err(Clone::clone)?;
        let metrics = &self.0.metrics;
        let pending = &metrics.allocated_bytes;
        let mut old = pending.load(Relaxed);
        let current = loop {
            let next = old
                .checked_add(bytes)
                .ok_or("session allocation overflow")?;
            if next > limit {
                let mut pool = self.0.pool.lock().map_err(unavailable)?;
                old = pending.load(Relaxed);
                let needed = old.saturating_add(bytes).saturating_sub(limit);
                if needed > pool.total {
                    return Err(format!("GPU_EXECUTION_MEMORY_MIB budget exceeded: {bytes} requested, {} live, {limit} limit",old-pool.total));
                }
                let keep = pool.total - needed;
                pool.evict_to(keep, usize::MAX, metrics);
                old = pending.load(Relaxed);
                continue;
            }
            match pending.compare_exchange_weak(old, next, Relaxed, Relaxed) {
                Ok(_) => break next,
                Err(latest) => old = latest,
            }
        };
        let reservation = Reservation(metrics, bytes);
        let storage = make()?;
        std::mem::forget(reservation);
        metrics.allocations.fetch_add(1, Relaxed);
        metrics.peak_bytes.fetch_max(current, Relaxed);
        Ok(Buffer {
            owner: self.clone(),
            len,
            storage,
            recycle: false,
            index_cache: Default::default(),
            shape: Vec::new(),
        })
    }
    /// Exact-sized, bounded scratch reuse. The caller must write the full range.
    #[doc(hidden)]
    pub fn scratch_empty<T: Element>(&self, len: usize) -> Result<Buffer<T>> {
        self.validate_len::<T>(len)?;
        let bytes = len * size_of::<T>();
        if let Ok(mut pool) = self.0.pool.lock() {
            for i in (0..pool.cached.len()).rev() {
                if pool.cached[i].bytes == bytes && pool.cached[i].storage.is::<Storage<T>>() {
                    let entry = pool.cached.remove(i);
                    pool.total -= bytes;
                    self.0.metrics.scratch_hits.fetch_add(1, Relaxed);
                    let Ok(storage) = entry.storage.downcast::<Storage<T>>() else {
                        unreachable!()
                    };
                    return Ok(Buffer {
                        owner: self.clone(),
                        len,
                        storage: *storage,
                        recycle: true,
                        index_cache: Default::default(),
                        shape: Vec::new(),
                    });
                }
            }
        }
        let mut buffer = self.empty(len)?;
        buffer.recycle = true;
        Ok(buffer)
    }
    pub fn scratch<T: Element>(&self, len: usize, initial: T) -> Result<Buffer<T>> {
        let mut buffer = self.scratch_empty(len)?;
        buffer.fill(initial)?;
        Ok(buffer)
    }
    pub fn trim_scratch(&self) {
        if let Ok(mut pool) = self.0.pool.lock() {
            pool.cached.clear();
            self.0
                .metrics
                .allocated_bytes
                .fetch_sub(pool.total, Relaxed);
            pool.total = 0;
        }
    }
}

#[cfg(feature = "views")]
impl<T: Element + bytemuck::Pod> Buffer<T> {
    /// Reinterpret the entire allocation, consuming the old typed handle.
    /// Device bytes stay resident and ordered on the original stream.
    /// CPU vectors can have incompatible alignments, so copy their bytes
    /// into a correctly aligned vector. Return ownership on validation error.
    pub fn reinterpret<U: Element + bytemuck::Pod>(
        mut self,
    ) -> std::result::Result<Buffer<U>, Box<(Self, String)>> {
        let bytes = self.len * size_of::<T>();
        if size_of::<U>() == 0 || size_of::<T>() == 0 || !bytes.is_multiple_of(size_of::<U>()) {
            return Err(Box::new((
                self,
                "view size must divide the buffer byte length".into(),
            )));
        }
        let len = bytes / size_of::<U>();
        if let Err(error) = self.owner.validate_len::<U>(len) {
            return Err(Box::new((self, error)));
        }
        match std::mem::replace(&mut self.storage, Storage::Cpu(Vec::new())) {
            Storage::Cpu(values) => {
                let mut v = Vec::new();
                if let Err(e) = v.try_reserve_exact(len) {
                    self.storage = Storage::Cpu(values);
                    return Err(Box::new((self, e.to_string())));
                }
                v.resize(len, U::zeroed());
                bytemuck::cast_slice_mut::<U, u8>(&mut v)
                    .copy_from_slice(bytemuck::cast_slice(&values));
                self.len = 0;
                Ok(Buffer {
                    owner: self.owner.clone(),
                    len,
                    storage: Storage::Cpu(v),
                    recycle: self.recycle,
                    index_cache: Default::default(),
                    shape: Vec::new(),
                })
            }
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            Storage::Gpu(raw) => {
                // Zero logical length uses a nonempty, typed binding.
                let next = if len == 0 {
                    super::accelerator::RawBuffer::new(&self.owner.accelerator().unwrap().client, 1)
                } else {
                    raw.retype(len)
                };
                // Allocation and pool accounting belong to the new owner.
                self.len = 0;
                Ok(Buffer {
                    owner: self.owner.clone(),
                    len,
                    storage: Storage::Gpu(next),
                    recycle: self.recycle,
                    shape: Vec::new(),
                    index_cache: Default::default(),
                })
            }
        }
    }
}

impl<T: Element> Drop for Buffer<T> {
    fn drop(&mut self) {
        let bytes = self.len * size_of::<T>();
        if self.recycle && bytes > 0 {
            if let Ok(mut pool) = self.owner.0.pool.lock() {
                if pool.admit(bytes, &self.owner.0.metrics) {
                    let old = std::mem::replace(&mut self.storage, Storage::Cpu(Vec::new()));
                    pool.cached.push(Entry {
                        bytes,
                        storage: Box::new(old),
                    });
                    pool.total += bytes;
                    return;
                }
            }
        }
        self.owner
            .0
            .metrics
            .allocated_bytes
            .fetch_sub(bytes, Relaxed);
    }
}

impl<T: Element> Buffer<T> {
    pub fn fill(&mut self, value: T) -> Result<()> {
        Device::check_target(self.owner.target())?;
        if self.is_empty() {
            return Ok(());
        }
        self.invalidate();
        match &mut self.storage {
            Storage::Cpu(v) => v.fill(value),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            Storage::Gpu(raw) => {
                T::dispatch_fill(
                    self.owner.accelerator().unwrap(),
                    raw.arg(),
                    value,
                    self.len,
                );
                self.owner.0.metrics.dispatches.fetch_add(1, Relaxed);
            }
        }
        // Remember the complete value of a one-element index buffer.
        // Other writes discard this proof via invalidate(). A fill always
        // issues the write, even when restoring a previous mode.
        if self.len == 1 {
            if let Ok(cache) = self.index_cache.get_mut() {
                cache.filled = (&value as &dyn Any).downcast_ref::<i32>().copied();
            }
        }
        Ok(())
    }
    /// A temporary copy with the same shape, for transactional launches.
    #[doc(hidden)]
    pub fn scratch_copy(&self) -> Result<Self> {
        let mut staged = self.device().scratch_empty(self.len)?;
        staged.shape.clone_from(&self.shape);
        staged.copy_from(self, 0, 0, self.len)?;
        Ok(staged)
    }
    /// Same-session copy. Out-of-range requests fail before dispatch.
    pub fn copy_from(
        &mut self,
        src: &Self,
        dst_offset: usize,
        src_offset: usize,
        count: usize,
    ) -> Result<()> {
        self.copy_same_layout(src, dst_offset, src_offset, count, <[T]>::copy_from_slice)
    }

    // Only called for identical types or i32/u32 bit patterns. The
    // resident copy shader sees equal strides and alignment. No
    // floating-point conversion or reinterpretation of host references.
    pub(crate) fn copy_same_layout<U: Element>(
        &mut self,
        src: &Buffer<U>,
        dst_offset: usize,
        src_offset: usize,
        count: usize,
        host_copy: impl FnOnce(&mut [T], &[U]),
    ) -> Result<()> {
        const {
            assert!(size_of::<T>() == size_of::<U>() && align_of::<T>() == align_of::<U>());
        }
        Device::check_target(self.owner.target())?;
        if !Arc::ptr_eq(&self.owner.0, &src.owner.0) {
            return Err("different device sessions".into());
        }
        if count > self.len
            || count > src.len
            || dst_offset > self.len - count
            || src_offset > src.len - count
        {
            return Err("copy range exceeds buffer".into());
        }
        if count == 0 {
            return Ok(());
        }
        self.invalidate();
        match (&mut self.storage, &src.storage) {
            (Storage::Cpu(d), Storage::Cpu(s)) => host_copy(
                &mut d[dst_offset..dst_offset + count],
                &s[src_offset..src_offset + count],
            ),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            (Storage::Gpu(d), Storage::Gpu(s)) => {
                T::dispatch_copy(
                    self.owner.accelerator().unwrap(),
                    d.arg(),
                    s.arg(),
                    dst_offset,
                    src_offset,
                    count,
                );
                let stats = &self.owner.0.metrics;
                stats.dispatches.fetch_add(1, Relaxed);
                stats.d2d_count.fetch_add(1, Relaxed);
                stats.d2d_bytes.fetch_add(count * size_of::<T>(), Relaxed);
            }
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            _ => unreachable!(),
        }
        Ok(())
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod accelerated {
    use super::super::{
        accelerator::{count, Accelerator},
        LANES,
    };
    use crate::StridedLayout;
    use cubecl::prelude::*;
    #[cube(launch)]
    fn permute<T: Numeric>(
        dst: &mut [T],
        src: &[T],
        n: u32,
        offset: u32,
        lanes: u32,
        mid: u32,
        inner: u32,
        stride0: u32,
        stride1: u32,
        stride2: u32,
        #[comptime] scatter: bool,
    ) {
        let i = ABSOLUTE_POS;
        if i < n as usize {
            let item = (i as u32) / lanes;
            let addr = offset
                + (i as u32) % lanes
                + item % inner * stride2
                + item / inner % mid * stride1
                + item / inner / mid * stride0;
            if scatter {
                dst[addr as usize] = src[i];
            } else {
                dst[i] = src[addr as usize];
            }
        }
    }
    #[doc(hidden)]
    pub trait Ops: Copy + Send + Sync + 'static {
        fn dispatch_strided(
            gpu: &Accelerator,
            dst: BufferArg,
            src: BufferArg,
            layout: StridedLayout,
            scatter: bool,
        );
        fn dispatch_fill(gpu: &Accelerator, dst: BufferArg, value: Self, len: usize);
        fn dispatch_copy(
            gpu: &Accelerator,
            dst: BufferArg,
            src: BufferArg,
            d: usize,
            s: usize,
            len: usize,
        );
    }
    macro_rules! device_ops {
        ($ty:ident,$fill:ident,$copy:ident) => {
            #[cube(launch)]
            fn $fill(output: &mut [$ty], value: $ty) {
                let i = ABSOLUTE_POS;
                if i < output.len() {
                    output[i] = value;
                }
            }
            #[cube(launch)]
            fn $copy(output: &mut [$ty], input: &[$ty], d: u32, s: u32, n: u32) {
                let i = ABSOLUTE_POS;
                if i < n as usize {
                    output[i + d as usize] = input[i + s as usize];
                }
            }
            impl Ops for $ty {
                fn dispatch_strided(
                    gpu: &Accelerator,
                    dst: BufferArg,
                    src: BufferArg,
                    layout: StridedLayout,
                    scatter: bool,
                ) {
                    let [s0, s1, s2] = layout.steps;
                    permute::launch::<$ty>(
                        &gpu.client,
                        count(layout.count),
                        CubeDim::new_1d(LANES),
                        dst,
                        src,
                        layout.count as u32,
                        layout.offset as u32,
                        layout.lanes as u32,
                        layout.dims[1] as u32,
                        layout.dims[2] as u32,
                        s0 as u32,
                        s1 as u32,
                        s2 as u32,
                        scatter,
                    );
                }
                fn dispatch_fill(gpu: &Accelerator, dst: BufferArg, value: Self, len: usize) {
                    $fill::launch(&gpu.client, count(len), CubeDim::new_1d(LANES), dst, value);
                }
                fn dispatch_copy(
                    gpu: &Accelerator,
                    dst: BufferArg,
                    src: BufferArg,
                    d: usize,
                    s: usize,
                    len: usize,
                ) {
                    $copy::launch(
                        &gpu.client,
                        count(len),
                        CubeDim::new_1d(LANES),
                        dst,
                        src,
                        d as u32,
                        s as u32,
                        len as u32,
                    );
                }
            }
        };
    }
    device_ops!(f64, fill_f64, copy_f64);
    device_ops!(f32, fill_f32, copy_f32);
    device_ops!(i64, fill_i64, copy_i64);
    device_ops!(u64, fill_u64, copy_u64);
    device_ops!(i32, fill_i32, copy_i32);
    device_ops!(u32, fill_u32, copy_u32);
    device_ops!(i16, fill_i16, copy_i16);
    device_ops!(u16, fill_u16, copy_u16);
    device_ops!(u8, fill_u8, copy_u8);
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub use accelerated::Ops;

#[derive(Default)]
pub(super) struct IndexValidation {
    pub(super) filled: Option<i32>,
    uploaded: Option<Box<[i32]>>,
    rows: Option<(usize, usize, bool)>,
    offsets: Option<(usize, usize)>,
    signed_end: Option<(usize, usize)>,
    magnitude: Option<usize>,
    lane_end: Option<usize>,
    pub(super) identity: Option<Arc<()>>,
    pub(super) grouped: Option<Arc<crate::GroupedRows>>,
    independent: Option<Independent>,
}

struct Independent {
    links: Arc<()>,
    optional: bool,
    width: usize,
    count: usize,
    limit: usize,
}
impl<T: Element> Buffer<T> {
    #[doc(hidden)]
    pub fn invalidate(&mut self) {
        if let Ok(cache) = self.index_cache.get_mut() {
            *cache = IndexValidation::default();
        }
    }
}

impl Buffer<i32> {
    /// Refresh a small host-supplied index table. A byte-identical image
    /// preserves every access proof. Any intervening write drops the image
    /// along with the rest of IndexValidation, including device-side writes.
    #[doc(hidden)]
    pub fn refresh_indices(&mut self, values: &[i32]) -> Result<()> {
        Device::check_target(self.owner.target())?;
        const MAX_IMAGE_BYTES: usize = 1 << 20;
        if values.is_empty() || std::mem::size_of_val(values) > MAX_IMAGE_BYTES {
            return self.write(values);
        }
        if self
            .index_cache
            .get_mut()
            .is_ok_and(|cache| cache.uploaded.as_deref() == Some(values))
        {
            return Ok(());
        }
        self.write(values)?;
        if let Ok(cache) = self.index_cache.get_mut() {
            cache.uploaded = Some(values.into());
            if let [value] = values {
                cache.filled = Some(*value);
            }
        }
        Ok(())
    }
}

impl Buffer<u8> {
    /// Validate every component selector once per version of the buffer.
    #[doc(hidden)]
    pub fn validate_lanes(&self, device: &Device, limit: usize) -> Result<()> {
        self.check(device, 0, false, "vector selectors")?;
        let Ok(mut cache) = self.index_cache.lock() else {
            return Err("index cache unavailable".into());
        };
        if cache.lane_end.is_none() {
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            if device.accelerator().is_some() {
                cache.lane_end = Some(super::validation::lane_end(self)?);
            }
            if cache.lane_end.is_none() {
                let mut end = 0;
                for &entry in self.host().iter() {
                    end = end.max(usize::from(entry) + 1);
                }
                cache.lane_end = Some(end);
            }
        }
        if cache.lane_end > Some(limit) {
            return Err("component selector exceeds available vector width".into());
        }
        Ok(())
    }
}
impl Buffer<i32> {
    /// Bounds for every orientation of a signed, one-based index table.
    #[doc(hidden)]
    pub fn validate_magnitudes(&self, device: &Device, limit: usize) -> Result<()> {
        self.check(device, 0, false, "index table")?;
        let Ok(mut cache) = self.index_cache.lock() else {
            return Err("index cache unavailable".into());
        };
        if cache.magnitude.is_none() {
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            if device.accelerator().is_some() {
                cache.magnitude = Some(super::validation::max_magnitude(self)?);
            }
            if cache.magnitude.is_none() {
                let mut max = 0;
                for &entry in self.host().iter() {
                    if entry == 0 || entry == i32::MIN {
                        return Err("invalid signed one-based index".into());
                    }
                    max = max.max(entry.unsigned_abs() as usize);
                }
                cache.magnitude = Some(max);
            }
        }
        if cache.magnitude > Some(limit) {
            return Err("signed one-based index beyond available records".into());
        }
        Ok(())
    }
    /// Check independence of a colour or other selected set of rows.
    /// Cache the proof against the live versions of both inputs. Keeping
    /// a token alive avoids pointer recycling without retaining the data.
    #[doc(hidden)]
    pub fn validate_independent(
        &self,
        device: &Device,
        count: usize,
        limit: usize,
        links: &Self,
    ) -> Result<()> {
        self.validate_line_links(device, count, limit, links, false)
    }
    /// Negative neighbours are sentinels only in code with a dominating
    /// nonnegative guard. That distinction is part of the cache key.
    #[doc(hidden)]
    pub fn validate_line_links(
        &self,
        device: &Device,
        count: usize,
        limit: usize,
        links: &Self,
        optional: bool,
    ) -> Result<()> {
        self.check(device, count, false, "row indices")?;
        links.check(device, 0, false, "adjacency")?;
        let shape = links.dimensions(2, &[])?;
        let width = shape[1];
        if (width == 0 && !optional)
            || shape[0] < limit
            || limit > i32::MAX as usize
            || std::ptr::eq(self, links)
        {
            return Err("invalid adjacency dimensions".into());
        }
        let token = {
            let Ok(mut cache) = links.index_cache.lock() else {
                return Err("link cache unavailable".into());
            };
            if cache.identity.is_none() {
                cache.identity = Some(Arc::new(()));
            }
            cache.identity.as_ref().unwrap().clone()
        };
        let Ok(mut cache) = self.index_cache.lock() else {
            return Err("map cache unavailable".into());
        };
        if let Some(proof) = &cache.independent {
            if proof.optional == optional
                && proof.width == width
                && proof.count == count
                && proof.limit == limit
                && Arc::ptr_eq(&proof.links, &token)
            {
                return Ok(());
            }
        }
        let end = if device.target() == super::Target::Cpu {
            let mut selected = vec![false; limit];
            let mut end = 0;
            for &row in &self.host()[..count] {
                let i = row as usize;
                if i >= limit || std::mem::replace(&mut selected[i], true) {
                    return Err("invalid or repeated writer".into());
                }
                end = end.max(i + 1);
            }
            for &row in &self.host()[..count] {
                let start = row as usize * width;
                for &next in &links.host()[start..start + width] {
                    if optional && next < 0 {
                        continue;
                    }
                    if next as usize >= limit || (next != row && selected[next as usize]) {
                        return Err("invalid edge or in-place read from another writer".into());
                    }
                }
            }
            end
        } else {
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            {
                super::validation::independent(self, count, limit, links, width, optional)?
            }
            #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
            {
                return Err("accelerator unavailable".into());
            }
        };
        cache.rows = Some((count, end, true));
        cache.independent = Some(Independent {
            links: token,
            optional,
            count,
            width,
            limit,
        });
        Ok(())
    }

    /// Validate all links once per allocation version. A negative sentinel
    /// is allowed only when every use is dominated by a nonnegative guard.
    #[doc(hidden)]
    pub fn validate_links(&self, device: &Device, limit: usize, signed: bool) -> Result<()> {
        self.validate_selection(device, self.len(), limit, signed)
    }
    #[doc(hidden)]
    pub fn validate_selection(
        &self,
        device: &Device,
        count: usize,
        limit: usize,
        signed: bool,
    ) -> Result<()> {
        if !signed {
            return self.validate_indices(device, count, limit, false);
        }
        self.check(device, count, false, "links")?;
        let Ok(mut cache) = self.index_cache.lock() else {
            return Err("index cache unavailable".into());
        };
        if let Some((checked, end)) = cache.signed_end {
            if checked == count && end <= limit {
                return Ok(());
            }
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if device.accelerator().is_some() {
            cache.signed_end = Some((
                count,
                super::validation::check(self, count, limit, false, true)?,
            ));
            return Ok(());
        }
        let rows = self.host();
        let end = rows[..count].iter().copied().max().unwrap_or(-1).max(-1) as i64 + 1;
        if end as usize > limit {
            return Err("link table refers to a missing row".into());
        }
        cache.signed_end = Some((count, end as usize));
        Ok(())
    }

    /// Validate the monotone partition used by a segmented scatter.
    /// The returned count is the required length of the row-ID list.
    #[doc(hidden)]
    pub fn segment_end(&self, device: &Device, groups: usize) -> Result<usize> {
        let required = groups.checked_add(1).ok_or("invalid segment count")?;
        self.check(device, required, false, "offsets")?;
        let Ok(mut cache) = self.index_cache.lock() else {
            return Err("offset cache unavailable".into());
        };
        if let Some((checked, end)) = cache.offsets {
            if checked == groups {
                return Ok(end);
            }
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if device.accelerator().is_some() {
            let end = super::validation::segment_end(self, groups)?;
            cache.offsets = Some((groups, end));
            return Ok(end);
        }
        let offsets = self.host();
        if offsets[0] != 0 {
            return Err("segment offsets must start at zero".into());
        }
        for pair in offsets[..required].windows(2) {
            if pair[1] < pair[0] {
                return Err("segment offsets must be nondecreasing".into());
            }
        }
        let end = offsets[groups] as usize;
        cache.offsets = Some((groups, end));
        Ok(end)
    }
    /// Check a packed map once per version, including injectivity for writes.
    /// The first device check reads a four-byte result and caches the bound.
    #[doc(hidden)]
    pub fn validate_indices(
        &self,
        device: &Device,
        count: usize,
        limit: usize,
        unique: bool,
    ) -> Result<()> {
        self.check(device, count, false, "row indices")?;
        let Ok(mut cache) = self.index_cache.lock() else {
            return Err("index cache unavailable".into());
        };
        if let Some((checked, bound, distinct)) = cache.rows {
            if checked == count && bound <= limit && (!unique || distinct) {
                return Ok(());
            }
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if device.accelerator().is_some() {
            let bound = super::validation::check(self, count, limit, unique, false)?;
            cache.rows = Some((count, bound, unique));
            return Ok(());
        }
        let rows = self.host();
        let mut bits = if unique {
            vec![0u64; limit.div_ceil(64)]
        } else {
            Vec::new()
        };
        let mut bound = 0;
        for &row in &rows[..count] {
            let i = row as usize;
            if i >= limit {
                return Err(format!("packed row {row} outside [0, {limit})"));
            }
            bound = bound.max(i + 1);
            if unique {
                let mask = 1u64 << (i % 64);
                if bits[i / 64] & mask != 0 {
                    return Err(format!("conflicting scatter writes to row {row}"));
                }
                bits[i / 64] |= mask;
            }
        }
        cache.rows = Some((count, bound, unique));
        Ok(())
    }
}

macro_rules! copy_words {
    ($dst:ty, $src:ty) => {
        impl Buffer<$dst> {
            pub(crate) fn copy_words(
                &mut self,
                src: &Buffer<$src>,
                dst_base: usize,
                src_base: usize,
                len: usize,
            ) -> Result<()> {
                fn host_copy(dst: &mut [$dst], src: &[$src]) {
                    for (target, &value) in dst.iter_mut().zip(src) {
                        *target = value as $dst;
                    }
                }
                self.copy_same_layout(src, dst_base, src_base, len, host_copy)
            }
        }
    };
}
copy_words!(i32, u32);
copy_words!(u32, i32);

#[cfg(test)]
mod budget_tests {
    use super::*;
    fn limited(bytes: usize) -> Device {
        let mut d = Device::cpu();
        Arc::get_mut(&mut d.0).unwrap().limits.bytes = Ok(bytes);
        d
    }
    #[test]
    fn evict_before_refusing_and_recover() -> Result<()> {
        let d = limited(64);
        d.configure_scratch(64, 4)?;
        drop(d.scratch_empty::<f64>(8)?);
        let lease = d.scratch_empty::<f64>(8)?;
        assert_eq!(d.stats().scratch_hits, 1);
        assert!(d.upload(&[1i32]).is_err());
        drop(lease);
        let keep = d.from_vec(vec![1i32; 12])?;
        assert_eq!(d.scratch_stats()?.cached_bytes, 0);
        assert!(d
            .allocate::<i32>(4, || Err("simulated allocation failure".into()))
            .is_err());
        assert_eq!(d.stats().allocated_bytes, 48);
        assert!(d.empty::<f64>(3).is_err());
        drop(keep);
        drop(d.zeros::<f64>(8)?);
        assert_eq!(d.stats().allocated_bytes, 0);
        assert_eq!(d.stats().peak_bytes, 64);
        Ok(())
    }

    #[test]
    fn concurrent_reservations_cannot_oversubscribe() {
        let d = limited(64);
        let ready = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let lease = d.empty::<u32>(4);
                        ready.wait();
                        lease.is_ok()
                    })
                })
                .collect();
            assert_eq!(
                jobs.into_iter()
                    .map(|j| j.join().unwrap())
                    .filter(|ok| *ok)
                    .count(),
                4
            );
        });
        assert_eq!(d.stats().allocated_bytes, 0);
    }
}
