// SPDX-License-Identifier: AGPL-3.0-only
//! Define an elementwise kernel once in Rust and run it on a checked device.
//! Buffers stay on their device until an explicit read or write.
//!
//! ```
//! use gpu_execution::{Device, kernel};
//! #[kernel]
//! fn advance(i: usize, position: &mut [f64], velocity: &[f64], dt: f64) {
//!     position[i] += velocity[i] * dt;
//! }
//! let device = Device::cpu();
//! let mut x = device.zeros::<f64>(2)?;
//! let v = device.upload(&[2., -1.])?;
//! advance(&device, 2, &mut x, &v, 0.5)?;
//! assert_eq!(x.read()?, [1., -0.5]);
//! # Ok::<(), String>(())
//! ```

extern crate self as gpu_execution;
mod axis;
pub mod checked;
mod grouping;
pub use grouping::GroupedRows;
pub mod math;
mod memory;
pub mod noise;
#[doc(hidden)]
pub mod point;
mod strided;
pub mod warp_spatial;
mod neighbours;
pub mod resident;
mod mesh;
pub use mesh::mesh_positions;
pub use neighbours::NeighbourGrid;
pub use memory::{DeviceStats, ScratchStats, DEFAULT_SCRATCH_ENTRIES};
pub use strided::StridedLayout;
pub mod reduction;
mod stencil;
pub use stencil::PackedStencil;
mod two_colour;
pub use two_colour::{TwoColourCycle, TwoColourLevel};
mod scan;

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
mod target;
pub use gpu_execution_macros::kernel;
#[cfg(feature = "warp")]
pub use gpu_execution_macros::{import_warp, warp_source};
pub use target::Target;
#[cfg(feature = "vulkan")]
mod vulkan;
#[cfg(all(feature = "vulkan-cache", any(target_os = "linux", target_os = "windows", target_os = "macos", target_os = "android")))]
mod spirv_cache;
#[cfg(feature = "vulkan")]
pub use vulkan::{vulkan_adapters, VulkanAdapter};

pub type Result<T> = std::result::Result<T, String>;
pub const LANES: u32 = 128;

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod accelerator;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod predicate;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub use predicate::IndirectPlan;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub mod tuning;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod validation;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub use cubecl;

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub trait Element: cubecl::prelude::CubeElement + Default + memory::Ops {}
#[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
pub trait Element: Default + Copy + Send + Sync + 'static {}

impl Element for i32 {}
impl Element for i64 {}
impl Element for u64 {}
impl Element for u32 {}
impl Element for u16 {}
impl Element for i16 {}
impl Element for u8 {}
impl Element for f32 {}
impl Element for f64 {}

struct Session {
    metrics: memory::Counters,
    limits: memory::Limits,
    pool: std::sync::Mutex<memory::Pool>,
    target: Target,
    launches: AtomicUsize,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    gpu: Option<accelerator::Accelerator>,
    #[cfg(feature = "vulkan")]
    policy: Option<tuning::Policy>,
}

/// Clones share the same session. Device selection never silently falls back.
#[derive(Clone)]
pub struct Device(
    Arc<Session>,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    Option<Arc<predicate::Grids>>,
);

impl Device {
    fn check_target(target: Target) -> Result<()> {
        match std::env::var("GPU_EXECUTION_GPU_ONLY") {
            Ok(mode) if mode == "1" => {
                if matches!(target, Target::Cpu | Target::VulkanSoftware) {
                    return Err(format!("GPU-only mode rejects device {target:?}"));
                }
            }
            Ok(mode) if mode == "0" => {}
            Err(std::env::VarError::NotPresent) => {}
            _ => return Err("GPU_EXECUTION_GPU_ONLY must be 0 or 1".into()),
        }
        Ok(())
    }
    pub fn open(target: Target) -> Result<Self> {
        Self::check_target(target)?;
        if target == Target::Cpu {
            return Ok(Self::cpu());
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        let gpu = accelerator::Accelerator::open_compute(target)?;
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        return Ok(Self(
            Arc::new(Session {
                target,
                launches: AtomicUsize::new(0),
                metrics: Default::default(),
                limits: memory::Limits::read(),
                pool: Default::default(),
                #[cfg(feature = "vulkan")]
                policy: tuning::Policy::new(&gpu)?,
                gpu: Some(gpu),
            }),
            None,
        ));
        #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
        Err(format!(
            "{target:?} requires a build with vulkan, cuda or rocm"
        ))
    }

    pub fn cpu() -> Self {
        Self(
            Arc::new(Session {
                target: Target::Cpu,
                launches: AtomicUsize::new(0),
                metrics: Default::default(),
                limits: memory::Limits::read(),
                pool: Default::default(),
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                gpu: None,
                #[cfg(feature = "vulkan")]
                policy: None,
            }),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            None,
        )
    }

    pub fn target(&self) -> Target {
        self.0.target
    }
    pub fn same_session(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    #[cfg(feature = "vulkan")]
    pub fn vulkan_adapter(&self) -> Option<&VulkanAdapter> {
        self.accelerator()?.adapter.as_ref()
    }

    pub fn adapter(&self) -> &str {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            return &a.client.properties().identity.name;
        }
        "cpu"
    }
    /// Submitted kernel calls. Read back a buffer to check device completion.
    pub fn launches(&self) -> usize {
        self.0.launches.load(Ordering::Relaxed)
    }
    #[doc(hidden)]
    pub fn submitted(&self) {
        self.0.metrics.dispatches.fetch_add(1, Ordering::Relaxed);
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if self.1.is_some() {
            self.0
                .metrics
                .indirect_submissions
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
        self.0.launches.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    pub fn accelerator(&self) -> Option<&accelerator::Accelerator> {
        self.0.gpu.as_ref()
    }

    pub fn supports_i64(&self) -> bool {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            return a.supports_i64;
        }
        true
    }
    pub fn supports_u64(&self) -> bool {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            return a.supports_u64;
        }
        true
    }
    pub fn supports_u16(&self) -> bool {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            return a.supports_u16;
        }
        true
    }
    pub fn supports_i16(&self) -> bool {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            return a.supports_i16;
        }
        true
    }
    pub fn supports_u8(&self) -> bool {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            return a.supports_u8;
        }
        true
    }
    pub fn supports_f64(&self) -> bool {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            return a.supports_f64;
        }
        true
    }
    #[doc(hidden)]
    pub fn require(&self, double: bool, bindings: usize) -> Result<()> {
        Self::check_target(self.target())?;
        let _ = (double, bindings);
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            if double {
                a.require_f64()?;
            }
            if bindings > a.storage_bindings {
                return Err(format!(
                    "kernel needs {bindings} storage bindings, limit is {}",
                    a.storage_bindings
                ));
            }
        }
        Ok(())
    }
    fn validate_len<T: Element>(&self, len: usize) -> Result<()> {
        self.require(
            std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>(),
            1,
        )?;
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<i64>() && !self.supports_i64() {
            return Err("device lacks signed 64-bit integer support".into());
        }
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<u64>() && !self.supports_u64() {
            return Err("device lacks unsigned 64-bit integer support".into());
        }
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<u16>() && !self.supports_u16() {
            return Err("device lacks 16-bit unsigned storage or arithmetic".into());
        }
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<i16>() && !self.supports_i16() {
            return Err("device lacks 16-bit signed storage or arithmetic".into());
        }
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<u8>() && !self.supports_u8() {
            return Err("device lacks 8-bit unsigned storage or arithmetic".into());
        }
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or("buffer size overflow")?;
        if bytes > u32::MAX as usize {
            return Err("buffer must fit 32-bit byte addressing".into());
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            if bytes > a.max_len * size_of::<f64>() {
                return Err(format!(
                    "requested {bytes} bytes exceed the device allocation limit"
                ));
            }
        }
        Ok(())
    }

    pub fn zeros<T: Element>(&self, len: usize) -> Result<Buffer<T>> {
        let mut b = self.empty::<T>(len)?;
        if self.target() != Target::Cpu {
            b.fill(T::default())?;
        }
        Ok(b)
    }

    pub fn upload<T: Element>(&self, values: &[T]) -> Result<Buffer<T>> {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if self.accelerator().is_some() {
            // The transport makes its own staging copy. Keep the caller's
            // slice borrowed instead of first cloning it into another Vec.
            let mut buffer = self.empty(values.len())?;
            buffer.write(values)?;
            return Ok(buffer);
        }
        self.validate_len::<T>(values.len())?;
        self.allocate(values.len(), || {
            let mut copy = Vec::new();
            copy.try_reserve_exact(values.len())
                .map_err(|e| e.to_string())?;
            copy.extend_from_slice(values);
            Ok(Storage::Cpu(copy))
        })
    }

    pub fn from_vec<T: Element>(&self, values: Vec<T>) -> Result<Buffer<T>> {
        let len = values.len();
        self.validate_len::<T>(len)?;
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if self.accelerator().is_some() {
            let mut b = self.empty(len)?;
            b.write(&values)?;
            return Ok(b);
        }
        self.allocate(len, || Ok(Storage::Cpu(values)))
    }
}

enum Storage<T: Element> {
    Cpu(Vec<T>),
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    Gpu(accelerator::RawBuffer<T>),
}

/// Typed data with an owning session. An independent session cannot bind it.
pub struct Buffer<T: Element> {
    owner: Device,
    len: usize,
    storage: Storage<T>,
    recycle: bool,
    shape: Vec<usize>,
    index_cache: std::sync::Mutex<memory::IndexValidation>,
}

impl<T: Element> Buffer<T> {
    /// Attach checked, contiguous row-major metadata without moving data.
    pub fn reshape(&mut self, shape: &[usize]) -> Result<()> {
        self.reshape_records(shape, 1)
    }
    /// Set the logical array axes without changing the underlying packed
    /// storage. One-dimensional vectors keep the legacy scalar length.
    pub fn reshape_records(&mut self, shape: &[usize], width: usize) -> Result<()> {
        if !(1..=execution_ir::MAX_RECORD_WIDTH).contains(&width) {
            return Err("invalid array record width".into());
        }
        if !(1..=3).contains(&shape.len()) {
            return Err("expected one to three axes".into());
        }
        let mut n = 1usize;
        for &d in shape {
            if d > i32::MAX as usize {
                return Err("array axis exceeds int32".into());
            }
            n = n.checked_mul(d).ok_or("array size overflow")?;
        }
        if n.checked_mul(width) != Some(self.len) {
            return Err("reshape changes the number of elements".into());
        }
        let shape = if shape.len() == 1 && width > 1 {
            std::slice::from_ref(&self.len)
        } else {
            shape
        };
        if self.shape != shape {
            self.shape.clear();
            self.shape.extend_from_slice(shape);
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn dimensions<'s>(&'s self, rank: usize, launch: &'s [usize]) -> Result<&'s [usize]> {
        if self.shape.is_empty() {
            if rank == 1 {
                return Ok(std::slice::from_ref(&self.len));
            }
            if launch.len() == rank && launch_size(launch)? == self.len {
                return Ok(launch);
            }
            return Err("use reshape to specify independent array dimensions".into());
        }
        if self.shape.len() != rank {
            return Err(format!("expected a {rank}D array"));
        }
        Ok(&self.shape)
    }
    /// Confirm all axes refer to complete, densely packed records before
    /// flattening their indices to signed scalar offsets in the shader.
    #[doc(hidden)]
    pub fn check_records(&self, width: usize, required: &[usize]) -> Result<()> {
        if width == 0 || self.len > i32::MAX as usize {
            return Err("record addressing exceeds int32".into());
        }
        if required.len() == 1 {
            if !self.len.is_multiple_of(width) || self.len / width < required[0] {
                return Err("invalid record count".into());
            }
            self.dimensions(1, &[])?;
            return Ok(());
        }
        let shape = self.dimensions(required.len(), required)?;
        let mut size = width;
        for (&dim, &need) in shape.iter().zip(required) {
            if dim < need {
                return Err("array is too short along a record axis".into());
            }
            size = size.checked_mul(dim).ok_or("record shape overflow")?;
        }
        if size != self.len {
            return Err("array dimensions disagree with record width".into());
        }
        Ok(())
    }
    #[doc(hidden)]
    pub fn covers(&self, launch: &[usize]) -> Result<()> {
        let dims = self.dimensions(launch.len(), launch)?;
        for (d, n) in dims.iter().zip(launch) {
            if d < n {
                return Err("array is smaller than the launch along an axis".into());
            }
        }
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn device(&self) -> &Device {
        &self.owner
    }
    pub fn read(&self) -> Result<Vec<T>> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        match &self.storage {
            Storage::Cpu(v) => Ok(v.clone()),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            Storage::Gpu(v) => {
                let data = v.read(&self.owner.accelerator().unwrap().client)?;
                let stats = &self.owner.0.metrics;
                stats.d2h_count.fetch_add(1, Ordering::Relaxed);
                stats
                    .d2h_bytes
                    .fetch_add(self.len * size_of::<T>(), Ordering::Relaxed);
                stats.synchronizations.fetch_add(1, Ordering::Relaxed);
                Ok(data)
            }
        }
    }

    /// Read two one-element buffers from one session with a single
    /// synchronization. Both logical transfers count towards device stats.
    pub fn read_scalar_pair<U: Element>(&self, other: &Buffer<U>) -> Result<(T, U)> {
        if self.len != 1 || other.len != 1 {
            return Err("expected two one-element buffers".into());
        }
        if !self.owner.same_session(&other.owner) {
            return Err("scalar buffers belong to different sessions".into());
        }
        match (&self.storage, &other.storage) {
            (Storage::Cpu(a), Storage::Cpu(b)) => Ok((a[0], b[0])),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            (Storage::Gpu(a), Storage::Gpu(b)) => {
                let client = &self.owner.accelerator().unwrap().client;
                let data = client
                    .read(vec![a.handle(), b.handle()])
                    .map_err(|e| format!("scalar readback failed: {e:?}"))?;
                let [first, second] = data.as_slice() else {
                    return Err("device returned an unexpected scalar count".into());
                };
                if first.len() != size_of::<T>() || second.len() != size_of::<U>() {
                    return Err("device returned an unexpected scalar size".into());
                }
                let stats = &self.owner.0.metrics;
                stats.d2h_count.fetch_add(2, Ordering::Relaxed);
                stats.paired_readbacks.fetch_add(1, Ordering::Relaxed);
                stats
                    .d2h_bytes
                    .fetch_add(first.len() + second.len(), Ordering::Relaxed);
                stats.synchronizations.fetch_add(1, Ordering::Relaxed);
                Ok((T::from_bytes(first)[0], U::from_bytes(second)[0]))
            }
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            _ => Err("inconsistent scalar storage".into()),
        }
    }

    pub fn write(&mut self, values: &[T]) -> Result<()> {
        if self.len != values.len() {
            return Err("buffer length mismatch".into());
        }
        self.invalidate();
        match &mut self.storage {
            Storage::Cpu(v) => v.copy_from_slice(values),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            Storage::Gpu(v) => {
                if !values.is_empty() {
                    v.write(&self.owner.accelerator().unwrap().client, values);
                    self.owner.0.metrics.upload(std::mem::size_of_val(values));
                }
            }
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn check(&self, device: &Device, len: usize, exact: bool, name: &str) -> Result<()> {
        if !Arc::ptr_eq(&self.owner.0, &device.0) {
            return Err(format!("{name} belongs to another device session"));
        }
        if self.len < len || (exact && self.len != len) {
            return Err(format!(
                "{name} length {} does not match launch size {len}",
                self.len
            ));
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn host(&self) -> &[T] {
        match &self.storage {
            Storage::Cpu(v) => v,
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            _ => unreachable!("host access on a device buffer"),
        }
    }
    #[doc(hidden)]
    pub fn host_mut(&mut self) -> &mut [T] {
        self.invalidate();
        match &mut self.storage {
            Storage::Cpu(v) => v,
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            _ => unreachable!("host access on a device buffer"),
        }
    }
    #[doc(hidden)]
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    pub fn arg(&self) -> cubecl::prelude::BufferArg {
        match &self.storage {
            Storage::Gpu(v) => v.arg(),
            _ => unreachable!("device access on a host buffer"),
        }
    }
}

#[doc(hidden)]
pub fn launch_size(dims: &[usize]) -> Result<usize> {
    if dims.is_empty() {
        return Err("a launch requires at least one axis".into());
    }
    let count = dims.iter().try_fold(1usize, |p, &n| p.checked_mul(n));
    count
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| "invalid or overflowing launch shape".into())
}

impl Device {
    /// Complete all submitted work and surface deferred driver errors.
    pub fn synchronize(&self) -> Result<()> {
        self.0
            .metrics
            .synchronizations
            .fetch_add(1, Ordering::Relaxed);
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(a) = self.accelerator() {
            cubecl::future::block_on(a.client.sync())
                .map_err(|e| format!("device synchronization failed: {e:?}"))?;
        }
        Ok(())
    }
}
