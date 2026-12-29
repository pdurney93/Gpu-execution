// SPDX-License-Identifier: AGPL-3.0-only
use crate::{Result, Target, LANES};
use cubecl::{
    bytes::Bytes,
    features::TypeUsage,
    ir::{FloatKind, IntKind, UIntKind},
    prelude::*,
    server::Handle,
};
#[derive(Clone)]
pub struct Accelerator {
    pub client: Client,
    #[cfg(feature = "vulkan")]
    pub(crate) adapter: Option<crate::VulkanAdapter>,
    pub max_len: usize,
    pub driver: Option<String>,
    pub supports_f64: bool,
    pub supports_i64: bool,
    pub supports_u64: bool,
    pub supports_u16: bool,
    pub supports_i16: bool,
    pub supports_u8: bool,
    pub storage_bindings: usize,
    fp64_check: std::sync::Arc<std::sync::OnceLock<Result<()>>>,
}

impl Accelerator {
    pub fn open(target: Target) -> Result<Self> {
        let device = Self::open_compute(target)?;
        device.require_f64()?;
        if !device.client.features().device_memory_scope {
            return Err("solver requires storage barrier support".into());
        }
        Ok(device)
    }
    pub(crate) fn open_compute(target: Target) -> Result<Self> {
        crate::Device::check_target(target)?;
        let device = match target {
            Target::Cpu => return Err("use the host device for cpu".into()),
            Target::Cuda if !cfg!(feature = "cuda") => {
                return Err("rebuild with --features cuda".into())
            }
            Target::Rocm if !cfg!(feature = "rocm") => {
                return Err("rebuild with --features rocm".into())
            }
            Target::Cuda => cubecl::Device::cuda(0),
            Target::Rocm => cubecl::Device::rocm(0),
            Target::Arc | Target::Vulkan | Target::VulkanSoftware | Target::VulkanIndex(_) => {
                #[cfg(feature = "vulkan")]
                return Self::vulkan(target);
                #[cfg(not(feature = "vulkan"))]
                return Err("rebuild with --features vulkan".into());
            }
        }
        .map_err(|e| format!("{target:?} unavailable: {e}"))?;
        Self::checked(device.client(), None)
    }

    #[cfg(feature = "vulkan")]
    fn vulkan(target: Target) -> Result<Self> {
        use std::{
            collections::HashMap,
            sync::{Mutex, OnceLock},
        };
        // Selectors such as arc and vulkan:0 may resolve to the same CubeCL
        // kind. Registration is per physical selector, not per spelling.
        static DEVICES: OnceLock<Mutex<HashMap<String, Result<Accelerator>>>> = OnceLock::new();
        let Ok(mut devices) = DEVICES.get_or_init(Default::default).lock() else {
            return Err("Vulkan registry unavailable".into());
        };
        let adapters = crate::vulkan_adapters();
        let adapter = crate::vulkan::select(target, &adapters)?;
        let key = format!("{:?}", adapter.kind);
        if let Some(device) = devices.get(&key) {
            return device.clone();
        }
        #[cfg(all(feature = "vulkan-cache", any(target_os = "linux", target_os = "windows", target_os = "macos", target_os = "android")))]
        crate::spirv_cache::configure(&adapters)?;
        let device = Self::init_vulkan(target, adapter);
        devices.insert(key, device.clone());
        device
    }

    #[cfg(feature = "vulkan")]
    fn init_vulkan(target: Target, adapter: &crate::VulkanAdapter) -> Result<Self> {
        use cubecl::wgpu::{self, RuntimeOptions, Vulkan, WgpuBackend, WgpuDevice};
        let dev = WgpuDevice::new(adapter.kind.clone()).on(WgpuBackend::Vulkan);
        let opts = RuntimeOptions::try_default().map_err(|e| format!("Vulkan options: {e}"))?;
        let setup = wgpu::try_init_setup::<Vulkan>(&dev, opts)
            .map_err(|e| format!("cannot initialise Vulkan: {e}"))?;
        let info = setup.adapter.get_info();
        // Enumeration and registration use separate Vulkan instances. Verify
        // the actual adapter before dispatching even the precision probe.
        if adapter.name != info.name
            || adapter.device_id != info.device
            || adapter.vendor_id != info.vendor
            || adapter.pci_bus_id != info.device_pci_bus_id
        {
            return Err("Vulkan adapter identity changed after enumeration".into());
        }
        if target == Target::Arc && !crate::vulkan::matches_arc(&info) {
            return Err(format!("expected an Intel Arc GPU, got {}", info.name));
        }
        if (info.device_type == wgpu::wgpu::DeviceType::Cpu) != (target == Target::VulkanSoftware) {
            return Err(format!(
                "unexpected adapter {}. Use vulkan-software for software testing",
                info.name
            ));
        }
        let client = cubecl::Device::Wgpu(dev).client();
        if client.name() != "wgpu<spirv>" {
            return Err(format!("{} lacks native SPIR-V support", info.name));
        }
        let driver = format!("{} {}", info.driver, info.driver_info)
            .trim()
            .to_owned();
        let mut selected = Self::checked(client, Some(driver))?;
        let limits = setup.device.limits();
        let bound = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        selected.max_len = selected.max_len.min((bound / 8) as usize);
        selected.storage_bindings = limits.max_storage_buffers_per_shader_stage as usize;
        selected.supports_f64 &= adapter.shader_float64;
        selected.supports_i64 &= adapter.shader_int64;
        selected.supports_u64 &= adapter.shader_int64;
        let mut actual = adapter.clone();
        actual.limits.max_invocations = limits.max_compute_invocations_per_workgroup;
        actual.limits.workgroup_size = [
            limits.max_compute_workgroup_size_x,
            limits.max_compute_workgroup_size_y,
            limits.max_compute_workgroup_size_z,
        ];
        actual.limits.max_groups_per_axis = limits.max_compute_workgroups_per_dimension;
        selected.adapter = Some(actual);
        Ok(selected)
    }

    fn checked(client: Client, driver: Option<String>) -> Result<Self> {
        let usage = client
            .features()
            .type_usage(ElemType::Float(FloatKind::F64));
        let props = client.properties();
        let name = &props.identity.name;
        let supports_f64 =
            usage.contains(TypeUsage::Arithmetic) && usage.contains(TypeUsage::Buffer);
        let integer = client.features().type_usage(ElemType::Int(IntKind::I64));
        let supports_i64 =
            integer.contains(TypeUsage::Arithmetic) && integer.contains(TypeUsage::Buffer);
        let unsigned = client.features().type_usage(ElemType::UInt(UIntKind::U64));
        let supports_u64 =
            unsigned.contains(TypeUsage::Arithmetic) && unsigned.contains(TypeUsage::Buffer);
        let short = client.features().type_usage(ElemType::UInt(UIntKind::U16));
        let supports_u16 =
            short.contains(TypeUsage::Arithmetic) && short.contains(TypeUsage::Buffer);
        let short = client.features().type_usage(ElemType::Int(IntKind::I16));
        let supports_i16 =
            short.contains(TypeUsage::Arithmetic) && short.contains(TypeUsage::Buffer);
        let byte = client.features().type_usage(ElemType::UInt(UIntKind::U8));
        let supports_u8 = byte.contains(TypeUsage::Arithmetic) && byte.contains(TypeUsage::Buffer);
        let fp32 = client
            .features()
            .type_usage(ElemType::Float(FloatKind::F32));
        if !fp32.contains(TypeUsage::Arithmetic) || !fp32.contains(TypeUsage::Buffer) {
            return Err(format!("{name} lacks required FP32 support"));
        }
        let hw = &props.hardware;
        if hw.max_units_per_cube < LANES || hw.max_cube_dim.0 < LANES {
            return Err(format!("{name} lacks required workgroup support"));
        }

        let max_len = props.memory.max_page_size.min(u32::MAX as u64) as usize / size_of::<f64>();
        Ok(Self {
            client,
            max_len,
            driver,
            supports_f64,
            supports_i64,
            supports_u64,
            supports_u16,
            supports_i16,
            supports_u8,
            storage_bindings: usize::MAX,
            #[cfg(feature = "vulkan")]
            adapter: None,
            fp64_check: Default::default(),
        })
    }
    pub fn require_f64(&self) -> Result<()> {
        if !self.supports_f64 {
            return Err(format!(
                "{} lacks required FP64 support",
                self.client.properties().identity.name
            ));
        }
        if let Some(status) = self.fp64_check.get() {
            return status.clone();
        }
        let result = verify_fp64(&self.client);
        let _ = self.fp64_check.set(result.clone());
        result
    }
}

/// Low-level typed storage for CubeCL clients. The portable kernel API
/// additionally checks the owning session before launching.
pub struct RawBuffer<T: CubeElement> {
    handle: Handle,
    len: usize,
    element: std::marker::PhantomData<T>,
}

impl<T: CubeElement> RawBuffer<T> {
    pub fn new(client: &Client, len: usize) -> Self {
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("raw allocation overflow");
        assert!((1..=u32::MAX as usize).contains(&bytes));
        Self {
            handle: client.empty(bytes),
            len,
            element: Default::default(),
        }
    }
    #[cfg(feature = "views")]
    pub(super) fn retype<U: CubeElement>(self, len: usize) -> RawBuffer<U> {
        let bytes = self.len * size_of::<T>(); // bounded in new
        assert_eq!(len.checked_mul(size_of::<U>()), Some(bytes));
        RawBuffer {
            handle: self.handle,
            len,
            element: Default::default(),
        }
    }
    pub fn upload(client: &Client, data: &[T]) -> Self {
        let buf = Self::new(client, data.len());
        buf.write(client, data);
        buf
    }
    #[cfg(feature = "vulkan")]
    pub(crate) fn retain(&self) -> Self {
        Self {
            handle: self.handle.clone(),
            len: self.len,
            element: std::marker::PhantomData,
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn prefix(&self, len: usize) -> Option<Self> {
        if len == 0 || len > self.len {
            return None;
        }
        let remaining = (self.len - len) * size_of::<T>();
        Some(Self {
            handle: self.handle.clone().offset_end(remaining as u64),
            len,
            element: std::marker::PhantomData,
        })
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn in_use(&self) -> bool {
        // Ask CubeCL about external owners, including our own recordings.
        // A false negative only invalidates the recording on its next use.
        !self.handle.clone().can_mut()
    }

    pub fn handle(&self) -> Handle {
        self.handle.clone()
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn write(&self, client: &Client, data: &[T]) {
        assert_eq!(self.len, data.len());
        client.write(
            &self.handle,
            Bytes::from_bytes_vec(T::as_bytes(data).to_vec()),
        );
    }
    pub fn read(&self, client: &Client) -> Result<Vec<T>> {
        let bytes = client
            .read_one(self.handle())
            .map_err(|e| format!("readback failed: {e:?}"))?;
        if bytes.len() != self.len * size_of::<T>() {
            return Err("device returned an unexpected byte count".into());
        }
        Ok(T::from_bytes(&bytes).to_vec())
    }
    pub fn arg(&self) -> BufferArg {
        // SAFETY: new allocates exactly len T elements. Retyping consumes
        // the old handle and checks the byte extent before changing len.
        // Prefixes preserve the start and trim the end by whole T values.
        // The cloned handle
        // retains the complete allocation while queued work uses it.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }
    pub fn count(&self) -> CubeCount {
        count(self.len)
    }
}

pub fn count(len: usize) -> CubeCount {
    // All caller-provided launch sizes have passed launch_size or the
    // raw allocation limit. Refuse a truncated count on lower-level calls.
    let groups = u32::try_from(len)
        .expect("grid extent exceeds u32")
        .div_ceil(LANES);
    // Vulkan guarantees 65535 groups per axis. Flatten across both axes.
    let rows = groups.div_ceil(65535).max(1);
    CubeCount::Static(groups.div_ceil(rows), rows, 1)
}

#[cube(launch)]
fn probe(values: &[f64], output: &mut [f64], scale: f64) {
    let i = ABSOLUTE_POS;
    if i < values.len() {
        output[i] = values[i] * scale;
    }
}

/// Both expected values would round to 0.5 in FP32.
fn verify_fp64(client: &Client) -> Result<()> {
    let delta = 2_f64.powi(-40);
    let input = RawBuffer::upload(client, &[1. + delta, 1. - delta]);
    let out = RawBuffer::<f64>::new(client, 2);
    probe::launch(
        client,
        out.count(),
        CubeDim::new_1d(LANES),
        input.arg(),
        out.arg(),
        0.5,
    );
    if out.read(client)? != [0.5 + delta / 2., 0.5 - delta / 2.] {
        return Err(format!(
            "{} failed the FP64 arithmetic probe",
            client.properties().identity.name
        ));
    }
    Ok(())
}
