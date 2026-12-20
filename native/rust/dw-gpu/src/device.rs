// SPDX-License-Identifier: AGPL-3.0-only
use crate::kernels::LANES;
use cubecl::{
    bytes::Bytes,
    features::TypeUsage,
    ir::FloatKind,
    prelude::*,
    server::Handle,
    wgpu::{self, RuntimeOptions, Vulkan, WgpuBackend, WgpuDevice, WgpuDeviceKind},
};
use dw_core::Result;
use std::sync::OnceLock;

/// Software Vulkan is a separate, explicit test target. Never report it as
/// hardware acceleration, even on a machine with no other Vulkan adapters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Vulkan,
    VulkanSoftware,
}

#[derive(Clone)]
pub(crate) struct Device {
    pub client: Client,
    pub max_len: usize,
    pub driver: String,
}

impl Device {
    pub fn open(target: Target) -> Result<Self> {
        // CubeCL registers each selector once per process.
        static HARDWARE: OnceLock<Result<Device>> = OnceLock::new();
        static SOFTWARE: OnceLock<Result<Device>> = OnceLock::new();
        let entry = match target {
            Target::Vulkan => &HARDWARE,
            Target::VulkanSoftware => &SOFTWARE,
        };
        entry.get_or_init(|| Self::init(target)).clone()
    }

    fn init(target: Target) -> Result<Self> {
        let kind = match target {
            Target::Vulkan => WgpuDeviceKind::DefaultDevice,
            Target::VulkanSoftware => WgpuDeviceKind::Cpu,
        };
        let dev = WgpuDevice::new(kind).on(WgpuBackend::Vulkan);
        let opts = RuntimeOptions::try_default().map_err(|e| format!("Vulkan options: {e}"))?;
        let setup = wgpu::try_init_setup::<Vulkan>(&dev, opts)
            .map_err(|e| format!("cannot initialise {target:?}: {e}"))?;
        let info = setup.adapter.get_info();
        if (info.device_type == wgpu::wgpu::DeviceType::Cpu) != (target == Target::VulkanSoftware) {
            return Err(format!(
                "{} is a software adapter. Use vulkan-software explicitly for testing",
                info.name
            ));
        }
        let client = cubecl::Device::Wgpu(dev).client();
        let usage = client
            .features()
            .type_usage(ElemType::Float(FloatKind::F64));
        if !usage.contains(TypeUsage::Arithmetic) || !usage.contains(TypeUsage::Buffer) {
            return Err(format!("{} lacks required Vulkan FP64 support", info.name));
        }
        let hw = &client.properties().hardware;
        if client.name() != "wgpu<spirv>"
            || hw.max_units_per_cube < LANES
            || hw.max_cube_dim.0 < LANES
            || !client.features().device_memory_scope
        {
            return Err(format!(
                "{} does not support the required SPIR-V compute pipeline",
                info.name
            ));
        }
        let max_len = client
            .properties()
            .memory
            .max_page_size
            .min(u32::MAX as u64) as usize
            / size_of::<f64>();
        Ok(Self {
            client,
            max_len,
            driver: format!("{} {}", info.driver, info.driver_info)
                .trim()
                .to_owned(),
        })
    }
}

/// All kernel parameters bound through this wrapper are slices of f64.
/// Keep the byte count and the element count together at allocation.
pub(crate) struct Buffer {
    handle: Handle,
    len: usize,
}

impl Buffer {
    pub fn new(client: &Client, len: usize) -> Self {
        Self {
            handle: client.empty(len * size_of::<f64>()),
            len,
        }
    }

    pub fn handle(&self) -> Handle {
        self.handle.clone()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn write(&self, client: &Client, data: &[f64]) {
        assert_eq!(self.len, data.len());
        client.write(
            &self.handle,
            Bytes::from_bytes_vec(f64::as_bytes(data).to_vec()),
        );
    }

    pub fn arg(&self) -> BufferArg {
        // SAFETY: new reserves exactly len f64s and no subslices or other
        // element types are bound. All launches use CubeCL's checked mode.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }

    pub fn count(&self) -> CubeCount {
        // Vulkan guarantees 65535 groups per axis. A second axis is
        // necessary already at 3000² cells with 128 threads per group.
        let groups = (self.len as u32).div_ceil(LANES);
        let rows = groups.div_ceil(65535);
        CubeCount::Static(groups.div_ceil(rows), rows, 1)
    }
}
