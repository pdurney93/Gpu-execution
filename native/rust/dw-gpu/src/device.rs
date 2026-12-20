// SPDX-License-Identifier: AGPL-3.0-only
use crate::kernels::LANES;
use cubecl::{bytes::Bytes, features::TypeUsage, ir::FloatKind, prelude::*, server::Handle};
use dw_core::Result;
use std::str::FromStr;

/// CUDA and ROCm select the first visible device. Software Vulkan is a
/// separate explicit target, even on a machine without a physical GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Vulkan,
    Arc,
    VulkanSoftware,
    Cuda,
    Rocm,
}

impl FromStr for Target {
    type Err = String;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "arc" => Ok(Self::Arc),
            "vulkan" => Ok(Self::Vulkan),
            "vulkan-software" => Ok(Self::VulkanSoftware),
            "cuda" => Ok(Self::Cuda),
            "rocm" => Ok(Self::Rocm),
            _ => Err(format!(
                "unknown device {s}, expected cpu, arc, vulkan, vulkan-software, cuda or rocm"
            )),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Device {
    pub client: Client,
    pub max_len: usize,
    pub driver: Option<String>,
}

impl Device {
    pub fn open(target: Target) -> Result<Self> {
        let device = match target {
            Target::Cuda if !cfg!(feature = "cuda") => {
                return Err("rebuild with --features cuda".into())
            }
            Target::Rocm if !cfg!(feature = "rocm") => {
                return Err("rebuild with --features rocm".into())
            }
            Target::Cuda => cubecl::Device::cuda(0),
            Target::Rocm => cubecl::Device::rocm(0),
            Target::Arc | Target::Vulkan | Target::VulkanSoftware => {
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
        use std::sync::OnceLock;
        // CubeCL registers each Vulkan selector once per process.
        static HARDWARE: OnceLock<Result<Device>> = OnceLock::new();
        static SOFTWARE: OnceLock<Result<Device>> = OnceLock::new();
        static ARC: OnceLock<Result<Device>> = OnceLock::new();
        let entry = match target {
            Target::VulkanSoftware => &SOFTWARE,
            Target::Arc => &ARC,
            _ => &HARDWARE,
        };
        entry.get_or_init(|| Self::init_vulkan(target)).clone()
    }

    #[cfg(feature = "vulkan")]
    fn init_vulkan(target: Target) -> Result<Self> {
        use cubecl::wgpu::{self, RuntimeOptions, Vulkan, WgpuBackend, WgpuDevice, WgpuDeviceKind};
        let kind = match target {
            Target::VulkanSoftware => WgpuDeviceKind::Cpu,
            Target::Arc => crate::vulkan::select_arc(&crate::vulkan_adapters())?
                .kind
                .clone(),
            _ => WgpuDeviceKind::DefaultDevice,
        };
        let dev = WgpuDevice::new(kind).on(WgpuBackend::Vulkan);
        let opts = RuntimeOptions::try_default().map_err(|e| format!("Vulkan options: {e}"))?;
        let setup = wgpu::try_init_setup::<Vulkan>(&dev, opts)
            .map_err(|e| format!("cannot initialise Vulkan: {e}"))?;
        let info = setup.adapter.get_info();
        // Enumeration and registration use separate Vulkan instances. Verify
        // the actual adapter before dispatching even the precision probe.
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
        Self::checked(client, Some(driver))
    }

    fn checked(client: Client, driver: Option<String>) -> Result<Self> {
        let usage = client
            .features()
            .type_usage(ElemType::Float(FloatKind::F64));
        let props = client.properties();
        let name = &props.identity.name;
        if !usage.contains(TypeUsage::Arithmetic) || !usage.contains(TypeUsage::Buffer) {
            return Err(format!("{name} lacks required FP64 support"));
        }
        let hw = &props.hardware;
        if hw.max_units_per_cube < LANES
            || hw.max_cube_dim.0 < LANES
            || !client.features().device_memory_scope
        {
            return Err(format!(
                "{name} lacks required workgroup or storage barrier support"
            ));
        }
        verify_fp64(&client)?;
        let max_len = props.memory.max_page_size.min(u32::MAX as u64) as usize / size_of::<f64>();
        Ok(Self {
            client,
            max_len,
            driver,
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

/// Exercise a real kernel, including scalar binding, FP64 arithmetic,
/// storage and readback. Both expected results would round to 0.5 in FP32.
fn verify_fp64(client: &Client) -> Result<()> {
    let d = Buffer::new(client, 2);
    let b = Buffer::new(client, 2);
    let out = Buffer::new(client, 2);
    let delta = 2_f64.powi(-40);
    d.write(client, &[2., 2.]);
    b.write(client, &[1. + delta, 1. - delta]);
    crate::kernels::first_sweep::launch(
        client,
        out.count(),
        CubeDim::new_1d(LANES),
        d.arg(),
        b.arg(),
        out.arg(),
        1.,
    );
    let bytes = client
        .read_one(out.handle())
        .map_err(|e| format!("FP64 probe dispatch failed: {e:?}"))?;
    if f64::from_bytes(&bytes) != [0.5 + delta / 2., 0.5 - delta / 2.] {
        return Err(format!(
            "{} failed the FP64 arithmetic probe",
            client.properties().identity.name
        ));
    }
    Ok(())
}

/// A separate binding for CSR offsets and columns. The checked kernel
/// signatures use i32 elements, independent of the width of a host usize.
pub(crate) struct Indices {
    handle: Handle,
    len: usize,
}

impl Indices {
    pub fn upload(client: &Client, indices: &[i32]) -> Self {
        let handle = client.empty(size_of_val(indices));
        client.write(
            &handle,
            Bytes::from_bytes_vec(i32::as_bytes(indices).to_vec()),
        );
        Self {
            handle,
            len: indices.len(),
        }
    }

    pub fn arg(&self) -> BufferArg {
        // SAFETY: upload allocates exactly len i32s. Only the checked CSR
        // product binds this buffer, as an immutable i32 slice.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }
}
