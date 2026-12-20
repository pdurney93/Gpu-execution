// SPDX-License-Identifier: AGPL-3.0-only
use crate::{Result, Target, LANES};
use cubecl::{bytes::Bytes, features::TypeUsage, ir::FloatKind, prelude::*, server::Handle};
#[derive(Clone)]
pub struct Accelerator {
    pub client: Client,
    pub max_len: usize,
    pub driver: Option<String>,
}

impl Accelerator {
    pub fn open(target: Target) -> Result<Self> {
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
        static HARDWARE: OnceLock<Result<Accelerator>> = OnceLock::new();
        static SOFTWARE: OnceLock<Result<Accelerator>> = OnceLock::new();
        static ARC: OnceLock<Result<Accelerator>> = OnceLock::new();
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

/// Low-level typed storage for CubeCL clients. The portable kernel API
/// additionally checks the owning session before launching.
pub struct RawBuffer<T: CubeElement> {
    handle: Handle,
    len: usize,
    element: std::marker::PhantomData<T>,
}

impl<T: CubeElement> RawBuffer<T> {
    pub fn new(client: &Client, len: usize) -> Self {
        assert!(len > 0 && len <= u32::MAX as usize / size_of::<T>());
        Self {
            handle: client.empty(len * size_of::<T>()),
            len,
            element: Default::default(),
        }
    }
    pub fn upload(client: &Client, data: &[T]) -> Self {
        let buf = Self::new(client, data.len());
        buf.write(client, data);
        buf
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
        // SAFETY: new allocates exactly len T elements. The handle always
        // refers to the complete allocation, never to an offset or view.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }
    pub fn count(&self) -> CubeCount {
        count(self.len)
    }
}

pub fn count(len: usize) -> CubeCount {
    let groups = (len as u32).div_ceil(LANES);
    // Vulkan guarantees 65535 groups per axis. Flatten across both axes.
    let rows = groups.div_ceil(65535);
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
