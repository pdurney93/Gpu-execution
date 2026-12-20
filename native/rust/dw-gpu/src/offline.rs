// SPDX-License-Identifier: AGPL-3.0-only
//! Compile every hot-path specialization without a driver. Building the
//! host executable alone never lowers a #[cube] kernel to device code.
use super::kernels::*;
use super::surface::{li_limit, li_momentum, li_update};
use cubecl::{
    ir::{HardwareProperties, MemoryDeviceProperties},
    prelude::*,
    Compiler, CubeKernel,
};
use std::sync::Arc;

fn kernels(wave: u32, mut check: impl FnMut(KernelDefinition)) {
    let hardware = HardwareProperties {
        plane_size_min: wave,
        plane_size_max: wave,
        load_width: 128,
        max_bindings: 32,
        max_shared_memory_size: 32768,
        max_cube_count: (65535, 65535, 65535),
        max_units_per_cube: 256,
        max_cube_dim: (256, 256, 64),
        max_vector_size: VectorSize::MAX,
        vector_register_count: None,
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        last_level_cache_size: None,
        cube_mma_reserved_shared_memory: 0,
    };
    let mut device = DeviceProperties::new(
        Default::default(),
        MemoryDeviceProperties::new(1 << 30, 256),
        hardware,
        cubecl::profile::TimingMethod::Device,
        Default::default(),
    );
    device.features.device_memory_scope = true;
    let device = Arc::new(device);
    let buf = || BufferCompilationArg { inplace: None };
    // Buffers are distinct and runtime scalars take () as their compilation
    // argument. Keep the same checked addressing as the real launches.
    macro_rules! emit {
        ($module:ident::$kernel:ident, $($arg:expr),+) => {
            check($module::$kernel::new(
                KernelSettings::new(*CubeDim::new_1d(LANES), ExecutionMode::Checked, AddressType::U32),
                device.clone(),
                Arc::new(TargetProperties::default()),
                $($arg),+
            ).define())
        }
    }
    emit!(
        csr_product::CsrProduct,
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf()
    );
    for rounded in [true, false] {
        emit!(
            li_momentum::LiMomentum,
            buf(),
            buf(),
            buf(),
            buf(),
            buf(),
            (),
            (),
            (),
            (),
            rounded
        );
    }
    emit!(li_limit::LiLimit, buf(), buf(), buf(), (), (), (), ());
    emit!(
        li_update::LiUpdate,
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        (),
        (),
        (),
        ()
    );
    emit!(dot_blocks::DotBlocks, buf(), buf(), buf(), buf());
    emit!(normalize::Normalize, buf(), ());
    for precondition in [true, false] {
        emit!(axpy::Axpy, buf(), buf(), buf(), (), precondition);
    }
    emit!(first_sweep::FirstSweep, buf(), buf(), buf(), ());
    for op in [SMOOTH, PRODUCT, RESIDUAL] {
        emit!(
            stencil::Stencil,
            buf(),
            buf(),
            buf(),
            buf(),
            buf(),
            buf(),
            (),
            (),
            op
        );
    }
    for flag in [true, false] {
        emit!(restrict::Restrict, buf(), buf(), buf(), (), flag);
        emit!(products::Products, buf(), buf(), buf(), buf(), buf(), flag);
        emit!(update::Update, buf(), buf(), buf(), flag);
    }
    emit!(prolong::Prolong, buf(), buf(), buf(), ());
    emit!(
        coarse::Coarse,
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        (),
        ()
    );
    for op in [PROJECT, STEP, COMBINE] {
        emit!(scale::Scale, buf(), buf(), buf(), (), op);
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_fp64() {
    use cubecl::{wgpu::SpirvCompiler, VulkanCompilationOptions, WgpuCompilationOptions};
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let options = WgpuCompilationOptions {
        supports_vulkan_compiler: true,
        supports_u64: true,
        vulkan: VulkanCompilationOptions {
            max_spirv_version: (1, 6),
            max_vector_size: 4,
            push_constant_size: 128,
            ..Default::default()
        },
        ..Default::default()
    };
    kernels(16, |k| {
        let module = SpirvCompiler.compile(k, &options).unwrap();
        assert!(module.to_string().contains("OpCapability Float64"));
        if std::env::var("DW_SPIRV_VAL").as_deref() == Ok("1") {
            let mut child = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3", "-"])
                .stdin(Stdio::piped())
                .spawn()
                .expect("install SPIRV-Tools for DW_SPIRV_VAL=1");
            let bytes: Vec<_> = module
                .assembled_module
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            assert!(child.wait().unwrap().success());
        }
    });
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_fp64() {
    use cubecl::{
        cuda::{CudaCompilationOptions, CudaCompiler, CudaRepresentation},
        ir::nvidia::SmArch,
    };
    let options = CudaCompilationOptions {
        arch: Some(SmArch::new(80, false)),
        ..Default::default()
    };
    kernels(32, |k| {
        let CudaRepresentation::Llvm(module) =
            CudaCompiler::default().compile(k, &options).unwrap()
        else {
            panic!("expected PTX");
        };
        let bytes: Vec<_> = module.ptx.into_iter().map(|c| c as u8).collect();
        let ptx = std::str::from_utf8(&bytes).unwrap();
        assert!(ptx.contains(".entry") && ptx.contains(".f64"));
    });
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_fp64() {
    use cubecl::{
        hip::{HipCompilationOptions, HipCompiler, HipRepresentation},
        ir::amd::GfxArch,
    };
    let options = HipCompilationOptions {
        arch: Some(GfxArch::parse("gfx90a")),
        ..Default::default()
    };
    kernels(64, |k| {
        let HipRepresentation::Llvm(module) = HipCompiler::default().compile(k, &options).unwrap()
        else {
            panic!("expected AMDGPU code object");
        };
        assert!(module.ir.contains("double"));
        assert!(module.code_object.starts_with(b"\x7fELF"));
    });
}
