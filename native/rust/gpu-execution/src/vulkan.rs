// SPDX-License-Identifier: AGPL-3.0-only
//! Vulkan discovery and explicit Intel Arc selection on multi-GPU systems.
use crate::{Result, Target};
use cubecl::wgpu::{
    wgpu::{AdapterInfo, Backends, DeviceType, Features, Instance, InstanceDescriptor},
    WgpuDeviceKind,
};

/// Driver-reported capabilities. shader_float64 can include emulation.
/// Opening a device also verifies a dispatch and FP64 readback.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub max_buffer_bytes: u64,
    pub max_binding_bytes: u64,
    pub storage_bindings: u32,
    pub max_invocations: u32,
    pub workgroup_size: [u32; 3],
    pub workgroup_storage_bytes: u32,
    pub max_groups_per_axis: u32,
    pub subgroup_sizes: [u32; 2],
    pub float32_atomic: bool,
    pub int64_atomic_min_max: bool,
    pub int64_atomic_all: bool,
    pub timestamp_query: bool,
    pub subgroup: bool,
    pub subgroup_barrier: bool,
    pub indirect_dispatch: bool,
}
#[derive(Debug, Clone)]
pub struct VulkanAdapter {
    pub selector: String,
    pub pci_bus_id: String,
    pub limits: Limits,
    pub name: String,
    pub driver: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub kind: WgpuDeviceKind,
    pub shader_float64: bool,
    pub shader_int64: bool,
}

impl VulkanAdapter {
    pub fn software(&self) -> bool {
        self.kind == WgpuDeviceKind::Cpu
    }
    pub fn vendor(&self) -> &'static str {
        match self.vendor_id {
            0x8086 => "Intel",
            0x10de => "NVIDIA",
            0x1002 | 0x1022 => "AMD",
            0x13b5 => "Arm",
            0x5143 => "Qualcomm",
            0x10005 => "Mesa",
            _ => "Unknown",
        }
    }
    pub fn is_arc(&self) -> bool {
        is_arc(self.vendor_id, &self.name) && self.kind != WgpuDeviceKind::Cpu
    }
}

fn is_arc(vendor: u32, name: &str) -> bool {
    // Some Mesa versions identify discrete Arc by the chip family only.
    vendor == 0x8086
        && name
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|token| {
                ["arc", "dg2", "bmg"]
                    .iter()
                    .any(|family| token.eq_ignore_ascii_case(family))
            })
}

pub(super) fn matches_arc(info: &AdapterInfo) -> bool {
    info.device_type != DeviceType::Cpu && is_arc(info.vendor, &info.name)
}

/// CubeCL indexes Vulkan adapters separately within each device type.
/// Count every adapter, including non-Intel and non-FP64 devices.
pub fn vulkan_adapters() -> Vec<VulkanAdapter> {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::VULKAN,
        ..InstanceDescriptor::new_without_display_handle()
    });
    let adapters = cubecl::future::block_on(instance.enumerate_adapters(Backends::VULKAN));
    let mut counts = std::collections::HashMap::new();
    let mut devices = Vec::new();
    let mut index_hw = 0;
    for adapter in adapters {
        let info = adapter.get_info();
        let index = counts.entry(info.device_type).or_insert(0);
        let kind = match info.device_type {
            DeviceType::DiscreteGpu => WgpuDeviceKind::DiscreteGpu(*index),
            DeviceType::IntegratedGpu => WgpuDeviceKind::IntegratedGpu(*index),
            DeviceType::VirtualGpu => WgpuDeviceKind::VirtualGpu(*index),
            DeviceType::Other => WgpuDeviceKind::Other(*index),
            DeviceType::Cpu => WgpuDeviceKind::Cpu,
        };
        *index += 1;
        let selector = if kind == WgpuDeviceKind::Cpu {
            "vulkan-software".to_string()
        } else {
            let selector = format!("vulkan:{index_hw}");
            index_hw += 1;
            selector
        };
        let f = adapter.features();
        let l = adapter.limits();
        devices.push(VulkanAdapter {
            selector,
            pci_bus_id: info.device_pci_bus_id,
            limits: Limits {
                max_buffer_bytes: l.max_buffer_size,
                max_binding_bytes: l.max_storage_buffer_binding_size,
                storage_bindings: l.max_storage_buffers_per_shader_stage,
                max_invocations: l.max_compute_invocations_per_workgroup,
                workgroup_size: [
                    l.max_compute_workgroup_size_x,
                    l.max_compute_workgroup_size_y,
                    l.max_compute_workgroup_size_z,
                ],
                workgroup_storage_bytes: l.max_compute_workgroup_storage_size,
                max_groups_per_axis: l.max_compute_workgroups_per_dimension,
                subgroup_sizes: [info.subgroup_min_size, info.subgroup_max_size],
                float32_atomic: f.contains(Features::SHADER_FLOAT32_ATOMIC),
                int64_atomic_min_max: f.contains(Features::SHADER_INT64_ATOMIC_MIN_MAX),
                int64_atomic_all: f.contains(Features::SHADER_INT64_ATOMIC_ALL_OPS),
                timestamp_query: f.contains(Features::TIMESTAMP_QUERY),
                subgroup: f.contains(Features::SUBGROUP),
                subgroup_barrier: f.contains(Features::SUBGROUP_BARRIER),
                indirect_dispatch: adapter
                    .get_downlevel_capabilities()
                    .flags
                    .contains(cubecl::wgpu::wgpu::DownlevelFlags::INDIRECT_EXECUTION),
            },
            name: info.name,
            driver: format!("{} {}", info.driver, info.driver_info)
                .trim()
                .to_owned(),
            vendor_id: info.vendor,
            device_id: info.device,
            kind,
            shader_int64: adapter.features().contains(Features::SHADER_INT64),
            shader_float64: adapter.features().contains(Features::SHADER_F64),
        });
    }
    devices
}

pub(super) fn select(target: Target, adapters: &[VulkanAdapter]) -> Result<&VulkanAdapter> {
    if target == Target::Arc {
        return select_arc(adapters);
    }
    let mut fallback = None;
    let mut index = 0;
    for adapter in adapters {
        if adapter.software() {
            if target == Target::VulkanSoftware {
                return Ok(adapter);
            }
            continue;
        }
        if target == Target::VulkanIndex(index) {
            return Ok(adapter);
        }
        if target == Target::Vulkan {
            if adapter.shader_float64 {
                return Ok(adapter);
            }
            if fallback.is_none() {
                fallback = Some(adapter);
            }
        }
        index += 1;
    }
    match fallback {
        Some(adapter) => Ok(adapter),
        None => Err(format!(
            "{target:?} unavailable, {index} hardware Vulkan adapters visible"
        )),
    }
}

pub(super) fn select_arc(adapters: &[VulkanAdapter]) -> Result<&VulkanAdapter> {
    if let Some(adapter) = adapters
        .iter()
        .filter(|a| a.is_arc() && a.shader_float64)
        .min_by_key(|a| !matches!(a.kind, WgpuDeviceKind::DiscreteGpu(_)))
    {
        return Ok(adapter);
    }
    if let Some(arc) = adapters.iter().find(|a| a.is_arc()) {
        return Err(format!("{} does not expose Vulkan shaderFloat64. Check the driver and the Arc FP64 notes in the device guide",arc.name));
    }
    Err("no Intel Arc Vulkan adapter found. Check vulkan_adapters()".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(
        vendor_id: u32,
        name: &str,
        kind: WgpuDeviceKind,
        shader_float64: bool,
    ) -> VulkanAdapter {
        VulkanAdapter {
            selector: String::new(),
            pci_bus_id: String::new(),
            limits: Limits::default(),
            name: name.to_owned(),
            driver: String::new(),
            vendor_id,
            device_id: 0,
            kind,
            shader_float64,
            shader_int64: true,
        }
    }

    #[test]
    fn hardware_index_never_counts_software() {
        let cards = [
            adapter(0x10005, "cpu", WgpuDeviceKind::Cpu, true),
            adapter(0x1002, "first", WgpuDeviceKind::IntegratedGpu(0), false),
            adapter(0x10de, "second", WgpuDeviceKind::DiscreteGpu(0), true),
        ];
        assert_eq!(
            select("vulkan:0".parse().unwrap(), &cards).unwrap().name,
            "first"
        );
        assert_eq!(select(Target::Vulkan, &cards).unwrap().name, "second");
        assert!(select(Target::VulkanIndex(2), &cards).is_err());
        assert!(select(Target::Vulkan, &cards[..1]).is_err());
        assert!(select(Target::VulkanSoftware, &cards).unwrap().software());
        assert!("vulkan:-1".parse::<Target>().is_err());
    }
    #[test]
    fn arc_selection_never_falls_through_to_another_gpu() {
        use WgpuDeviceKind::{DiscreteGpu, IntegratedGpu};
        let mut cards = vec![
            adapter(0x10de, "NVIDIA", DiscreteGpu(0), true),
            adapter(0x8086, "Intel(R) UHD Graphics", IntegratedGpu(0), true),
            adapter(0x1002, "Arc", DiscreteGpu(1), true),
            adapter(
                0x8086,
                "Intel(R) Arc(TM) A770 Graphics",
                DiscreteGpu(2),
                false,
            ),
            adapter(0x8086, "Intel(R) Arc(TM) Graphics", IntegratedGpu(1), true),
            adapter(
                0x8086,
                "Intel(R) Arc(TM) B580 Graphics (BMG G21)",
                DiscreteGpu(3),
                true,
            ),
        ];
        assert!(select_arc(&cards[..3]).is_err());
        assert!(select_arc(&cards[..4])
            .unwrap_err()
            .contains("shaderFloat64"));
        assert_eq!(select_arc(&cards[..5]).unwrap().kind, IntegratedGpu(1));
        assert_eq!(select_arc(&cards).unwrap().kind, DiscreteGpu(3));
        cards[3].shader_float64 = true;
        assert_eq!(select_arc(&cards).unwrap().kind, DiscreteGpu(2));
        assert!(is_arc(0x8086, "Intel(R) Graphics (DG2)"));
        assert!(!is_arc(0x8086, "Other architecture"));
    }
}
