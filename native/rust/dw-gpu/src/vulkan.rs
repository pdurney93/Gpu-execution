// SPDX-License-Identifier: AGPL-3.0-only
//! Vulkan discovery and explicit Intel Arc selection on multi-GPU systems.
use cubecl::wgpu::{
    wgpu::{AdapterInfo, Backends, DeviceType, Features, Instance, InstanceDescriptor},
    WgpuDeviceKind,
};
use dw_core::Result;

/// Driver-reported capabilities. shader_float64 can include emulation.
/// Initialising a Gpu also verifies a dispatch and FP64 readback.
#[derive(Debug)]
pub struct VulkanAdapter {
    pub name: String,
    pub driver: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub kind: WgpuDeviceKind,
    pub shader_float64: bool,
}

impl VulkanAdapter {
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
    adapters
        .into_iter()
        .map(|adapter| {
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
            VulkanAdapter {
                name: info.name,
                driver: format!("{} {}", info.driver, info.driver_info)
                    .trim()
                    .to_owned(),
                vendor_id: info.vendor,
                device_id: info.device,
                kind,
                shader_float64: adapter.features().contains(Features::SHADER_F64),
            }
        })
        .collect()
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
        return Err(format!("{} does not expose Vulkan shaderFloat64. Check the driver and the Arc FP64 notes in docs/rust_gpu.md",arc.name));
    }
    Err("no Intel Arc Vulkan adapter found. Check dw --list-vulkan".into())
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
            name: name.to_owned(),
            driver: String::new(),
            vendor_id,
            device_id: 0,
            kind,
            shader_float64,
        }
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
