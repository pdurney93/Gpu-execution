// SPDX-License-Identifier: AGPL-3.0-only
//! Opt-in CubeCL SPIR-V storage. CubeCL already keys artifacts by build,
//! launch mode and full specialized shader. Scope the process environment
//! to the driver's capabilities and platform compiler configuration too.
use super::{Result, VulkanAdapter};
use cubecl::config::{cache::CacheConfig, CubeClRuntimeConfig, RuntimeConfig};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::OnceLock;

fn namespace(adapters: &[VulkanAdapter], config: &CubeClRuntimeConfig) -> String {
    let mut hash = DefaultHasher::new();
    env!("GPU_EXECUTION_RUNTIME").hash(&mut hash);
    env!("GPU_EXECUTION_COMPILER").hash(&mut hash);
    format!("{adapters:?}").hash(&mut hash);
    format!("{:?}", config.compilation).hash(&mut hash);
    for key in [
        "WARP_FLOAT",
        "WARP_CHECKED",
        "WARP_ORDERED",
        "GPU_EXECUTION_STRUCTURED_SHADER",
    ] {
        std::env::var_os(key).hash(&mut hash);
    }
    format!("vulkan-{:016x}", hash.finish())
}

pub(super) fn configure(adapters: &[VulkanAdapter]) -> Result<()> {
    let Some(root) = std::env::var_os("GPU_EXECUTION_SPIRV_CACHE") else {
        return Ok(());
    };
    let root = PathBuf::from(root);
    if !root.is_absolute() {
        return Err("GPU_EXECUTION_SPIRV_CACHE requires an absolute, trusted directory".into());
    }
    // One CubeCL environment per process. Within it CubeCL distinguishes
    // devices by vendor and device only. Reject ambiguous driver bindings.
    for (i, a) in adapters.iter().enumerate() {
        if adapters[..i].iter().any(|b| {
            a.vendor_id == b.vendor_id
                && a.device_id == b.device_id
                && (a.driver != b.driver || a.limits != b.limits)
        }) {
            return Err(
                "indistinguishable Vulkan cache targets with different drivers or limits".into(),
            );
        }
    }
    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.compilation.cache = true;
    let name = namespace(adapters, &config);
    static ACTIVE: OnceLock<(PathBuf, String)> = OnceLock::new();
    if let Some(active) = ACTIVE.get() {
        if active != &(root, name) {
            return Err("Vulkan shader cache environment changed after initialization".into());
        }
        return Ok(());
    }
    config.environment.name.clone_from(&name);
    config.environment.path = CacheConfig::Directory(root.clone());
    if !CubeClRuntimeConfig::try_set(config) {
        return Err("Vulkan shader cache must be selected before CubeCL initialization".into());
    }
    let _ = ACTIVE.set((root, name));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::wgpu::WgpuDeviceKind;

    #[test]
    fn namespace_tracks_driver_and_binding_limits() {
        let config = CubeClRuntimeConfig::from_current_dir();
        let mut cards = [VulkanAdapter {
            selector: String::new(),
            pci_bus_id: String::new(),
            limits: Default::default(),
            name: "test".into(),
            driver: "v1".into(),
            vendor_id: 1,
            device_id: 2,
            kind: WgpuDeviceKind::DiscreteGpu(0),
            shader_float64: true,
            shader_int64: true,
        }];
        let first = namespace(&cards, &config);
        assert_eq!(namespace(&cards, &config), first);
        cards[0].driver = "v2".into();
        let second = namespace(&cards, &config);
        assert_ne!(first, second);
        cards[0].limits.storage_bindings = 16;
        assert_ne!(second, namespace(&cards, &config));
    }
}
