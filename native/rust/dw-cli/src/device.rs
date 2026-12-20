// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::{kcycle::backend::CycleBackend, Result};
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
use serde_json::json;
use serde_json::Value;

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
use dw_gpu::Gpu;

pub struct Session {
    host: dw_core::sparse::Cpu,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    gpu: Option<Gpu>,
}

impl Session {
    pub fn open(name: &str) -> Result<Self> {
        match name {
            "cpu" => Ok(Self {
                host: dw_core::sparse::Cpu,
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                gpu: None,
            }),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            _ => Ok(Self {
                host: dw_core::sparse::Cpu,
                gpu: Some(Gpu::new(name.parse()?)?),
            }),
            #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
            _ => {
                let feature = match name {
                    "arc" | "vulkan" | "vulkan-software" => "vulkan",
                    v if v.starts_with("vulkan:") => "vulkan",
                    "cuda" | "rocm" => name,
                    _ => return Err(format!("unknown device {name}")),
                };
                Err(format!(
                    "rebuild dw-cli with --features {feature} for experimental GPU support"
                ))
            }
        }
    }

    pub fn coupled(&mut self) -> &mut dyn dw_coupling::Backend {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(gpu) = &mut self.gpu {
            return gpu;
        }
        &mut self.host
    }

    pub fn backend(&mut self) -> Option<&mut dyn CycleBackend> {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(gpu) = &mut self.gpu {
            return Some(gpu);
        }
        None
    }

    pub fn report(&self) -> Value {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(gpu) = &self.gpu {
            return json!({"adapter":gpu.adapter(),"driver":gpu.driver(),"runtime":gpu.runtime(),"precision":"fp64",
                "systems":gpu.systems(),"batches":gpu.batches()});
        }
        Value::Null
    }
}

pub fn list_vulkan() -> Result<Value> {
    #[cfg(feature = "vulkan")]
    {
        Ok(Value::Array(dw_gpu::vulkan_adapters().into_iter().map(|a| json!({
            "name": a.name, "driver": a.driver, "kind":format!("{:?}",a.kind),
            "vendor_id":format!("{:#06x}",a.vendor_id), "device_id":format!("{:#06x}",a.device_id),
            "selector":a.selector, "vendor":a.vendor(),"pci_bus_id":a.pci_bus_id,
            "software":a.software(),"intel_arc": a.is_arc(),"shader_float32":true, "shader_float64":a.shader_float64,
            "memory_budget_bytes":Value::Null,"max_buffer_bytes":a.limits.max_buffer_bytes,
            "max_storage_binding_bytes":a.limits.max_binding_bytes,"storage_bindings":a.limits.storage_bindings,
            "max_workgroup_invocations":a.limits.max_invocations,"workgroup_size":a.limits.workgroup_size,
            "workgroup_storage_bytes":a.limits.workgroup_storage_bytes,"max_groups_per_axis":a.limits.max_groups_per_axis,
            "subgroup_sizes":a.limits.subgroup_sizes,"subgroups":a.limits.subgroup,
            "subgroup_barrier":a.limits.subgroup_barrier,"fp32_atomics":a.limits.float32_atomic,
            "indirect_dispatch":a.limits.indirect_dispatch
        })).collect()))
    }
    #[cfg(not(feature = "vulkan"))]
    Err("rebuild with --features vulkan to list adapters".into())
}
