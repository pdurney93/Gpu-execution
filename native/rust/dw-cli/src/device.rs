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
            "intel_arc": a.is_arc(), "shader_float64":a.shader_float64
        })).collect()))
    }
    #[cfg(not(feature = "vulkan"))]
    Err("rebuild with --features vulkan to list adapters".into())
}
