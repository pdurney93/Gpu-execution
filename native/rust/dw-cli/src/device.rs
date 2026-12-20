// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::{kcycle::backend::CycleBackend, Result};
#[cfg(feature = "vulkan")]
use serde_json::json;
use serde_json::Value;

#[cfg(feature = "vulkan")]
use dw_gpu::{Gpu, Target};

pub struct Session {
    #[cfg(feature = "vulkan")]
    gpu: Option<Gpu>,
}

impl Session {
    pub fn open(name: &str) -> Result<Self> {
        match name {
            "cpu" => Ok(Self {
                #[cfg(feature = "vulkan")]
                gpu: None,
            }),
            #[cfg(feature = "vulkan")]
            "vulkan" | "vulkan-software" => {
                let target = if name == "vulkan" {
                    Target::Vulkan
                } else {
                    Target::VulkanSoftware
                };
                Ok(Self {
                    gpu: Some(Gpu::new(target)?),
                })
            }
            #[cfg(not(feature = "vulkan"))]
            "vulkan" | "vulkan-software" => {
                Err("rebuild dw-cli with --features vulkan for experimental GPU support".into())
            }
            _ => Err(format!(
                "unknown device {name}, expected cpu, vulkan or vulkan-software"
            )),
        }
    }

    pub fn backend(&mut self) -> Option<&mut dyn CycleBackend> {
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &mut self.gpu {
            return Some(gpu);
        }
        None
    }

    pub fn report(&self) -> Value {
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            return json!({"adapter":gpu.adapter(),"driver":gpu.driver(),"runtime":"CubeCL Vulkan SPIR-V","precision":"fp64",
                "systems":gpu.systems(),"batches":gpu.batches()});
        }
        Value::Null
    }
}
