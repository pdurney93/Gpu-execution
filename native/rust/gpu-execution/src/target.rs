// SPDX-License-Identifier: AGPL-3.0-only
use crate::Result;
use std::str::FromStr;

/// CUDA and ROCm select the first visible device. Software Vulkan is a
/// separate explicit target, even on a machine without a physical GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Cpu,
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
            "cpu" => Ok(Self::Cpu),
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
