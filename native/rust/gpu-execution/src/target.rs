// SPDX-License-Identifier: AGPL-3.0-only
use crate::Result;
use std::str::FromStr;

/// CUDA and ROCm select the first visible device. Software Vulkan is a
/// separate explicit target, even on a machine without a physical GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Cpu,
    Vulkan,
    VulkanIndex(usize),
    Arc,
    VulkanSoftware,
    Cuda,
    Rocm,
}

fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

impl FromStr for Target {
    type Err = String;
    fn from_str(s: &str) -> Result<Self> {
        if let Some(index) = s.strip_prefix("vulkan:") {
            if !index.is_empty() && index.bytes().all(is_digit) {
                if let Ok(i) = index.parse::<usize>() {
                    return Ok(Self::VulkanIndex(i));
                }
            }
            return Err(format!("invalid physical Vulkan index {index:?}"));
        }
        match s {
            "cpu" => Ok(Self::Cpu),
            "arc" => Ok(Self::Arc),
            "vulkan" => Ok(Self::Vulkan),
            "vulkan-software" => Ok(Self::VulkanSoftware),
            "cuda" | "cuda:0" => Ok(Self::Cuda),
            "rocm" => Ok(Self::Rocm),
            _ => Err(format!(
                "unknown device {s}, expected cpu, arc, vulkan, vulkan:N, vulkan-software, cuda or rocm"
            )),
        }
    }
}
