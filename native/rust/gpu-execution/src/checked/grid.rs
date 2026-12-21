// SPDX-License-Identifier: AGPL-3.0-only
pub(super) use execution_ir::Grid;

/// Direct shader expansion can cost more than a short solve. Use
/// large shaders only when repeated launches can amortize compilation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ShaderBudget {
    #[default]
    Disabled,
    Compact,
    Large,
}

// Preserve the original queue API.
pub use ShaderBudget as QueueShader;

impl ShaderBudget {
    pub(super) fn parse(key: &str, value: &str) -> super::Result<Self> {
        match value {
            "0" => Ok(Self::Disabled),
            "1" => Ok(Self::Compact),
            "large" => Ok(Self::Large),
            _ => Err(format!("{key} must be 0, 1 or large")),
        }
    }
}

// The queue length lives in device storage. Expand a bounded number
// of workers per logical group without reading the count back to the
// host. Persisted plans also carry the validated workgroup size.
#[derive(Clone, Copy)]
pub(super) struct Settings {
    pub width: usize,
    #[cfg_attr(
        not(any(feature = "vulkan", feature = "cuda", feature = "rocm")),
        allow(dead_code)
    )]
    pub compile: QueueShader,
    #[cfg(any(feature = "vulkan", feature = "rocm", feature = "cuda"))]
    pub lanes: Option<u32>,
    #[cfg(feature = "vulkan")]
    pub calibration: bool,
}

impl Settings {
    pub fn new(width: usize, compile: QueueShader) -> super::Result<Self> {
        if !(1..=4096).contains(&width) {
            return Err("GPU_EXECUTION_QUEUE_WIDTH must be between 1 and 4096".into());
        }
        Ok(Self {
            width,
            compile,
            #[cfg(any(feature = "vulkan", feature = "rocm", feature = "cuda"))]
            lanes: None,
            #[cfg(feature = "vulkan")]
            calibration: false,
        })
    }

    /// Width zero is internal only. An unresolved policy always runs
    /// the original schedule. Explicit widths still require 1..=4096.
    pub const fn automatic(calibration: bool) -> Self {
        #[cfg(not(feature = "vulkan"))]
        let _ = calibration;
        Self {
            width: 0,
            compile: QueueShader::Compact,
            #[cfg(any(feature = "vulkan", feature = "rocm", feature = "cuda"))]
            lanes: None,
            #[cfg(feature = "vulkan")]
            calibration,
        }
    }

    #[cfg(feature = "vulkan")]
    pub fn resolve(
        &mut self,
        device: &super::Device,
        bindings: &[super::Binding<'_>],
        compiled: bool,
    ) {
        use super::Binding;
        let mut records = 0;
        for arg in bindings {
            let count = match arg {
                Binding::Input(x, _, width) => x.elements() / (*width as usize).max(1),
                Binding::Update(x, _, width) => x.elements() / (*width as usize).max(1),
                _ => 0,
            };
            records = records.max(count);
        }
        let family = if compiled {
            crate::tuning::Family::CompiledQueue
        } else {
            crate::tuning::Family::WorkQueue
        };
        if let Some((width, lanes)) = device.tuned_queue(family, records, self.calibration) {
            self.width = width;
            self.lanes = Some(lanes);
        }
    }

    pub fn read() -> super::Result<Self> {
        let width = match std::env::var("GPU_EXECUTION_QUEUE_WIDTH") {
            Err(std::env::VarError::NotPresent) => 1,
            Ok(value) if value == "auto" => 0,
            Ok(value) => value
                .parse::<std::num::NonZeroUsize>()
                .map_err(|_| "invalid GPU_EXECUTION_QUEUE_WIDTH")?
                .get(),
            _ => return Err("invalid GPU_EXECUTION_QUEUE_WIDTH".into()),
        };
        let default = if width == 0 {
            QueueShader::Compact
        } else {
            QueueShader::Disabled
        };
        let compile = match std::env::var("GPU_EXECUTION_QUEUE_SHADER") {
            Err(std::env::VarError::NotPresent) => default,
            Ok(value) => ShaderBudget::parse("GPU_EXECUTION_QUEUE_SHADER", &value)?,
            _ => return Err("invalid GPU_EXECUTION_QUEUE_SHADER".into()),
        };
        if width == 0 {
            // Automatic selection never opts into large shader expansion.
            if compile == QueueShader::Disabled {
                return Self::new(1, compile);
            }
            return Ok(Self::automatic(false));
        }
        Self::new(width, compile)
    }
}
