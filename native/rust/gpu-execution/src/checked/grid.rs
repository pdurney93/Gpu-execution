// SPDX-License-Identifier: AGPL-3.0-only
pub(super) use execution_ir::Grid;

/// Direct shader expansion can cost more than a short solve. Use
/// large shaders only when repeated launches can amortize compilation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum QueueShader {
    #[default]
    Disabled,
    Compact,
    Large,
}

// The queue length lives in device storage. Expand a bounded number
// of workers per logical group without reading the count back to the
// host. Physical workgroup sizes still come from plan_launch.
#[derive(Clone, Copy)]
pub(super) struct Settings {
    pub width: usize,
    pub compile: QueueShader,
}

impl Settings {
    pub fn new(width: usize, compile: QueueShader) -> super::Result<Self> {
        if !(1..=4096).contains(&width) {
            return Err("GPU_EXECUTION_QUEUE_WIDTH must be between 1 and 4096".into());
        }
        Ok(Self { width, compile })
    }

    pub fn read() -> super::Result<Self> {
        let width = match std::env::var("GPU_EXECUTION_QUEUE_WIDTH") {
            Err(std::env::VarError::NotPresent) => 1,
            Ok(value) => value
                .parse()
                .map_err(|_| "invalid GPU_EXECUTION_QUEUE_WIDTH")?,
            _ => return Err("invalid GPU_EXECUTION_QUEUE_WIDTH".into()),
        };
        let compile = match std::env::var("GPU_EXECUTION_QUEUE_SHADER").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => QueueShader::Disabled,
            Ok("1") => QueueShader::Compact,
            Ok("large") => QueueShader::Large,
            _ => return Err("GPU_EXECUTION_QUEUE_SHADER must be 0, 1 or large".into()),
        };
        Self::new(width, compile)
    }
}
