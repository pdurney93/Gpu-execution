// SPDX-License-Identifier: AGPL-3.0-only
pub(super) use execution_ir::Grid;

// The queue length lives in device storage. Expand a bounded number
// of workers per logical group without reading the count back to the
// host. Physical workgroup sizes still come from plan_launch.
#[derive(Clone, Copy)]
pub(super) struct Settings {
    pub width: usize,
    pub compile: bool,
}

impl Settings {
    pub fn new(width: usize, compile: bool) -> super::Result<Self> {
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
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            _ => return Err("GPU_EXECUTION_QUEUE_SHADER must be 0 or 1".into()),
        };
        Self::new(width, compile)
    }
}
