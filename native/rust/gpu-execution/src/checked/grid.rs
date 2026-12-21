// SPDX-License-Identifier: AGPL-3.0-only
pub(super) use execution_ir::Grid;

// The queue length lives in device storage. Expand a bounded number
// of workers per logical group without reading the count back to the
// host. Physical workgroup sizes still come from plan_launch.
pub(super) fn queue_width() -> super::Result<usize> {
    match std::env::var("GPU_EXECUTION_QUEUE_WIDTH") {
        Err(std::env::VarError::NotPresent) => Ok(1),
        Ok(value) => match value.parse::<usize>() {
            Ok(n @ 1..=4096) => Ok(n),
            _ => Err("GPU_EXECUTION_QUEUE_WIDTH must be between 1 and 4096".into()),
        },
        _ => Err("invalid GPU_EXECUTION_QUEUE_WIDTH".into()),
    }
}
