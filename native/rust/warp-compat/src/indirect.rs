// SPDX-License-Identifier: AGPL-3.0-only
//! Conservative device-side predicates for captured, direct launches.
//! The Rust plan still submits both grids. Exactly one side gets nonzero
//! workgroups. Keep ordinary host checks for tracing and complex effects.
use super::*;

/// Use the device's calibrated Graph strategy unless a diagnostic run
/// explicitly selects one of the same bounded calibration candidates.
pub(super) fn batch_size(device: &Device, largest: usize) -> PyResult<usize> {
    let key = "GPU_EXECUTION_INDIRECT_BATCH";
    match std::env::var(key) {
        Err(std::env::VarError::NotPresent) => return Ok(device.indirect_batch(largest)),
        Ok(value) => {
            if let Ok(n @ (1 | 2 | 4 | 8 | 16 | 32)) = value.parse::<usize>() {
                return Ok(n);
            }
        }
        _ => {}
    }
    Err(value_error(format!("{key} must be 1, 2, 4, 8, 16 or 32")))
}

fn collect(py: Python<'_>, plan: &[Op], sizes: &mut Vec<usize>) -> PyResult<bool> {
    for op in plan {
        match op {
            Op::Launch(invocation) => {
                if !invocation.contract.supports_indirect() {
                    return Ok(false);
                }
                let [n] = invocation.dims.as_slice() else {
                    return Ok(false);
                };
                if *n == 0 {
                    return Ok(false);
                }
                let mut arrays = Vec::new();
                for value in &invocation.flat {
                    let Ok(array) = value.bind(py).extract::<PyRef<'_, Array>>() else {
                        continue;
                    };
                    // A window may need a staging copy, and overlapping
                    // arguments require a snapshot. Stay on the normal path.
                    if array.window.is_some() || array.host_view.active() {
                        return Ok(false);
                    }
                    let area = array.interval();
                    for previous in &arrays {
                        if area.overlaps(previous) {
                            return Ok(false);
                        }
                    }
                    arrays.push(area);
                }
                if !sizes.contains(n) {
                    sizes.push(*n);
                }
            }
            Op::Replay(child) => {
                if !collect(py, child, sizes)? {
                    return Ok(false);
                }
            }
            _ => return Ok(false),
        }
    }
    Ok(true)
}

fn execute_plan(py: Python<'_>, plan: &[Op], device: &Device) -> PyResult<()> {
    for op in plan {
        match op {
            Op::Launch(call) => execute(
                call.contract.id,
                device,
                &call.dims,
                &bound_args(py, &call.flat),
                &call.storage,
            )?,
            Op::Replay(child) => execute_plan(py, child, device)?,
            _ => return Err(value_error("unexpected indirect operation")),
        }
    }
    Ok(())
}

fn prepare<'a>(
    py: Python<'_>,
    test: &Py<Array>,
    plan: &'a mut gpu_execution::IndirectPlan,
) -> PyResult<(&'a Device, &'a Device)> {
    let condition = test.bind(py).try_borrow()?;
    condition.prepare(py)?;
    let storage = condition.data()?;
    match &*storage {
        Storage::I32(b) => plan.update(b),
        _ => return Err(value_error("expected integer condition")),
    }
    .map_err(value_error)
}

pub(super) fn conditional(
    py: Python<'_>,
    test: &Py<Array>,
    yes: &[Op],
    no: &[Op],
    repeat: bool,
) -> PyResult<bool> {
    // Evidence must have exact launch counts. A skipped grid cannot
    // establish that a kernel actually executed.
    if trace::active() {
        return Ok(false);
    }
    match std::env::var("GPU_EXECUTION_INDIRECT").as_deref() {
        Ok("off") => return Ok(false),
        Ok("auto") | Err(std::env::VarError::NotPresent) => {}
        _ => return Err(value_error("GPU_EXECUTION_INDIRECT must be auto or off")),
    }
    let device = {
        let condition = test.bind(py).try_borrow()?;
        let device = open(&condition.target)?;
        if condition.window.is_some()
            || condition.host_view.active()
            || !matches!(
                device.target(),
                Target::Arc | Target::VulkanSoftware | Target::Vulkan | Target::VulkanIndex(_)
            )
        {
            return Ok(false);
        }
        device
    };
    let mut sizes = Vec::new();
    if !collect(py, yes, &mut sizes)? || !collect(py, no, &mut sizes)? || sizes.is_empty() {
        return Ok(false);
    }
    // Grids are local to this replay. Recollect dimensions and aliases
    // every time a recorded command might have changed its bindings.
    let mut grids = device.indirect_plan(&sizes).map_err(value_error)?;
    if repeat {
        // A false predicate leaves all remaining bodies inactive. Check
        // once per bounded group to retain termination and signal handling.
        let batch = batch_size(&device, sizes.iter().copied().max().unwrap_or(1))?;
        loop {
            for _ in 0..batch {
                let (take, _) = prepare(py, test, &mut grids)?;
                execute_plan(py, yes, take)?;
            }
            py.check_signals()?;
            if !check_condition(py, test)? {
                break;
            }
        }
    } else {
        let (take, skip) = prepare(py, test, &mut grids)?;
        execute_plan(py, yes, take)?;
        execute_plan(py, no, skip)?;
    }
    Ok(true)
}
