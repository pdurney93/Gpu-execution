// SPDX-License-Identifier: AGPL-3.0-only
//! Conservative device-side predicates for captured, direct launches.
//! The Rust plan still submits both grids. Exactly one side gets nonzero
//! workgroups. Keep ordinary host checks for tracing and complex effects.
use super::*;

const CHUNK: usize = 8;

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
                    if array.window.is_some() || array.host_view.get().is_some() {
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

fn prepare(py: Python<'_>, test: &Py<Array>, sizes: &[usize]) -> PyResult<(Device, Device)> {
    let condition = test.bind(py).try_borrow()?;
    let storage = condition.data()?;
    match &*storage {
        Storage::I32(b) => b.device().indirect_branches(b, sizes),
        Storage::U32(b) => b.device().indirect_branches(b, sizes),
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
    {
        let condition = test.bind(py).try_borrow()?;
        if condition.window.is_some()
            || condition.host_view.get().is_some()
            || !matches!(
                open(&condition.target)?.target(),
                Target::Arc | Target::VulkanSoftware | Target::Vulkan | Target::VulkanIndex(_)
            )
        {
            return Ok(false);
        }
    }
    let mut sizes = Vec::new();
    if !collect(py, yes, &mut sizes)? || !collect(py, no, &mut sizes)? || sizes.is_empty() {
        return Ok(false);
    }
    if repeat {
        // A false predicate leaves all remaining bodies inactive. Check
        // once per bounded group to retain termination and signal handling.
        loop {
            for _ in 0..CHUNK {
                let (take, _) = prepare(py, test, &sizes)?;
                execute_plan(py, yes, &take)?;
            }
            py.check_signals()?;
            if !check_condition(py, test)? {
                break;
            }
        }
    } else {
        let (take, skip) = prepare(py, test, &sizes)?;
        execute_plan(py, yes, &take)?;
        execute_plan(py, no, &skip)?;
    }
    Ok(true)
}
