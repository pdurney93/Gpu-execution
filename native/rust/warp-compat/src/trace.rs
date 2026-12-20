// SPDX-License-Identifier: AGPL-3.0-only
//! Optional per-thread evidence of submitted, nonempty production kernel
//! invocations. A command merely recorded during capture is not a launch.
//! The caller synchronizes and validates numerical results separately.
use super::*;
use pyo3::types::PyDict;

struct Record {
    module: String,
    name: String,
    id: usize,
    launches: usize,
}
struct Trace {
    target: String,
    records: Vec<Record>,
}
thread_local! {
    static TRACE:RefCell<Option<Trace>>=const {RefCell::new(None)};
}

pub(super) fn record(target: &str, id: usize, module: &str, key: &str, dims: &[usize]) {
    let Some(mut trace) = TRACE.take() else {
        return;
    };
    if trace.target == target && !dims.contains(&0) {
        let mut found = false;
        for item in &mut trace.records {
            if item.id == id && item.module == module && item.name == key {
                item.launches += 1;
                found = true;
                break;
            }
        }
        if !found {
            trace.records.push(Record {
                module: module.into(),
                name: key.into(),
                id,
                launches: 1,
            });
        }
    }
    TRACE.set(Some(trace));
}

#[pyfunction(signature=(device=None))]
fn start_kernel_trace(device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let target = device_name(device)?;
    open(&target)?;
    if let Some(previous) = TRACE.take() {
        TRACE.set(Some(previous));
        return Err(value_error("a kernel trace is already active"));
    }
    TRACE.set(Some(Trace {
        target,
        records: Vec::new(),
    }));
    Ok(())
}

#[pyfunction]
fn stop_kernel_trace(py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
    let Some(trace) = TRACE.take() else {
        return Err(value_error("no active kernel trace"));
    };
    let mut out = Vec::with_capacity(trace.records.len());
    for item in trace.records {
        let row = PyDict::new(py);
        row.set_item("module", item.module)?;
        row.set_item("name", item.name)?;
        row.set_item("translation_id", translation_stamp(item.id))?;
        if let Some(name) = super::requires_empty(item.id) {
            row.set_item("requires_empty", name)?;
        }
        row.set_item("execution_mode", super::execution_mode(item.id))?;
        row.set_item("launches", item.launches)?;
        out.push(row.unbind());
    }
    Ok(out)
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(start_kernel_trace, module)?)?;
    module.add_function(wrap_pyfunction!(stop_kernel_trace, module)?)?;
    Ok(())
}
