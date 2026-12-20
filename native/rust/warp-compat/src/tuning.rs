// SPDX-License-Identifier: AGPL-3.0-only
//! Optional Python access to the same offline Rust calibration API.
use super::*;
use gpu_execution::tuning::{devices, Options};
use std::time::Duration;

fn report(py: Python<'_>, data: serde_json::Result<String>) -> PyResult<Py<PyAny>> {
    let json = data.map_err(|_| value_error("could not serialize tuning report"))?;
    Ok(py.import("json")?.call_method1("loads", (json,))?.unbind())
}
fn options(
    seconds: Option<u64>,
    exhaustive: bool,
    family: Option<&str>,
    precision: Option<&str>,
    size: Option<&str>,
) -> PyResult<Options> {
    let seconds = seconds.unwrap_or(if exhaustive { 240 } else { 60 });
    if !(1..=86400).contains(&seconds) {
        return Err(value_error("expected 1 to 86400 seconds"));
    }
    macro_rules! filter {
        ($input:expr) => {
            match $input {
                None => None,
                Some(name) => Some(
                    serde_json::from_value(serde_json::Value::String(name.to_owned()))
                        .map_err(|_| value_error(concat!("invalid tuning ", stringify!($input))))?,
                ),
            }
        };
    }
    Ok(Options {
        budget: Duration::from_secs(seconds),
        exhaustive,
        family: filter!(family),
        precision: filter!(precision),
        size: filter!(size),
    })
}

#[pyfunction]
fn tuning_devices(py: Python<'_>) -> PyResult<Py<PyAny>> {
    graph::outside("Vulkan probes")?;
    report(py, serde_json::to_string(&devices()))
}

#[pyfunction(signature=(device=None))]
fn tuning_profile(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
    let d = open(&device_name(device)?)?;
    report(
        py,
        serde_json::to_string(&d.tuning_profile().map_err(value_error)?),
    )
}
#[pyfunction(signature=(device=None))]
fn reset_tuning(device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    graph::outside("tuning reset")?;
    open(&device_name(device)?)?
        .reset_tuning()
        .map_err(value_error)
}
#[pyfunction(signature=(device=None,*,seconds=None,exhaustive=false,family=None,precision=None,size=None))]
fn tune(
    py: Python<'_>,
    device: Option<&Bound<'_, PyAny>>,
    seconds: Option<u64>,
    exhaustive: bool,
    family: Option<&str>,
    precision: Option<&str>,
    size: Option<&str>,
) -> PyResult<Py<PyAny>> {
    graph::outside("Vulkan calibration")?;
    let opts = options(seconds, exhaustive, family, precision, size)?;
    let d = open(&device_name(device)?)?;
    let result = d.tune(&opts).map_err(value_error)?;
    report(py, serde_json::to_string(&result))
}
#[pyfunction(signature=(device=None,*,seconds=None,exhaustive=false,family=None,precision=None,size=None))]
fn benchmark(
    py: Python<'_>,
    device: Option<&Bound<'_, PyAny>>,
    seconds: Option<u64>,
    exhaustive: bool,
    family: Option<&str>,
    precision: Option<&str>,
    size: Option<&str>,
) -> PyResult<Py<PyAny>> {
    graph::outside("Vulkan benchmark")?;
    let opts = options(seconds, exhaustive, family, precision, size)?;
    let d = open(&device_name(device)?)?;
    let result = d.benchmark(&opts).map_err(value_error)?;
    report(py, serde_json::to_string(&result))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tuning_devices, m)?)?;
    m.add_function(wrap_pyfunction!(tuning_profile, m)?)?;
    m.add_function(wrap_pyfunction!(reset_tuning, m)?)?;
    m.add_function(wrap_pyfunction!(tune, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark, m)?)?;
    Ok(())
}
