// SPDX-License-Identifier: AGPL-3.0-only
//! Stream handles share one ordered device queue. Markers wait for completion,
//! so their timestamps measure elapsed host time across synchronized work.
use super::*;
use std::time::Instant;

#[pyclass(frozen)]
pub(super) struct Stream {
    pub(super) target: String,
}

#[pyclass]
struct Event {
    target: String,
    timing: bool,
    recorded: Option<Instant>,
}

#[pymethods]
impl Event {
    #[new]
    #[pyo3(signature=(device=None, *, enable_timing=false))]
    fn new(device: Option<&Bound<'_, PyAny>>, enable_timing: bool) -> PyResult<Self> {
        Ok(Self {
            target: get_device(device, None)?.alias,
            timing: enable_timing,
            recorded: None,
        })
    }

    #[getter]
    fn device(&self) -> DeviceInfo {
        DeviceInfo {
            alias: self.target.clone(),
        }
    }

    #[getter]
    fn is_complete(&self) -> bool {
        self.recorded.is_some()
    }
}

#[pymethods]
impl Stream {
    #[new]
    #[pyo3(signature=(device=None))]
    fn new(device: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(Self {
            target: get_device(device, None)?.alias,
        })
    }

    #[getter]
    fn device(&self) -> DeviceInfo {
        DeviceInfo {
            alias: self.target.clone(),
        }
    }

    fn __str__(&self) -> &str {
        &self.target
    }

    #[pyo3(signature=(event=None))]
    fn record_event(&self, py: Python<'_>, event: Option<Py<Event>>) -> PyResult<Py<Event>> {
        record_event(py, event, Some(self))
    }

    fn wait_event(&self, event: &Event) -> PyResult<()> {
        if self.target != event.target {
            return Err(value_error("event belongs to another device"));
        }
        synchronize_event(event)
    }
}

#[pyfunction(signature=(device=None))]
fn get_stream(device: Option<&Bound<'_, PyAny>>) -> PyResult<Stream> {
    Stream::new(device)
}

#[pyfunction(signature=(event=None, stream=None))]
fn record_event(
    py: Python<'_>,
    event: Option<Py<Event>>,
    stream: Option<&Stream>,
) -> PyResult<Py<Event>> {
    graph::outside("event recording")?;
    let event = match event {
        Some(event) => event,
        None => Py::new(
            py,
            Event {
                target: stream.map_or_else(context::default_device, |s| s.target.clone()),
                timing: false,
                recorded: None,
            },
        )?,
    };
    {
        let mut e = event.bind(py).try_borrow_mut()?;
        if stream.is_some_and(|s| s.target != e.target) {
            return Err(value_error("stream and event devices differ"));
        }
        open(&e.target)?.synchronize().map_err(value_error)?;
        e.recorded = Some(Instant::now());
    }
    Ok(event)
}

#[pyfunction]
fn synchronize_event(event: &Event) -> PyResult<()> {
    graph::outside("event synchronization")?;
    check_device(&event.target)?;
    event
        .recorded
        .ok_or_else(|| value_error("unrecorded event"))?;
    Ok(())
}

#[pyfunction(signature=(start_event,end_event,synchronize=true))]
fn get_event_elapsed_time(
    start_event: &Event,
    end_event: &Event,
    synchronize: bool,
) -> PyResult<f64> {
    if !start_event.timing || !end_event.timing || start_event.target != end_event.target {
        return Err(value_error("expected timing events from one device"));
    }
    if synchronize {
        synchronize_event(end_event)?;
    }
    let (Some(start), Some(end)) = (start_event.recorded, end_event.recorded) else {
        return Err(value_error("unrecorded event"));
    };
    let dt = end
        .checked_duration_since(start)
        .ok_or_else(|| value_error("events out of order"))?;
    Ok(dt.as_secs_f64() * 1000.)
}

#[pyfunction(signature=(device=None))]
fn get_mempool_used_mem_current(device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    Ok(open(&device_name(device)?)?.stats().allocated_bytes)
}

#[pyfunction(signature=(device=None))]
fn get_mempool_used_mem_high(device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    Ok(open(&device_name(device)?)?.stats().peak_bytes)
}

#[pyfunction(signature=(device=None))]
fn get_mempool_release_threshold(device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    Ok(open(&device_name(device)?)?
        .scratch_stats()
        .map_err(value_error)?
        .limit_bytes)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Event>()?;
    m.add_class::<Stream>()?;
    m.add_function(wrap_pyfunction!(get_stream, m)?)?;
    m.add_function(wrap_pyfunction!(record_event, m)?)?;
    m.add_function(wrap_pyfunction!(synchronize_event, m)?)?;
    m.add_function(wrap_pyfunction!(get_event_elapsed_time, m)?)?;
    m.add_function(wrap_pyfunction!(get_mempool_used_mem_current, m)?)?;
    m.add_function(wrap_pyfunction!(get_mempool_used_mem_high, m)?)?;
    m.add_function(wrap_pyfunction!(get_mempool_release_threshold, m)?)?;
    Ok(())
}
