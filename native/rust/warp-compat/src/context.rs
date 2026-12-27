// SPDX-License-Identifier: AGPL-3.0-only
//! Host context managers and headless imports for applications using optional rendering.
use super::*;
use std::time::Instant;

thread_local! {
    static DEFAULT: RefCell<Option<String>> = const { RefCell::new(None) };
}

pub(super) fn default_device() -> String {
    if let Some(device) = DEFAULT.with_borrow(Clone::clone) {
        return device;
    }
    match std::env::var("GPU_EXECUTION_DEVICE") {
        Ok(name) => name,
        Err(_) => "cpu".into(),
    }
}

#[pyclass(unsendable, module = "warp")]
struct ScopedDevice {
    #[pyo3(get)]
    device: Py<DeviceInfo>,
    saved: Option<Option<String>>,
}

#[pymethods]
impl ScopedDevice {
    #[new]
    #[pyo3(signature=(device))]
    fn new(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let resolved = get_device(device, None)?;
        Ok(Self {
            device: Py::new(py, resolved)?,
            saved: None,
        })
    }

    fn __enter__(&mut self, py: Python<'_>) -> PyResult<Py<DeviceInfo>> {
        if self.saved.is_some() {
            return Err(value_error("ScopedDevice already entered"));
        }
        let alias = self.device.borrow(py).alias.clone();
        self.saved = Some(DEFAULT.replace(Some(alias)));
        Ok(self.device.clone_ref(py))
    }

    fn __exit__(
        &mut self,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let Some(previous) = self.saved.take() else {
            return Err(value_error("ScopedDevice was not entered"));
        };
        DEFAULT.set(previous);
        Ok(())
    }
}

#[pyclass(module = "warp")]
struct ScopedTimer {
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    active: bool,
    print: bool,
    #[pyo3(get)]
    elapsed: f64,
    start: Option<Instant>,
}

#[pymethods]
impl ScopedTimer {
    #[new]
    #[pyo3(signature=(name, active=true, print=true))]
    fn new(name: String, active: bool, print: bool) -> Self {
        Self {
            name,
            active,
            print,
            elapsed: 0.0,
            start: None,
        }
    }

    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        if slf.start.is_some() {
            return Err(value_error("ScopedTimer already entered"));
        }
        if slf.active {
            slf.start = Some(Instant::now());
        }
        Ok(slf)
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if let Some(start) = self.start.take() {
            self.elapsed = start.elapsed().as_secs_f64() * 1000.0;
            if self.print {
                let message = format!("{} took {:.2} ms", self.name, self.elapsed);
                py.import("builtins")?.call_method1("print", (message,))?;
            }
        }
        Ok(())
    }
}

#[pyfunction(name="UsdRenderer",signature=(*_args, **_kwargs))]
fn usd_renderer(
    _args: &Bound<'_, PyTuple>,
    _kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<()> {
    Err(unsupported(
        "USD rendering is unavailable, select headless execution",
    ))
}

// Both wp.array2d(dtype=float) and wp.array2d[float] describe a rank-two
// array. Calling an alias with data still uses the regular array constructor.
#[pyclass(frozen, module = "warp")]
struct RankedArray {
    rank: usize,
}

#[pymethods]
impl RankedArray {
    #[pyo3(signature=(*args, **kwargs))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options = match kwargs {
            Some(values) => values.copy()?,
            None => pyo3::types::PyDict::new(py),
        };
        options.set_item("ndim", self.rank)?;
        py.get_type::<Array>().call(args, Some(&options))
    }

    fn __getitem__(&self, dtype: &Bound<'_, PyAny>) -> PyResult<Array> {
        if dtype.is_instance_of::<PyTuple>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "wp.array{}d expects a single dtype",
                self.rank
            )));
        }
        Array::new(
            dtype.py(),
            None,
            Some(dtype),
            None,
            Some(self.rank),
            None,
            false,
            true,
            None,
            None,
            false,
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for rank in 1..=3 {
        m.add(format!("array{rank}d").as_str(), RankedArray { rank })?;
    }
    m.add_class::<ScopedDevice>()?;
    m.add_class::<ScopedTimer>()?;
    let render = PyModule::new(m.py(), "warp.render")?;
    render.add_function(wrap_pyfunction!(usd_renderer, &render)?)?;
    m.add("render", &render)?;
    m.py()
        .import("sys")?
        .getattr("modules")?
        .set_item("warp.render", render)?;
    for alias in ["vec2", "vec3", "vec4"] {
        m.add(alias, m.getattr(format!("{alias}f"))?)?;
    }
    Ok(())
}
