// SPDX-License-Identifier: AGPL-3.0-only
//! Declarations can be imported before the application selects a solver.
//! Unsupported device code fails when used.
use super::*;

#[pyfunction(signature=(device=None))]
fn synchronize_device(device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    open(&device_name(device)?)?
        .synchronize()
        .map_err(value_error)
}

#[pyfunction]
fn synchronize() -> PyResult<()> {
    if let Some(devices) = DEVICES.get() {
        let all = devices
            .lock()
            .map_err(|_| value_error("device registry unavailable"))?
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for d in all {
            d.synchronize().map_err(value_error)?;
        }
    }
    Ok(())
}

#[pyfunction(signature=(shape,value,dtype=None,device=None))]
fn full(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<Array> {
    let mut a = empty(py, shape, dtype, device, false)?;
    a.fill_(value)?;
    Ok(a)
}
#[pyfunction(signature=(shape,dtype=None,device=None))]
fn ones(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<Array> {
    full(
        py,
        shape,
        &1i32.into_pyobject(py)?.into_any(),
        dtype,
        device,
    )
}

#[pyfunction]
fn ones_like(py: Python<'_>, src: &Array) -> PyResult<Array> {
    let mut a = empty_like(py, src)?;
    a.fill_(&1i32.into_pyobject(py)?.into_any())?;
    Ok(a)
}

#[pyfunction(name="clone",signature=(src,device=None))]
fn clone_array(
    py: Python<'_>,
    src: &mut Array,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<Array> {
    let name = if device.is_none() {
        src.target.clone()
    } else {
        device_name(device)?
    };
    let mut a = Array::allocate(
        py,
        src.dims.clone(),
        src.dtype_name.clone(),
        name,
        None,
        false,
    )?;
    copy(py, &mut a, src, 0, 0, None)?;
    Ok(a)
}

#[pyfunction]
fn constant(value: Py<PyAny>) -> Py<PyAny> {
    value
}

// The static compiler decides whether a call inside a kernel can be translated.
#[pyfunction]
fn func(function: Py<PyAny>) -> Py<PyAny> {
    function
}

#[pyclass]
struct NativeDeclaration;
#[pymethods]
impl NativeDeclaration {
    fn __call__(&self, function: &Bound<'_, PyAny>) -> PyResult<Kernel> {
        Ok(Kernel {
            key: function.getattr("__name__")?.extract()?,
            compiled: Err("native code snippets are unsupported".into()),
        })
    }
}
#[pyfunction]
fn func_native(_source: &str) -> NativeDeclaration {
    NativeDeclaration
}

#[pyfunction]
fn overload(kernel: &Kernel, _signature: &Bound<'_, PyAny>) -> Kernel {
    Kernel {
        key: kernel.key.clone(),
        compiled: Err("dynamic kernel overloads are unsupported".into()),
    }
}

#[pyfunction]
fn vector<'py>(
    py: Python<'py>,
    length: usize,
    dtype: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if length == 0 {
        return Err(value_error("vector length must be positive"));
    }
    py.import("numpy")?
        .getattr("dtype")?
        .call1(((dtype, (length,)),))
}

#[pyfunction]
fn type_size_in_bytes(py: Python<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<usize> {
    py.import("numpy")?
        .getattr("dtype")?
        .call1((dtype,))?
        .getattr("itemsize")?
        .extract()
}

#[pyfunction(signature=(device=None))]
fn device_stats(device: Option<&Bound<'_, PyAny>>) -> PyResult<HashMap<&'static str, usize>> {
    let stats = open(&device_name(device)?)?.stats();
    macro_rules! fields { ($($name:ident),*)=>{HashMap::from([$( (stringify!($name),stats.$name) ),*])}; }
    Ok(fields!(
        allocations,
        allocated_bytes,
        peak_bytes,
        scratch_hits,
        h2d_count,
        h2d_bytes,
        d2h_count,
        d2h_bytes,
        d2d_count,
        d2d_bytes,
        dispatches,
        synchronizations
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let np = m.py().import("numpy")?;
    m.add_function(wrap_pyfunction!(device_stats, m)?)?;
    for name in ["int64", "uint8", "uint16", "nan"] {
        m.add(name, np.getattr(name)?)?;
    }
    // Subarray descriptors support declarations only. Unsupported vector
    // allocation and launch still raise explicit errors.
    for (suffix, dtype) in [("f", "float32"), ("d", "float64"), ("i", "int32")] {
        for width in 2..=4 {
            let name = format!("vec{width}{suffix}");
            m.add(
                name.as_str(),
                np.getattr("dtype")?.call1(((dtype, (width,)),))?,
            )?;
        }
    }
    let types = PyModule::new(m.py(), "types")?;
    types.add_function(wrap_pyfunction!(type_size_in_bytes, &types)?)?;
    types.add_function(wrap_pyfunction!(vector, &types)?)?;
    m.add("types", types)?;
    m.add_function(wrap_pyfunction!(synchronize_device, m)?)?;
    m.add_function(wrap_pyfunction!(synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(full, m)?)?;
    m.add_function(wrap_pyfunction!(ones, m)?)?;
    m.add_function(wrap_pyfunction!(ones_like, m)?)?;
    m.add_function(wrap_pyfunction!(clone_array, m)?)?;
    m.add_function(wrap_pyfunction!(constant, m)?)?;
    m.add_function(wrap_pyfunction!(func, m)?)?;
    m.add_function(wrap_pyfunction!(func_native, m)?)?;
    m.add_function(wrap_pyfunction!(overload, m)?)?;
    m.add("struct", m.getattr("func")?)?;
    Ok(())
}
