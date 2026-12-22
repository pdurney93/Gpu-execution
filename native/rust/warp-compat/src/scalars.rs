// SPDX-License-Identifier: AGPL-3.0-only
//! Scalar operations for forward helpers called directly by the host.
use super::*;
// Host calls use Warp's scalar overloads. Plain Python float and int
// arguments are rounded at the FP32 and INT32 boundary respectively.
// Keep the first operand on ties and ignore a single NaN.
fn extreme<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    high: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = x.py();
    let ty = dtype_name(py, Some(x.get_type().as_any()))?;
    if dtype_name(py, Some(y.get_type().as_any()))? != ty {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "min/max require matching scalar types",
        ));
    }
    macro_rules! select {
        ($t:ty) => {{
            let a = x.extract::<$t>()?;
            let b = y.extract::<$t>()?;
            let value = if a == b {
                a
            } else if high {
                a.max(b)
            } else {
                a.min(b)
            };
            x.get_type().call1((value,))
        }};
    }
    match ty.as_str() {
        "int16" => select!(i16),
        "int32" => select!(i32),
        "int64" => select!(i64),
        "uint64" => select!(u64),
        "uint8" => select!(u8),
        "uint16" => select!(u16),
        "uint32" => select!(u32),
        "float32" => select!(f32),
        "float64" => select!(f64),
        _ => Err(unsupported(
            "expected supported scalar arguments to min/max",
        )),
    }
}

#[pyfunction(name = "max")]
fn maximum<'py>(x: &Bound<'py, PyAny>, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    extreme(x, y, true)
}
#[pyfunction(name = "min")]
fn minimum<'py>(x: &Bound<'py, PyAny>, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    extreme(x, y, false)
}

macro_rules! scalar_math {
    ($name:ident, $op:ident) => {
        #[pyfunction]
        fn $name<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
            let class = x.get_type();
            match dtype_name(x.py(), Some(class.as_any()))?.as_str() {
                "float32" => class.call1((x.extract::<f32>()?.$op(),)),
                "float64" => class.call1((x.extract::<f64>()?.$op(),)),
                _ => Err(pyo3::exceptions::PyRuntimeError::new_err(concat!(
                    stringify!($name),
                    " requires a floating-point scalar"
                ))),
            }
        }
    };
}
scalar_math!(exp, exp);
scalar_math!(log, ln);
scalar_math!(log2, log2);
scalar_math!(sqrt, sqrt);
scalar_math!(floor, floor);
scalar_math!(ceil, ceil);

#[pyfunction]
fn abs<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let class = x.get_type();
    match dtype_name(x.py(), Some(class.as_any()))?.as_str() {
        "int16" => class.call1((x.extract::<i16>()?.wrapping_abs(),)),
        "int32" => class.call1((x.extract::<i32>()?.wrapping_abs(),)),
        "int64" => class.call1((x.extract::<i64>()?.wrapping_abs(),)),
        "float32" => class.call1((x.extract::<f32>()?.abs(),)),
        "float64" => class.call1((x.extract::<f64>()?.abs(),)),
        _ => Err(unsupported("abs requires a signed scalar")),
    }
}
#[pyfunction]
fn isfinite(x: &Bound<'_, PyAny>) -> PyResult<bool> {
    match dtype_name(x.py(), Some(x.get_type().as_any()))?.as_str() {
        "float32" => Ok(x.extract::<f32>()?.is_finite()),
        "float64" => Ok(x.extract::<f64>()?.is_finite()),
        _ => Err(unsupported("isfinite requires a floating-point scalar")),
    }
}
#[pyfunction]
fn isnan(x: &Bound<'_, PyAny>) -> PyResult<bool> {
    match dtype_name(x.py(), Some(x.get_type().as_any()))?.as_str() {
        "float32" => Ok(x.extract::<f32>()?.is_nan()),
        "float64" => Ok(x.extract::<f64>()?.is_nan()),
        _ => Err(unsupported("isnan requires a floating-point scalar")),
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(maximum, m)?)?;
    m.add_function(wrap_pyfunction!(minimum, m)?)?;
    m.add_function(wrap_pyfunction!(abs, m)?)?;
    m.add_function(wrap_pyfunction!(exp, m)?)?;
    m.add_function(wrap_pyfunction!(log, m)?)?;
    m.add_function(wrap_pyfunction!(log2, m)?)?;
    m.add_function(wrap_pyfunction!(sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(ceil, m)?)?;
    m.add_function(wrap_pyfunction!(floor, m)?)?;
    m.add_function(wrap_pyfunction!(isfinite, m)?)?;
    m.add_function(wrap_pyfunction!(isnan, m)?)?;
    Ok(())
}
