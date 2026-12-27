// SPDX-License-Identifier: AGPL-3.0-only
//! Whole-array and axis reductions. A captured operation retains array
//! handles and scalar options. Each replay imports current view contents.
use super::*;

pub(super) struct Reduction {
    a: Py<Array>,
    b: Option<Py<Array>>,
    out: Py<Array>,
    count: Option<usize>,
    axis: Option<usize>,
}

impl Reduction {
    pub(super) fn run(&self, py: Python<'_>) -> PyResult<()> {
        let a = self.a.bind(py).try_borrow()?;
        let other = match &self.b {
            Some(b) => Some(b.bind(py).try_borrow()?),
            None => None,
        };
        let out = self.out.bind(py).try_borrow()?;
        a.prepare(py)?;
        if let Some(b) = &other {
            b.prepare(py)?;
        }
        let width = width(&a.dtype_name);
        {
            let x = a.data()?;
            let y = match &other {
                Some(b) => Some(b.data()?),
                None => None,
            };
            let mut z = out.data_mut()?;
            macro_rules! compute {
                ($x:expr,$z:expr,$variant:ident) => {
                    match y.as_deref() {
                        Some(Storage::$variant(v)) => {
                            $x.inner_axis(v, &a.dims, width, self.axis, self.count, $z)
                        }
                        None => $x.sum_axis(&a.dims, width, self.axis, self.count, $z),
                        _ => return Err(value_error("incompatible inner product storage")),
                    }
                };
            }
            match (&*x, &mut *z) {
                (Storage::F64(u), Storage::F64(v)) => compute!(u, v, F64),
                (Storage::F32(u), Storage::F32(v)) => compute!(u, v, F32),
                _ => return Err(value_error("invalid reduction storage")),
            }
            .map_err(value_error)?;
        }
        out.export_view(py)
    }
}

fn check_array(a: &Array) -> PyResult<()> {
    if matches!(*a.data()?, Storage::Annotation) {
        return Err(value_error("cannot reduce an array annotation"));
    }
    Ok(())
}

pub(super) fn conflicts(py: Python<'_>, a: &Array, b: &Array) -> PyResult<bool> {
    if a.interval().overlaps(&b.interval()) || Rc::ptr_eq(&a.storage, &b.storage) {
        return Ok(true);
    }
    match (a.host_mirror(py), b.host_mirror(py)) {
        (Some(x), Some(y)) => mirror::overlap(py, &x, &y),
        _ => Ok(false),
    }
}

fn reduce<'py>(
    a: &Bound<'py, Array>,
    b: Option<&Bound<'py, Array>>,
    out: Option<&Bound<'py, Array>>,
    count: Option<usize>,
    axis: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = a.py();
    let source = a.try_borrow()?;
    check_array(&source)?;
    let scalar = base(&source.dtype_name);
    if !matches!(scalar, "float32" | "float64") {
        return Err(unsupported("reduction requires floating-point arrays"));
    }
    let (shape, available) = if let Some(idx) = axis {
        let mut shape = source.dims.clone();
        let n = *shape.get(idx).ok_or_else(bad_axis)?;
        shape[idx] = 1;
        (shape, n)
    } else {
        (vec![1], source.size())
    };
    if matches!(count,Some(n) if n>available) {
        return Err(value_error("reduction count exceeds input axis"));
    }
    let ty = if let Some(other) = b {
        let other = other.try_borrow()?;
        check_array(&other)?;
        if source.target != other.target
            || source.dtype_name != other.dtype_name
            || source.size() != other.size()
            || axis.is_some() && other.dims != source.dims
        {
            return Err(value_error(
                "inner product requires compatible arrays on the same device",
            ));
        }
        scalar
    } else {
        &source.dtype_name
    };
    let dest = if let Some(output) = out {
        let result = output.try_borrow()?;
        check_array(&result)?;
        if result.target != source.target || result.dims != shape || result.dtype_name != ty {
            return Err(value_error(
                "invalid reduction output device, shape or type",
            ));
        }
        let mut alias = conflicts(py, &source, &result)?;
        if let Some(other) = b {
            let other = other.try_borrow()?;
            alias |= conflicts(py, &other, &result)?;
        }
        if alias {
            return Err(value_error("reduction output overlaps its input"));
        }
        output.clone()
    } else {
        graph::outside("reduction without explicit output")?;
        Bound::new(
            py,
            Array::allocate(py, shape, ty.into(), source.target.clone(), None, false)?,
        )?
    };
    let op = Reduction {
        a: a.clone().unbind(),
        b: b.cloned().map(Bound::unbind),
        out: dest.clone().unbind(),
        count,
        axis,
    };
    if graph::active() {
        graph::reduction(&source.target, op)?;
    } else {
        op.run(py)?;
    }
    if out.is_none() && axis.is_none() {
        return dest.try_borrow()?.snapshot(py)?.get_item(0);
    }
    Ok(dest.into_any())
}

fn bad_axis() -> PyErr {
    value_error("invalid array reduction axis")
}

#[pyfunction(signature=(a,b,out=None,count=None,axis=None))]
pub(super) fn array_inner<'py>(
    a: &Bound<'py, Array>,
    b: &Bound<'py, Array>,
    out: Option<&Bound<'py, Array>>,
    count: Option<usize>,
    axis: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    reduce(a, Some(b), out, count, axis)
}

#[pyfunction(signature=(values,out=None,value_count=None,axis=None))]
fn array_sum<'py>(
    values: &Bound<'py, Array>,
    out: Option<&Bound<'py, Array>>,
    value_count: Option<usize>,
    axis: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    reduce(values, None, out, value_count, axis)
}

#[gpu_execution::kernel]
fn include_counts(i: usize, src: &[i32], dst: &mut [i32]) {
    dst[i] += src[i];
}

#[pyfunction(signature=(in_array,out_array,inclusive=true))]
fn array_scan(
    py: Python<'_>,
    in_array: &Array,
    out_array: &Array,
    inclusive: bool,
) -> PyResult<()> {
    graph::outside("array_scan")?;
    if in_array.dims.len() != 1
        || in_array.dims != out_array.dims
        || in_array.target != out_array.target
        || conflicts(py, in_array, out_array)?
    {
        return Err(value_error(
            "array_scan requires separate matching vectors on one device",
        ));
    }
    in_array.prepare(py)?;
    out_array.prepare(py)?;
    {
        let input = in_array.data()?;
        let mut output = out_array.data_mut()?;
        let (Storage::I32(x), Storage::I32(y)) = (&*input, &mut *output) else {
            return Err(unsupported("array_scan supports nonnegative int32 counts"));
        };
        // The exclusive scan checks the entire total before publishing offsets.
        x.exclusive_scan(y, 0).map_err(value_error)?;
        if inclusive && !x.is_empty() {
            include_counts(x.device(), x.len(), x, y).map_err(value_error)?;
        }
    }
    out_array.export_view(py)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let utils = PyModule::new(py, "warp.utils")?;
    utils.add_function(wrap_pyfunction!(array_sum, &utils)?)?;
    utils.add_function(wrap_pyfunction!(array_scan, &utils)?)?;
    utils.add_function(wrap_pyfunction!(array_inner, &utils)?)?;
    m.add("utils", &utils)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("warp.utils", utils)
}
