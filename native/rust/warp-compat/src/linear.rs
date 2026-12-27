// SPDX-License-Identifier: AGPL-3.0-only
//! Single-system Krylov solvers with device-resident vectors and host convergence tests.
use super::*;
pub(crate) mod gmres;

#[pyclass(name = "LinearOperator", module = "warp.optim.linear")]
pub(crate) struct LinearOperator {
    #[pyo3(get)]
    shape: (usize, usize),
    #[pyo3(get)]
    dtype: Py<PyAny>,
    #[pyo3(get)]
    device: Py<PyAny>,
    #[pyo3(get)]
    matvec: Py<PyAny>,
    #[pyo3(get)]
    batch_offsets: Option<Py<PyAny>>,
}
#[pymethods]
impl LinearOperator {
    #[new]
    #[pyo3(signature=(shape,dtype,device,matvec,batch_offsets=None))]
    fn new(
        py: Python<'_>,
        shape: (usize, usize),
        dtype: Py<PyAny>,
        device: Py<PyAny>,
        matvec: Py<PyAny>,
        batch_offsets: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if !matvec.bind(py).is_callable() {
            return Err(value_error("matvec callback is required"));
        }
        Ok(Self {
            shape,
            dtype,
            device,
            matvec,
            batch_offsets,
        })
    }
}
type Vector<'py> = Bound<'py, Array>;

macro_rules! vector_ops {
    ($module:ident, $ty:ident) => {
        mod $module {
            use gpu_execution::kernel;

            #[kernel]
            pub fn combine(i: usize, a: &[$ty], b: &[$ty], c: $ty, dst: &mut [$ty]) {
                dst[i] = a[i] + c * b[i];
            }
            #[kernel]
            pub fn add(i: usize, a: &[$ty], c: $ty, dst: &mut [$ty]) {
                dst[i] += c * a[i];
            }
            #[kernel]
            pub fn scale(i: usize, a: &[$ty], b: &[$ty], dst: &mut [$ty]) {
                dst[i] = a[i] * b[i];
            }
        }
    };
}
vector_ops!(single, f32);
vector_ops!(double, f64);

enum Op {
    Combine(f64),
    Add(f64),
    Scale,
}

fn update(a: &Vector<'_>, b: &Vector<'_>, out: &Vector<'_>, op: Op) -> PyResult<()> {
    let py = a.py();
    let (x, y, z) = (a.try_borrow()?, b.try_borrow()?, out.try_borrow()?);
    x.prepare(py)?;
    y.prepare(py)?;
    z.prepare(py)?;
    let n = x.size();
    macro_rules! run {
        ($api:ident, $a:ident, $b:ident, $dst:ident) => {
            match op {
                Op::Combine(c) => $api::combine($a.device(), n, $a, $b, c as _, $dst),
                Op::Add(c) => $api::add($a.device(), n, $a, c as _, $dst),
                Op::Scale => $api::scale($a.device(), n, $a, $b, $dst),
            }
        };
    }
    match (&*x.data()?, &*y.data()?, &mut *z.data_mut()?) {
        (Storage::F64(u), Storage::F64(v), Storage::F64(w)) => run!(double, u, v, w),
        (Storage::F32(u), Storage::F32(v), Storage::F32(w)) => run!(single, u, v, w),
        _ => return Err(value_error("expected matching floating-point vectors")),
    }
    .map_err(value_error)?;
    z.export_view(py)
}

pub(super) fn subtract<'py>(a: &Vector<'py>, b: &Vector<'py>) -> PyResult<Vector<'py>> {
    graph::outside("array subtraction")?;
    let py = a.py();
    let (lhs, rhs) = (a.try_borrow()?, b.try_borrow()?);
    if lhs.dims != rhs.dims || lhs.dtype_name != rhs.dtype_name || lhs.target != rhs.target
        || !matches!(lhs.dtype_name.as_str(), "float32" | "float64")
    {
        return Err(value_error("expected matching floating-point arrays on one device"));
    }
    let result = Bound::new(py, allocate_like(py, &lhs, None, false, false)?)?;
    drop((lhs, rhs));
    update(a, b, &result, Op::Combine(-1.))?;
    Ok(result)
}

fn dot<'py>(a: &Vector<'py>, b: &Vector<'py>) -> PyResult<f64> {
    utils::array_inner(a, b, None, None, None)?.extract()
}

fn norm(v: &Vector<'_>) -> PyResult<f64> {
    Ok(dot(v, v)?.sqrt())
}

impl LinearOperator {
    fn validate(&self, py: Python<'_>, v: &Array) -> PyResult<()> {
        let n = v.size();
        if self.shape != (n, n)
            || dtype_name(py, Some(self.dtype.bind(py)))? != v.dtype_name
            || device_name(Some(self.device.bind(py)))? != v.target
        {
            return Err(value_error(
                "linear operator shape, dtype or device mismatch",
            ));
        }
        if let Some(offsets) = &self.batch_offsets {
            let offsets = offsets.bind(py).extract::<PyRef<'_, Array>>()?;
            if offsets.dims != [2]
                || offsets.dtype_name != "int32"
                || offsets
                    .numpy(py)?
                    .call_method0("tolist")?
                    .extract::<Vec<usize>>()?
                    != [0, n]
            {
                return Err(unsupported("expected a single linear system"));
            }
        }
        Ok(())
    }
    fn apply(&self, src: &Vector<'_>, dst: &Vector<'_>) -> PyResult<()> {
        self.matvec
            .bind(src.py())
            .call1((src, src, dst, 1.0, 0.0))?;
        Ok(())
    }
}

#[allow(non_snake_case, clippy::too_many_arguments)]
#[pyfunction(signature=(A,b,x,tol=None,atol=None,maxiter=None,M=None,callback=None,check_every=10,use_cuda_graph=true,is_left_preconditioner=false,run=true))]
pub(crate) fn bicgstab<'py>(
    A: &LinearOperator,
    b: &Vector<'py>,
    x: &Vector<'py>,
    tol: Option<f64>,
    atol: Option<f64>,
    maxiter: Option<usize>,
    M: Option<&Bound<'py, PyAny>>,
    callback: Option<&Bound<'py, PyAny>>,
    check_every: usize,
    use_cuda_graph: bool,
    is_left_preconditioner: bool,
    run: bool,
) -> PyResult<(usize, f64, f64)> {
    graph::outside("BiCGStab")?;
    if !run || check_every == 0 || is_left_preconditioner {
        return Err(unsupported(
            "BiCGStab requires immediate execution, host checks and right preconditioning",
        ));
    }
    let _ = use_cuda_graph;
    let py = b.py();
    let rhs = b.try_borrow()?;
    let n = rhs.size();
    let maxiter = maxiter.filter(|&k| k > 0).unwrap_or(n);
    let default = match rhs.dtype_name.as_str() {
        "float32" => 1e-6,
        "float64" => 1e-12,
        _ => return Err(unsupported("BiCGStab supports float32 and float64 systems")),
    };
    let rtol = tol.or(atol).unwrap_or(default);
    let atol = atol.unwrap_or(rtol);
    if !rtol.is_finite() || !atol.is_finite() || rtol < 0. || atol < 0. {
        return Err(value_error("invalid BiCGStab tolerances"));
    }
    let validate = |v: &Array| {
        if v.dims != [n] || v.target != rhs.target || v.dtype_name != rhs.dtype_name {
            return Err(value_error(
                "BiCGStab requires matching one-dimensional vectors",
            ));
        }
        Ok(())
    };
    validate(&rhs)?;
    A.validate(py, &rhs)?;
    {
        let solution = x.try_borrow()?;
        validate(&solution)?;
        if utils::conflicts(py, &rhs, &solution)? {
            return Err(value_error("BiCGStab input and solution overlap"));
        }
        if let Some(m) = M {
            if let Ok(diag) = m.cast::<Array>() {
                let diag = diag.try_borrow()?;
                validate(&diag)?;
                if utils::conflicts(py, &diag, &solution)? {
                    return Err(value_error("BiCGStab preconditioner overlaps solution"));
                }
            } else {
                m.extract::<PyRef<'_, LinearOperator>>()?
                    .validate(py, &rhs)?;
            }
        }
    }
    let precondition = |src: &Vector<'py>, dst: &Vector<'py>| match M {
        Some(m) => match m.cast::<Array>() {
            Ok(diag) => update(src, diag, dst, Op::Scale),
            Err(_) => m.extract::<PyRef<'_, LinearOperator>>()?.apply(src, dst),
        },
        None => update(src, src, dst, Op::Combine(0.0)),
    };
    let scratch = || Bound::new(py, allocate_like(py, &rhs, None, false, false)?);
    let (r, shadow, p, v) = (scratch()?, scratch()?, scratch()?, scratch()?);
    let (phat, shat, s, t) = (scratch()?, scratch()?, scratch()?, scratch()?);
    drop(rhs);
    let tolerance = atol.max(rtol * norm(b)?);
    let notify = |k, error| -> PyResult<()> {
        if let Some(f) = callback {
            f.call1((k, error, tolerance))?;
        }
        Ok(())
    };
    A.apply(x, &v)?;
    update(b, &v, &r, Op::Combine(-1.))?;
    update(&r, &r, &shadow, Op::Combine(0.))?;
    let mut error = norm(&r)?;
    notify(0usize, error)?;
    let (mut previous, mut alpha, mut omega) = (1., 1., 1.);
    let mut k = 0;
    while k < maxiter && error.is_finite() && error > tolerance {
        let rho = dot(&shadow, &r)?;
        if rho == 0. || !rho.is_finite() {
            break;
        }
        if k == 0 {
            update(&r, &r, &p, Op::Combine(0.))?;
        } else {
            let beta = (rho / previous) * (alpha / omega);
            update(&p, &v, &t, Op::Combine(-omega))?;
            update(&r, &t, &p, Op::Combine(beta))?;
        }
        precondition(&p, &phat)?;
        A.apply(&phat, &v)?;
        alpha = rho / dot(&shadow, &v)?;
        if !alpha.is_finite() {
            break;
        }
        update(&r, &v, &s, Op::Combine(-alpha))?;
        update(&phat, &phat, x, Op::Add(alpha))?;
        k += 1;
        error = norm(&s)?;
        if !error.is_finite() || error <= tolerance {
            break;
        }
        precondition(&s, &shat)?;
        A.apply(&shat, &t)?;
        omega = dot(&t, &s)? / dot(&t, &t)?;
        if !omega.is_finite() || omega == 0. {
            break;
        }
        update(&shat, &shat, x, Op::Add(omega))?;
        update(&s, &t, &r, Op::Combine(-omega))?;
        error = norm(&r)?;
        previous = rho;
        if k % check_every == 0 && k < maxiter && error > tolerance {
            notify(k, error)?;
        }
    }
    if k > 0 {
        notify(k, error)?;
    }
    Ok((k, error, tolerance))
}
