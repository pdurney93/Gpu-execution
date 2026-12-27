// SPDX-License-Identifier: AGPL-3.0-only
//! Restarted GMRES. Keep Krylov vectors on the selected device. The small
//! upper triangular least-squares system is updated on the host.
#![allow(non_snake_case)]
use super::*;

#[pyclass(name = "GMRES", module = "warp.optim.linear", subclass)]
pub(crate) struct Gmres {
    A: Py<LinearOperator>,
    b: Py<Array>,
    x: Py<Array>,
    M: Option<Py<LinearOperator>>,
    callback: Option<Py<PyAny>>,
    restart: usize,
    left: bool,
    tol: f64,
    #[pyo3(get, set)]
    _atol: f64,
    #[pyo3(get, set)]
    _maxiter: usize,
    check_every: usize,
}

#[pymethods]
impl Gmres {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(A,b,x,tol=None,atol=None,restart=31,maxiter=None,M=None,callback=None,check_every=31,use_cuda_graph=true,is_left_preconditioner=false))]
    fn new(
        py: Python<'_>,
        A: Py<LinearOperator>,
        b: Py<Array>,
        x: Py<Array>,
        tol: Option<f64>,
        atol: Option<f64>,
        restart: usize,
        maxiter: Option<usize>,
        M: Option<Py<LinearOperator>>,
        callback: Option<Py<PyAny>>,
        check_every: usize,
        use_cuda_graph: bool,
        is_left_preconditioner: bool,
    ) -> PyResult<Self> {
        let _ = use_cuda_graph;
        if restart == 0 || check_every == 0 {
            return Err(value_error(
                "GMRES requires positive restart and check_every",
            ));
        }
        let n = b.bind(py).try_borrow()?.size();
        let default = if b.bind(py).try_borrow()?.dtype_name == "float32" {
            1.0e-6
        } else {
            1.0e-12
        };
        let tol = tol.or(atol).unwrap_or(default);
        Ok(Self {
            A,
            b,
            x,
            M,
            callback,
            restart,
            left: is_left_preconditioner,
            tol,
            _atol: atol.unwrap_or(tol),
            _maxiter: maxiter.filter(|s| *s > 0).unwrap_or(n),
            check_every,
        })
    }

    #[pyo3(signature=(A=None,b=None,x=None,M=None))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        A: Option<Py<LinearOperator>>,
        b: Option<Py<Array>>,
        x: Option<Py<Array>>,
        M: Option<Py<LinearOperator>>,
    ) -> PyResult<(usize, f64, f64)> {
        graph::outside("GMRES")?;
        let A = A.as_ref().unwrap_or(&self.A).bind(py).try_borrow()?;
        let M = M
            .as_ref()
            .or(self.M.as_ref())
            .map(|op| op.bind(py).try_borrow())
            .transpose()?;
        let b = b.as_ref().unwrap_or(&self.b).bind(py);
        let x = x.as_ref().unwrap_or(&self.x).bind(py);
        let rhs = b.try_borrow()?;
        let n = rhs.size();
        if !self.tol.is_finite() || self.tol < 0. || !self._atol.is_finite() || self._atol < 0. {
            return Err(value_error("invalid GMRES tolerances"));
        }
        A.validate(py, &rhs)?;
        if let Some(m) = &M {
            m.validate(py, &rhs)?;
        }
        {
            let sol = x.try_borrow()?;
            if n == 0
                || rhs.dims != [n]
                || sol.dims != [n]
                || sol.target != rhs.target
                || !matches!(rhs.dtype_name.as_str(), "float32" | "float64")
                || sol.dtype_name != rhs.dtype_name
                || utils::conflicts(py, &rhs, &sol)?
            {
                return Err(value_error(
                    "GMRES requires distinct compatible floating-point vectors",
                ));
            }
        }
        let scratch = || Bound::new(py, allocate_like(py, &rhs, None, false, false)?);
        let cap = self.restart.min(n).min(self._maxiter);
        let basis = (0..=cap).map(|_| scratch()).collect::<PyResult<Vec<_>>>()?;
        let (w, r, tmp) = (scratch()?, scratch()?, scratch()?);
        drop(rhs);
        let tolerance = self._atol.max(self.tol * norm(b)?);
        let residual = || -> PyResult<f64> {
            A.apply(x, &w)?;
            update(b, &w, &r, Op::Combine(-1.))?;
            norm(&r)
        };
        let mut err = residual()?;
        let mut k = 0;
        let mut reported = 0;
        let notify = |k, err| -> PyResult<()> {
            if let Some(cb) = &self.callback {
                cb.bind(py).call1((k, err, tolerance))?;
            }
            Ok(())
        };
        notify(0, err)?;
        while k < self._maxiter && err.is_finite() && err > tolerance {
            let first = match (&M, self.left) {
                (Some(m), true) => {
                    m.apply(&r, &tmp)?;
                    &tmp
                }
                _ => &r,
            };
            let beta = norm(first)?;
            if beta == 0. || !beta.is_finite() {
                break;
            }
            let scale = |src: &Vector<'_>, dst: &Vector<'_>, length: f64| -> PyResult<()> {
                dst.try_borrow_mut()?.zero_(py)?;
                update(src, src, dst, Op::Add(1. / length))
            };
            scale(first, &basis[0], beta)?;
            let steps = cap.min(self._maxiter - k);
            let mut rotations = Vec::<(f64, f64)>::new();
            let mut columns = Vec::new();
            let mut g = vec![0.; steps + 1];
            g[0] = beta;
            for j in 0..steps {
                match (&M, self.left) {
                    (Some(m), true) => {
                        A.apply(&basis[j], &tmp)?;
                        m.apply(&tmp, &w)?;
                    }
                    (Some(m), false) => {
                        m.apply(&basis[j], &tmp)?;
                        A.apply(&tmp, &w)?;
                    }
                    _ => A.apply(&basis[j], &w)?,
                }
                let mut h = Vec::with_capacity(j + 2);
                for v in &basis[..=j] {
                    let a = dot(v, &w)?;
                    h.push(a);
                    update(v, v, &w, Op::Add(-a))?;
                }
                let next = norm(&w)?;
                h.push(next);
                for (i, &(c, s)) in rotations.iter().enumerate() {
                    (h[i], h[i + 1]) = (c * h[i] + s * h[i + 1], -s * h[i] + c * h[i + 1]);
                }
                let d = h[j].hypot(next);
                if d == 0. || !d.is_finite() {
                    break;
                }
                let (c, s) = (h[j] / d, next / d);
                rotations.push((c, s));
                h[j] = d;
                columns.push(h);
                (g[j], g[j + 1]) = (c * g[j], -s * g[j]);
                k += 1;
                if next == 0. || (!self.left && g[j + 1].abs() <= tolerance) || j + 1 == steps {
                    break;
                }
                scale(&w, &basis[j + 1], next)?;
            }
            if columns.is_empty() {
                break;
            }
            tmp.try_borrow_mut()?.zero_(py)?;
            for j in (0..columns.len()).rev() {
                let a = g[j] / columns[j][j];
                for (i, entry) in g[..j].iter_mut().enumerate() {
                    *entry -= a * columns[j][i];
                }
                update(&basis[j], &basis[j], &tmp, Op::Add(a))?;
            }
            let correction = match (&M, self.left) {
                (Some(m), false) => {
                    m.apply(&tmp, &w)?;
                    &w
                }
                _ => &tmp,
            };
            update(correction, correction, x, Op::Add(1.))?;
            err = residual()?;
            if k - reported >= self.check_every {
                notify(k, err)?;
                reported = k;
            }
        }
        if k != reported {
            notify(k, err)?;
        }
        Ok((k, err, tolerance))
    }
}
