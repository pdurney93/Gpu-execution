// SPDX-License-Identifier: AGPL-3.0-only
//! Copy validated inputs once per linear solve. No Warp or NumPy pointer
//! is retained by the solver or accessed by a Rayon worker.
use super::{data, kernels::KernelPool, value, Array, Int};
use dw_core::kcycle::{Cycle, Grid};
use numpy::PyReadwriteArray1;
use pyo3::prelude::*;

#[pyclass]
pub(crate) struct KCycle2D {
    cycle: Cycle,
}

fn mask(array: Int<'_>) -> PyResult<Vec<i32>> {
    Ok(array.as_slice()?.to_vec())
}

#[pymethods]
impl KCycle2D {
    #[new]
    fn new(before: Vec<f32>, after: Vec<f32>, iterations: usize) -> Self {
        Self {
            cycle: Cycle::new(before, after, iterations),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (shape, masks, fields, storage, state, pool))]
    fn push(
        &mut self,
        py: Python<'_>,
        shape: [usize; 2],
        masks: [Int<'_>; 3],
        fields: [Array<'_>; 4],
        storage: Option<Array<'_>>,
        state: Option<(Array<'_>, Array<'_>)>,
        pool: Option<&KernelPool>,
    ) -> PyResult<()> {
        let [active, fixed, ghb] = masks;
        let [t, factor, values, inv] = fields;
        let grid = Grid {
            shape,
            transmissivity: data(t)?,
            active: mask(active)?,
            fixed: mask(fixed)?,
            ghb: mask(ghb)?,
            factor: data(factor)?,
            values: data(values)?,
            inverse: data(inv)?,
            storage: storage.map(data).transpose()?,
        };
        let initial = if let Some((x, rhs)) = state {
            Some((data(x)?, data(rhs)?))
        } else {
            None
        };
        py.detach(|| {
            super::coupled(pool.map(KernelPool::workers), || {
                self.cycle.push(grid, initial)
            })
        })
        .map_err(value)
    }

    #[pyo3(signature = (count, out, pool))]
    fn advance(
        &mut self,
        py: Python<'_>,
        count: usize,
        mut out: PyReadwriteArray1<'_, f64>,
        pool: Option<&KernelPool>,
    ) -> PyResult<()> {
        let x = py
            .detach(|| super::coupled(pool.map(KernelPool::workers), || self.cycle.advance(count)))
            .map_err(value)?;
        let dest = out.as_slice_mut()?;
        if x.len() != dest.len() {
            return Err(value("invalid K-cycle destination".into()));
        }
        dest.copy_from_slice(x);
        Ok(())
    }
}

use dw_core::kcycle::unconfined::{Controls, FrozenVfcg};
use numpy::IntoPyArray;
use pyo3::types::PyDict;

/// Native inner iteration for the 2D development API. Each object belongs
/// to one Picard solve with fixed topology and source rates.
#[pyclass]
pub(crate) struct VFCG2D {
    workspace: FrozenVfcg,
}

#[pymethods]
impl VFCG2D {
    #[new]
    fn new(
        shape: [usize; 2],
        masks: [Int<'_>; 2],
        source: Array<'_>,
        hierarchy: [usize; 3],
        sweeps: [usize; 3],
        spectrum: [f64; 2],
        tolerances: [f64; 3],
    ) -> PyResult<Self> {
        let [active, fixed] = masks;
        let [max_levels, min_coarse_cells, check_every_no] = hierarchy;
        let [nu_pre, nu_post, nu_coarse] = sweeps;
        let [cheby_lambda_min, cheby_lambda_max] = spectrum;
        let [rel_tol, abs_tol_min, dh_rms_tol] = tolerances;
        let controls = Controls {
            max_levels,
            min_coarse_cells,
            check_every_no,
            nu_pre,
            nu_post,
            nu_coarse,
            cheby_lambda_min,
            cheby_lambda_max,
            rel_tol,
            abs_tol_min,
            dh_rms_tol,
            ..Controls::default()
        };
        let workspace =
            FrozenVfcg::new(shape, mask(active)?, mask(fixed)?, data(source)?, controls)
                .map_err(value)?;
        Ok(Self { workspace })
    }

    #[classattr]
    const SUPPORTS_STORAGE: bool = true;

    #[pyo3(signature = (t, head, limit, pool, storage=None))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        t: Array<'_>,
        head: Array<'_>,
        limit: usize,
        pool: Option<&KernelPool>,
        storage: Option<(Array<'_>, Array<'_>)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let storage = match storage {
            Some((d, b)) => Some((data(d)?, data(b)?)),
            None => None,
        };
        let t = data(t)?;
        let head = data(head)?;
        let r = py
            .detach(|| {
                super::coupled(pool.map(KernelPool::workers), || {
                    self.workspace.solve_with_storage(t, head, limit, storage)
                })
            })
            .map_err(value)?;
        let info = PyDict::new(py);
        info.set_item("head", r.head.into_pyarray(py))?;
        info.set_item("converged", r.converged)?;
        info.set_item("n_cycles_used", r.cycles)?;
        info.set_item("levels_used", r.levels)?;
        info.set_item("r_rms_end", r.residual)?;
        info.set_item("tol_abs", r.tolerance)?;
        info.set_item("h_rms_end", r.head_residual)?;
        info.set_item("dh_rms_lastcheck", r.rms_change)?;
        info.set_item("dh_max_lastcheck", r.max_change)?;
        Ok(info)
    }
}
