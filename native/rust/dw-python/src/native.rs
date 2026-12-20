// SPDX-License-Identifier: AGPL-3.0-only
//! Native 2D bridge. A session owns workers and optional compute buffers.
//! Physical state is supplied again for every trial, including rollback.
use super::{data, value, Array, Int};
use dw_core::{
    kcycle::{
        backend::CycleBackend,
        unconfined::{Conditions, Controls, Exchange, GeneralHead, Model, Storage},
        CycleKind,
    },
    ThreadPool,
};
use numpy::IntoPyArray;
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyDict};

#[pyclass]
pub(crate) struct Native2D {
    workers: ThreadPool,
    device: String,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    gpu: Option<dw_gpu::Gpu>,
}

fn settings(confined: bool, profile: &str, overrides: &Bound<'_, PyDict>) -> PyResult<Controls> {
    let mut c = if confined {
        Controls::confined()
    } else {
        Controls::default()
    };
    c.kind = match profile {
        "v" | "v-fcg" => CycleKind::V,
        "k" | "k-fcg" => CycleKind::K,
        _ => return Err(value("expected v-fcg, k-fcg, v or k".into())),
    };
    c.fcg = profile.ends_with("-fcg");
    macro_rules! set {
        ($($field:ident),+) => {
            for (key, v) in overrides.iter() {
                let key = key.extract::<String>()?;
                match key.as_str() {
                    $(stringify!($field) => c.$field = v.extract()?,)+
                    _ => return Err(value(format!("unsupported native control {key}"))),
                }
            }
        }
    }
    set!(
        max_levels,
        min_coarse_cells,
        max_cycles,
        max_outer_iterations,
        check_every_no,
        jacobi,
        nu_pre,
        nu_post,
        nu_coarse,
        rel_tol,
        abs_tol_min,
        dh_rms_tol,
        inner_forcing_eta,
        inner_head_residual_tol_min,
        inner_head_residual_tol_max,
        hclose,
        flow_atol,
        flow_rtol,
        omega,
        omega_min,
        omega_max,
        max_head_change_per_outer_iteration,
        min_saturated_thickness,
        chebyshev_enabled,
        chebyshev_order,
        chebyshev_rejection_factor,
        chebyshev_reset_factor,
        cheby_lambda_min,
        cheby_lambda_max
    );
    Ok(c)
}

#[pymethods]
impl Native2D {
    #[new]
    fn new(py: Python<'_>, device: String, threads: usize) -> PyResult<Self> {
        let workers = dw_core::worker_pool(threads).map_err(value)?;
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        let gpu = if device == "cpu" {
            None
        } else {
            let target = device.parse().map_err(value)?;
            Some(
                py.detach(|| dw_gpu::Gpu::new(target))
                    .map_err(PyRuntimeError::new_err)?,
            )
        };
        #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
        {
            let _ = py;
            if device != "cpu" {
                let feature = match device.as_str() {
                    "arc" | "vulkan" | "vulkan-software" => "vulkan",
                    "cuda" | "rocm" => &device,
                    _ => return Err(value(format!("unknown compute device {device}"))),
                };
                return Err(PyRuntimeError::new_err(format!(
                    "rebuild darcywarp-rust with --features {feature}"
                )));
            }
        }
        Ok(Self {
            workers,
            device,
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            gpu,
        })
    }

    #[staticmethod]
    fn validate_controls(
        confined: bool,
        profile: &str,
        controls: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        settings(confined, profile, controls)?
            .validate()
            .map_err(value)
    }

    fn report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("device", &self.device)?;
        d.set_item("threads", self.workers.current_num_threads())?;
        d.set_item("precision", "fp64")?;
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if let Some(g) = &self.gpu {
            d.set_item("adapter", g.adapter())?;
            d.set_item("driver", g.driver())?;
            d.set_item("runtime", g.runtime())?;
            d.set_item("systems", g.systems())?;
            d.set_item("batches", g.batches())?;
        }
        Ok(d)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(shape, dx, masks, fields, confined, profile, controls, storage=None, ghb=None, exchange=None, guess=None))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        shape: [usize; 2],
        dx: f64,
        masks: [Int<'_>; 2],
        fields: [Array<'_>; 6],
        confined: bool,
        profile: &str,
        controls: &Bound<'_, PyDict>,
        storage: Option<[f64; 3]>,
        ghb: Option<[Array<'_>; 2]>,
        exchange: Option<[Array<'_>; 2]>,
        guess: Option<Array<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let settings = settings(confined, profile, controls)?;
        let [active, fixed] = masks;
        let [values, conductivity, bottom, top, recharge, previous] = fields;
        let model = Model {
            shape,
            dx,
            active: active.as_slice()?.to_vec(),
            fixed: fixed.as_slice()?.to_vec(),
            values: data(values)?,
            conductivity: data(conductivity)?,
            bottom: data(bottom)?,
            top: data(top)?,
            recharge: data(recharge)?,
            initial_head: data(previous)?,
        };
        let ghb = match ghb {
            None => None,
            Some([factor, stage]) => Some(GeneralHead {
                factor: data(factor)?,
                stage: data(stage)?,
            }),
        };
        let terms = Conditions {
            storage: storage.map(|[dt, sy, ss]| Storage { dt, sy, ss }),
            ghb: ghb.as_ref(),
        };
        let exchange = match exchange {
            None => None,
            Some([d, stage]) => Some((data(d)?, data(stage)?)),
        };
        let boundary = exchange.as_ref().map(|(d, stage)| Exchange {
            conductance: d,
            stage,
        });
        let guess = guess.map(data).transpose()?;
        let result = py
            .detach(|| {
                super::coupled(Some(&self.workers), || {
                    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                    let backend = self.gpu.as_mut().map(|g| g as &mut dyn CycleBackend);
                    #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
                    let backend: Option<&mut dyn CycleBackend> = None;
                    model.solve_with_exchange(&settings, terms, boundary, guess.as_deref(), backend)
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("head", result.head.into_pyarray(py))?;
        d.set_item("n_cycles_used", result.cycles)?;
        d.set_item("n_outer_iterations", result.outer_iterations)?;
        d.set_item("max_change", result.max_change)?;
        d.set_item("band_solves", result.band_solves)?;
        let b = result.balance;
        d.set_item("inflow", b.inflow)?;
        d.set_item("outflow", b.outflow)?;
        d.set_item("ghb_rate", b.ghb_rate)?;
        d.set_item("sy_rate", b.sy_rate)?;
        d.set_item("ss_rate", b.ss_rate)?;
        d.set_item("max_cell_ratio", b.max_cell_ratio)?;
        d.set_item("max_component_ratio", b.max_component_ratio)?;
        d.set_item("budget_ratio", b.budget_ratio)?;
        d.set_item("max_head_residual", b.max_head_residual)?;
        d.set_item("max_cell_residual", b.max_cell_residual)?;
        d.set_item("residual_rms", b.residual_rms)?;
        Ok(d)
    }
}
