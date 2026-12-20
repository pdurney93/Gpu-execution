// SPDX-License-Identifier: AGPL-3.0-only
//! Native multigrid and sparse solver bridge. A session owns workers and optional compute buffers.
//! Physical state is supplied again for every trial, including rollback.
use super::{data, value, Array, Int};
use dw_core::{
    kcycle::{
        backend::CycleBackend,
        unconfined::{newton::Newton, Conditions, Controls, Exchange, GeneralHead, Model, Storage},
        CycleKind,
    },
    sparse, ThreadPool,
};
use numpy::IntoPyArray;
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyDict};

#[pyclass]
pub(crate) struct NativeCompute {
    workers: ThreadPool,
    device: String,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    gpu: Option<dw_gpu::Gpu>,
}

fn settings(
    confined: bool,
    profile: &str,
    overrides: &Bound<'_, PyDict>,
) -> PyResult<(Controls, Option<Newton>)> {
    let mut c = if confined {
        Controls::confined()
    } else {
        Controls::default()
    };
    let newton = if profile == "newton-gmres" {
        if confined {
            return Err(value("Newton requires unconfined flow".into()));
        }
        Some(newton_controls(overrides)?)
    } else {
        None
    };
    c.kind = match profile {
        "v" | "v-fcg" | "newton-gmres" => CycleKind::V,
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
                    _ if newton.is_some() && key.starts_with("newton_") => (),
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
        warm_start_picard,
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
    Ok((c, newton))
}

fn newton_controls(overrides: &Bound<'_, PyDict>) -> PyResult<Newton> {
    let mut n = Newton::default();
    if overrides.contains("newton_fgmres_relative_tolerance")? {
        n.inexact_forcing_enabled = false;
    }
    macro_rules! assign {
        ($($field:ident),+) => {
            for (key,v) in overrides.iter() {
                let key=key.extract::<String>()?;
                let Some(name) = key.strip_prefix("newton_") else {continue};
                match name {
                    $(stringify!($field) => n.$field=v.extract()?,)+
                    "fgmres_max_iterations" => n.linear.maximum_iterations=v.extract()?,
                    "fgmres_restart" => n.linear.restart=v.extract()?,
                    "fgmres_relative_tolerance" => n.linear.relative_tolerance=v.extract()?,
                    "fgmres_absolute_tolerance" => n.linear.absolute_tolerance=v.extract()?,
                    _ => return Err(value(format!("unsupported native Newton control {key}"))),
                }
            }
        }
    }
    assign!(
        max_iterations,
        max_backtracks,
        min_step_length,
        armijo_coefficient,
        max_head_change,
        residual_rms_tolerance,
        head_equivalent_rms_tolerance,
        inexact_forcing_enabled,
        forcing_eta_initial,
        forcing_eta_min,
        forcing_eta_max,
        forcing_eta_power,
        forcing_safeguard_backtracks,
        forcing_final_tighten_ratio
    );
    n.validate().map_err(value)?;
    Ok(n)
}

#[pymethods]
impl NativeCompute {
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

    /// One mass-conservative backward Euler Richards step, with native top-down faces.
    #[allow(clippy::too_many_arguments)]
    fn richards_step<'py>(
        &mut self,
        py: Python<'py>,
        widths: [Array<'_>; 3],
        fields: [Array<'_>; 6],
        top_flux: Array<'_>,
        bottom_kind: &str,
        bottom_data: Array<'_>,
        dt: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        use dw_core::richards::{Bottom, Soil};
        use dw_core::sparse::SparseBackend;
        let [x, y, z] = widths;
        let (x, y, z) = (data(x)?, data(y)?, data(z)?);
        let [old, r, s, a, n, k] = fields;
        let (old, r, s, a, n, k) = (data(old)?, data(r)?, data(s)?, data(a)?, data(n)?, data(k)?);
        let top = data(top_flux)?;
        let bottom = data(bottom_data)?;
        let bed = match bottom_kind {
            "free" if bottom.is_empty() => Bottom::FreeDrainage,
            "pressure" => Bottom::Pressure(&bottom),
            "flux" => Bottom::Flux(&bottom),
            _ => return Err(value("invalid soil bottom boundary".into())),
        };
        let soil = Soil {
            widths: [&x, &y, &z],
            theta_r: &r,
            theta_s: &s,
            alpha: &a,
            n: &n,
            ks: &k,
            top_flux: &top,
            bottom: bed,
        };
        let result = py
            .detach(|| {
                self.workers.install(|| {
                    let mut cpu = sparse::Cpu;
                    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                    let backend = self
                        .gpu
                        .as_mut()
                        .map(|g| g as &mut dyn SparseBackend)
                        .unwrap_or(&mut cpu);
                    #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
                    let backend: &mut dyn SparseBackend = &mut cpu;
                    soil.advance(&old, dt, tolerance, max_iterations, backend)
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("pressure_head", result.pressure.into_pyarray(py))?;
        d.set_item("theta_start", result.theta_start.into_pyarray(py))?;
        d.set_item("theta_end", result.theta_end.into_pyarray(py))?;
        for (key, v) in ["qx_volume", "qy_volume", "qz_volume"]
            .into_iter()
            .zip(result.volumes)
        {
            d.set_item(key, v.into_pyarray(py))?;
        }
        d.set_item("iterations", result.iterations)?;
        d.set_item("krylov_iterations", result.krylov_iterations)?;
        d.set_item("max_defect_m3", result.max_defect)?;
        Ok(d)
    }

    /// One closed, coarse local-inertial surface step after source application.
    fn surface_li<'py>(
        &mut self,
        py: Python<'py>,
        width: usize,
        spacing: [f64; 2],
        dt: f64,
        fields: [Array<'_>; 4],
        floodwarp_exponent: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        use dw_core::surface::{LocalInertia, SurfaceBackend};

        let [h, z, n2, q] = fields;
        let (depth, bed, resistance, previous) = (data(h)?, data(z)?, data(n2)?, data(q)?);
        let step = LocalInertia {
            floodwarp_exponent,
            width,
            dx: spacing[0],
            dy: spacing[1],
            dt,
            depth: &depth,
            bed: &bed,
            resistance: &resistance,
            previous: &previous,
        };
        let result = py
            .detach(|| {
                self.workers.install(|| {
                    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                    let backend = self.gpu.as_mut().map(|g| g as &mut dyn SurfaceBackend);
                    #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
                    let backend: Option<&mut dyn SurfaceBackend> = None;
                    step.advance(backend)
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("depth", result.depth.into_pyarray(py))?;
        d.set_item("discharge", result.discharge.into_pyarray(py))?;
        Ok(d)
    }

    /// Solve a square nonsymmetric system in zero-based CSR format.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(offsets, columns, values, rhs, initial, *, relative_tolerance=1e-10,
        absolute_tolerance=1e-12, maximum_iterations=300, restart=30))]
    fn solve_csr<'py>(
        &mut self,
        py: Python<'py>,
        offsets: Int<'_>,
        columns: Int<'_>,
        values: Array<'_>,
        rhs: Array<'_>,
        initial: Array<'_>,
        relative_tolerance: f64,
        absolute_tolerance: f64,
        maximum_iterations: usize,
        restart: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let offsets = offsets.as_slice()?.to_vec();
        let columns = columns.as_slice()?.to_vec();
        let (values, rhs, initial) = (data(values)?, data(rhs)?, data(initial)?);
        let system = sparse::System {
            offsets: &offsets,
            columns: &columns,
            values: &values,
            rhs: &rhs,
            initial: &initial,
        };
        let controls = sparse::Controls {
            relative_tolerance,
            absolute_tolerance,
            maximum_iterations,
            restart,
        };
        let result = py
            .detach(|| {
                self.workers.install(|| {
                    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                    if let Some(gpu) = &mut self.gpu {
                        return sparse::SparseBackend::solve_sparse(gpu, system, controls);
                    }
                    system.solve(controls)
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("solution", result.x.into_pyarray(py))?;
        d.set_item("converged", true)?;
        d.set_item("iterations", result.iterations)?;
        d.set_item("initial_residual", result.initial_residual)?;
        d.set_item("final_residual", result.residual)?;
        Ok(d)
    }

    #[staticmethod]
    fn validate_controls(
        confined: bool,
        profile: &str,
        controls: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        settings(confined, profile, controls)?
            .0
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
        let (settings, newton) = settings(confined, profile, controls)?;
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
        let (result, backtracks) = py
            .detach(|| {
                super::coupled(Some(&self.workers), || {
                    if let Some(options) = newton {
                        let mut cpu = sparse::Cpu;
                        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                        let backend = self
                            .gpu
                            .as_mut()
                            .map(|g| g as &mut dyn sparse::SparseBackend)
                            .unwrap_or(&mut cpu);
                        #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
                        let backend = &mut cpu;
                        return model
                            .solve_newton(
                                &settings,
                                options,
                                terms,
                                boundary,
                                guess.as_deref(),
                                backend,
                            )
                            .map(|r| (r.solution, r.backtracks));
                    }
                    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                    let backend = self.gpu.as_mut().map(|g| g as &mut dyn CycleBackend);
                    #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
                    let backend: Option<&mut dyn CycleBackend> = None;
                    model
                        .solve_with_exchange(&settings, terms, boundary, guess.as_deref(), backend)
                        .map(|s| (s, 0))
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("head", result.head.into_pyarray(py))?;
        d.set_item("n_cycles_used", result.cycles)?;
        d.set_item("n_outer_iterations", result.outer_iterations)?;
        d.set_item("newton_backtracks", backtracks)?;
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
