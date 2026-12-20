// SPDX-License-Identifier: AGPL-3.0-only
//! The boundary always takes an owned copy before releasing the GIL.
mod cycle;
mod kernels;
mod native;
mod prepare;
use dw_core::{
    sequence::{Diagnostics, Schedule},
    setup::{conductivity, Barrier, Columns, Layers, Package, Prior, StressTable},
    setup::{Channels, Period},
    *,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::collections::HashMap;
type Array<'a> = PyReadonlyArray1<'a, f64>;
type Int<'a> = PyReadonlyArray1<'a, i32>;
type Indices<'a> = PyReadonlyArray1<'a, i64>;
type Mask<'a> = PyReadonlyArray1<'a, bool>;
type Pack<'a> = (Option<Indices<'a>>, Vec<Array<'a>>, Option<Indices<'a>>);
type Wells<'a> = (Indices<'a>, Array<'a>);
type Output<'a> = Bound<'a, PyArray1<f64>>;
fn arrays<const N: usize>(raw: Vec<Array<'_>>) -> PyResult<[Field; N]> {
    raw.into_iter()
        .map(data)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| value(format!("expected {N} fields")))
}
fn indices(a: Indices<'_>) -> PyResult<Vec<i64>> {
    Ok(a.as_slice()?.to_vec())
}
fn columns(raw: Pack<'_>) -> PyResult<Columns> {
    let (cells, fields, offsets) = raw;
    Ok(Columns {
        cells: cells.map(indices).transpose()?,
        fields: fields.into_iter().map(data).collect::<PyResult<_>>()?,
        offsets: offsets.map(indices).transpose()?.unwrap_or_default(),
    })
}
fn well_data(raw: Option<Wells<'_>>) -> PyResult<(Vec<i64>, Field)> {
    match raw {
        Some((c, r)) => Ok((indices(c)?, data(r)?)),
        None => Ok((vec![], vec![])),
    }
}
type Channel<'a> = (
    Vec<Indices<'a>>,
    Vec<Array<'a>>,
    Option<Array<'a>>,
    Option<Vec<Array<'a>>>,
    [f64; 4],
);
fn channel(raw: Channel<'_>) -> PyResult<Channels> {
    let (ii, ff, ust, old, [conversion, dt, weight, depth_tolerance]) = raw;
    let [mapped, layers, rows, cols, offsets, parents, section_offsets]: [Vec<i64>; 7] = ii
        .into_iter()
        .map(indices)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| value("expected seven stream index columns".into()))?;
    let mut ff = ff;
    let fixed_stage = if ff.len() == 7 {
        ff.pop().map(data).transpose()?
    } else {
        None
    };
    let [geometry, sections, fractions, q, lateral, rain] = arrays::<6>(ff)?;
    Ok(Channels {
        fixed_stage,
        geometry,
        mapped,
        coordinates: [layers, rows, cols],
        offsets,
        parents,
        fractions,
        upstream_fraction: ust.map(data).transpose()?,
        sections,
        section_offsets,
        forcing: [q, lateral, rain],
        previous: old.map(arrays::<2>).transpose()?,
        conversion,
        dt,
        weight,
        depth_tolerance,
    })
}
type ScheduleData<'py> = (Vec<Array<'py>>, Option<Vec<Option<Wells<'py>>>>);
fn diagnostics(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    d: Diagnostics,
    rows: usize,
) -> PyResult<()> {
    let result = d.report;
    dict.set_item("outer_iterations", result.outer)?;
    dict.set_item("krylov_iterations", result.iterations)?;
    dict.set_item("trials", result.trials)?;
    dict.set_item("true_linear_relative", result.relative)?;
    dict.set_item("krylov_method", if result.pcg { "PCG" } else { "FGMRES" })?;
    dict.set_item("physical_rms", d.physical)?;
    dict.set_item("relative_cell_imbalance", d.relative)?;
    dict.set_item("head_rms", d.head_rms)?;
    dict.set_item("max_cell_residual", d.worst)?;
    dict.set_item("signed_imbalance", d.signed)?;
    dict.set_item("free_rows", rows)?;
    dict.set_item("seconds", d.seconds)?;
    dict.set_item("streams", d.streams.into_pyarray(py))?;
    Ok(())
}
fn runtime(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}
fn value(e: String) -> PyErr {
    PyValueError::new_err(e)
}
fn data(a: Array<'_>) -> PyResult<Vec<f64>> {
    Ok(a.as_slice()?.to_vec())
}
fn fields<'py>(py: Python<'py>, a: Action) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (k, x) in a.values {
        dict.set_item(k, x.into_pyarray(py))?;
    }
    dict.set_item("iterations", a.iterations)?;
    dict.set_item("relative", a.relative)?;
    Ok(dict)
}
#[pyclass]
struct Regularization {
    prior: Prior,
    owner: u64,
    epoch: u64,
}
#[pyclass]
struct Checkpoint {
    snap: Snapshot,
    owner: u64,
    epoch: u64,
}
#[pymethods]
impl Checkpoint {
    #[getter]
    fn memory_bytes(&self) -> usize {
        self.snap.memory_bytes()
    }
}
#[pyclass]
struct Engine {
    model: Model,
    stresses: StressTable,
    owner: u64,
    epoch: u64,
}
#[pymethods]
impl Engine {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        shape: [usize; 3],
        dx: Array<'_>,
        dy: Array<'_>,
        interfaces: Array<'_>,
        masks: Vec<Mask<'_>>,
        k: Vec<Array<'_>>,
        barriers: Vec<Barrier>,
        threads: usize,
    ) -> PyResult<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static ID: AtomicU64 = AtomicU64::new(1);
        if !(2..=3).contains(&masks.len()) {
            return Err(value(
                "expected active and fixed masks, optional pass-through".into(),
            ));
        }
        let layers = Layers {
            shape,
            dx: data(dx)?,
            dy: data(dy)?,
            interfaces: data(interfaces)?,
            active: masks[0].as_slice()?.to_vec(),
            fixed: masks[1].as_slice()?.to_vec(),
            pass_through: if masks.len() == 3 {
                Some(masks[2].as_slice()?.to_vec())
            } else {
                None
            },
            barriers,
        };
        let k = arrays::<3>(k)?;
        let model = py
            .detach(move || Model::from_layers(layers, k.each_ref().map(Vec::as_slice), threads))
            .map_err(value)?;
        Ok(Self {
            model,
            owner: ID.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
            stresses: StressTable::default(),
        })
    }
    fn receivers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.model.recharge_receivers().into_pyarray(py)
    }
    fn column_values<'py>(&self, py: Python<'py>, field: Array<'py>) -> PyResult<Output<'py>> {
        Ok(self
            .model
            .column_values(field.as_slice()?)
            .map_err(value)?
            .into_pyarray(py))
    }
    fn check_field(&self, name: &str, field: Array<'_>) -> PyResult<()> {
        self.model
            .check_field(name, field.as_slice()?)
            .map_err(value)
    }
    fn boundary<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        raw: Vec<Array<'py>>,
        uniform: bool,
        mask: Option<Mask<'py>>,
    ) -> PyResult<Vec<Output<'py>>> {
        let kind = match name {
            "ghb" => Package::Ghb,
            "drn" => Package::Drn,
            "riv" => Package::Riv,
            _ => return Err(value("invalid package".into())),
        };
        let fields = raw.into_iter().map(data).collect::<PyResult<Vec<_>>>()?;
        let selected = if let Some(m) = mask {
            Some(m.as_slice()?.to_vec())
        } else {
            None
        };
        let fields = py
            .detach(|| {
                self.model
                    .boundary(kind, fields, uniform, selected.as_deref())
            })
            .map_err(value)?;
        Ok(fields.into_iter().map(|v| v.into_pyarray(py)).collect())
    }
    fn prepare_stresses(
        &mut self,
        py: Python<'_>,
        packages: Vec<Option<Pack<'_>>>,
    ) -> PyResult<[usize; 4]> {
        let raw = packages
            .into_iter()
            .map(|p| p.map(columns).transpose())
            .collect::<PyResult<Vec<_>>>()?
            .try_into()
            .map_err(|_| value("expected four packages".into()))?;
        self.stresses = py.detach(|| self.model.stress_table(raw)).map_err(value)?;
        Ok(self.stresses.ends)
    }
    fn update_k(&mut self, py: Python<'_>, fields: Vec<Array<'_>>) -> PyResult<()> {
        let k = arrays::<3>(fields)?;
        py.detach(|| {
            self.model.update_k(conductivity(
                self.model.size(),
                k.each_ref().map(Vec::as_slice),
            )?)
        })
        .map_err(value)?;
        self.epoch += 1;
        Ok(())
    }
    fn log_update<'py>(
        &mut self,
        py: Python<'py>,
        z: Array<'py>,
        w: Array<'py>,
    ) -> PyResult<(Vec<Output<'py>>, Regularization)> {
        let (z, w) = (data(z)?, data(w)?);
        let (k, prior) = py
            .detach(|| -> dw_core::Result<_> {
                let prior = self.model.update_log_k(&z, &w)?;
                Ok((self.model.conductivity_fields(), prior))
            })
            .map_err(value)?;
        self.epoch += 1;
        Ok((
            k.into_iter().map(|x| x.into_pyarray(py)).collect(),
            Regularization {
                prior,
                owner: self.owner,
                epoch: self.epoch,
            },
        ))
    }
    fn forcing_direction<'py>(
        &self,
        py: Python<'py>,
        rhs: Array<'py>,
        r: Array<'py>,
        wells: Option<Wells<'py>>,
    ) -> PyResult<Output<'py>> {
        let (coords, q) = well_data(wells)?;
        let (rhs, r) = (data(rhs)?, data(r)?);
        let f = py
            .detach(|| {
                self.model
                    .forcing(rhs, 1., &r, &self.model.well_cells(&coords)?, &q)
            })
            .map_err(value)?;
        Ok(f.source.into_pyarray(py))
    }
    fn forcing_transpose<'py>(
        &self,
        py: Python<'py>,
        source: Array<'py>,
        coords: Option<Indices<'py>>,
    ) -> PyResult<(Output<'py>, Output<'py>)> {
        let coords = coords.map(indices).transpose()?.unwrap_or_default();
        let s = data(source)?;
        let (r, q) = py
            .detach(|| {
                self.model
                    .forcing_transpose(&s, &self.model.well_cells(&coords)?)
            })
            .map_err(value)?;
        Ok((r.into_pyarray(py), q.into_pyarray(py)))
    }
    /// Select the general CSR path for the layered physical Jacobian.
    fn enable_sparse<'py>(
        &mut self,
        py: Python<'py>,
        device: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let meta = PyDict::new(py);
        meta.set_item("device", device)?;
        meta.set_item("precision", "fp64")?;
        meta.set_item("algorithm", "csr-gmres")?;
        if device == "cpu" {
            self.model
                .set_sparse_backend(sparse::Cpu)
                .map_err(runtime)?;
            return Ok(meta);
        }
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        {
            let target = device.parse().map_err(value)?;
            let gpu = py.detach(|| dw_gpu::Gpu::new(target)).map_err(runtime)?;
            meta.set_item("adapter", gpu.adapter())?;
            meta.set_item("driver", gpu.driver())?;
            meta.set_item("runtime", gpu.runtime())?;
            self.model.set_sparse_backend(gpu).map_err(runtime)?;
            Ok(meta)
        }
        #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
        Err(runtime(
            "rebuild darcywarp-rust with the vulkan, cuda or rocm feature".into(),
        ))
    }
    #[getter]
    fn revision(&self) -> u64 {
        self.model.revision()
    }
    fn checkpoint(&self) -> PyResult<Checkpoint> {
        Ok(Checkpoint {
            snap: self.model.checkpoint().map_err(runtime)?,
            owner: self.owner,
            epoch: self.epoch,
        })
    }
    fn workspace(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            model: py.detach(|| self.model.workspace()).map_err(runtime)?,
            stresses: StressTable::default(),
            owner: self.owner,
            epoch: self.epoch,
        })
    }
    fn restore(&mut self, py: Python<'_>, saved: &Checkpoint) -> PyResult<()> {
        if self.owner != saved.owner || self.epoch != saved.epoch {
            return Err(value("stale or unrelated checkpoint".into()));
        }
        py.detach(|| self.model.restore(&saved.snap))
            .map_err(runtime)
    }
    #[allow(clippy::too_many_arguments)]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        raw: Vec<Array<'py>>,
        types: Int<'py>,
        dt: f64,
        forcing: (f64, Array<'py>, Option<Wells<'py>>),
        channels: Vec<Channel<'py>>,
        limits: [usize; 3],
        tolerances: [f64; 5],
        gmres: bool,
        audit: bool,
        schedule: Option<ScheduleData<'py>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let [initial, fixed, rhs, ghb, ghb_head, previous, ss, sy] = arrays::<8>(raw)?;
        let (factor, r, entries) = forcing;
        let (wells, rates) = well_data(entries)?;
        let p = Period {
            initial,
            fixed,
            rhs,
            factor: Some(factor),
            depth: data(r)?,
            wells,
            rates,
            ghb,
            ghb_head,
            previous,
            ss,
            sy,
            convertible: types.as_slice()?.to_vec(),
            dt,
            channels: channels.into_iter().map(channel).collect::<PyResult<_>>()?,
        };
        let [max_outer, max_linear, restart] = limits;
        let [relative, absolute, head_tol, linear_tol, polish_fraction] = tolerances;
        let opts = Controls {
            max_outer,
            max_linear,
            restart,
            relative,
            absolute,
            head_tol,
            linear_tol,
            force_gmres: gmres,
            polish_fraction,
        };
        if let Some((fields, entries)) = schedule {
            if audit {
                return Err(value("independent checks require individual solves".into()));
            }
            let [times, factors, depths] = arrays::<3>(fields)?;
            let wells = entries
                .map(|v| v.into_iter().map(well_data).collect::<PyResult<_>>())
                .transpose()?;
            let config = Schedule {
                times,
                factors,
                depths,
                wells,
            };
            let trajectory = py
                .detach(|| self.model.march(p, &self.stresses, opts, config))
                .map_err(runtime)?;
            let dict = PyDict::new(py);
            let mut periods = Vec::with_capacity(trajectory.periods.len());
            for d in trajectory.periods {
                let record = PyDict::new(py);
                diagnostics(py, &record, d, self.model.rows())?;
                periods.push(record);
            }
            dict.set_item("periods", periods)?;
            dict.set_item("head", trajectory.heads.into_pyarray(py))?;
            dict.set_item("order", trajectory.order.into_pyarray(py))?;
            dict.set_item("recharge", trajectory.last_recharge.into_pyarray(py))?;
            return Ok(dict);
        }
        let prepared = py
            .detach(|| self.model.prepare_period(p, &self.stresses))
            .map_err(value)?;
        let s = prepared.step;
        let order = prepared.order;
        let checked = audit.then(|| s.source.clone());
        let result = py.detach(|| self.model.solve(s, opts)).map_err(runtime)?;
        let a = self.model.state().map_err(runtime)?;
        let dict = PyDict::new(py);
        dict.set_item("head", a.head.clone().into_pyarray(py))?;
        dict.set_item("recharge", prepared.recharge.into_pyarray(py))?;
        if let Some(source) = checked {
            dict.set_item("source", source.into_pyarray(py))?;
            dict.set_item("gross", prepared.gross.into_pyarray(py))?;
        }
        dict.set_item("order", order.into_pyarray(py))?;
        diagnostics(
            py,
            &dict,
            self.model.diagnostics(result, 0.).map_err(runtime)?,
            self.model.rows(),
        )?;
        Ok(dict)
    }
    fn coupled_budget<'py>(
        &self,
        py: Python<'py>,
        recharge: Array<'py>,
        wells: Option<Wells<'py>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let r = data(recharge)?;
        let (coords, rates) = well_data(wells)?;
        let b = py
            .detach(|| {
                self.model
                    .coupled_budget(r, &self.model.well_cells(&coords)?, &rates)
            })
            .map_err(runtime)?;
        let dict = PyDict::new(py);
        let storage = self.model.state().map_err(runtime)?.storage.clone();
        for (k, v) in [
            ("residual", b.residual),
            ("gross", b.gross),
            ("chd", b.chd),
            ("storage", storage),
        ] {
            dict.set_item(k, v.into_pyarray(py))?;
        }
        Ok(dict)
    }
    fn budget<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = self.model.state().map_err(runtime)?;
        let dict = PyDict::new(py);
        let e = py.detach(|| self.model.exchanges()).map_err(runtime)?;
        for (name, v) in [
            ("flux", e.flux),
            ("source", e.source),
            ("ghb", e.ghb),
            ("chd", e.chd),
            ("residual", e.residual),
        ] {
            dict.set_item(name, v.into_pyarray(py))?;
        }
        for (name, v) in [("storage", &a.storage), ("stress", &a.stress)] {
            dict.set_item(name, v.clone().into_pyarray(py))?;
        }
        Ok(dict)
    }
    fn action<'py>(
        &mut self,
        py: Python<'py>,
        seeds: HashMap<String, Array<'py>>,
        keys: Vec<String>,
        reverse: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = seeds
            .into_iter()
            .map(|(k, v)| Ok((k, data(v)?)))
            .collect::<PyResult<Fields>>()?;
        fields(
            py,
            py.detach(|| self.model.action(&d, &keys, reverse))
                .map_err(runtime)?,
        )
    }
    fn objective_gradient<'py>(
        &mut self,
        py: Python<'py>,
        residual: Array<'py>,
        weights: Array<'py>,
        keys: Vec<String>,
    ) -> PyResult<(f64, Bound<'py, PyDict>)> {
        let (r, w) = (data(residual)?, data(weights)?);
        let (cost, a) = py
            .detach(|| self.model.objective_gradient(&r, &w, &keys))
            .map_err(runtime)?;
        Ok((cost, fields(py, a)?))
    }
    fn history_gradient<'py>(
        &self,
        py: Python<'py>,
        periods: Vec<(f64, f64)>,
        observations: Vec<(usize, usize, f64, f64)>,
        block: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x = py
            .detach(|| self.model.history_gradient(&periods, &observations, block))
            .map_err(runtime)?;
        let d = PyDict::new(py);
        let gradients = PyDict::new(py);
        for (k, v) in x.gradient {
            gradients.set_item(k, v.into_pyarray(py))?;
        }
        d.set_item("gradient", gradients)?;
        d.set_item("cost", x.cost)?;
        d.set_item("simulated", x.simulated.into_pyarray(py))?;
        d.set_item("replayed", x.replayed)?;
        d.set_item("peak_checkpoints", x.peak_checkpoints)?;
        d.set_item("worst_rms", x.worst_rms)?;
        Ok(d)
    }
    #[pyo3(signature=(observations,prior=None))]
    fn log_k_gradient<'py>(
        &mut self,
        py: Python<'py>,
        observations: Vec<(usize, f64, f64)>,
        prior: Option<&Regularization>,
    ) -> PyResult<(f64, Output<'py>)> {
        if prior.is_some_and(|p| p.owner != self.owner || p.epoch != self.epoch) {
            return Err(value("stale prior".into()));
        }
        let (cost, x) = py
            .detach(|| {
                let (loss, g) = self.model.log_k_gradient(&observations)?;
                match prior {
                    Some(p) => p.prior.combine(loss, g),
                    None => Ok((loss, g)),
                }
            })
            .map_err(runtime)?;
        Ok((cost, x.into_pyarray(py)))
    }
}
#[pymodule]
fn darcywarp_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    prepare::register(m)?;
    m.add(
        "DEFAULT_WORKERS",
        std::thread::available_parallelism().map_or(1, |n| n.get().min(4)),
    )?;
    m.add_class::<Engine>()?;
    m.add_class::<kernels::KernelPool>()?;
    m.add_class::<cycle::KCycle2D>()?;
    m.add_class::<cycle::VFCG2D>()?;
    m.add_class::<native::NativeCompute>()?;
    m.add("Native2D", m.getattr("NativeCompute")?)?;
    m.add_class::<Catchment>()?;
    m.add_class::<Overlap>()?;
    m.add_function(wrap_pyfunction!(demand, m)?)?;
    m.add_class::<Checkpoint>()?;
    Ok(())
}

// Coupled work shares the groundwater model's pool, including sensitivity
// replays. Leave standalone and one-worker calls on the caller's thread.
fn coupled<T: Send>(pool: Option<&ThreadPool>, f: impl FnOnce() -> T + Send) -> T {
    match pool {
        Some(p) if p.current_num_threads() > 1 => p.install(f),
        _ => f(),
    }
}

#[pyclass]
struct Catchment {
    pool: Option<std::sync::Arc<ThreadPool>>,
    terrain: land::Terrain,
    trace: Option<land::DelayTrace>,
}
#[pymethods]
impl Catchment {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (shape, controls, geometry, active, bx, by, engine=None))]
    fn new(
        py: Python<'_>,
        shape: [usize; 3],
        controls: [f64; 3],
        geometry: Vec<Array<'_>>,
        active: Mask<'_>,
        bx: Indices<'_>,
        by: Indices<'_>,
        engine: Option<&Engine>,
    ) -> PyResult<Self> {
        let [dx, maximum_dt, cfl] = controls;
        let [elevation, manning] = arrays::<2>(geometry)?;
        let raster = terrain::Raster {
            shape,
            elevation,
            manning,
            active: active.as_slice()?.to_vec(),
            boundaries: [indices(bx)?, indices(by)?],
        };
        let terrain = py
            .detach(|| land::Terrain::from_dem(raster, dx, maximum_dt, cfl))
            .map_err(value)?;
        Ok(Self {
            terrain,
            pool: engine.map(|e| e.model.worker_pool()),
            trace: None,
        })
    }
    /// Diagnostic copies in the same order as the independent geometry.
    fn geometry<'py>(&self, py: Python<'py>) -> Vec<Output<'py>> {
        let t = &self.terrain;
        [&t.relief[..], &t.levels, &t.breaks, t.lanes.as_flattened()]
            .into_iter()
            .map(|v| v.to_vec().into_pyarray(py))
            .collect()
    }
    fn track_delay(&mut self) {
        self.trace = Some(land::DelayTrace::new(self.terrain.relief.len()));
    }
    fn delay_change<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, usize)> {
        let (x, count) = self
            .trace
            .as_mut()
            .ok_or_else(|| value("enable delay tracking first".into()))?
            .take()
            .map_err(runtime)?;
        Ok((x.into_pyarray(py), count))
    }
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        depth: Array<'py>,
        inputs: Vec<Array<'py>>,
        seconds: f64,
        day_end: bool,
        local: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inputs = inputs
            .into_iter()
            .map(data)
            .collect::<PyResult<Vec<_>>>()?
            .try_into()
            .map_err(|_| value("expected 16 soil arrays".into()))?;
        let depth = data(depth)?;
        let s = py
            .detach(|| {
                coupled(self.pool.as_deref(), || {
                    self.terrain.soil_step(
                        depth,
                        inputs,
                        seconds,
                        day_end,
                        local,
                        self.trace.as_mut(),
                    )
                })
            })
            .map_err(runtime)?;
        let d = PyDict::new(py);
        for (k, v) in [
            ("smd", s.smd),
            ("mobile", s.mobile),
            ("vadose", s.vadose),
            ("daily", s.daily_et),
            ("root", s.root),
            ("recharge", s.recharge),
            ("percolation", s.percolation),
            ("depth", s.surface.depth),
            ("uptake", s.surface.uptake),
            ("direct", s.surface.direct),
            ("faces", s.surface.faces),
        ] {
            d.set_item(k, v.into_pyarray(py))?;
        }
        d.set_item("steps", s.surface.steps)?;
        Ok(d)
    }
}
type Pair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
#[pyfunction(signature = (inputs, priority, controls, season, engine=None))]
fn demand<'py>(
    py: Python<'py>,
    inputs: Vec<Array<'py>>,
    priority: Vec<usize>,
    controls: [f64; 6],
    season: bool,
    engine: Option<&Engine>,
) -> PyResult<Pair<'py>> {
    let [smd, paw, days, shares, limits]: [Field; 5] = inputs
        .into_iter()
        .map(data)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| value("expected demand inputs".into()))?;
    let pool = engine.map(|e| e.model.worker_pool());
    let (req, alloc) = py
        .detach(|| {
            coupled(pool.as_deref(), || {
                land::demand(
                    [smd, paw, days],
                    &priority,
                    shares,
                    limits,
                    controls,
                    season,
                )
            })
        })
        .map_err(value)?;
    Ok((req.into_pyarray(py), alloc.into_pyarray(py)))
}

#[pyclass]
struct Overlap {
    map: projection::Projection,
}
#[pymethods]
impl Overlap {
    #[new]
    fn new(
        py: Python<'_>,
        edges: Vec<Array<'_>>,
        active: Mask<'_>,
        receivers: Mask<'_>,
    ) -> PyResult<Self> {
        let edges = arrays::<4>(edges)?;
        let (a, b) = (active.as_slice()?.to_vec(), receivers.as_slice()?.to_vec());
        let map = py
            .detach(|| projection::Projection::new(edges.each_ref().map(Vec::as_slice), a, b))
            .map_err(value)?;
        Ok(Self { map })
    }
    fn volumes<'py>(&self, py: Python<'py>, field: Array<'py>) -> PyResult<Output<'py>> {
        let v = data(field)?;
        Ok(py
            .detach(|| self.map.volumes(&v))
            .map_err(value)?
            .into_pyarray(py))
    }
    fn transpose<'py>(&self, py: Python<'py>, field: Array<'py>) -> PyResult<Output<'py>> {
        let v = data(field)?;
        Ok(py
            .detach(|| self.map.transpose(&v))
            .map_err(value)?
            .into_pyarray(py))
    }
    fn clear(
        &self,
        py: Python<'_>,
        engine: &Engine,
        raw: Vec<Array<'_>>,
        convertible: Mask<'_>,
        minimum: f64,
    ) -> PyResult<bool> {
        let [head, z, roots] = arrays::<3>(raw)?;
        let c = convertible.as_slice()?.to_vec();
        py.detach(|| {
            self.map
                .clear(&engine.model, &head, &c, &z, &roots, minimum)
        })
        .map_err(value)
    }
}
