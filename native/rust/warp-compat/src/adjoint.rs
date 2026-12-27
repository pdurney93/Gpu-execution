// SPDX-License-Identifier: AGPL-3.0-only
//! Explicit adjoint launches for compiled float64 kernels.
use super::*;
use std::sync::Arc;
pub(super) type Plans = HashMap<(usize, Vec<(usize, String)>), Arc<Plan>>;
use gpu_execution::checked::{Binding, Program};
use warp_import::derivative::{self, Extra};

pub(super) struct Plan {
    pub(super) launch: derivative::Launch,
    pub(super) program: Program<'static>,
    pub(super) arguments: Vec<warp_import::Argument>,
    pub(super) rank: usize,
    pub(super) atomic_i32: Vec<usize>,
    pub(super) extra: Vec<Extra>,
    pub(super) consume: Vec<usize>,
}

impl From<derivative::Product> for Plan {
    fn from(p: derivative::Product) -> Self {
        Self {
            launch: p.launch,
            program: Program::owned(p.registers, p.code, p.literals),
            arguments: p.arguments,
            rank: p.rank,
            atomic_i32: p.atomic_i32,
            extra: p.extra,
            consume: p.consume,
        }
    }
}

impl Array {
    pub(super) fn gradient_view(&self, py: Python<'_>, dims: Vec<usize>) -> PyResult<Array> {
        let mut view = self.reshaped(dims.clone())?;
        if let Some(grad) = &self.gradient {
            view.gradient = Some(Py::new(py, grad.bind(py).try_borrow()?.reshaped(dims)?)?);
        }
        Ok(view)
    }

    pub(super) fn with_gradient(mut self, py: Python<'_>, enabled: bool) -> PyResult<Self> {
        self.set_requires_grad(py, enabled)?;
        Ok(self)
    }
}

#[derive(PartialEq, Eq)]
struct GradientLayout {
    interval: window::Interval,
    dims: Vec<usize>,
    steps: Vec<usize>,
    dtype: String,
}

pub(super) struct Product {
    pub(super) plan: Arc<Plan>,
    pub(super) slots: Vec<usize>,
    pub(super) gradients: Vec<Option<Py<Array>>>,
}

impl Product {
    pub(super) fn new(
        contract: &binding::Contract,
        gradients: &[Bound<'_, PyAny>],
    ) -> PyResult<Self> {
        if contract.fp32 {
            return Err(unsupported("adjoints require float64 specialization"));
        }
        let schema = signature(contract.id).ok_or_else(|| value_error("missing kernel"))?;
        let mut active = Vec::new();
        let mut flat = Vec::new();
        for field in schema.fields {
            let mut grad = gradients[field.position].clone();
            for &name in field.path {
                if grad.is_none() {
                    break;
                }
                if !grad.hasattr(name)? {
                    grad = grad.py().None().into_bound(grad.py());
                    break;
                }
                grad = grad.getattr(name)?;
            }
            if !grad.is_none() && field.ndim != 0 {
                active.push((field.position, field.path.join(".")));
            }
            flat.push(grad);
        }
        let path = &contract.meta.source_path;
        let mut cache = MODULES
            .get_or_init(Default::default)
            .lock()
            .map_err(|_| value_error("module cache unavailable"))?;
        let module = cache
            .get_mut(path)
            .ok_or_else(|| value_error("missing compiled source"))?;
        let current = std::fs::read_to_string(path)?;
        if !module.current(&std::fs::canonicalize(path)?, &current)
            || module
                .linked
                .bindings
                .registry
                .get(&contract.meta.key)
                .and_then(|id| id.as_ref().ok())
                != Some(&contract.id)
        {
            return Err(value_error("adjoint source changed, reload the extension"));
        }
        let key = (contract.id, active);
        let plan = match module.products.get(&key) {
            Some(plan) => Arc::clone(plan),
            None => {
                let plan = Arc::new(Plan::from(
                    derivative::product(
                        std::path::Path::new(path),
                        &current,
                        &contract.meta.key,
                        module.precision,
                        option_env!("WARP_IMPORT_ROOTS"),
                        &key.1,
                    )
                    .map_err(|reason| unsupported(format!("{}: {reason}", contract.meta.key)))?,
                ));
                module.products.insert(key, Arc::clone(&plan));
                plan
            }
        };
        drop(cache);
        let mut slots = Vec::new();
        let mut targets = Vec::new();
        for arg in &plan.arguments {
            let slot = schema
                .fields
                .iter()
                .position(|field| {
                    field.position == arg.position
                        && field.ndim == arg.rank
                        && field.lanes == arg.width
                        && field.component == arg.component
                        && field.path.join(".") == arg.field.as_deref().unwrap_or("")
                        && field.types[0] == arg.ty
                })
                .ok_or_else(|| unsupported(format!("incompatible adjoint field {}", arg.name)))?;
            slots.push(slot);
            let grad = &flat[slot];
            targets.push(if grad.is_none() {
                None
            } else {
                Some(grad.extract::<Py<Array>>()?)
            });
        }
        Ok(Self {
            plan,
            slots,
            gradients: targets,
        })
    }

    pub(super) fn run(
        &self,
        c: &binding::Contract,
        dims: &[usize],
        flat: &[Bound<'_, PyAny>],
    ) -> PyResult<()> {
        graph::outside("explicit adjoint")?;
        c.check_globals()?;
        let sample = trace::begin(c, dims);
        self.execute(&c.device, dims, flat)?;
        let elapsed = if let Some(start) = sample {
            c.device.synchronize().map_err(value_error)?;
            Some(start.elapsed())
        } else {
            None
        };
        trace::record(c, dims, "fp64", "adjoint", false, elapsed);
        Ok(())
    }

    pub(super) fn execute(
        &self,
        device: &Device,
        dims: &[usize],
        flat: &[Bound<'_, PyAny>],
    ) -> PyResult<()> {
        let plan = &self.plan;
        if plan.rank != dims.len() {
            return Err(value_error("adjoint rank mismatch"));
        }
        let n = gpu_execution::launch_size(dims).map_err(value_error)?;
        let py = flat
            .first()
            .ok_or_else(|| value_error("missing arguments"))?
            .py();
        let mut inputs = Vec::new();
        let mut scratch = Vec::new();
        let mut seeds = Vec::new();
        let mut writes = Vec::new();
        let mut destinations: Vec<(usize, GradientLayout)> = Vec::new();
        let mut aliases = Vec::new();
        let offset = plan.arguments.len() + dims.len().saturating_sub(1);
        for (arg, &slot) in plan.arguments.iter().zip(&self.slots) {
            if arg.array {
                let a = flat[slot].extract::<PyRef<'_, Array>>()?;
                a.prepare(py)?;
                inputs.push(Some(a));
            } else {
                inputs.push(None);
            }
        }
        for (at, extra) in plan.extra.iter().enumerate() {
            let i = match *extra {
                Extra::Gradient(i) | Extra::Seed(i) | Extra::LastWrite(i) | Extra::Replay(i) => i,
            };
            let a = inputs[i]
                .as_ref()
                .ok_or_else(|| value_error("adjoint expects array"))?;
            let mut copy = if matches!(extra, Extra::LastWrite(_) | Extra::Replay(_)) {
                device
                    .scratch(a.size() * plan.arguments[i].width, 0f64)
                    .map_err(value_error)?
            } else {
                let handle = self.gradients[i]
                    .as_ref()
                    .ok_or_else(|| value_error("missing adjoint buffer"))?;
                let grad = handle.bind(py).try_borrow()?;
                if grad.target != a.target || grad.dims != a.dims || grad.dtype_name != a.dtype_name
                {
                    return Err(value_error("adjoint array shape, dtype or device mismatch"));
                }
                if matches!(extra, Extra::Gradient(_)) {
                    let interval = grad.interval();
                    let layout = GradientLayout {
                        interval,
                        dims: grad.dims.clone(),
                        steps: grad.steps(),
                        dtype: grad.dtype_name.clone(),
                    };
                    if let Some((owner, _)) =
                        destinations.iter().find(|(_, prior)| *prior == layout)
                    {
                        aliases.push((offset + at, *owner));
                        continue;
                    }
                    if destinations
                        .iter()
                        .any(|(_, prior)| interval.overlaps(&prior.interval))
                    {
                        return Err(unsupported("partially overlapping input gradients"));
                    }
                    destinations.push((offset + at, layout));
                    writes.push((scratch.len(), handle));
                }
                grad.prepare(py)?;
                // Writes stay staged until execution succeeds. Seeds can borrow
                // the original, even when they also name a gradient destination.
                if matches!(extra, Extra::Seed(_)) {
                    seeds.push(grad);
                    continue;
                }
                let data = grad.data()?;
                let Storage::F64(buffer) = &*data else {
                    return Err(value_error("expected FP64 gradient"));
                };
                buffer.scratch_copy().map_err(value_error)?
            };
            copy.reshape_records(&a.dims, plan.arguments[i].width)
                .map_err(value_error)?;
            scratch.push(copy);
        }

        {
            let data = inputs
                .iter()
                .map(|x| x.as_ref().map(|a| a.data()).transpose())
                .collect::<PyResult<Vec<_>>>()?;
            let mut bindings = Vec::new();
            for (i, arg) in plan.arguments.iter().enumerate() {
                let source = match data[i].as_deref() {
                    None => {
                        let v = &flat[self.slots[i]];
                        let number = match arg.ty {
                            "bool" => f64::from(v.extract::<bool>()?),
                            "i32" => v.extract::<i32>()? as f64,
                            "f64" | "f32" => v.extract::<f64>()?,
                            _ => return Err(unsupported("adjoint scalar type")),
                        };
                        bindings.push(Binding::Scalar(number));
                        continue;
                    }
                    Some(Storage::F64(v)) => v as &dyn gpu_execution::checked::Array,
                    Some(Storage::F32(v)) => v,
                    Some(Storage::I32(v)) => v,
                    Some(Storage::U8(v)) => v,
                    Some(Storage::U16(v)) => v,
                    Some(Storage::U32(v)) => v,
                    _ => return Err(unsupported("adjoint array type")),
                };
                bindings.push(Binding::Input(source, arg.rank as u32, arg.width as u32));
            }
            for &extent in dims.iter().skip(1) {
                bindings.push(Binding::Scalar(extent as f64));
            }
            let seed_data = seeds
                .iter()
                .map(|a| a.data())
                .collect::<PyResult<Vec<_>>>()?;
            let mut seeds = seed_data.iter();
            let mut buffers = scratch.iter_mut();
            for extra in &plan.extra {
                if let Extra::Gradient(i) = *extra {
                    if aliases.iter().any(|&(slot, _)| slot == bindings.len()) {
                        let arg = &plan.arguments[i];
                        bindings.push(Binding::SharedUpdate(arg.rank as u32, arg.width as u32));
                        continue;
                    }
                }
                bindings.push(match *extra {
                    Extra::Seed(i) => {
                        let Some(Storage::F64(buf)) = seeds.next().map(|data| &**data) else {
                            return Err(value_error("expected FP64 seed"));
                        };
                        Binding::Input(
                            buf,
                            plan.arguments[i].rank as u32,
                            plan.arguments[i].width as u32,
                        )
                    }
                    Extra::Gradient(i) | Extra::LastWrite(i) | Extra::Replay(i) => Binding::Update(
                        buffers
                            .next()
                            .ok_or_else(|| value_error("missing adjoint storage"))?,
                        plan.arguments[i].rank as u32,
                        plan.arguments[i].width as u32,
                    ),
                });
            }
            for &i in &plan.consume {
                let primal = inputs[i]
                    .as_ref()
                    .ok_or_else(|| value_error("missing primal"))?;
                let consume = match (&primal.gradient, &self.gradients[i]) {
                    (Some(owned), Some(seed)) if !primal.retain_grad => {
                        owned.bind(py).try_borrow()?.interval()
                            == seed.bind(py).try_borrow()?.interval()
                    }
                    _ => false,
                };
                bindings.push(Binding::Scalar(f64::from(consume)));
            }
            plan.program
                .execute_with_aliases(device, n, &mut bindings, &aliases)
                .map_err(value_error)?;
        }
        for (at, handle) in writes {
            let grad = handle.bind(py).try_borrow()?;
            if let Storage::F64(dst) = &mut *grad.data_mut()? {
                dst.copy_from(&scratch[at], 0, 0, scratch[at].len())
                    .map_err(value_error)?;
            }
            grad.export_view(py)?;
        }
        Ok(())
    }
}
