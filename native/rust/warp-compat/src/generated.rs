// SPDX-License-Identifier: AGPL-3.0-only
//! Explicitly supplied source uses the checked interpreter on the selected
//! device. It never enters the ahead-of-time registry or runs Python bodies.
use super::*;
use gpu_execution::checked::Binding;
use std::sync::Arc;
use warp_import::derivative;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let declarations = PyModule::from_code(
        m.py(),
        pyo3::ffi::c_str!(include_str!("declarations.py")),
        pyo3::ffi::c_str!("declarations.py"),
        pyo3::ffi::c_str!("warp._declarations"),
    )?;
    m.add("_record_layout", declarations.getattr("record_layout")?)?;
    m.add("get_module", declarations.getattr("get_module")?)?;
    m.add("func", declarations.getattr("Function")?)?;
    m.add("Function", declarations.getattr("Function")?)?;
    m.add("_collect_declarations", declarations.getattr("collect")?)
}

type Specialization = (usize, Option<Vec<bool>>);

pub(super) struct Declaration {
    source: String,
    stamp: String,
    plans: Mutex<HashMap<Specialization, Arc<adjoint::Plan>>>,
}

impl Declaration {
    fn plan(
        &self,
        key: &str,
        arity: usize,
        active: Option<Vec<bool>>,
    ) -> PyResult<Arc<adjoint::Plan>> {
        let mut plans = self
            .plans
            .lock()
            .map_err(|_| value_error("generated plan cache unavailable"))?;
        let signature = (arity, active);
        if let Some(plan) = plans.get(&signature) {
            return Ok(Arc::clone(plan));
        }
        let product = derivative::generated(&self.source, key, arity, signature.1.as_deref())
            .map_err(|e| unsupported(format!("{key}: {e}")))?;
        let plan = Arc::new(adjoint::Plan::from(product));
        // Gradient masks grow exponentially with arity. Recorded commands
        // keep their own references when the declaration cache turns over.
        if plans.len() >= 16 {
            plans.clear();
        }
        plans.insert(signature, Arc::clone(&plan));
        Ok(plan)
    }
}

pub(super) fn declare(
    function: &Bound<'_, PyAny>,
    key: String,
    module: &Bound<'_, PyAny>,
    source: &str,
) -> PyResult<Kernel> {
    let code = function
        .py()
        .import("warp")?
        .getattr("_collect_declarations")?
        .call1((function, &key, source))?;
    let source: String = code.extract()?;
    Ok(Kernel {
        key,
        generated: Some(Arc::new(Declaration {
            stamp: warp_import::translation_id(&source),
            source,
            plans: Mutex::default(),
        })),
        source_module: module.getattr("name")?.extract()?,
        source_path: function
            .getattr("__code__")?
            .getattr("co_filename")?
            .extract()?,
        compiled: Err("generated kernel has no static entry point".into()),
        constraints: Vec::new(),
        choices: Vec::new(),
        record: None,
        meta: OnceLock::new(),
    })
}

#[pyclass(unsendable)]
pub(super) struct Command {
    meta: Arc<binding::KernelMeta>,
    stamp: String,
    target: String,
    dims: Vec<usize>,
    plan: adjoint::Product,
    flat: Vec<Py<PyAny>>,
    reverse: bool,
}

pub(super) fn launch<'py>(
    declaration: &Declaration,
    kernel: &Kernel,
    dims: Vec<usize>,
    args: &[Bound<'py, PyAny>],
    gradients: Option<&[Bound<'py, PyAny>]>,
    device: Option<&Bound<'py, PyAny>>,
    record: bool,
) -> PyResult<Option<Py<PyAny>>> {
    let key = &kernel.key;
    graph::outside("generated kernel")?;
    let py = args
        .first()
        .ok_or_else(|| value_error("expected generated arguments"))?
        .py();
    let active = gradients.map(|v| v.iter().map(|g| !g.is_none()).collect::<Vec<_>>());
    let plan = declaration.plan(key, args.len(), active)?;
    if plan.rank != dims.len() {
        return Err(value_error("generated kernel rank mismatch"));
    }
    let mut flat = Vec::new();
    let mut targets = Vec::new();
    let mut target = device.map(|d| device_name(Some(d))).transpose()?;
    for field in &plan.arguments {
        let mut obj = args[field.position].clone();
        if let Some(path) = &field.field {
            if let Some((class, key)) = field.record_column() {
                let array = obj.extract::<PyRef<'_, Array>>()?;
                let col = array.column(py, class, key)?;
                drop(array);
                obj = col;
            } else {
                for name in path.split('.') {
                    obj = obj.getattr(name)?;
                }
            }
        }
        if field.array {
            if obj.is_none() {
                // An omitted optional array has no addressable elements.
                // Any executed load or store still fails the checked launch.
                let ty = match field.ty {
                    "f64" => "float64",
                    "f32" => "float32",
                    "i32" => "int32",
                    "u8" => "uint8",
                    "u16" => "uint16",
                    "u32" => "uint32",
                    _ => return Err(unsupported("generated array type")),
                };
                let device = target.get_or_insert_with(context::default_device);
                obj = Bound::new(
                    py,
                    Array::empty_binding(py, field.rank, ty, field.width, device)?,
                )?
                .into_any();
            }
            let a = obj.extract::<PyRef<'_, Array>>()?;
            let ty = match base(&a.dtype_name) {
                "float64" => "f64",
                "float32" => "f32",
                "int32" => "i32",
                "uint16" => "u16",
                "uint8" => "u8",
                "uint32" => "u32",
                _ => return Err(unsupported("generated array type")),
            };
            if ty != field.ty
                || field.rank != a.dims.len()
                || field.width != width(&a.dtype_name)
                || target.as_ref().is_some_and(|d| *d != a.target)
            {
                return Err(value_error(format!(
                    "wrong shape, dtype or device for {}",
                    field.name
                )));
            }
            target = Some(a.target.clone());
        }
        let gradient = gradients.map(|g| &g[field.position]);
        targets.push(match gradient {
            Some(g) if !g.is_none() && field.record_column().is_some() && field.ty == "f64" => {
                let (class, key) = field.record_column().unwrap();
                Some(
                    g.extract::<PyRef<'_, Array>>()?
                        .column(py, class, key)?
                        .extract()?,
                )
            }
            Some(g) if field.array && !g.is_none() && field.field.is_none() => {
                Some(g.extract::<Py<Array>>()?)
            }
            _ => None,
        });
        flat.push(obj.unbind());
    }
    let cmd = Command {
        meta: binding::kernel_meta(kernel),
        stamp: declaration.stamp.clone(),
        target: target.unwrap_or_else(context::default_device),
        dims,
        plan: adjoint::Product {
            slots: (0..flat.len()).collect(),
            gradients: targets,
            plan,
        },
        flat,
        reverse: gradients.is_some(),
    };
    if record {
        Ok(Some(Py::new(py, cmd)?.into_any()))
    } else {
        cmd.launch(py)?;
        Ok(None)
    }
}

#[pymethods]
impl Command {
    fn set_dim(&mut self, dim: &Bound<'_, PyAny>) -> PyResult<()> {
        let dims = shape(dim)?;
        if dims.len() != self.plan.plan.rank {
            return Err(value_error("generated kernel rank mismatch"));
        }
        gpu_execution::launch_size(&dims).map_err(value_error)?;
        self.dims = dims;
        Ok(())
    }
    fn set_param_by_name(&mut self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let (index, arg) = self
            .plan
            .plan
            .arguments
            .iter()
            .enumerate()
            .find(|(_, a)| a.name == name && a.field.is_none())
            .ok_or_else(|| value_error("unknown generated parameter"))?;
        if arg.array {
            return Err(unsupported("generated commands accept scalar edits only"));
        }
        self.flat[index] = binding::scalar(arg.ty, value)?.unbind();
        Ok(())
    }
    fn launch(&self, py: Python<'_>) -> PyResult<()> {
        graph::outside("generated kernel")?;
        let device = open(&self.target)?;
        let sample = trace::begin_target(&self.target, &self.dims);
        self.run(py, &device)?;
        let elapsed = if let Some(start) = sample {
            device.synchronize().map_err(value_error)?;
            Some(start.elapsed())
        } else {
            None
        };
        trace::record_program(
            &self.target,
            &self.meta,
            usize::MAX,
            Some(&self.stamp),
            &self.dims,
            if self.plan.plan.arguments.iter().any(|a| a.ty == "f64") {
                "fp64"
            } else {
                "fp32"
            },
            if self.reverse {
                "generated_adjoint"
            } else {
                "generated"
            },
            false,
            elapsed,
        );
        Ok(())
    }
}
impl Command {
    fn run(&self, py: Python<'_>, device: &Device) -> PyResult<()> {
        let flat = self
            .flat
            .iter()
            .map(|a| a.bind(py).clone())
            .collect::<Vec<_>>();
        if self.reverse {
            return self.plan.execute(device, &self.dims, &flat);
        }
        let plan = &self.plan.plan;
        let n = gpu_execution::launch_size(&self.dims).map_err(value_error)?;
        let mut arrays: Vec<Option<PyRef<'_, Array>>> = Vec::new();
        for (i, (field, v)) in plan.arguments.iter().zip(&flat).enumerate() {
            if !field.array {
                arrays.push(None);
                continue;
            }
            let a = v.extract::<PyRef<'_, Array>>()?;
            for (prior, other) in plan.arguments[..i].iter().zip(&arrays) {
                if let Some(b) = other {
                    if (field.writable || prior.writable) && utils::conflicts(py, &a, b)? {
                        return Err(unsupported("overlapping generated kernel outputs"));
                    }
                }
            }
            a.prepare(py)?;
            arrays.push(Some(a));
        }
        {
            let mut updates = vec![];
            let mut inputs = vec![];
            for (field, a) in plan.arguments.iter().zip(&arrays) {
                updates.push(if field.writable {
                    a.as_ref().map(|x| x.data_mut()).transpose()?
                } else {
                    None
                });
                inputs.push(if field.writable {
                    None
                } else {
                    a.as_ref().map(|x| x.data()).transpose()?
                });
            }
            let mut bindings = Vec::new();
            for (i, ((arg, update), input)) in plan
                .arguments
                .iter()
                .zip(&mut updates)
                .zip(&inputs)
                .enumerate()
            {
                let (rank, width) = (arg.rank as u32, arg.width as u32);
                if let Some(storage) = update.as_deref_mut() {
                    if plan.atomic_i32.contains(&i) {
                        let Storage::I32(b) = storage else {
                            return Err(value_error("expected an int32 counter"));
                        };
                        bindings.push(Binding::Atomic(b, rank));
                        continue;
                    }
                    let array: &mut dyn gpu_execution::checked::Array = match storage {
                        Storage::F64(b) => b,
                        Storage::F32(b) => b,
                        Storage::I32(b) => b,
                        Storage::U8(b) => b,
                        Storage::U16(b) => b,
                        Storage::U32(b) => b,
                        _ => return Err(unsupported("generated output dtype")),
                    };
                    bindings.push(Binding::Update(array, rank, width));
                } else if let Some(storage) = input.as_deref() {
                    let array: &dyn gpu_execution::checked::Array = match storage {
                        Storage::F64(b) => b,
                        Storage::F32(b) => b,
                        Storage::I32(b) => b,
                        Storage::U8(b) => b,
                        Storage::U16(b) => b,
                        Storage::U32(b) => b,
                        _ => return Err(unsupported("generated input dtype")),
                    };
                    bindings.push(Binding::Input(array, rank, width));
                } else {
                    bindings.push(Binding::Scalar(
                        binding::scalar(arg.ty, &flat[i])?.extract()?,
                    ));
                }
            }
            for &extent in self.dims.iter().skip(1) {
                bindings.push(Binding::Scalar(extent as f64));
            }
            plan.program
                .execute(device, n, &mut bindings)
                .map_err(value_error)?;
        }
        for (arg, a) in plan.arguments.iter().zip(&arrays) {
            if arg.writable {
                if let Some(a) = a {
                    a.export_view(py)?;
                }
            }
        }
        Ok(())
    }
}
