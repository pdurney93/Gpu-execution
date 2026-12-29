// SPDX-License-Identifier: AGPL-3.0-only
//! Explicitly supplied source uses the checked interpreter on the selected
//! device. It never enters the ahead-of-time registry or runs Python bodies.
use super::*;
use gpu_execution::checked::Binding;
use std::sync::Arc;
use warp_import::derivative;

#[cfg(feature = "vulkan")]
#[path = "transactions.rs"]
pub(crate) mod transactions;
#[cfg(feature = "vulkan")]
use transactions::Transaction;
#[cfg(not(feature = "vulkan"))]
type Transaction = ();

#[cfg(feature = "portable")]
#[derive(Default)]
struct Translation {
    lookup_ns: u64,
    compile_ns: u64,
    hits: u64,
    misses: u64,
}
#[cfg(feature = "portable")]
thread_local! {
    static TRANSLATION: RefCell<Translation> = RefCell::default();
}

#[cfg(feature = "portable")]
#[pyfunction]
fn translation_stats() -> HashMap<&'static str, u64> {
    TRANSLATION.with_borrow(|t| HashMap::from([
        ("lookup_ns", t.lookup_ns),
        ("compile_ns", t.compile_ns),
        ("hits", t.hits),
        ("misses", t.misses),
    ]))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "portable")]
    m.add_function(wrap_pyfunction!(translation_stats, m)?)?;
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
    pub(super) rank: Option<usize>,
    pub(super) parameters: Vec<String>,
    pub(super) transfer: Option<(usize, Option<usize>, String)>,
    pub(super) overloads: HashMap<usize, Arc<Declaration>>,
    source: Option<String>,
    float32: Option<(usize, Arc<adjoint::Plan>)>,
    variants: Vec<(usize, &'static str, Result<Arc<Declaration>, String>)>,
    pub(super) stamp: String,
    plans: Mutex<HashMap<Specialization, Arc<adjoint::Plan>>>,
}

#[cfg(feature = "portable")]
#[derive(PartialEq)]
struct Source {
    path: std::path::PathBuf,
    text: String,
    precision: Option<String>,
    roots: Option<String>,
    globals: Option<std::ffi::OsString>,
}

#[cfg(feature = "portable")]
struct Module {
    input: Source,
    linked: LinkedModule,
    plans: Vec<Result<Arc<Declaration>, String>>,
}

#[cfg(feature = "portable")]
impl Module {
    fn current(&self, input: &Source) -> bool {
        self.input == *input
            && self.linked.resolution.current(input.roots.as_deref())
            && self
                .linked
                .dependencies
                .iter()
                .all(|dep| std::fs::read_to_string(&dep.path).is_ok_and(|s| s == dep.source))
    }

    fn compile(input: Source) -> Result<Self, String> {
        let audit = derivative::module_audit(
            &input.path,
            &input.text,
            input.precision.as_deref(),
            input.roots.as_deref(),
        )?;
        let mut plans = Vec::new();
        let linked = LinkedModule::link(
            audit,
            true,
            |_| true,
            |translation| {
                let id = plans.len();
                plans.push(Declaration::from_translation(translation));
                Some(id)
            },
        );
        for (key, choices) in &linked.bindings.choices {
            let Some(Ok(base)) = linked.bindings.registry.get(key) else {
                continue;
            };
            for choice in choices {
                let Ok(id) = choice.compiled else { continue };
                if let Ok(alternative) = plans[id].clone() {
                    if let Ok(primary) = &mut plans[*base] {
                        Arc::get_mut(primary)
                            .ok_or("shared base plan")?
                            .overloads
                            .insert(id, alternative);
                    }
                }
            }
        }
        Ok(Self {
            input,
            linked,
            plans,
        })
    }
}

impl Declaration {
    #[cfg(feature = "portable")]
    fn from_translation(mut translation: warp_import::Translation) -> Result<Arc<Self>, String> {
        let mut variants = Vec::new();
        for (slot, ty, variant) in std::mem::take(&mut translation.dtype_variants) {
            let dtype = match ty {
                "u16" => "uint16",
                "i32" => "int32",
                "i64" => "int64",
                name if warp_import::vector(name).is_some() => name,
                _ => return Err("unsupported specialization type".into()),
            };
            // Preserve the base signature if an optional specialization
            // cannot be lowered by the portable compiler.
            variants.push((slot, dtype, Self::from_translation(variant)));
        }
        let f = derivative::module_forward(translation)?;
        Ok(Arc::new(Self {
            rank: Some(f.product.rank),
            parameters: f.parameters,
            transfer: f.transfer,
            overloads: HashMap::new(),
            stamp: f.stamp,
            source: None,
            variants,
            float32: f.float32.map(|(slot, product)| (slot, Arc::new(adjoint::Plan::from(product)))),
            plans: Mutex::new(HashMap::from([(
                (f.arity, None),
                Arc::new(adjoint::Plan::from(f.product)),
            )])),
        }))
    }

    fn specialization(&self, args: &[Bound<'_, PyAny>]) -> PyResult<&Self> {
        for (index, dtype, alternative) in &self.variants {
            let input = args.get(*index).ok_or_else(|| value_error("missing generic array"))?;
            if input.extract::<PyRef<'_, Array>>()?.dtype_name == *dtype {
                return alternative.as_deref().map_err(value_error);
            }
        }
        Ok(self)
    }

    #[cfg(feature = "portable")]
    pub(super) fn module(
        function: &Bound<'_, PyAny>,
        key: &str,
        choices: &mut Vec<RecordChoice>,
    ) -> Result<Arc<Self>, String> {
        if let Ok(selected) = std::env::var("WARP_ONLY_KERNELS") {
            if !selected.split(',').any(|s| s.trim() == key) {
                return Err("kernel not selected for this run".into());
            }
        }
        let lookup = std::time::Instant::now();
        let code = function.getattr("__code__").map_err(py_error)?;
        let path: std::path::PathBuf = code
            .getattr("co_filename")
            .and_then(|v| v.extract())
            .map_err(py_error)?;
        let path = path.canonicalize().map_err(io_error)?;
        let source = std::fs::read_to_string(&path).map_err(io_error)?;
        let default = std::env::var("WARP_FLOAT").ok();
        let mut precision = default.as_deref();
        if source.contains("WP_FLOAT") {
            let globals = function.getattr("__globals__").map_err(py_error)?;
            if let Ok(value) = globals.get_item("WP_FLOAT") {
                precision = Some(
                    match dtype_name(function.py(), Some(&value))
                        .map_err(py_error)?
                        .as_str()
                    {
                        "float32" => "f32",
                        "float64" => "f64",
                        ty => return Err(format!("unsupported WP_FLOAT {ty}")),
                    },
                );
            }
        }
        let roots = std::env::var("WARP_IMPORT_ROOTS").ok();
        // Keep at most one module alive beyond its Python declarations.
        // A new import or helper edit cannot reuse another file's plans.
        static LAST: OnceLock<Mutex<Option<Module>>> = OnceLock::new();
        let input = Source {
            path,
            text: source,
            precision: precision.map(str::to_owned),
            roots,
            globals: std::env::var_os("WARP_GLOBALS"),
        };
        let mut last = LAST
            .get_or_init(Default::default)
            .lock()
            .map_err(|_| "portable module cache unavailable")?;
        let hit = last.as_ref().is_some_and(|m| m.current(&input));
        TRANSLATION.with_borrow_mut(|t| {
            t.lookup_ns += lookup.elapsed().as_nanos() as u64;
            t.hits += u64::from(hit);
        });
        if !hit {
            let start = std::time::Instant::now();
            let compiled = Module::compile(input);
            TRANSLATION.with_borrow_mut(|t| {
                t.compile_ns += start.elapsed().as_nanos() as u64;
                t.misses += 1;
            });
            *last = Some(compiled?);
        }
        let module = last.as_ref().ok_or("missing portable module")?;
        let id = linked_entry(&module.linked, function, key, choices)?;
        module.plans[id].clone()
    }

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
        let Some(source) = &self.source else {
            return Err(if signature.1.is_some() {
                unsupported("portable module adjoints require the ahead-of-time runtime")
            } else {
                value_error("incorrect number of kernel parameters")
            });
        };
        let product = derivative::generated(source, key, arity, signature.1.as_deref())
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
            rank: None,
            parameters: vec![],
            transfer: None,
            overloads: HashMap::new(),
            stamp: warp_import::translation_id(&source),
            source: Some(source),
            float32: None,
            variants: Vec::new(),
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
    pub(super) target: String,
    dims: Vec<usize>,
    plan: adjoint::Product,
    pub(super) flat: Vec<Py<PyAny>>,
    reverse: bool,
    block: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch<'py>(
    declaration: &Declaration,
    kernel: &Kernel,
    dims: Vec<usize>,
    args: &[Bound<'py, PyAny>],
    gradients: Option<&[Bound<'py, PyAny>]>,
    device: Option<&Bound<'py, PyAny>>,
    record: bool,
    block: Option<usize>,
) -> PyResult<Option<Py<PyAny>>> {
    let key = &kernel.key;
    if gradients.is_some() || record {
        graph::outside("generated adjoint or recorded command")?;
    }
    let py = args
        .first()
        .ok_or_else(|| value_error("expected generated arguments"))?
        .py();
    binding::check_record(&kernel.record, args)?;
    for c in &kernel.constraints {
        let v = args
            .get(c.position)
            .ok_or_else(|| value_error("missing array parameter"))?
            .extract::<PyRef<'_, Array>>()?;
        if v.dtype_name != c.dtype || v.dims.len() != c.ndim {
            return Err(value_error("array overload mismatch"));
        }
    }
    let active = gradients.map(|v| v.iter().map(|g| !g.is_none()).collect::<Vec<_>>());
    let declaration = declaration.specialization(args)?;
    let mut plan = declaration.plan(key, args.len(), active)?;
    if let Some((slot, single)) = &declaration.float32 {
        let input = args
            .get(*slot)
            .ok_or_else(|| value_error("missing generic array"))?;
        if input.extract::<PyRef<'_, Array>>()?.dtype_name == "float32" {
            plan = Arc::clone(single);
        }
    }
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
        if let Some((i, n)) = field.component {
            if obj.len()? != n
                || (obj.hasattr("shape")? && obj.getattr("shape")?.extract::<Vec<usize>>()? != [n])
            {
                return Err(value_error(format!("expected {n} vector components")));
            }
            obj = binding::scalar(field.ty, &obj.get_item(i)?)?;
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
                    "i16" => "int16",
                    "u64" => "uint64",
                    "i64" => "int64",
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
                "int16" => "i16",
                "uint64" => "u64",
                "int64" => "i64",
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
        if !field.array && graph::active() {
            // Freeze mutable NumPy scalars alongside the rest of a captured invocation.
            obj = binding::scalar(field.ty, &obj)?;
        }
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
        block,
    };
    if record {
        Ok(Some(Py::new(py, cmd)?.into_any()))
    } else {
        if graph::active() {
            graph::generated(py, cmd)?;
        } else {
            cmd.launch(py)?;
        }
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
    pub(super) fn launch(&self, py: Python<'_>) -> PyResult<()> {
        graph::outside("generated kernel")?;
        let device = open(&self.target)?;
        let sample = trace::begin_target(&self.target, &self.dims);
        self.run(py, &device, None)?;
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
// Keep the checked input, update and transactional storage types identical.
macro_rules! storage_ops {
    ($($kind:ident),+) => {
        macro_rules! checked_buffer {
            ($storage:expr) => {match $storage {
                $(Storage::$kind(b) => b,)+
                _ => return Err(unsupported("generated array dtype")),
            }};
        }
        fn scratch(src: &Storage) -> PyResult<Storage> {
            match src {
                $(Storage::$kind(b) => b.scratch_copy().map(Storage::$kind).map_err(value_error),)+
                _ => Err(unsupported("generated scratch dtype")),
            }
        }
        fn publish(dst:&mut Storage,src:&Storage)->PyResult<()> {
            match (dst,src) {
                $((Storage::$kind(d), Storage::$kind(s)) => d.copy_from(s,0,0,s.len()).map_err(value_error),)+
                _ => Err(value_error("inconsistent staged output")),
            }
        }
    };
}
storage_ops!(F32, F64, I32, I64, U64, U32, U16, U8, I16);

impl Command {
    pub(super) fn fuse(&self, py: Python<'_>, next: &Command) -> PyResult<Option<Self>> {
        let eligible = |c: &Command| {
            let p = &c.plan.plan;
            !c.reverse
                && c.dims.len() == 1
                && p.arguments.len() == 2
                && p.atomic_i32.is_empty()
                && p.launch == derivative::Launch::default()
                && p.arguments.iter().enumerate().all(|(i, a)| {
                    a.ty == "f64"
                        && a.array
                        && a.rank == 1
                        && a.width == 1
                        && a.writable == (i == 1)
                        && a.field.is_none()
                })
        };
        if !eligible(self)
            || !eligible(next)
            || self.dims != next.dims
            || self.target != next.target
            || !self.flat[1].is(&next.flat[0])
        {
            return Ok(None);
        }
        let Some(program) = self
            .plan
            .plan
            .program
            .fuse_pointwise(&next.plan.plan.program)
        else {
            return Ok(None);
        };
        let mut arrays: Vec<PyRef<'_, Array>> = Vec::new();
        for value in [&self.flat[0], &self.flat[1], &next.flat[1]] {
            let array = value.bind(py).extract::<PyRef<'_, Array>>()?;
            if array.dims[0] < self.dims[0]
                || array.window.is_some()
                || array.host_mirror(py).is_some()
            {
                return Ok(None);
            }
            for prior in &arrays {
                if utils::conflicts(py, &array, prior)? {
                    return Ok(None);
                }
            }
            arrays.push(array);
        }
        let mut arguments = self.plan.plan.arguments.clone();
        arguments.push(next.plan.plan.arguments[1].clone());
        arguments[2].position = 2;
        Ok(Some(Self {
            meta: Arc::clone(&self.meta),
            stamp: format!("{}+{}", self.stamp, next.stamp),
            dims: self.dims.clone(),
            target: self.target.clone(),
            reverse: false,
            block: None,
            flat: vec![
                self.flat[0].clone_ref(py),
                self.flat[1].clone_ref(py),
                next.flat[1].clone_ref(py),
            ],
            plan: adjoint::Product {
                plan: Arc::new(adjoint::Plan {
                    program,
                    arguments,
                    rank: 1,
                    atomic_i32: vec![],
                    launch: Default::default(),
                    extra: vec![],
                    consume: vec![],
                }),
                slots: vec![0, 1, 2],
                gradients: vec![None, None, None],
            },
        }))
    }

    pub(super) fn extent(&self) -> usize {
        gpu_execution::launch_size(&self.dims).unwrap_or(1)
    }
    #[cfg(feature = "vulkan")]
    pub(super) fn can_record_sequence(&self) -> bool {
        self.sequence_rejection().is_none()
    }

    #[cfg(feature = "vulkan")]
    pub(super) fn profile_name(&self) -> &str {
        &self.meta.key
    }

    fn sequence_rejection(&self) -> Option<&'static str> {
        let p = &self.plan.plan;
        if self.reverse { return Some("sequence_reverse"); }
        if !self.target.starts_with("vulkan") { return Some("sequence_backend"); }
        if !p.atomic_i32.is_empty() && self.extent() != 1 { return Some("sequence_parallel_atomic"); }
        if !p.launch.snapshots.is_empty() { return Some("sequence_snapshot"); }
        if !p.launch.atomic_bits.is_empty() { return Some("sequence_atomic_bits"); }
        if p.launch.append.is_some() { return Some("sequence_append"); }
        if p.launch.ballot.is_some() { return Some("sequence_ballot"); }
        for arg in &p.arguments {
            if arg.array && arg.ty != "f64" &&
                !(arg.width == 1 && (arg.ty == "i32" || (arg.ty == "i64" && arg.writable))) {
                return Some("sequence_storage_type");
            }
        }
        None
    }

    fn workers(&self, flat: &[Bound<'_, PyAny>]) -> PyResult<usize> {
        let plan = &self.plan.plan;
        let launch = &plan.launch;
        let logical = gpu_execution::launch_size(&self.dims).map_err(value_error)?;
        let scalar = |position| {
            let i = plan
                .arguments
                .iter()
                .position(|a| a.position == position && !a.array && a.field.is_none())
                .ok_or_else(|| value_error("missing tile width"))?;
            binding::scalar("i32", &flat[i])?.extract::<i32>()
        };
        if self.block == Some(0) {
            return Err(value_error("invalid block size"));
        }
        for &(slot, minimum) in &launch.scalar_tiles {
            if !(minimum..=1).contains(&scalar(slot)?) {
                return Err(value_error(format!(
                    "guarded tile reduction requires argument {slot} in {minimum}..=1"
                )));
            }
        }
        if let Some(slot) = launch.width {
            let width = scalar(slot)?;
            if width <= 0
                || (launch.paired && !logical.is_multiple_of(width as usize))
                || (!(launch.paired && width == 1)
                    && self.block.is_some_and(|b| b != width as usize))
            {
                return Err(value_error("invalid logical tile width"));
            }
        }
        let mut n = logical;
        if let Some(width) = launch.fixed {
            if !logical.is_multiple_of(width)
                || (launch.single_group && logical != width)
                || self.block.is_some_and(|b| b != width)
            {
                return Err(value_error("invalid fixed tile dimensions"));
            }
            if launch.collapse {
                n /= width;
            }
        }

        Ok(n)
    }

    fn run(&self, py: Python<'_>, device: &Device, trial: Option<&mut Transaction>) -> PyResult<()> {
        let mut profile = profile::begin(device);
        let flat = self
            .flat
            .iter()
            .map(|a| a.bind(py).clone())
            .collect::<Vec<_>>();
        if self.reverse {
            return self.plan.execute(device, &self.dims, &flat);
        }
        #[cfg(feature = "vulkan")]
        let flat = if let Some(batch) = trial.as_ref() {
            let mut prepared = flat;
            batch.bind(py, &mut prepared)?;
            prepared
        } else {
            flat
        };
        let n = self.workers(&flat)?;
        let plan = &self.plan.plan;
        let launch = &plan.launch;
        let mut arrays: Vec<Option<PyRef<'_, Array>>> = Vec::with_capacity(flat.len());
        let mut aliases = Vec::new();
        let mut windows = Vec::new();
        let mut owner: Vec<usize> = (0..flat.len()).collect();
        for (i, (field, v)) in plan.arguments.iter().zip(&flat).enumerate() {
            if !field.array {
                arrays.push(None);
                continue;
            }
            let a = v.extract::<PyRef<'_, Array>>()?;
            for (j, (prior, other)) in plan.arguments[..i].iter().zip(&arrays).enumerate() {
                let Some(b) = other else { continue };
                if !(field.writable || prior.writable) || !utils::conflicts(py, &a, b)? {
                    continue;
                }
                if launch.restricted
                    || launch.append.is_some()
                    || [i, j].iter().any(|slot| {
                        plan.atomic_i32.contains(slot)
                            || launch.atomic_bits.contains(slot)
                            || launch.snapshots.contains(slot)
                    })
                {
                    return Err(unsupported("overlapping generated kernel outputs"));
                }
                if !Rc::ptr_eq(&a.storage, &b.storage) {
                    if field.writable != prior.writable {
                        let (reader, writer, input, output) = if prior.writable {
                            (i, j, &a, b)
                        } else {
                            (j, i, b, &a)
                        };
                        if let Some(offset) = input.contained_offset(output) {
                            // Share the parent's snapshot and per-element
                            // ownership tags. Only the writer span commits.
                            if !windows.iter().any(|&(r, w, _)| reader == r || writer == w) {
                                windows.push((reader, writer, offset));
                                continue;
                            }
                        }
                    }
                    return Err(value_error("overlap requires one contained dense writer"));
                }
                if a.dims != b.dims || a.dtype_name != b.dtype_name {
                    return Err(value_error("checked aliases require identical layouts"));
                }
                // A checked alias points to one mutable owner. The journal
                // enforces cross-lane ownership on its physical storage.
                if prior.writable {
                    owner[i] = owner[j];
                    break;
                }
                if field.writable {
                    owner[j] = i;
                }
            }
            a.prepare(py)?;
            arrays.push(Some(a));
        }
        // Read-only arguments may precede multiple names for their writer.
        for i in 0..owner.len() {
            if owner[i] != i {
                aliases.push((i, owner[owner[i]]));
            }
        }
        if !windows.is_empty() && !aliases.is_empty() {
            return Err(value_error("mixed exact and partial output aliases"));
        }
        self.execute(device, n, &flat, &arrays, &aliases, &windows, &owner, profile.as_mut(), trial)?;
        for (arg, a) in plan.arguments.iter().zip(&arrays) {
            if arg.writable {
                if let Some(a) = a {
                    a.export_view(py)?;
                }
            }
        }
        if let Some(sample) = profile {
            sample.finish(device, &self.meta.key, n, &plan.program, self.sequence_rejection());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &self,
        device: &Device,
        n: usize,
        flat: &[Bound<'_, PyAny>],
        arrays: &[Option<PyRef<'_, Array>>],
        aliases: &[(usize, usize)],
        windows: &[(usize, usize, usize)],
        owner: &[usize],
        profile: Option<&mut profile::Sample>,
        _trial: Option<&mut Transaction>,
    ) -> PyResult<()> {
        let plan = &self.plan.plan;
        let launch = &plan.launch;
        let snapshots = launch
            .snapshots
            .iter()
            .map(|&slot| {
                let array = arrays[slot]
                    .as_ref()
                    .ok_or_else(|| value_error("missing snapshot"))?;
                scratch(&*array.data()?)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let mut updates = Vec::with_capacity(arrays.len());
        let mut inputs = Vec::with_capacity(arrays.len());
        let mut staged = Vec::with_capacity(arrays.len());
        for (i, (field, a)) in plan.arguments.iter().zip(arrays).enumerate() {
            let mut update = if field.writable && owner[i] == i {
                a.as_ref().map(|x| x.data_mut()).transpose()?
            } else {
                None
            };
            let pending = if let Some(storage) = update.as_deref_mut() {
                if launch.append == Some(i) {
                    Some(Storage::I32(device.scratch(n, 0i32).map_err(value_error)?))
                } else if launch.append.is_some() {
                    Some(scratch(storage)?)
                } else if launch.ballot == Some(i) {
                    let blocks = n / launch
                        .fixed
                        .ok_or_else(|| value_error("missing ballot width"))?;
                    let Storage::I32(dst) = storage else {
                        return Err(value_error("expected ballot output"));
                    };
                    dst.check(device, blocks, false, "ballot output")
                        .map_err(value_error)?;
                    Some(Storage::I32(
                        device.scratch(blocks, 0i32).map_err(value_error)?,
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            staged.push(pending);
            updates.push(update);
            inputs.push(if field.writable || owner[i] != i {
                None
            } else {
                a.as_ref().map(|x| x.data()).transpose()?
            });
        }
        let mut bindings = Vec::with_capacity(arrays.len() + self.dims.len() + snapshots.len());
        for (i, (((arg, update), input), stage)) in plan
            .arguments
            .iter()
            .zip(&mut updates)
            .zip(&inputs)
            .zip(&mut staged)
            .enumerate()
        {
            let (rank, width) = (arg.rank as u32, arg.width as u32);
            let binding = if owner[i] != i {
                if arg.writable {
                    Binding::SharedUpdate(rank, width)
                } else {
                    Binding::Alias(rank, width)
                }
            } else if let Some(storage) = stage.as_mut().or(update.as_deref_mut()) {
                if plan.atomic_i32.contains(&i) {
                    let Storage::I32(b) = storage else {
                        return Err(value_error("expected an int32 counter"));
                    };
                    Binding::Atomic(b, rank)
                } else if launch.atomic_bits.contains(&i) {
                    let Storage::U32(b) = storage else {
                        return Err(value_error("expected a uint32 atomic array"));
                    };
                    Binding::AtomicBits(b, rank)
                } else {
                    Binding::Update(checked_buffer!(storage), rank, width)
                }
            } else if let Some(storage) = input.as_deref() {
                Binding::Input(checked_buffer!(storage), rank, width)
            } else {
                let value = binding::scalar(arg.ty, &flat[i])?;
                // The evaluator stores full-width integers as raw register
                // bits, matching the ahead-of-time importer's scalar ABI.
                Binding::Scalar(match arg.ty {
                    "i64" => f64::from_bits(value.extract::<i64>()? as u64),
                    "u64" => f64::from_bits(value.extract::<u64>()?),
                    _ => value.extract()?,
                })
            };
            bindings.push(binding);
        }
        for &extent in self.dims.iter().skip(1) {
            bindings.push(Binding::Scalar(extent as f64));
        }
        if launch.host_flag {
            bindings.push(Binding::Scalar(
                if device.target() == gpu_execution::Target::Cpu {
                    1.
                } else {
                    0.
                },
            ));
        }
        for (&slot, snapshot) in launch.snapshots.iter().zip(&snapshots) {
            bindings.push(Binding::Input(
                checked_buffer!(snapshot),
                plan.arguments[slot].rank as u32,
                1,
            ));
        }
        if let Some(sample) = profile {
            sample.bound();
        }
        #[cfg(feature = "vulkan")]
        if let Some(batch) = _trial {
            if !windows.is_empty()
                || !batch.reports.submit(&plan.program, n, &mut bindings, aliases).map_err(value_error)?
            {
                batch.declined = true;
            }
            return Ok(());
        }
        plan.program
            .execute_with_views(device, n, &mut bindings, aliases, windows)
            .map_err(value_error)?;
        drop(bindings);
        // The scan verifies capacity before any writes are published.
        if let Some(slot) = launch.append {
            let (Some(Storage::I32(flags)), Some(Storage::I32(out))) =
                (staged[slot].take(), updates[slot].as_deref_mut())
            else {
                return Err(value_error("invalid index compaction buffers"));
            };
            if out.is_empty() {
                flags.compact_indices(out, 0).map_err(value_error)?;
            } else {
                let count = out.read_count().map_err(value_error)?;
                let at = count
                    .checked_add(1)
                    .filter(|&x| x > 0)
                    .ok_or_else(|| value_error("invalid initial append count"))?;
                let end = flags.compact_indices(out, at).map_err(value_error)?;
                if end != at {
                    out.write_count(end - 1).map_err(value_error)?;
                }
            }
        }
        for (stage, update) in staged.iter().zip(&mut updates) {
            if let (Some(src), Some(dst)) = (stage, update.as_deref_mut()) {
                publish(dst, src)?;
            }
        }

        Ok(())
    }
}
