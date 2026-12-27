// SPDX-License-Identifier: AGPL-3.0-only
//! One typed ABI for direct launches, command edits and captured calls.
//! Bind structure fields by value at capture. Array handles retain storage.
use super::*;

pub(crate) struct Field {
    pub position: usize,
    pub selectors: &'static [usize],
    pub component: Option<(usize, usize)>,
    pub path: &'static [&'static str],
    pub types: [&'static str; 2],
    pub ndim: usize,
    pub lanes: usize,
    pub direct: bool,
    pub nullable: bool,
    pub output: bool,
}
pub(crate) struct Signature {
    pub cpu_blocks: [bool; 2],
    #[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
    pub indirect: bool,
    pub precision: [&'static str; 2],
    pub arity: usize,
    pub rank: usize,
    pub aliases: &'static [(usize, usize, bool)],
    pub fields: &'static [Field],
    pub tile: Option<usize>,
    pub partial_tile: bool,
    pub transfer: Option<(usize, Option<usize>, &'static str)>,
    pub fixed_tile: Option<usize>,
    pub generic: Option<usize>,
    pub single: bool,
}
#[derive(Clone)]
pub(crate) struct Constraint {
    pub position: usize,
    pub dtype: String,
    pub ndim: usize,
}
#[derive(Clone)]
pub(crate) struct RecordType {
    pub position: usize,
    pub class: std::sync::Arc<Py<PyAny>>,
}

pub(super) fn check_record(record: &Option<RecordType>, args: &[Bound<'_, PyAny>]) -> PyResult<()> {
    if let Some(record) = record {
        let Some(value) = args.get(record.position) else {
            return Err(value_error("missing record argument"));
        };
        if !value.get_type().is(record.class.bind(value.py())) {
            return Err(value_error(format!(
                "wrong record type for argument {}",
                record.position
            )));
        }
    }
    Ok(())
}
pub(crate) struct KernelMeta {
    pub module: String,
    pub source_path: String,
    pub key: String,
    pub constraints: Vec<Constraint>,
}

pub(crate) fn kernel_meta(kernel: &Kernel) -> std::sync::Arc<KernelMeta> {
    kernel
        .meta
        .get_or_init(|| {
            std::sync::Arc::new(KernelMeta {
                module: kernel.source_module.clone(),
                source_path: kernel.source_path.clone(),
                key: kernel.key.clone(),
                constraints: kernel.constraints.clone(),
            })
        })
        .clone()
}

pub(crate) struct Contract {
    record: Option<RecordType>,
    pub id: usize,
    pub target: String,
    pub device: Device,
    pub meta: std::sync::Arc<KernelMeta>,
    globals: HashMap<String, warp_import::ScalarBinding>,
    schema: &'static Signature,
    pub(super) fp32: bool,
    block_dim: Option<usize>,
}

pub(super) fn scalar<'py>(ty: &str, arg: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = arg.py();
    macro_rules! cast {
        ($t:ty) => {
            arg.extract::<$t>()?.into_pyobject(py)?.into_any()
        };
    }
    Ok(match ty {
        "bool" => arg
            .extract::<bool>()?
            .into_pyobject(py)?
            .to_owned()
            .into_any(),
        "i32" | "int32" => cast!(i32),
        "u32" | "uint32" => cast!(u32),
        "i64" | "int64" => cast!(i64),
        "u64" | "uint64" => cast!(u64),
        "i16" | "int16" => cast!(i16),
        "u16" | "uint16" => cast!(u16),
        "u8" | "uint8" => cast!(u8),
        "f32" | "float32" => cast!(f32),
        "f64" | "float64" => cast!(f64),
        _ => return Err(value_error("unknown scalar type")),
    })
}

impl Signature {
    pub(crate) fn in_place(&self, args: &[Bound<'_, PyAny>]) -> PyResult<usize> {
        let mut selected = 0;
        for (i, &(source, dest, supported)) in self.aliases.iter().enumerate() {
            let input = args[source].extract::<PyRef<'_, Array>>()?;
            let output = args[dest].extract::<PyRef<'_, Array>>()?;
            if input.interval().overlaps(&output.interval()) {
                if !supported
                    || selected != 0
                    || !Rc::ptr_eq(&input.storage, &output.storage)
                    || input.dims != output.dims
                    || input.dtype_name != output.dtype_name
                {
                    return Err(value_error(format!(
                        "cannot preserve in-place reads across bindings {source} and {dest}"
                    )));
                }
                selected = i + 1;
            }
        }
        Ok(selected)
    }
    fn flatten<'py>(&self, args: &[Bound<'py, PyAny>]) -> PyResult<Vec<Bound<'py, PyAny>>> {
        if self.arity != args.len() {
            return Err(value_error(format!("expected {} arguments", self.arity)));
        }
        let mut flat = Vec::with_capacity(self.fields.len());
        for field in self.fields {
            let mut value = args[field.position].clone();
            if let [tag, member] = field.path {
                if let Some(class) = tag.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    let array = value.extract::<PyRef<'_, Array>>()?;
                    flat.push(array.column(value.py(), class, member)?);
                    continue;
                }
            }
            for &key in field.path {
                value = value.getattr(key)?;
            }
            if let Some((index, width)) = field.component {
                // Warp 1.17 accepts vector objects, arrays and scalar
                // sequences. Convert each lane to the declared type during
                // binding so capture retains numbers even if the source
                // vector changes before replay.
                if index == 0
                    && (value.len()? != width
                        || (value.hasattr("shape")?
                            && value.getattr("shape")?.extract::<Vec<usize>>()? != [width]))
                {
                    return Err(value_error(format!(
                        "argument {} requires a vector with {width} components",
                        field.position
                    )));
                }
                value = value.get_item(index)?;
            }
            flat.push(value);
        }
        Ok(flat)
    }
}

impl Contract {
    pub fn new<'py>(
        kernel: &Kernel,
        device: Option<&Bound<'_, PyAny>>,
        block_dim: Option<usize>,
        dims: &[usize],
        args: &[Bound<'py, PyAny>],
    ) -> PyResult<(Self, Call<'py>)> {
        let id = match &kernel.compiled {
            Ok(id) => *id,
            Err(reason) => return Err(unsupported(format!("{}: {reason}", kernel.key))),
        };
        let id = match super::dtype_slot(id).and_then(|i| args.get(i)) {
            Some(arg) if !arg.is_none() => {
                super::specialize_id(id, &arg.extract::<PyRef<'_, Array>>()?.dtype_name)
            }
            _ => id,
        };
        let schema = signature(id).ok_or_else(missing_schema)?;
        check_record(&kernel.record, args)?;
        let mut flat = schema.flatten(args)?;
        let mut selected = None;
        let mut fp32 = false;
        for (field, arg) in schema.fields.iter().zip(&flat) {
            if field.ndim == 0 || (field.nullable && arg.is_none()) {
                continue;
            }
            let array = arg.extract::<PyRef<'_, Array>>()?;
            if selected.is_none() {
                selected = Some(array.target.clone());
            }
            if schema.generic == Some(field.position) {
                fp32 = array.dtype_name == "float32";
            }
        }
        let target = match (device, selected) {
            (None, Some(name)) => name,
            _ => device_name(device)?,
        };
        // A paired program explicitly selects direct stores at width
        // one. Hosts can choose that path on any device and still pass a
        // GPU block hint. Unpaired collectives always need matching widths.
        // Freeze the effective width even when no block hint was supplied.
        let mut block_dim = block_dim;
        if let Some(slot) = schema.tile {
            let width = args[slot].extract::<usize>()?;
            if block_dim.is_none() || (width == 1 && !schema.partial_tile && block_dim != Some(0)) {
                block_dim = Some(width);
            }
        }
        super::check_environment()?;
        let contract = Self {
            id,
            schema,
            device: open(&target)?,
            target,
            meta: kernel_meta(kernel),
            globals: warp_import::scalar_bindings(std::path::Path::new(&kernel.source_path))
                .map_err(value_error)?,
            record: kernel.record.clone(),
            fp32,
            block_dim,
        };
        let plan = contract.check(dims, &mut flat)?;
        Ok((contract, Call { flat, plan }))
    }
    pub fn bind<'py>(&self, dims: &[usize], args: &[Bound<'py, PyAny>]) -> PyResult<Call<'py>> {
        check_record(&self.record, args)?;
        let mut flat = self.schema.flatten(args)?;
        let plan = self.check(dims, &mut flat)?;
        Ok(Call { flat, plan })
    }
    fn check(&self, dims: &[usize], flat: &mut [Bound<'_, PyAny>]) -> PyResult<StoragePlan> {
        if self.schema.rank != dims.len() {
            return Err(value_error(format!(
                "expected {} launch dimensions",
                self.schema.rank
            )));
        }
        let logical = gpu_execution::launch_size(dims).map_err(value_error)?;
        if self.block_dim == Some(0) {
            return Err(value_error("invalid block size"));
        }
        let mut groups = logical;
        if let Some(width) = self.schema.fixed_tile {
            if !logical.is_multiple_of(width)
                || (self.block_dim.is_some() && self.block_dim != Some(width))
            {
                return Err(value_error("invalid fixed tile dimensions"));
            }
            groups = logical / width;
        }
        for (field, value) in self.schema.fields.iter().zip(flat.iter_mut()) {
            let ty = field.types[usize::from(self.fp32)];
            let position = field.position;
            if field.ndim == 0 {
                *value = scalar(ty, value)?;
                if self.schema.tile == Some(position) {
                    let lanes = value.extract::<usize>()?;
                    if lanes == 0 || (!self.schema.partial_tile && !logical.is_multiple_of(lanes)) {
                        return Err(value_error("launch must contain complete logical tiles"));
                    }
                    if let Some(block) = self.block_dim {
                        if block != lanes {
                            return Err(value_error("block_dim must match the logical tile width"));
                        }
                    }
                    groups = logical.div_ceil(lanes);
                }
                continue;
            }
            let expected = match ty {
                "i32" => "int32",
                "i64" => "int64",
                "u64" => "uint64",
                "u32" => "uint32",
                "i16" => "int16",
                "u16" => "uint16",
                "u8" => "uint8",
                "f32" => "float32",
                "f64" => "float64",
                _ => return Err(value_error("unknown array type")),
            };
            if value.is_none() && field.nullable {
                // Direct programs require an inactive guard. Checked
                // programs abort transactionally on any access to it.
                let missing = Array::empty_binding(
                    value.py(),
                    field.ndim,
                    expected,
                    field.lanes,
                    &self.target,
                )?;
                *value = Bound::new(value.py(), missing)?.into_any();
            }
            let array = value.extract::<PyRef<'_, Array>>()?;
            if array.target != self.target {
                return Err(value_error(format!(
                    "argument {position} belongs to a different device"
                )));
            }
            if matches!(&*array.data()?, Storage::Annotation) {
                return Err(value_error("expected an allocated array"));
            }
            if base(&array.dtype_name) != expected
                || width(&array.dtype_name) != field.lanes
                || array.dims.len() != field.ndim
            {
                return Err(value_error(format!(
                    "argument {position} requires a {}D {expected} array with {} component(s)",
                    field.ndim, field.lanes
                )));
            }
            for restriction in self.meta.constraints.iter() {
                if restriction.position == position
                    && (array.dtype_name != restriction.dtype
                        || array.dims.len() != restriction.ndim)
                {
                    return Err(value_error(format!(
                        "argument {position} requires a {} array of rank {}",
                        restriction.dtype, restriction.ndim
                    )));
                }
            }
            if field.direct {
                if let Err(err) = array.check(dims) {
                    return Err(value_error(format!(
                        "argument {position} has shape {:?} for launch {dims:?} ({err})",
                        array.dims
                    )));
                }
            }
        }
        if self.schema.single && groups != 1 {
            return Err(value_error("scalar kernel requires a single invocation"));
        }
        for (field, value) in self.schema.fields.iter().zip(flat.iter()) {
            for &selector in field.selectors {
                let row = flat[selector].extract::<i32>()?;
                if row >= 0 {
                    let table = value.extract::<PyRef<'_, Array>>()?;
                    if row as usize >= table.dims[0] || logical > table.dims[1] {
                        return Err(value_error(format!(
                            "argument {} does not cover row {row} and {logical} columns",
                            field.position
                        )));
                    }
                }
            }
        }
        StoragePlan::new(
            self.schema,
            flat,
            execution_mode(self.id) == "checked_parallel",
        )
    }
    #[cfg(feature = "vulkan")]
    pub fn supports_indirect(&self) -> bool {
        self.schema.indirect
    }

    pub fn run(
        &self,
        dims: &[usize],
        flat: &[Bound<'_, PyAny>],
        plan: &StoragePlan,
    ) -> PyResult<()> {
        self.check_globals()?;
        self.launch_checked(dims, flat, plan)
    }

    pub(super) fn check_globals(&self) -> PyResult<()> {
        if !self.globals.is_empty() {
            Python::attach(|py| -> PyResult<()> {
                let module = py.import("sys")?.getattr("modules")?.get_item(&self.meta.module)?;
                for (name, binding) in &self.globals {
                    let value = module.getattr(name.as_str())?;
                    let matched = match *binding {
                        warp_import::ScalarBinding::Int(k) => value.extract::<i32>()? == k,
                        warp_import::ScalarBinding::Float(x) => value.extract::<f64>()?.to_bits() == x.to_bits(),
                    };
                    if !matched {
                        return Err(value_error(format!("global {name} changed, rebuild with updated WARP_GLOBALS")));
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn launch_checked(&self, dims: &[usize], flat: &[Bound<'_, PyAny>], plan: &StoragePlan) -> PyResult<()> {
        let sample = trace::begin(self, dims);
        execute(self.id, &self.device, dims, flat, plan)?;
        let elapsed = if let Some(started) = sample {
            self.device.synchronize().map_err(value_error)?;
            Some(started.elapsed())
        } else {
            None
        };
        let specialization = if self.schema.generic.is_none() {
            "fixed"
        } else if self.fp32 {
            "fp32"
        } else {
            "fp64"
        };
        trace::record(
            self,
            dims,
            self.schema.precision[usize::from(self.fp32)],
            specialization,
            self.schema.cpu_blocks[usize::from(self.fp32)],
            elapsed,
        );
        Ok(())
    }
}
fn missing_schema() -> PyErr {
    value_error("unknown compiled kernel")
}

/// A plan belongs to one flat argument list. Captures retain the array
/// objects, whose dimensions, dtype, window and storage identity never
/// change. An edited command (including its source structs) binds afresh.
pub(crate) struct Call<'py> {
    pub flat: Vec<Bound<'py, PyAny>>,
    pub plan: StoragePlan,
}

#[derive(Default)]
pub(crate) struct StoragePlan {
    arrays: Vec<usize>,
    snapshots: Vec<usize>,
    pub in_place: usize,
    pub aliases: Vec<(usize, usize)>,
    pub windows: Vec<(usize, usize, usize)>,
}

impl StoragePlan {
    fn new(schema: &Signature, args: &[Bound<'_, PyAny>], checked: bool) -> PyResult<Self> {
        let mut plan = Self::default();
        let mut writers: Vec<(usize, _)> = vec![];
        'fields: for (i, field) in schema.fields.iter().enumerate() {
            if field.ndim == 0 {
                continue;
            }
            plan.arrays.push(i);
            if !field.output {
                continue;
            }
            let writer = args[i].extract::<PyRef<'_, Array>>()?;
            let area = writer.interval();
            for &(owner, ref prior) in &writers {
                let first = args[owner].extract::<PyRef<'_, Array>>()?;
                // Reuse a single Rust mutable borrow and a single staged
                // output. Cross-worker conflicts are still checked even
                // when they use two different argument names.
                if checked
                    && Rc::ptr_eq(&first.storage, &writer.storage)
                    && first.dims == writer.dims
                    && first.dtype_name == writer.dtype_name
                {
                    plan.aliases.push((i, owner));
                    continue 'fields;
                }
                if area.overlaps(prior) {
                    return Err(value_error(
                        "two writable arguments alias without a shared checked layout",
                    ));
                }
            }
            writers.push((i, area));
        }
        // Two copy=False wrappers can own different Rust allocations over
        // overlapping NumPy memory. Reject conflicting write-back before
        // staging, including through a window or a captured command.
        for &(i, _) in &writers {
            let writer = args[i].extract::<PyRef<'_, Array>>()?;
            let Some(a) = writer.host_mirror(args[i].py()) else {
                continue;
            };
            let py = args[i].py();
            for &j in &plan.arrays {
                let other = args[j].extract::<PyRef<'_, Array>>()?;
                let Some(b) = other.host_mirror(py) else {
                    continue;
                };
                if mirror::overlap(py, &a, &b)? {
                    return Err(value_error(format!(
                        "overlapping NumPy storage at arguments {i} and {j}, use one shared array"
                    )));
                }
            }
        }
        plan.in_place = schema.in_place(args)?;
        let mut views = HashMap::new();
        for &i in &plan.arrays {
            let input = args[i].extract::<PyRef<'_, Array>>()?;
            if !schema.fields[i].output {
                let area = input.interval();
                for &(output, ref range) in &writers {
                    let writer = args[output].extract::<PyRef<'_, Array>>()?;
                    let same = Rc::ptr_eq(&writer.storage, &input.storage);
                    if checked && area.overlaps(range) {
                        if !same {
                            if let Some(offset) = input.contained_offset(&writer) {
                                if writers.iter().filter(|(_, other)| area.overlaps(other)).count() == 1
                                    && !plan.windows.iter().any(|&(_, slot, _)| slot == output)
                                {
                                    plan.windows.push((i, output, offset));
                                    break;
                                }
                            }
                        }
                        if !same
                            || writer.dims != input.dims
                            || writer.dtype_name != input.dtype_name
                        {
                            return Err(value_error("checked input overlaps writable storage without an identical layout"));
                        }
                        plan.aliases.push((i, output));
                        break;
                    }
                    if same {
                        plan.snapshots.push(i);
                        break;
                    }
                }
            }
            if plan.snapshots.last() == Some(&i) {
                continue;
            }
            if let Some(previous) = views.insert(Rc::as_ptr(&input.storage), i) {
                let other = args[previous].extract::<PyRef<'_, Array>>()?;
                if other.dims != input.dims || other.dtype_name != input.dtype_name {
                    return Err(unsupported(
                        "different input layouts on a shared allocation",
                    ));
                }
            }
        }
        Ok(plan)
    }

    /// Refresh host views and stage windows on every replay. Only the
    /// storage relationships and argument positions are immutable.
    pub fn prepare<'py>(
        &self,
        args: &[Bound<'py, PyAny>],
    ) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
        let mut copies = None;
        for &i in &self.snapshots {
            let arg = &args[i];
            let mut src = arg.extract::<PyRefMut<'_, Array>>()?;
            let mut temp = empty_like(arg.py(), &src, None, false, Some(false))?;
            copy(arg.py(), &mut temp, &mut src, 0, 0, None)?;
            copies.get_or_insert_with(|| args.to_vec())[i] = Bound::new(arg.py(), temp)?.into_any();
        }
        let bound = copies.as_deref().unwrap_or(args);
        for &i in &self.arrays {
            bound[i]
                .extract::<PyRef<'_, Array>>()?
                .prepare(bound[i].py())?;
        }
        Ok(copies)
    }
}
