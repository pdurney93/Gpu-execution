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
    #[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
    pub indirect: bool,
    pub precision: [&'static str; 2],
    pub arity: usize,
    pub rank: usize,
    pub aliases: &'static [(usize, usize, bool)],
    pub fields: &'static [Field],
    pub tile: Option<usize>,
    pub partial_tile: bool,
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
pub(crate) struct Contract {
    pub id: usize,
    pub target: String,
    pub device: Device,
    pub module: String,
    pub source_path: String,
    pub key: String,
    schema: &'static Signature,
    constraints: Vec<Constraint>,
    fp32: bool,
    block_dim: Option<usize>,
}

fn scalar<'py>(ty: &str, arg: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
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
        "i32" => cast!(i32),
        "u32" => cast!(u32),
        "i64" => cast!(i64),
        "i16" => cast!(i16),
        "u16" => cast!(u16),
        "u8" => cast!(u8),
        "f32" => cast!(f32),
        "f64" => cast!(f64),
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
    ) -> PyResult<(Self, Vec<Bound<'py, PyAny>>)> {
        let id = match &kernel.compiled {
            Ok(id) => *id,
            Err(reason) => return Err(unsupported(format!("{}: {reason}", kernel.key))),
        };
        let schema = signature(id).ok_or_else(missing_schema)?;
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
        let contract = Self {
            id,
            schema,
            device: open(&target)?,
            target,
            module: kernel.source_module.clone(),
            source_path: kernel.source_path.clone(),
            key: kernel.key.clone(),
            constraints: kernel.constraints.clone(),
            fp32,
            block_dim,
        };
        contract.check(dims, &mut flat)?;
        Ok((contract, flat))
    }
    pub fn bind<'py>(
        &self,
        dims: &[usize],
        args: &[Bound<'py, PyAny>],
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let mut flat = self.schema.flatten(args)?;
        self.check(dims, &mut flat)?;
        Ok(flat)
    }
    fn check(&self, dims: &[usize], flat: &mut [Bound<'_, PyAny>]) -> PyResult<()> {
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
            for restriction in &self.constraints {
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
        // Reject duplicate writers before a replay can snapshot or mutate an input.
        let mut writers = Vec::new();
        for (field, value) in self.schema.fields.iter().zip(flat.iter()) {
            if field.output {
                let array = value.extract::<PyRef<'_, Array>>()?;
                let area = array.interval();
                for prior in &writers {
                    if area.overlaps(prior) {
                        return Err(value_error("two writable arguments alias"));
                    }
                }
                writers.push(area);
            }
        }
        self.schema.in_place(flat)?;
        if execution_mode(self.id) == "checked_parallel" {
            let mut indices = vec![];
            for (i, field) in self.schema.fields.iter().enumerate() {
                if field.output {
                    indices.push(i);
                }
            }
            checked_aliases(flat, &indices)?;
        }
        Ok(())
    }
    #[cfg(feature = "vulkan")]
    pub fn supports_indirect(&self) -> bool {
        self.schema.indirect
    }

    pub fn run(&self, py: Python<'_>, dims: &[usize], flat: &[Bound<'_, PyAny>]) -> PyResult<()> {
        execute(py, self.id, &self.device, dims, flat)?;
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
        );
        Ok(())
    }
}
fn missing_schema() -> PyErr {
    value_error("unknown compiled kernel")
}

pub(crate) fn checked_aliases(
    args: &[Bound<'_, PyAny>],
    outputs: &[usize],
) -> PyResult<Vec<(usize, usize)>> {
    let mut aliases = vec![];
    for &output in outputs {
        let writer = args[output].extract::<PyRef<'_, Array>>()?;
        for (index, arg) in args.iter().enumerate() {
            if outputs.contains(&index) {
                continue;
            }
            let Ok(input) = arg.extract::<PyRef<'_, Array>>() else {
                continue;
            };
            if writer.interval().overlaps(&input.interval()) {
                if !Rc::ptr_eq(&writer.storage, &input.storage)
                    || writer.dims != input.dims
                    || writer.dtype_name != input.dtype_name
                {
                    return Err(value_error(
                        "checked input overlaps writable storage without an identical layout",
                    ));
                }
                aliases.push((index, output));
            }
        }
    }
    Ok(aliases)
}
