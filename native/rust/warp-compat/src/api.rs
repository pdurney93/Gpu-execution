// SPDX-License-Identifier: AGPL-3.0-only
//! Declarations can be imported before the application selects a solver.
//! Unsupported device code fails when used.
use super::*;

#[pyfunction(signature=(device=None))]
fn synchronize_device(device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    graph::outside("synchronization")?;
    open(&device_name(device)?)?
        .synchronize()
        .map_err(value_error)
}

#[pyfunction]
fn synchronize() -> PyResult<()> {
    graph::outside("synchronization")?;
    if let Some(devices) = DEVICES.get() {
        let all = devices
            .lock()
            .map_err(|_| value_error("device registry unavailable"))?
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for d in all {
            d.synchronize().map_err(value_error)?;
        }
    }
    Ok(())
}

#[pyfunction(signature=(shape,value,dtype=None,device=None))]
fn full(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<Array> {
    // Resolve the exact scalar class before allocating. warp_dtype maps
    // plain Python int and float to Warp defaults and preserves typed scalars.
    let value_type = value.get_type();
    let dtype = dtype.or(Some(value_type.as_any()));
    let mut a = empty(py, shape, dtype, device, false, false)?;
    a.fill_(value)?;
    Ok(a)
}
#[pyfunction(signature=(shape,dtype=None,device=None))]
fn ones(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<Array> {
    // ones has a fixed float32 default, independent of its fill value.
    let mut a = empty(py, shape, dtype, device, false, false)?;
    a.fill_(&1i32.into_pyobject(py)?.into_any())?;
    Ok(a)
}

#[pyfunction(signature=(src,value,device=None,*,pinned=false))]
fn full_like(
    py: Python<'_>,
    src: &Array,
    value: &Bound<'_, PyAny>,
    device: Option<&Bound<'_, PyAny>>,
    pinned: bool,
) -> PyResult<Array> {
    let mut a = empty_like(py, src, device, pinned, Some(false))?;
    a.fill_(value)?;
    Ok(a)
}

#[pyfunction(signature=(src,device=None,*,pinned=false))]
fn ones_like(
    py: Python<'_>,
    src: &Array,
    device: Option<&Bound<'_, PyAny>>,
    pinned: bool,
) -> PyResult<Array> {
    full_like(py, src, &1i32.into_pyobject(py)?.into_any(), device, pinned)
}

#[pyfunction(name="clone",signature=(src,device=None,*,requires_grad=None))]
fn clone_array(
    py: Python<'_>,
    src: &mut Array,
    device: Option<&Bound<'_, PyAny>>,
    requires_grad: Option<bool>,
) -> PyResult<Array> {
    let name = if device.is_none() {
        src.target.clone()
    } else {
        device_name(device)?
    };
    let mut a = Array::allocate(
        py,
        src.dims.clone(),
        src.dtype_name.clone(),
        name,
        None,
        false,
    )?;
    a.set_requires_grad(py, requires_grad.unwrap_or(src.requires_grad()))?;
    copy_with_grad(py, &mut a, src, 0, 0, None)?;
    Ok(a)
}

#[pyfunction]
fn constant(value: Py<PyAny>) -> Py<PyAny> {
    value
}

// Postponed annotations are strings. Resolve only an identifier from
// the existing module namespace or a single attribute of the Warp module.
// Array calls keep their null default. Never evaluate an annotation.
fn record_type<'py>(
    class: &Bound<'py, PyAny>,
    kind: Bound<'py, PyAny>,
    warp: &Bound<'py, PyModule>,
    builtins: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::types::{PyDict, PyString};
    let Ok(text) = kind.cast::<PyString>() else {
        return Ok(kind);
    };
    let name = text.to_str()?;
    let valid =
        |key: &str| !key.is_empty() && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    let (key, attr) = match name.split_once('.') {
        Some((prefix, attr)) if valid(prefix) && valid(attr) => (prefix, Some(attr)),
        None if valid(name) => (name, None),
        _ => return Ok(kind),
    };
    let modules = class.py().import("sys")?.getattr("modules")?;
    if let Some(module) = modules
        .cast::<PyDict>()?
        .get_item(class.getattr("__module__")?)?
    {
        if let Ok(module) = module.cast::<PyModule>() {
            if let Some(value) = module.dict().get_item(key)? {
                return match attr {
                    None => Ok(value),
                    Some(attr) if value.is(warp) => Ok(warp.dict().get_item(attr)?.unwrap_or(kind)),
                    _ => Ok(kind),
                };
            }
        }
    }
    if attr.is_none() && matches!(key, "int" | "float" | "bool") {
        return builtins.getattr(key);
    }
    Ok(kind)
}

// The static compiler decides whether a call inside a kernel can be translated.
/// Keep ordinary Python classes as the host representation. Factories
/// give each instance fresh nested structures and vector defaults.
#[pyfunction(name = "struct")]
fn structure<'py>(class: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::types::PyDict;
    let py = class.py();
    let module = py.import("dataclasses")?;
    let warp = py.import("warp")?;
    let builtins = py.import("builtins")?;
    let annotations = class.getattr("__annotations__")?;
    let fields = annotations.cast::<PyDict>()?;
    let columns = PyDict::new(py);
    let variables = PyDict::new(py);
    let namespace = py.import("types")?.getattr("SimpleNamespace")?;
    for (name, kind) in fields.iter() {
        let kind = record_type(class, kind, &warp, &builtins)?;
        let descriptor = namespace.call0()?;
        descriptor.setattr("label", &name)?;
        descriptor.setattr("type", &kind)?;
        variables.set_item(&name, descriptor)?;
        let attribute = name.extract::<String>()?;
        let scalar = warp_dtype(&kind)?;
        for ty in [
            "float32", "float64", "int32", "uint32", "uint8", "int16", "uint16",
        ] {
            if scalar.is(&warp.getattr(ty)?) {
                columns.set_item(&name, ty)?;
                break;
            }
        }
        let settings = PyDict::new(py);
        let mut factory = None;
        if kind.is_instance_of::<VectorType>() || kind.hasattr("__warp_record__")? {
            factory = Some(kind.clone());
        } else if !kind.is_instance_of::<Array>() {
            // Python scalar annotations default to Python scalar values
            // (e.g. int(0)), not NumPy scalar objects, so json.dumps and
            // isinstance(value, int) match Warp struct defaults.
            for alias in ["int", "float", "bool"] {
                if kind.is(&builtins.getattr(alias)?) {
                    factory = Some(builtins.getattr(alias)?);
                    break;
                }
            }
            for label in [
                "float32", "float64", "int32", "int64", "uint64", "uint8", "uint16", "int16", "uint32",
                "bool",
            ] {
                if kind.is(&warp.getattr(label)?) {
                    factory = Some(kind.clone());
                    break;
                }
            }
        }
        if let Some(value) = factory {
            settings.set_item("default_factory", value)?;
        } else {
            settings.set_item("default", py.None())?;
        }
        class.setattr(
            attribute.as_str(),
            module.getattr("field")?.call((), Some(&settings))?,
        )?;
    }
    let config = PyDict::new(py);
    config.set_item("eq", false)?;
    config.set_item("repr", false)?;
    if !fields.is_empty() && columns.len() == fields.len() {
        let layout = warp.getattr("_record_layout")?.call1((&columns,))?;
        class.setattr("ctype",layout.get_item(0)?)?;
        class.setattr("__warp_stride__",layout.get_item(1)?)?;
        class.setattr("__warp_columns__", columns)?;
        if !class.hasattr("numpy_value")? {
            // A tuple in declaration order matches Warp for scalar records.
            class.setattr("numpy_value", module.getattr("astuple")?)?;
        }
    }
    if !fields.contains("vars")? {
        class.setattr("vars", variables)?;
    }
    class.setattr("__warp_record__", true)?;
    module.getattr("dataclass")?.call((class,), Some(&config))
}

#[pyclass]
struct NativeDeclaration;
#[pymethods]
impl NativeDeclaration {
    fn __call__(&self, function: &Bound<'_, PyAny>) -> PyResult<Py<Kernel>> {
        let py = function.py();
        let kernel = Py::new(py, Kernel {
            generated: None,
            constraints: Vec::new(),
            choices: Vec::new(),
            record: None,
            meta: std::sync::OnceLock::new(),
            key: function.getattr("__name__")?.extract()?,
            source_module: function.getattr("__module__")?.extract()?,
            source_path: String::new(),
            compiled: Err("native code snippets are unsupported".into()),
        })?;
        kernel.bind(py).setattr("_native_declaration", function)?;
        Ok(kernel)
    }
}
#[pyfunction(signature=(_source,adj_snippet=None))]
fn func_native(_source: &str, adj_snippet: Option<&str>) -> NativeDeclaration {
    let _ = adj_snippet;
    NativeDeclaration
}

// Look up the exact class in its already-loaded declaring module. No
// module is imported from the kernel source to discover an overload.
fn select_record(
    kernel: &Kernel,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<(usize, binding::RecordType)> {
    if !value.is_instance_of::<pyo3::types::PyType>() || !value.hasattr("__warp_record__")? {
        return Err(value_error("expected a Warp struct or array annotation"));
    }
    let class: String = value.getattr("__qualname__")?.extract()?;
    let module = value
        .py()
        .import("sys")?
        .getattr("modules")?
        .get_item(value.getattr("__module__")?)?;
    if !module.getattr(class.as_str())?.is(value) {
        return Err(value_error("expected a module-level Warp record"));
    }
    let path: std::path::PathBuf = module.getattr("__file__")?.extract()?;
    let origin = path.canonicalize()?;
    let mut selected = None;
    for item in &kernel.choices {
        if item.parameter != name || item.class != class || item.origin.canonicalize()? != origin {
            continue;
        }
        if selected.is_some() {
            return Err(value_error("ambiguous record overload"));
        }
        let id = match &item.compiled {
            Ok(id) => *id,
            Err(reason) => return Err(unsupported(reason.clone())),
        };
        let position = if let Some(decl) = &kernel.generated {
            decl.overloads
                .get(&id)
                .and_then(|d| d.parameters.iter().position(|p| p == name))
        } else {
            parameter_index(id, name)
        }
        .ok_or_else(|| value_error("unknown record parameter"))?;
        selected = Some((
            id,
            binding::RecordType {
                position,
                class: std::sync::Arc::new(value.clone().unbind()),
            },
        ));
    }
    selected
        .ok_or_else(|| unsupported(format!("no static overload for {name} with record {class}")))
}

#[pyfunction]
fn overload(kernel: &Bound<'_,Kernel>, signature: &Bound<'_, PyAny>) -> PyResult<Py<Kernel>> {
    let py=kernel.py();
    let wrapped=Py::new(py, select_overload(&*kernel.try_borrow()?,signature))?;
    if let Ok(func)=kernel.getattr("func") {wrapped.bind(py).setattr("func",func)?;}
    Ok(wrapped)
}

fn select_overload(kernel: &Kernel, signature: &Bound<'_, PyAny>) -> Kernel {
    let mut result = Kernel {
        generated: None,
        key: kernel.key.clone(),
        source_module: kernel.source_module.clone(),
        source_path: kernel.source_path.clone(),
        compiled: kernel.compiled.clone(),
        constraints: kernel.constraints.clone(),
        choices: Vec::new(),
        record: kernel.record.clone(),
        meta: std::sync::OnceLock::new(),
    };
    let Ok(arguments) = signature.cast::<pyo3::types::PyDict>() else {
        result.compiled = Err("expected named array or record overload".into());
        return result;
    };
    for (name, value) in arguments {
        let Ok(name) = name.extract::<String>() else {
            result.compiled = Err("expected an argument name".into());
            break;
        };
        if arguments.len() == 1 && !value.is_instance_of::<Array>() {
            match select_record(kernel, &name, &value) {
                Ok((id, record)) => {
                    if let Some(decl) = &kernel.generated {
                        result.generated = decl.overloads.get(&id).cloned();
                    } else {
                        result.compiled = Ok(id);
                    }
                    result.record = Some(record);
                }
                Err(error) => result.compiled = Err(error.to_string()),
            }
            return result;
        }
        let index = if let Some(decl) = &kernel.generated {
            decl.parameters.iter().position(|p| p == &name)
        } else {
            result
                .compiled
                .as_ref()
                .ok()
                .and_then(|&id| parameter_index(id, &name))
        };
        let Some(index) = index else {
            result.compiled = Err(format!("unknown overload parameter {name}"));
            break;
        };
        let Ok(array) = value.extract::<PyRef<'_, Array>>() else {
            result.compiled = Err("expected an array annotation".into());
            break;
        };
        result.constraints.push(binding::Constraint {
            position: index,
            dtype: array.dtype_name.clone(),
            ndim: array.dims.len(),
        });
    }
    result.generated = kernel.generated.clone();
    result
}

/// Warp's device shape excludes component axes. Host checkpoint readers
/// use dtype._shape_ to recover those axes. NumPy reads the dtype property.
#[pyclass(frozen, module = "warp")]
struct VectorType {
    name: String,
    width: usize,
    #[pyo3(get)]
    dtype: Py<PyAny>,
}
#[pymethods]
impl VectorType {
    #[getter]
    fn _shape_(&self) -> (usize,) {
        (self.width,)
    }
    #[getter]
    fn _length_(&self) -> usize {
        self.width
    }
    #[getter]
    fn _wp_scalar_type_<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.dtype.bind(py).getattr("base")?.getattr("type")
    }
    #[getter]
    fn itemsize(&self, py: Python<'_>) -> PyResult<usize> {
        self.dtype.bind(py).getattr("itemsize")?.extract()
    }
    #[getter]
    fn __name__(&self) -> &str {
        &self.name
    }
    fn __repr__(&self) -> String {
        format!("warp.{}", self.name)
    }
    #[pyo3(signature=(*args))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let base = self._wp_scalar_type_(py)?;
        let np = py.import("numpy")?;
        match args.len() {
            0 => np.getattr("zeros")?.call1((self.width, base)),
            1 => np
                .getattr("full")?
                .call1((self.width, args.get_item(0)?, base)),
            n if n == self.width => np.getattr("array")?.call1((args, base)),
            _ => Err(value_error(
                "expected a scalar or one value per vector component",
            )),
        }
    }
}
#[pyfunction]
fn vector<'py>(
    py: Python<'py>,
    length: usize,
    dtype: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if length == 0 {
        return Err(value_error("vector length must be positive"));
    }
    let spec = py
        .import("numpy")?
        .getattr("dtype")?
        .call1(((warp_dtype(dtype)?, (length,)),))?;
    let key = dtype_name(py, Some(&spec))?;
    if warp_import::vector(&key).is_some() {
        return py.import("warp")?.getattr(key.as_str());
    }
    Ok(spec)
}

#[pyfunction]
fn matrix<'py>(
    py: Python<'py>,
    shape: (usize, usize),
    dtype: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if shape.0 == 0 || shape.1 == 0 {
        return Err(value_error("matrix dimensions must be positive"));
    }
    py.import("numpy")?
        .getattr("dtype")?
        .call1(((warp_dtype(dtype)?, shape),))
}
#[pyfunction]
fn type_size_in_bytes(py: Python<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<usize> {
    py.import("numpy")?
        .getattr("dtype")?
        .call1((warp_dtype(dtype)?,))?
        .getattr("itemsize")?
        .extract()
}

#[pyfunction(signature=(device=None))]
fn device_stats(device: Option<&Bound<'_, PyAny>>) -> PyResult<HashMap<&'static str, usize>> {
    let stats = open(&device_name(device)?)?.stats();
    macro_rules! fields { ($($name:ident),*)=>{HashMap::from([$( (stringify!($name),stats.$name) ),*])}; }
    Ok(fields!(
        allocations,
        allocated_bytes,
        peak_bytes,
        scratch_hits,
        h2d_count,
        h2d_bytes,
        d2h_count,
        d2h_bytes,
        paired_readbacks,
        d2d_count,
        d2d_bytes,
        dispatches,
        validation_dispatches,
        indirect_submissions,
        predicate_dispatches,
        replay_hits,
        replay_misses,
        replay_evictions,
        replay_unsupported_binding,
        replay_dynamic_access,
        replay_scatter_fallback,
        resident_hits,
        resident_misses,
        parameter_lookup_ns,
        parameter_upload_ns,
        proof_lookup_ns,
        checked_shader_ns,
        graph_record_ns,
        graph_submit_ns,
        graph_binding_ns,
        synchronizations
    ))
}

#[pyfunction(signature=(max_bytes,max_entries=gpu_execution::DEFAULT_SCRATCH_ENTRIES,device=None))]
fn configure_scratch(
    max_bytes: usize,
    max_entries: usize,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    graph::outside("scratch configuration")?;
    open(&device_name(device)?)?
        .configure_scratch(max_bytes, max_entries)
        .map_err(value_error)
}

#[pyfunction(signature=(device=None))]
fn scratch_stats(device: Option<&Bound<'_, PyAny>>) -> PyResult<HashMap<&'static str, usize>> {
    let stats = open(&device_name(device)?)?
        .scratch_stats()
        .map_err(value_error)?;
    Ok(HashMap::from([
        ("limit_bytes", stats.limit_bytes),
        ("limit_entries", stats.limit_entries),
        ("cached_bytes", stats.cached_bytes),
        ("cached_entries", stats.cached_entries),
    ]))
}

#[pyclass(module = "warp")]
struct Config { backward: bool }

#[pymethods]
impl Config {
    /// The prebuilt runtime has no per-module CPU compiler flags.
    #[getter]
    fn cpu_compiler_flags(&self) -> &'static str {
        ""
    }

    #[getter]
    fn enable_backward(&self) -> bool {
        self.backward
    }

    #[setter]
    fn set_enable_backward(&mut self, enabled: bool) {
        self.backward = enabled;
    }
}

/// Only the supported forward, default-precision configuration is accepted.
#[pyfunction]
fn set_module_options(options: HashMap<String, bool>) -> PyResult<()> {
    for (name, value) in options {
        match (name.as_str(), value) {
            ("enable_backward" | "fuse_fp" | "fast_math", false)
            | ("enable_vector_component_overwrites", true) => {}
            _ => {
                return Err(unsupported(format!(
                    "unsupported module option {name}={value}"
                )))
            }
        }
    }
    Ok(())
}
#[pyfunction(signature=(*args,**kwargs))]
fn private_gmres(
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<()> {
    let _ = (args, kwargs);
    Err(unsupported("private GMRES helper kernels are unavailable"))
}
#[pyfunction]
fn is_conditional_graph_supported() -> bool {
    true
}

#[pyfunction]
fn list_vulkan(py: Python<'_>) -> PyResult<Vec<Py<pyo3::types::PyDict>>> {
    let _ = py;
    #[allow(unused_mut)]
    let mut devices = Vec::new();
    #[cfg(feature = "vulkan")]
    for a in gpu_execution::vulkan_adapters() {
        let item = pyo3::types::PyDict::new(py);
        item.set_item("selector", &a.selector)?;
        item.set_item("name", &a.name)?;
        item.set_item("vendor", a.vendor())?;
        item.set_item("vendor_id", a.vendor_id)?;
        item.set_item("device_id", a.device_id)?;
        item.set_item("pci_bus_id", &a.pci_bus_id)?;
        item.set_item("software", a.software())?;
        item.set_item("driver", &a.driver)?;
        item.set_item("shader_float32", true)?;
        item.set_item("shader_float64", a.shader_float64)?;
        item.set_item("shader_int64", a.shader_int64)?;
        item.set_item("memory_budget_bytes", py.None())?;
        let limits = a.limits;
        macro_rules! limits {
            ($($key:ident),*)=>{$(item.set_item(stringify!($key),limits.$key)?;)*}
        }
        limits!(
            max_buffer_bytes,
            max_binding_bytes,
            storage_bindings,
            max_invocations,
            workgroup_size,
            workgroup_storage_bytes,
            max_groups_per_axis,
            subgroup_sizes,
            float32_atomic,
            int64_atomic_min_max,
            int64_atomic_all,
            timestamp_query,
            subgroup,
            subgroup_barrier,
            indirect_dispatch
        );
        devices.push(item.unbind());
    }
    Ok(devices)
}
#[pyfunction]
fn is_device_available(device: &Bound<'_, PyAny>) -> bool {
    get_device(Some(device), None).is_ok()
}
#[pyfunction]
fn is_cuda_available() -> bool {
    cfg!(feature = "cuda") && open("cuda:0").is_ok()
}
#[pyfunction(signature=(stream_or_device=None))]
fn synchronize_stream(stream_or_device: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    synchronize_device(stream_or_device)
}
#[pyfunction]
fn get_devices() -> PyResult<Vec<DeviceInfo>> {
    let mut devices = Vec::new();
    if !gpu_only()? {
        devices.push(DeviceInfo {
            alias: "cpu".to_owned(),
        });
    }
    #[cfg(feature = "vulkan")]
    for adapter in gpu_execution::vulkan_adapters() {
        if !adapter.software() {
            devices.push(DeviceInfo {
                alias: adapter.selector,
            });
        }
    }
    #[cfg(feature = "cuda")]
    if is_cuda_available() {
        devices.push(DeviceInfo { alias: "cuda:0".into() });
    }
    #[cfg(feature = "rocm")]
    if open("rocm").is_ok() {
        devices.push(DeviceInfo { alias: "rocm".into() });
    }
    Ok(devices)
}
#[pyfunction]
fn quat_rpy(roll: f32, pitch: f32, yaw: f32) -> (f32, f32, f32, f32) {
    let (sr, cr) = (roll * 0.5).sin_cos();
    let (sp, cp) = (pitch * 0.5).sin_cos();
    let (sy, cy) = (yaw * 0.5).sin_cos();
    (
        cy * sr * cp - sy * cr * sp,
        cy * cr * sp + sy * sr * cp,
        sy * cr * cp - cy * sr * sp,
        cy * cr * cp + sy * sr * sp,
    )
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let np = m.py().import("numpy")?;
    m.add("bool", np.getattr("bool_")?)?;
    super::scalars::register(m)?;
    #[cfg(feature = "vulkan")]
    super::tuning::register(m)?;
    m.add_function(wrap_pyfunction!(device_stats, m)?)?;
    m.add_function(wrap_pyfunction!(configure_scratch, m)?)?;
    m.add_function(wrap_pyfunction!(scratch_stats, m)?)?;
    m.add_function(wrap_pyfunction!(list_vulkan, m)?)?;
    m.add_function(wrap_pyfunction!(get_devices, m)?)?;
    m.add_function(wrap_pyfunction!(is_cuda_available, m)?)?;
    m.add_function(wrap_pyfunction!(is_device_available, m)?)?;
    m.add_function(wrap_pyfunction!(synchronize_stream, m)?)?;
    m.add_function(wrap_pyfunction!(set_module_options, m)?)?;
    m.add("config", Config { backward: true })?;
    for name in [
        "int64", "uint64", "int8", "int16", "uint8", "uint16", "nan", "inf",
    ] {
        m.add(name, np.getattr(name)?)?;
    }
    // Register a canonical descriptor for each supported vector type.
    for (suffix, dtype) in [
        ("f", "float32"),
        ("d", "float64"),
        ("i", "int32"),
        ("s", "int16"),
    ] {
        for width in 2..=warp_import::MAX_RECORD_WIDTH {
            let name = format!("vec{width}{suffix}");
            m.add(
                name.as_str(),
                VectorType {
                    name: name.clone(),
                    width,
                    dtype: np.getattr("dtype")?.call1(((dtype, (width,)),))?.unbind(),
                },
            )?;
        }
    }
    m.add("transform", m.getattr("vec7f")?)?;
    m.add("transformd", m.getattr("vec7d")?)?;
    m.add_function(wrap_pyfunction!(quat_rpy, m)?)?;
    for alias in ["quat", "quatf"] {
        m.add(alias, m.getattr("vec4f")?)?;
    }
    let types = PyModule::new(m.py(), "types")?;
    types.add_function(wrap_pyfunction!(type_size_in_bytes, &types)?)?;
    types.add_function(wrap_pyfunction!(vector, &types)?)?;
    types.add_function(wrap_pyfunction!(matrix, &types)?)?;
    m.add("types", types)?;
    let optim = PyModule::new(m.py(), "warp.optim")?;
    let linear = PyModule::new(m.py(), "warp.optim.linear")?;
    linear.add_class::<super::linear::LinearOperator>()?;
    linear.add_class::<super::linear::gmres::Gmres>()?;
    m.add("__version__", "1.17.0")?;
    m.add(
        "__implementation__",
        "gpu-execution Rust compatibility runtime",
    )?;
    m.add("__engine_version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(is_conditional_graph_supported, m)?)?;
    linear.add_function(wrap_pyfunction!(super::linear::bicgstab, &linear)?)?;
    optim.add("linear", &linear)?;
    m.add("optim", &optim)?;
    let modules = m.py().import("sys")?.getattr("modules")?;
    let private = PyModule::new(m.py(), "warp._src")?;
    let internal = PyModule::new(m.py(), "warp._src.optim")?;
    let ops = PyModule::new(m.py(), "warp._src.optim.linear")?;
    for symbol in [
        "_initialize_absolute_tolerance",
        "_gmres_update_x_kernel",
        "_gmres_add_active_entries_kernel",
    ] {
        ops.add(symbol, wrap_pyfunction!(private_gmres, &ops)?)?;
    }
    internal.add("linear", &ops)?;
    private.add("optim", &internal)?;
    m.add("_src", &private)?;
    modules.set_item("warp._src", private)?;
    modules.set_item("warp._src.optim", internal)?;
    modules.set_item("warp._src.optim.linear", ops)?;
    modules.set_item("warp.optim", optim)?;
    modules.set_item("warp.optim.linear", linear)?;
    m.add_function(wrap_pyfunction!(synchronize_device, m)?)?;
    m.add_function(wrap_pyfunction!(synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(full, m)?)?;
    m.add_function(wrap_pyfunction!(ones, m)?)?;
    m.add_function(wrap_pyfunction!(ones_like, m)?)?;
    m.add_function(wrap_pyfunction!(full_like, m)?)?;
    m.add_function(wrap_pyfunction!(clone_array, m)?)?;
    m.add_function(wrap_pyfunction!(constant, m)?)?;
    generated::register(m)?;
    m.add_function(wrap_pyfunction!(func_native, m)?)?;
    m.add_function(wrap_pyfunction!(overload, m)?)?;
    m.add_function(wrap_pyfunction!(structure, m)?)?;
    Ok(())
}
