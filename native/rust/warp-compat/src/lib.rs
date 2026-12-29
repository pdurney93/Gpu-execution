// SPDX-License-Identifier: AGPL-3.0-only
//! Optional Python import boundary. Only registered Rust kernels may execute.
#![cfg(feature = "python")]
#![forbid(unsafe_code)]
mod api;
mod events;
mod binding;
mod context;
mod graph;
mod generated;
mod linear;
mod adjoint;
mod mirror;
#[cfg(feature = "vulkan")]
mod readback;
mod records;
mod scalars;
mod spatial;
mod trace;
mod profile;
#[cfg(feature = "vulkan")]
mod tuning;
mod utils;
mod window;
use gpu_execution::{Buffer, Device, Target};
use pyo3::types::{PyByteArray, PyBytes, PyFloat, PyInt};
use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    prelude::*,
    types::{PyAny, PyModule, PyTuple},
};
use std::{
    cell::{Ref, RefCell, RefMut},
    collections::HashMap,
    rc::Rc,
    sync::{Mutex, OnceLock},
};
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

fn value_error(text: impl Into<String>) -> PyErr {
    PyValueError::new_err(text.into())
}
fn unsupported(text: impl Into<String>) -> PyErr {
    PyNotImplementedError::new_err(text.into())
}

static DEVICES: OnceLock<Mutex<HashMap<String, Device>>> = OnceLock::new();
fn gpu_only() -> PyResult<bool> {
    match std::env::var("GPU_EXECUTION_GPU_ONLY") {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok(mode) if mode == "0" => Ok(false),
        Ok(mode) if mode == "1" => Ok(true),
        _ => Err(value_error("GPU_EXECUTION_GPU_ONLY must be 0 or 1")),
    }
}

fn check_device(name: &str) -> PyResult<()> {
    if gpu_only()? && matches!(name, "cpu" | "vulkan-software") {
        return Err(value_error(format!("GPU-only mode rejects device {name}")));
    }
    Ok(())
}

fn open(name: &str) -> PyResult<Device> {
    let name = if name == "cuda" { "cuda:0" } else { name };
    check_device(name)?;
    let mut devices = DEVICES
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| value_error("session lock failed"))?;
    if let Some(d) = devices.get(name) {
        return Ok(d.clone());
    }
    let target = if name == "cuda:0" {
        Target::Cuda
    } else {
        name.parse().map_err(value_error)?
    };
    let device = Device::open(target).map_err(value_error)?;
    devices.insert(name.into(), device.clone());
    Ok(device)
}

// All bridge Vulkan selectors use the same resident storage semantics.
// GPU-only admission is independent and still excludes software devices.
fn vulkan_storage(target: &str) -> bool {
    matches!(target, "arc" | "vulkan" | "vulkan-software") || target.starts_with("vulkan:")
}

fn device_name(device: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    let name = match device {
        Some(v) => v.str()?.to_str()?.to_owned(),
        None => context::default_device(),
    };
    check_device(&name)?;
    Ok(if name == "cuda" {
        "cuda:0".into()
    } else {
        name
    })
}

fn array_size(dims: &[usize]) -> PyResult<usize> {
    if dims.contains(&0) {
        for n in dims {
            if *n > i32::MAX as usize {
                return Err(value_error("array extent too large"));
            }
        }
        return Ok(0);
    }
    gpu_execution::launch_size(dims).map_err(value_error)
}

fn shape(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let dims = if let Ok(n) = value.extract::<usize>() {
        vec![n]
    } else {
        value.extract::<Vec<usize>>()?
    };
    if !(1..=3).contains(&dims.len()) {
        return Err(value_error("expected a 1D, 2D or 3D shape"));
    }
    array_size(&dims)?;
    Ok(dims)
}

// NumPy gives the Python builtin classes platform-dependent defaults.
// Warp fixes both at 32 bits. Explicit NumPy classes keep their own widths.
fn warp_dtype<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if value.is(py.get_type::<PyInt>()) {
        py.import("numpy")?.getattr("int32")
    } else if value.is(py.get_type::<PyFloat>()) {
        py.import("numpy")?.getattr("float32")
    } else {
        Ok(value.clone())
    }
}

fn dtype_name(py: Python<'_>, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    let Some(value) = dtype else {
        return Ok("float32".into());
    };
    let spec = py
        .import("numpy")?
        .getattr("dtype")?
        .call1((warp_dtype(value)?,))?;
    let sub = spec.getattr("subdtype")?;
    if !sub.is_none() {
        let components = sub.get_item(1)?.extract::<Vec<usize>>()?;
        let name = sub.get_item(0)?.getattr("name")?.extract::<String>()?;
        if let [n] = components.as_slice() {
            return vector_dtype(&name, *n);
        }
    }
    spec.getattr("name")?.extract()
}

fn vector_dtype(name: &str, lanes: usize) -> PyResult<String> {
    let suffix = match name {
        "float64" => "d",
        "int16" => "s",
        "int32" => "i",
        "float32" => "f",
        _ => return Err(value_error("unsupported vector component type")),
    };
    Ok(format!("vec{lanes}{suffix}"))
}

fn base(name: &str) -> &str {
    match warp_import::vector(name) {
        Some((_, "f64")) => "float64",
        Some((_, "f32")) => "float32",
        Some((_, "i16")) => "int16",
        Some((_, "i32")) => "int32",
        _ => name,
    }
}
fn width(name: &str) -> usize {
    match warp_import::vector(name) {
        Some((n, _)) => n,
        None => 1,
    }
}

#[pyclass(frozen, name = "Device")]
struct DeviceInfo {
    #[pyo3(get)]
    alias: String,
}
#[pymethods]
impl DeviceInfo {
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        if let Ok(device) = other.extract::<PyRef<'_, Self>>() {
            return self.alias == device.alias;
        }
        other.extract::<&str>().is_ok_and(|name| {
            self.alias == name || (self.alias == "cuda:0" && name == "cuda")
        })
    }
    fn __str__(&self) -> String {
        self.alias.clone()
    }
    #[getter]
    fn is_cuda(&self) -> bool {
        self.alias == "cuda:0"
    }
    #[getter]
    fn is_capturing(&self) -> bool {
        graph::capturing(&self.alias)
    }
    #[getter]
    fn is_cpu(&self) -> bool {
        self.alias == "cpu"
    }
    #[getter]
    fn is_vulkan(&self) -> bool {
        self.alias.starts_with("vulkan") || self.alias == "arc"
    }
    #[getter]
    fn is_software(&self) -> bool {
        self.alias == "vulkan-software"
    }
    #[getter]
    fn supports_int16(&self) -> PyResult<bool> {
        Ok(open(&self.alias)?.supports_i16())
    }
    #[getter]
    fn supports_uint16(&self) -> PyResult<bool> {
        Ok(open(&self.alias)?.supports_u16())
    }
    #[getter]
    fn supports_uint8(&self) -> PyResult<bool> {
        Ok(open(&self.alias)?.supports_u8())
    }
    #[getter]
    fn supports_uint64(&self) -> PyResult<bool> {
        Ok(open(&self.alias)?.supports_u64())
    }
    #[getter]
    fn supports_int64(&self) -> PyResult<bool> {
        Ok(open(&self.alias)?.supports_i64())
    }
    #[getter]
    fn supports_fp64(&self) -> PyResult<bool> {
        Ok(open(&self.alias)?.supports_f64())
    }
    #[getter]
    fn name(&self) -> PyResult<String> {
        Ok(open(&self.alias)?.adapter().into())
    }
}

#[pyfunction(signature=(device=None,*,ident=None))]
fn get_device(
    device: Option<&Bound<'_, PyAny>>,
    ident: Option<&Bound<'_, PyAny>>,
) -> PyResult<DeviceInfo> {
    if device.is_some() && ident.is_some() {
        return Err(value_error("device specified twice"));
    }
    let alias = device_name(device.or(ident))?;
    open(&alias)?;
    Ok(DeviceInfo { alias })
}
#[pyfunction]
fn init() -> PyResult<()> {
    get_device(None, None).map(|_| ())
}

enum Storage {
    Annotation,
    Records(records::Columns),
    F64(Buffer<f64>),
    F32(Buffer<f32>),
    I32(Buffer<i32>),
    I64(Buffer<i64>),
    U64(Buffer<u64>),
    U32(Buffer<u32>),
    I16(Buffer<i16>),
    U16(Buffer<u16>),
    U8(Buffer<u8>),
}

fn element_bytes(ty: &str) -> PyResult<usize> {
    let bytes = match base(ty) {
        "float64" | "int64" | "uint64" => 8,
        "float32" | "int32" | "uint32" => 4,
        "uint16" | "int16" => 2,
        "uint8" => 1,
        _ => return Err(unsupported(format!("unsupported array dtype {ty}"))),
    };
    Ok(width(ty) * bytes)
}

impl Storage {
    // There is exactly one active typed owner for all aliases. A change of
    // interpretation transfers that ownership, invalidating cached index proofs.
    fn activate(&mut self, ty: &str) -> PyResult<()> {
        let kind = match self {
            Self::Records(_) => return Err(unsupported("record arrays are immutable")),
            Self::Annotation => return Err(value_error("annotation has no array data")),
            Self::F64(_) => "float64",
            Self::F32(_) => "float32",
            Self::I32(_) => "int32",
            Self::I64(_) => "int64",
            Self::U64(_) => "uint64",
            Self::U32(_) => "uint32",
            Self::I16(_) => "int16",
            Self::U16(_) => "uint16",
            Self::U8(_) => "uint8",
        };
        if base(ty) == kind {
            return Ok(());
        }
        macro_rules! change {
            ($value:ident,$old:ident,$new:ident) => {
                match $value.reinterpret() {
                    Ok(next) => Self::$new(next),
                    Err(err) => {
                        let (previous, error) = *err;
                        *self = Self::$old(previous);
                        return Err(value_error(error));
                    }
                }
            };
        }
        macro_rules! bind {
            ($value:ident,$old:ident) => {
                match base(ty) {
                    "float64" => change!($value, $old, F64),
                    "float32" => change!($value, $old, F32),
                    "int32" => change!($value, $old, I32),
                    "int64" => change!($value, $old, I64),
                    "uint64" => change!($value, $old, U64),
                    "uint32" => change!($value, $old, U32),
                    "int16" => change!($value, $old, I16),
                    "uint16" => change!($value, $old, U16),
                    "uint8" => change!($value, $old, U8),
                    _ => unreachable!("validated view type"),
                }
            };
        }
        *self = match std::mem::replace(self, Self::Annotation) {
            Self::F64(b) => bind!(b, F64),
            Self::F32(b) => bind!(b, F32),
            Self::I32(b) => bind!(b, I32),
            Self::I64(b) => bind!(b, I64),
            Self::U64(b) => bind!(b, U64),
            Self::U32(b) => bind!(b, U32),
            Self::I16(b) => bind!(b, I16),
            Self::U16(b) => bind!(b, U16),
            Self::U8(b) => bind!(b, U8),
            Self::Records(_) | Self::Annotation => unreachable!(),
        };
        Ok(())
    }
}

// Solvers use Python weak references to verify that a discarded workspace
// has no live owners before replacing it at another precision.
#[pyclass(name = "array", unsendable, weakref)]
struct Array {
    gradient: Option<Py<Array>>,
    retain_grad: bool,
    window: Option<Rc<window::Window>>,
    host_view: Rc<mirror::Mirror>,
    // Shared by every reshape and dtype alias of the same storage.
    revision: Rc<std::cell::Cell<u64>>,
    storage: Rc<RefCell<Storage>>,
    dims: Vec<usize>,
    dtype_name: String,
    target: String,
}

// Avoid allocating one Python number per cell. Copy the typed values from
// NumPy's C-order snapshot, which may be unaligned and non-native originally.
fn typed<T: bytemuck::Pod>(value: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    let packed = value.call_method0("tobytes")?;
    let bytes = packed.cast::<PyBytes>()?.as_bytes();
    if !bytes.len().is_multiple_of(size_of::<T>()) {
        return Err(value_error("invalid array bytes"));
    }
    let mut host = vec![T::zeroed(); bytes.len() / size_of::<T>()];
    bytemuck::cast_slice_mut(&mut host).copy_from_slice(bytes);
    Ok(host)
}
fn too_large() -> PyErr {
    value_error("stride overflow")
}
fn alias_error<E>(_: E) -> PyErr {
    value_error("array is already bound for a conflicting access")
}
impl Array {
    fn data(&self) -> PyResult<Ref<'_, Storage>> {
        self.storage.try_borrow().map_err(alias_error)
    }
    fn data_mut(&self) -> PyResult<RefMut<'_, Storage>> {
        let storage = self.typed_storage()?;
        self.revision.set(self.revision.get().saturating_add(1));
        Ok(storage)
    }
    // Metadata changes and read-only transfers preserve the byte contents.
    // All writers, including graph replay, must use data_mut instead.
    fn typed_storage(&self) -> PyResult<RefMut<'_, Storage>> {
        let mut storage = self.storage.try_borrow_mut().map_err(alias_error)?;
        #[cfg(feature = "vulkan")]
        readback::invalidate();
        storage.activate(&self.dtype_name)?;
        Ok(storage)
    }
    #[allow(dead_code)]
    fn prepare(&self, py: Python<'_>) -> PyResult<()> {
        self.import_view(py)?;
        let mut storage = self.typed_storage()?;
        let lanes = width(&self.dtype_name);
        match &mut *storage {
            Storage::F64(b) => b.reshape_records(&self.dims, lanes),
            Storage::F32(b) => b.reshape_records(&self.dims, lanes),
            Storage::I32(b) => b.reshape_records(&self.dims, lanes),
            Storage::I64(b) => b.reshape_records(&self.dims, lanes),
            Storage::U64(b) => b.reshape_records(&self.dims, lanes),
            Storage::U32(b) => b.reshape_records(&self.dims, lanes),
            Storage::I16(b) => b.reshape_records(&self.dims, lanes),
            Storage::U16(b) => b.reshape_records(&self.dims, lanes),
            Storage::U8(b) => b.reshape_records(&self.dims, lanes),
            Storage::Records(_) => return Err(unsupported("expected a plain numerical array")),
            Storage::Annotation => return Err(value_error("annotation has no array data")),
        }
        .map_err(value_error)
    }
    fn reshaped(&self, dims: Vec<usize>) -> PyResult<Self> {
        if matches!(&*self.data()?, Storage::Records(_)) {
            return Err(unsupported("record arrays do not support views"));
        }
        if dims != self.dims && !self.is_contiguous() {
            return Err(value_error("reshape requires a contiguous array"));
        }
        if array_size(&dims)? != self.size() {
            return Err(value_error("reshape changes the element count"));
        }
        Ok(Self {
            storage: self.storage.clone(),
            gradient: None,
            retain_grad: false,
            host_view: self.host_view.clone(),
            revision: self.revision.clone(),
            window: self.window.clone(),
            dims,
            dtype_name: self.dtype_name.clone(),
            target: self.target.clone(),
        })
    }
    // NumPy owns a safe mirror once a CPU view escapes. Reconcile only those
    // buffers at the Python boundary. GPU numpy() is an explicit snapshot.
    fn import_view(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(view) = &self.window {
            return view.transfer(py, self, false);
        }
        let Some(view) = self.host_view.get(py) else {
            return Ok(());
        };
        self.replace_values(view.bind(py))?;
        self.host_view.imported(py, view);
        Ok(())
    }
    fn replace_values(&self, data: &Bound<'_, PyAny>) -> PyResult<()> {
        // Snapshot before borrowing the destination. Even a non-contiguous
        // source (or a view of this output) is now immutable C-order bytes.
        // Copy unaligned bytes into native storage without an intermediate
        // typed Vec. host_mut also invalidates cached index proofs.
        let packed = data.call_method0("tobytes")?;
        let bytes = packed.cast::<PyBytes>()?.as_bytes();
        fn replace<T: gpu_execution::Element + bytemuck::Pod>(
            b: &mut gpu_execution::Buffer<T>,
            bytes: &[u8],
        ) -> PyResult<()> {
            if b.len().checked_mul(size_of::<T>()) != Some(bytes.len()) {
                return Err(value_error("buffer length mismatch"));
            }
            if b.device().target() == Target::Cpu {
                bytemuck::cast_slice_mut(b.host_mut()).copy_from_slice(bytes);
                Ok(())
            } else if let Ok(values) = bytemuck::try_cast_slice::<u8, T>(bytes) {
                // The immutable snapshot already has the required alignment.
                b.write(values).map_err(value_error)
            } else {
                let mut host = vec![T::zeroed(); b.len()];
                bytemuck::cast_slice_mut(&mut host).copy_from_slice(bytes);
                b.write(&host).map_err(value_error)
            }
        }
        match &mut *self.data_mut()? {
            Storage::F64(b) => replace(b, bytes),
            Storage::F32(b) => replace(b, bytes),
            Storage::I32(b) if vulkan_storage(&self.target) => {
                match bytemuck::try_cast_slice::<u8, i32>(bytes) {
                    Ok(values) => b.refresh_indices(values).map_err(value_error),
                    Err(_) => replace(b, bytes),
                }
            }
            Storage::I32(b) => replace(b, bytes),
            Storage::I64(b) => replace(b, bytes),
            Storage::U64(b) => replace(b, bytes),
            Storage::U32(b) => replace(b, bytes),
            Storage::I16(b) => replace(b, bytes),
            Storage::U16(b) => replace(b, bytes),
            Storage::U8(b) => replace(b, bytes),
            Storage::Records(_) => Err(unsupported("expected a plain numerical array")),
            Storage::Annotation => Err(value_error("annotation has no array data")),
        }
    }
    fn export_view(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(view) = &self.window {
            return view.transfer(py, self, true);
        }
        if let Some(view) = self.host_view.get(py) {
            py.import("numpy")?.call_method1(
                "copyto",
                (
                    view.bind(py)
                        .call_method0("ravel")?
                        .call_method1("view", ("uint8",))?,
                    self.snapshot(py)?
                        .call_method0("ravel")?
                        .call_method1("view", ("uint8",))?,
                ),
            )?;
        }
        Ok(())
    }
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let numpy = py.import("numpy")?.getattr("frombuffer")?;
        let storage = self.data()?;
        #[cfg(feature = "vulkan")]
        if let Some(bytes) = readback::snapshot(self, &storage).map_err(value_error)? {
            return numpy
                .call1((PyByteArray::new(py, &bytes), base(&self.dtype_name)))?
                .call_method1("reshape", (self.numpy_shape(py)?,));
        }
        macro_rules! read {
            ($buf:expr) => {{
                let data = if $buf.device().target() == Target::Cpu {
                    PyByteArray::new(py, bytemuck::cast_slice($buf.host()))
                } else {
                    PyByteArray::new(py, bytemuck::cast_slice(&$buf.read().map_err(value_error)?))
                };
                numpy.call1((data, base(&self.dtype_name)))?
            }};
        }
        let array = match &*storage {
            Storage::F64(b) => read!(b),
            Storage::F32(b) => read!(b),
            Storage::I32(b) => read!(b),
            Storage::I64(b) => read!(b),
            Storage::U64(b) => read!(b),
            Storage::U32(b) => read!(b),
            Storage::I16(b) => read!(b),
            Storage::U16(b) => read!(b),
            Storage::U8(b) => read!(b),
            Storage::Records(_) => return Err(unsupported("expected a plain numerical array")),
            Storage::Annotation => return Err(value_error("annotation has no array data")),
        };
        array.call_method1("reshape", (self.numpy_shape(py)?,))
    }
    fn numpy_shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut axes = self.dims.clone();
        let lanes = width(&self.dtype_name);
        if lanes > 1 {
            axes.push(lanes);
        }
        PyTuple::new(py, axes)
    }
    #[allow(dead_code)]
    fn check(&self, dims: &[usize]) -> PyResult<()> {
        // Shaped buffers are checked by the generated Rust launcher.
        if dims.is_empty() {
            return Ok(());
        }
        let prefix = dims.len() == 1 && self.dims.len() == 1 && self.dims[0] >= dims[0];
        if !prefix && self.dims != dims {
            return Err(value_error(
                "array shape does not match the launch dimensions",
            ));
        }
        Ok(())
    }

    fn allocate(
        py: Python<'_>,
        dims: Vec<usize>,
        ty: String,
        target: String,
        data: Option<&Bound<'_, PyAny>>,
        initialize: bool,
    ) -> PyResult<Self> {
        graph::outside("array allocation")?;
        Self::allocate_storage(py, dims, ty, target, data, initialize)
    }

    // Internal binding of an unset pointer in an otherwise valid record.
    // No user-visible allocation or copy is recorded. The launch keeps
    // this empty handle alive and validates any actual accesses.
    fn empty_binding(
        py: Python<'_>,
        rank: usize,
        ty: &str,
        lanes: usize,
        target: &str,
    ) -> PyResult<Self> {
        let dtype = if lanes == 1 {
            ty.to_owned()
        } else {
            vector_dtype(ty, lanes)?
        };
        Self::allocate_storage(py, vec![0; rank], dtype, target.to_owned(), None, false)
    }

    fn allocate_storage(
        py: Python<'_>,
        dims: Vec<usize>,
        ty: String,
        target: String,
        data: Option<&Bound<'_, PyAny>>,
        initialize: bool,
    ) -> PyResult<Self> {
        let device = open(&target)?;
        Self::storage_on(py, dims, ty, target, data, initialize, Some(&device))
    }

    // A transfer-only allocation does not register or enable CPU dispatch.
    // The NumPy mirror owns escaped views. Uploads enter the device queue,
    // while downloads finish before a previously exported view can be read.
    fn staging(
        py: Python<'_>, dims: Vec<usize>, ty: String, target: &str, initialize: bool,
    ) -> PyResult<Self> {
        graph::outside("staging allocation")?;
        if target != "cpu" {
            return Err(value_error("pinned applies only to host buffers"));
        }
        let mut array = if gpu_only()? {
            Self::storage_on(py, dims, ty, "cpu".to_owned(), None, initialize, None)?
        } else {
            Self::allocate_storage(py, dims, ty, "cpu".to_owned(), None, initialize)?
        };
        Rc::get_mut(&mut array.host_view).expect("fresh mirror").staging = true;
        Ok(array)
    }

    fn storage_on(
        py: Python<'_>, dims: Vec<usize>, ty: String, target: String,
        data: Option<&Bound<'_, PyAny>>, initialize: bool, device: Option<&Device>,
    ) -> PyResult<Self> {
        let components = width(&ty);
        let len = array_size(&dims)?
            .checked_mul(components)
            .ok_or_else(too_large)?;
        let values = if let Some(data) = data {
            Some(
                py.import("numpy")?
                    .getattr("asarray")?
                    .call1((data, base(&ty)))?,
            )
        } else {
            None
        };
        macro_rules! allocate {
            ($ty:ty,$kind:ident) => {{
                let mut buf = match (device, &values) {
                    (None, _) => Device::host_staging::<$ty>(len),
                    (Some(device), Some(values)) => {
                        let host = typed::<$ty>(values)?;
                        if host.len() != len {
                            return Err(value_error("array data and shape disagree"));
                        }
                        device.from_vec(host)
                    }
                    (Some(device), None) if initialize => device.zeros(len),
                    (Some(device), None) => device.empty(len),
                }
                .map_err(value_error)?;
                buf.reshape_records(&dims, components)
                    .map_err(value_error)?;
                Storage::$kind(buf)
            }};
        }
        let storage = match base(&ty) {
            "float64" => allocate!(f64, F64),
            "float32" => allocate!(f32, F32),
            "int32" => allocate!(i32, I32),
            "int64" => allocate!(i64, I64),
            "uint64" => allocate!(u64, U64),
            "uint32" => allocate!(u32, U32),
            "int16" => allocate!(i16, I16),
            "uint16" => allocate!(u16, U16),
            "uint8" => allocate!(u8, U8),
            _ => return Err(unsupported(format!("unsupported array dtype {ty}"))),
        };
        Ok(Self {
            gradient: None,
            retain_grad: false,
            host_view: Default::default(),
            revision: Default::default(),
            window: None,
            storage: Rc::new(RefCell::new(storage)),
            dims,
            dtype_name: ty,
            target,
        })
    }
}

#[pymethods]
impl Array {
    #[classmethod]
    fn __class_getitem__(
        _cls: &Bound<'_, pyo3::types::PyType>,
        params: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let py = params.py();
        let (dtype, ndim) = if let Ok(pair) = params.cast::<PyTuple>() {
            if pair.len() != 2 {
                return Err(value_error(
                    "expected wp.array[dtype] or wp.array[dtype, ndim]",
                ));
            }
            let mut rank = pair.get_item(1)?;
            let typing = py.import("typing")?;
            if typing
                .call_method1("get_origin", (&rank,))?
                .is(typing.getattr("Literal")?)
            {
                let args = typing.call_method1("get_args", (&rank,))?;
                if args.len()? != 1 {
                    return Err(value_error("expected one literal dimension count"));
                }
                rank = args.get_item(0)?;
            }
            (pair.get_item(0)?, rank.extract::<usize>()?)
        } else {
            (params.clone(), 1)
        };
        Self::new(py, None, Some(&dtype), None, Some(ndim), None, false, true, None, None, false)
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(data=None,dtype=None,shape=None,ndim=None,device=None,requires_grad=false,copy=true,*,ptr=None,strides=None,retain_grad=false))]
    fn new(
        py: Python<'_>,
        data: Option<&Bound<'_, PyAny>>,
        dtype: Option<&Bound<'_, PyAny>>,
        shape: Option<&Bound<'_, PyAny>>,
        ndim: Option<usize>,
        device: Option<&Bound<'_, PyAny>>,
        requires_grad: bool,
        copy: bool,
        ptr: Option<&window::Pointer>,
        strides: Option<Vec<usize>>,
        retain_grad: bool,
    ) -> PyResult<Self> {
        let configure = |mut a: Self| -> PyResult<Self> {
            a.set_requires_grad(py, requires_grad)?;
            a.set_retain_grad(retain_grad)?;
            Ok(a)
        };
        if ndim.is_some_and(|rank| !(1..=3).contains(&rank)) {
            return Err(value_error("expected 1 to 3 array dimensions"));
        }
        if let Some(ptr) = ptr {
            if data.is_some() {
                return Err(value_error("cannot combine data and ptr"));
            }
            let dims = crate::shape(shape.ok_or_else(|| value_error("pointer view requires shape"))?)?;
            if ndim.is_some_and(|rank| rank != dims.len()) {
                return Err(value_error("pointer view rank mismatch"));
            }
            array_size(&dims)?;
            let target = device.map(|d| device_name(Some(d))).transpose()?;
            return configure(ptr.view(py, target.as_deref(), &dtype_name(py, dtype)?, dims, strides)?);
        }
        if strides.is_some() {
            return Err(unsupported("explicit strides require a bridge pointer"));
        }
        let target = device_name(device)?;
        if let Some(class) = dtype {
            if class.hasattr("__warp_columns__")?
                || (class.hasattr("__warp_record__")? && data.is_none())
            {
                if shape.is_some() || ndim.is_some_and(|rank| rank != 1) || !copy {
                    return Err(unsupported(
                        "expected a copied, one-dimensional record sequence",
                    ));
                }
                return configure(Self::records(class, data, target)?);
            }
        }
        // An explicit shape changes the layout, never the inferred type.
        // Materialize a sequence once so inference and upload see the same values.
        let mut ty = dtype_name(py, dtype)?;
        let normalized = if let Some(input) = data {
            let numpy = py.import("numpy")?;
            let array = if dtype.is_none() {
                let array = numpy.call_method1("asarray", (input,))?;
                ty = array.getattr("dtype")?.getattr("name")?.extract()?;
                array
            } else {
                numpy.call_method1("asarray", (input, base(&ty)))?
            };
            Some(array)
        } else {
            None
        };
        let data = normalized.as_ref();
        let dims = if let Some(shape) = shape {
            crate::shape(shape)?
        } else if let Some(data) = data {
            let mut dims = data.getattr("shape")?.extract::<Vec<usize>>()?;
            let components = width(&ty);
            if components > 1 && dims.pop() != Some(components) {
                return Err(value_error("expected trailing vector width"));
            }
            if !(1..=3).contains(&dims.len()) {
                return Err(value_error("expected 1 to 3 array dimensions"));
            }
            dims
        } else {
            return Ok(Self {
                gradient: None,
                retain_grad: false,
                host_view: Default::default(),
                revision: Default::default(),
                window: None,
                storage: Rc::new(RefCell::new(Storage::Annotation)),
                dims: vec![0; ndim.unwrap_or(1)],
                dtype_name: ty,
                target,
            });
        };
        if ndim.is_some_and(|n| n != dims.len()) {
            return Err(value_error("array rank mismatch"));
        }
        // Warp aliases compatible CPU data after any required dtype
        // conversion. A device allocation still needs a separate upload.
        if !copy && target == "cpu" {
            if let Some(data) = data {
                // An inferred non-native byte order also needs conversion.
                let array = py
                    .import("numpy")?
                    .call_method1("asarray", (data, base(&ty)))?;
                let flags = array.getattr("flags")?;
                if !flags.getattr("c_contiguous")?.is_truthy()?
                    || !flags.getattr("writeable")?.is_truthy()?
                {
                    return Err(unsupported(
                        "copy=False on CPU requires writable C-contiguous data",
                    ));
                }
                // Retain a shallow view with independent shape metadata. No
                // pointer into Python memory survives a Rust call boundary.
                let view = array.call_method0("view")?;
                let result = Self::allocate(py, dims, ty, target, Some(&view), true)?;
                result.host_view.set(view.unbind(), false)?;
                return configure(result);
            }
        }
        configure(Self::allocate(py, dims, ty, target, data, true)?)
    }
    #[getter]
    fn requires_grad(&self) -> bool {
        self.gradient.is_some()
    }
    #[setter]
    fn set_requires_grad(&mut self, py: Python<'_>, enabled: bool) -> PyResult<()> {
        if enabled && self.gradient.is_none() {
            if base(&self.dtype_name) != "float64" && self.record_dtype(py)?.is_none() {
                return Err(unsupported("adjoints require float64 arrays"));
            }
            self.gradient = Some(Py::new(py, allocate_like(py, self, None, false, true)?)?);
        } else if !enabled {
            self.gradient = None;
            self.retain_grad = false;
        }
        Ok(())
    }
    #[getter]
    fn retain_grad(&self) -> bool {
        self.retain_grad
    }
    #[setter]
    fn set_retain_grad(&mut self, retain: bool) -> PyResult<()> {
        if retain && !self.requires_grad() {
            return Err(value_error("retain_grad=True requires requires_grad=True"));
        }
        self.retain_grad = retain;
        Ok(())
    }
    #[getter]
    fn grad(&self, py: Python<'_>) -> Option<Py<Array>> {
        self.gradient.as_ref().map(|g| g.clone_ref(py))
    }
    #[setter]
    fn set_grad(&mut self, py: Python<'_>, value: Option<Py<Array>>) -> PyResult<()> {
        if let Some(array) = &value {
            let grad = array.bind(py).try_borrow()?;
            if base(&self.dtype_name) != "float64" || self.dtype_name != grad.dtype_name
                || self.dims != grad.dims || self.target != grad.target {
                return Err(value_error("gradient must match the array shape, dtype and device"));
            }
        }
        self.retain_grad &= value.is_some();
        self.gradient = value;
        Ok(())
    }
    #[getter]
    fn pinned(&self) -> bool {
        // This backend uses ordinary host storage and queued device writes.
        false
    }
    #[getter]
    fn is_staging(&self) -> bool {
        self.host_view.staging
    }
    #[getter]
    fn device(&self) -> DeviceInfo {
        DeviceInfo {
            alias: self.target.clone(),
        }
    }
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(class) = self.record_dtype(py)? {
            return Ok(class);
        }
        if width(&self.dtype_name) > 1 {
            py.import("warp")?.getattr(self.dtype_name.as_str())
        } else {
            py.import("numpy")?.getattr(self.dtype_name.as_str())
        }
    }
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.dims)
    }
    #[getter]
    fn ndim(&self) -> usize {
        self.dims.len()
    }
    #[getter]
    fn size(&self) -> usize {
        self.dims.iter().product()
    }
    /// Warp reports shape[0] times the leading byte stride, including
    /// for strided views. This metadata is never a storage bounds proof.
    #[getter]
    fn capacity(&self, py: Python<'_>) -> PyResult<usize> {
        let Some(&rows) = self.dims.first() else {
            return Ok(0);
        };
        let stride = if let Some(class) = self.record_dtype(py)? {
            class.getattr("__warp_stride__")?.extract::<usize>()?
        } else {
            let bytes = element_bytes(&self.dtype_name)?;
            self.steps()[0].checked_mul(bytes).ok_or_else(too_large)?
        };
        rows.checked_mul(stride).ok_or_else(too_large)
    }
    /// Retain the allocation without exposing a host address.
    #[getter]
    fn ptr(slf: Py<Self>) -> window::Pointer {
        window::Pointer::new(slf)
    }
    #[getter]
    fn _ref(&self) -> PyResult<Option<Self>> {
        self.allocation_root()
    }
    fn __sub__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        linear::subtract(slf, other)
    }

    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut view = self.select(key)?;
        if let Some(grad) = &self.gradient {
            let py = key.py();
            view.gradient = Some(Py::new(py, grad.bind(py).try_borrow()?.select(key)?)?);
        }
        Ok(view)
    }
    #[getter]
    fn is_contiguous(&self) -> bool {
        self.window
            .as_deref()
            .is_none_or(window::Window::contiguous)
    }
    #[pyo3(signature=(axes=None))]
    fn transpose(&self, py: Python<'_>, axes: Option<Vec<usize>>) -> PyResult<Array> {
        self.permuted(py, axes)
    }
    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        if let Some(class)=self.record_dtype(py)? {
            return PyTuple::new(py,[class.getattr("__warp_stride__")?]);
        }
        let bytes = element_bytes(&self.dtype_name)?;
        let mut strides = Vec::new();
        for step in self.steps() {
            strides.push(step.checked_mul(bytes).ok_or_else(too_large)?);
        }
        PyTuple::new(py, strides)
    }
    fn view(&self, dtype: &Bound<'_, PyAny>) -> PyResult<Array> {
        if self.record_dtype(dtype.py())?.is_some() {
            return self.record_view(dtype.py(),dtype);
        }
        let name = dtype_name(dtype.py(), Some(dtype))?;
        let mut result = self.reshaped(self.dims.clone())?;
        if element_bytes(&name)? != element_bytes(&self.dtype_name)? {
            let (old, new) = (width(&self.dtype_name), width(&name));
            if !self.is_contiguous()
                || element_bytes(base(&name))? != element_bytes(base(&self.dtype_name))?
            {
                return Err(value_error(
                    "vector views require contiguous lanes of the same scalar size",
                ));
            }
            if old == 1 && new > 1 && result.dims.last() == Some(&new) {
                result.dims.pop();
                if result.dims.is_empty() {
                    result.dims.push(1);
                }
            } else if new == 1 && old > 1 && result.dims.len() < 3 {
                result.dims.push(old);
            } else {
                return Err(value_error(
                    "incompatible lane count or unsupported view rank",
                ));
            }
            array_size(&result.dims)?;
        }
        if let Some(view) = &self.window {
            result.window = Some(view.retyped(&name)?);
        }
        result.dtype_name = name;
        Ok(result)
    }
    fn reshape(&self, shape: &Bound<'_, PyAny>) -> PyResult<Array> {
        self.gradient_view(shape.py(), crate::shape(shape)?)
    }
    fn flatten(&self, py: Python<'_>) -> PyResult<Array> {
        self.gradient_view(py, vec![self.size()])
    }
    fn contiguous(&self, py: Python<'_>) -> PyResult<Array> {
        let mut src = self.reshaped(self.dims.clone())?;
        if self.is_contiguous() {
            return Ok(src);
        }
        let mut dest = Self::allocate(
            py,
            self.dims.clone(),
            self.dtype_name.clone(),
            self.target.clone(),
            None,
            false,
        )?;
        copy(py, &mut dest, &mut src, 0, 0, None)?;
        Ok(dest)
    }
    fn __len__(&self) -> usize {
        self.dims[0]
    }
    #[pyo3(signature=(dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if copy == Some(false) && self.target != "cpu" {
            return Err(value_error("a device array requires a host copy"));
        }
        let values = self.numpy(py)?;
        if let Some(dtype) = dtype {
            let requested = py.import("numpy")?.getattr("dtype")?.call1((dtype,))?;
            if !values.getattr("dtype")?.eq(&requested)? {
                if copy == Some(false) {
                    return Err(value_error("dtype conversion requires a copy"));
                }
                return values.call_method1("astype", (requested,));
            }
        }
        if copy == Some(true) && self.target == "cpu" {
            return values.call_method0("copy");
        }
        Ok(values)
    }
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        graph::outside("numpy")?;
        if let Some(view) = &self.window {
            if self.target == "cpu" {
                return view.numpy(py, self);
            }
            self.import_view(py)?;
        }
        if self.target != "cpu" {
            return self.snapshot(py);
        }
        if let Some(v) = self.host_view.get(py) {
            return v
                .bind(py)
                .call_method0("ravel")?
                .call_method1("view", (base(&self.dtype_name),))?
                .call_method1("reshape", (self.numpy_shape(py)?,));
        }
        let v = self.snapshot(py)?;
        if self.size() >= 4096 && mirror::can_retire(py).unwrap_or(false) {
            // Removing an intermediate view must never hide a retained
            // subview. A fresh owning ndarray has no other backing object.
            let owner = v.call_method0("copy")?;
            if owner.getattr("flags")?.getattr("owndata")?.is_truthy()? {
                let exported = owner.call_method0("view")?;
                self.host_view.set(owner.unbind(), true)?;
                return Ok(exported);
            }
        }
        self.host_view.set(v.clone().unbind(), false)?;
        Ok(v)
    }
    #[pyo3(name = "zero_")]
    fn py_zero(slf: &Bound<'_, Self>) -> PyResult<()> {
        graph::fill(slf, None)
    }
    #[pyo3(name = "fill_")]
    fn py_fill(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        graph::fill(slf, Some(value))
    }
    #[pyo3(name = "assign")]
    fn py_assign(slf: &Bound<'_, Self>, src: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(other) = src.cast::<Array>() {
            return graph::copy_bound(slf, other, 0, 0, None, None);
        }
        graph::outside("host assignment")?;
        slf.try_borrow_mut()?.assign(slf.py(), src)
    }
}
impl Array {
    fn zero_(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.is_staging() {
            self.numpy(py)?.call_method1("fill", (0,))?;
            return self.import_view(py);
        }
        if let Storage::Records(cols)=&*self.data()? {return cols.clear(py);}
        match &mut *self.data_mut()? {
            Storage::F64(b) => b.fill(0.),
            Storage::F32(b) => b.fill(0.),
            Storage::I32(b) => b.fill(0),
            Storage::I64(b) => b.fill(0),
            Storage::U64(b) => b.fill(0),
            Storage::U32(b) => b.fill(0),
            Storage::I16(b) => b.fill(0),
            Storage::U16(b) => b.fill(0),
            Storage::U8(b) => b.fill(0),
            Storage::Records(_) => return Err(unsupported("expected a plain numerical array")),
            Storage::Annotation => return Err(value_error("annotation has no array data")),
        }
        .map_err(value_error)?;
        self.export_view(py)
    }
    fn fill_(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.is_staging() {
            let py = value.py();
            let scalar = binding::scalar(base(&self.dtype_name), value)?;
            self.numpy(py)?.call_method1("fill", (scalar,))?;
            return self.import_view(py);
        }
        match &mut *self.data_mut()? {
            Storage::F64(b) => b.fill(value.extract()?),
            Storage::F32(b) => b.fill(value.extract()?),
            Storage::I32(b) => b.fill(value.extract()?),
            Storage::I64(b) => b.fill(value.extract()?),
            Storage::U64(b) => b.fill(value.extract()?),
            Storage::U32(b) => b.fill(value.extract()?),
            Storage::I16(b) => b.fill(value.extract()?),
            Storage::U16(b) => b.fill(value.extract()?),
            Storage::U8(b) => b.fill(value.extract()?),
            Storage::Records(_) => return Err(unsupported("expected a plain numerical array")),
            Storage::Annotation => return Err(value_error("annotation has no array data")),
        }
        .map_err(value_error)?;
        self.export_view(value.py())
    }
    fn assign(&mut self, py: Python<'_>, src: &Bound<'_, PyAny>) -> PyResult<()> {
        let data = py
            .import("numpy")?
            .getattr("asarray")?
            .call1((src, base(&self.dtype_name)))?;
        let scalars = data.getattr("size")?.extract::<usize>()?;
        let lanes = width(&self.dtype_name);
        if scalars < self.size() * lanes {
            if !scalars.is_multiple_of(lanes) {
                return Err(value_error("partial array element"));
            }
            let mut source = Array::allocate(
                py, vec![scalars / lanes], self.dtype_name.clone(), self.target.clone(), None, false,
            )?;
            source.replace_values(&data)?;
            return copy(py, self, &mut source, 0, 0, None);
        }
        self.replace_values(&data)?;
        self.export_view(py)
    }
}

#[pyfunction(signature=(shape,dtype=None,device=None,requires_grad=false,*,pinned=false))]
fn zeros(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    device: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    pinned: bool,
) -> PyResult<Array> {
    if pinned {
        let target = allocation_target(device, None)?;
        return Array::staging(py, crate::shape(shape)?, dtype_name(py, dtype)?, &target, true)?
            .with_gradient(py, requires_grad);
    }
    Array::new(
        py,
        None,
        dtype,
        Some(shape),
        None,
        device,
        requires_grad,
        true,
        None,
        None,
        false,
    )
}
#[pyfunction(signature=(src,device=None,*,pinned=false,requires_grad=None))]
fn zeros_like(
    py: Python<'_>,
    src: &Array,
    device: Option<&Bound<'_, PyAny>>,
    pinned: bool,
    requires_grad: Option<bool>,
) -> PyResult<Array> {
    allocate_like(py, src, device, pinned, true)?.with_gradient(py, requires_grad.unwrap_or(src.requires_grad()))
}
#[pyfunction(signature=(shape,dtype=None,device=None,requires_grad=false,*,pinned=false))]
fn empty(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    device: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    pinned: bool,
) -> PyResult<Array> {
    if pinned {
        let target = allocation_target(device, None)?;
        return Array::staging(py, crate::shape(shape)?, dtype_name(py, dtype)?, &target, false)?
            .with_gradient(py, requires_grad);
    }
    if let Some(class) = dtype {
        if class.hasattr("__warp_record__")?
            && !class.hasattr("__warp_columns__")?
            && crate::shape(shape)? == [1]
        {
            graph::outside("record handle allocation")?;
            let mut handle = Array::records(class, None, device_name(device)?)?;
            handle.dims = vec![1];
            return Ok(handle);
        }
    }
    Array::allocate(
        py,
        crate::shape(shape)?,
        dtype_name(py, dtype)?,
        device_name(device)?,
        None,
        false,
    )?.with_gradient(py, requires_grad)
}
#[pyfunction(signature=(src,device=None,*,pinned=false,requires_grad=None))]
fn empty_like(
    py: Python<'_>,
    src: &Array,
    device: Option<&Bound<'_, PyAny>>,
    pinned: bool,
    requires_grad: Option<bool>,
) -> PyResult<Array> {
    allocate_like(py, src, device, pinned, false)?.with_gradient(py, requires_grad.unwrap_or(src.requires_grad()))
}

fn allocation_target(device: Option<&Bound<'_, PyAny>>, source: Option<&Array>) -> PyResult<String> {
    if let Some(device) = device {
        return Ok(device.str()?.to_str()?.to_owned());
    }
    if let Some(source) = source {
        return Ok(source.target.clone());
    }
    Ok(context::default_device())
}

fn allocate_like(
    py: Python<'_>,
    src: &Array,
    device: Option<&Bound<'_, PyAny>>,
    pinned: bool,
    initialize: bool,
) -> PyResult<Array> {
    if pinned {
        let target = allocation_target(device, Some(src))?;
        if src.record_dtype(py)?.is_some() {
            return Err(unsupported("record staging requires plain numerical storage"));
        }
        return Array::staging(py, src.dims.clone(), src.dtype_name.clone(), &target, initialize);
    }
    let target = if device.is_some() {
        device_name(device)?
    } else {
        src.target.clone()
    };
    if src.record_dtype(py)?.is_some() { return src.like_records(py,target); }
    Array::allocate(
        py,
        src.dims.clone(),
        src.dtype_name.clone(),
        target,
        None,
        initialize,
    )
}
fn copy_with_grad(
    py: Python<'_>,
    dest: &mut Array,
    src: &mut Array,
    dest_offset: usize,
    src_offset: usize,
    count: Option<usize>,
) -> PyResult<()> {
    copy(py, dest, src, dest_offset, src_offset, count)?;
    if let (Some(d), Some(s)) = (&dest.gradient, &src.gradient) {
        if d.is(s) && dest_offset == src_offset {
            return Ok(());
        }
        let mut dst = d.bind(py).try_borrow_mut()?;
        let mut src = s.bind(py).try_borrow_mut()?;
        copy(py, &mut dst, &mut src, dest_offset, src_offset, count)?;
    }
    Ok(())
}

fn copy(
    py: Python<'_>,
    dest: &mut Array,
    src: &mut Array,
    dest_offset: usize,
    src_offset: usize,
    count: Option<usize>,
) -> PyResult<()> {
    let n = count.unwrap_or(src.size());
    if dest_offset > dest.size()
        || src_offset > src.size()
        || n > dest.size() - dest_offset
        || n > src.size() - src_offset
    {
        return Err(value_error("copy range exceeds an array"));
    }
    fn transfer<T: gpu_execution::Element>(
        dest: &mut Buffer<T>,
        src: &Buffer<T>,
        d: usize,
        s: usize,
        n: usize,
    ) -> PyResult<()> {
        if dest.device().same_session(src.device()) {
            return dest.copy_from(src, d, s, n).map_err(value_error);
        }
        if src.device().target() == Target::Cpu && n == dest.len() {
            return dest.write(&src.host()[s..s + n]).map_err(value_error);
        }
        let input = src.read().map_err(value_error)?;
        if dest.device().target() == Target::Cpu {
            dest.host_mut()[d..d+n].copy_from_slice(&input[s..s+n]);
            return Ok(());
        }
        if n == dest.len() {
            return dest.write(&input[s..s + n]).map_err(value_error);
        }
        let mut output = dest.read().map_err(value_error)?;
        output[d..d + n].copy_from_slice(&input[s..s + n]);
        dest.write(&output).map_err(value_error)
    }
    if src.dtype_name != dest.dtype_name {
        return Err(value_error("copy dtype mismatch"));
    }
    src.import_view(py)?;
    drop(src.typed_storage()?);
    if n != dest.size() {
        dest.import_view(py)?;
    }
    if Rc::ptr_eq(&dest.storage, &src.storage) {
        if dest_offset == src_offset || n == 0 {
            return Ok(());
        }
        return Err(unsupported(
            "overlapping array copies require a separate temporary",
        ));
    }
    let lanes = width(&src.dtype_name);
    let (dest_offset, src_offset, n) = (dest_offset * lanes, src_offset * lanes, n * lanes);
    match (&mut *dest.data_mut()?, &*src.data()?) {
        (Storage::F64(d), Storage::F64(s)) => transfer(d, s, dest_offset, src_offset, n),
        (Storage::F32(d), Storage::F32(s)) => transfer(d, s, dest_offset, src_offset, n),
        (Storage::I32(d), Storage::I32(s)) => transfer(d, s, dest_offset, src_offset, n),
        (Storage::I64(d), Storage::I64(s)) => transfer(d, s, dest_offset, src_offset, n),
        (Storage::U64(d), Storage::U64(s)) => transfer(d, s, dest_offset, src_offset, n),
        (Storage::U32(d), Storage::U32(s)) => transfer(d, s, dest_offset, src_offset, n),
        (Storage::I16(d), Storage::I16(s)) => transfer(d, s, dest_offset, src_offset, n),
        (Storage::U16(d), Storage::U16(s)) => transfer(d, s, dest_offset, src_offset, n),
        (Storage::U8(d), Storage::U8(s)) => transfer(d, s, dest_offset, src_offset, n),
        _ => Err(value_error("copy dtype mismatch")),
    }?;
    dest.export_view(py)
}

#[pyclass(dict, skip_from_py_object)]
#[derive(Clone)]
struct Kernel {
    generated: Option<std::sync::Arc<generated::Declaration>>,
    #[pyo3(get)]
    key: String,
    #[pyo3(get)]
    source_module: String,
    source_path: String,
    compiled: Result<usize, String>,
    constraints: Vec<binding::Constraint>,
    choices: Vec<RecordChoice>,
    record: Option<binding::RecordType>,
    meta: std::sync::OnceLock<std::sync::Arc<binding::KernelMeta>>,
}

#[pymethods]
impl Kernel {
    #[new]
    #[pyo3(signature=(func, *, key, module, source))]
    fn generated(func:&Bound<'_,PyAny>, key:String, module:&Bound<'_,PyAny>,source:&str) -> PyResult<Self> {
        generated::declare(func, key, module, source)
    }
    #[getter]
    fn module(&self) -> &str {
        &self.source_module
    }
    #[getter]
    fn requires_empty(&self) -> Option<&'static str> {
        requires_empty(*self.compiled.as_ref().ok()?)
    }
    #[getter]
    fn execution_mode(&self) -> Option<&'static str> {
        if self.generated.is_some() {
            return Some("checked_parallel");
        }
        Some(execution_mode(*self.compiled.as_ref().ok()?))
    }
    #[getter]
    fn translation_id(&self) -> Option<&str> {
        if let Some(generated) = &self.generated {
            return Some(&generated.stamp);
        }
        translation_stamp(*self.compiled.as_ref().ok()?)
    }
}

use warp_import::link::{Module as LinkedModule, RecordChoice};

type ModuleEntry = ((&'static str, Option<&'static str>), &'static [u8]);
struct CompiledModule {
    linked: LinkedModule,
    path: std::path::PathBuf,
    precision: Option<&'static str>,
    source: String,
    products: adjoint::Plans,
}
impl CompiledModule {
    fn current(&self, path: &std::path::Path, source: &str) -> bool {
        if self.source != source
            || self.path != path
            || !self
                .linked
                .resolution
                .current(option_env!("WARP_IMPORT_ROOTS"))
        {
            return false;
        }
        for dep in &self.linked.dependencies {
            match std::fs::read_to_string(&dep.path) {
                Ok(contents) if contents == dep.source => {}
                _ => return false,
            }
        }
        true
    }
}
static MODULES: OnceLock<Mutex<HashMap<String, CompiledModule>>> = OnceLock::new();

fn check_environment() -> PyResult<()> {
    if std::env::var("WARP_GLOBALS").ok().as_deref() != option_env!("WARP_GLOBALS") {
        return Err(value_error("WARP_GLOBALS changed, reload the matching extension in a new process"));
    }
    Ok(())
}

fn inspect_kernel(
    function: &Bound<'_, PyAny>,
    key: &str,
    choices: &mut Vec<RecordChoice>,
) -> Result<usize, String> {
    check_environment().map_err(py_error)?;
    let code = function.getattr("__code__").map_err(py_error)?;
    let path = code
        .getattr("co_filename")
        .map_err(py_error)?
        .extract::<String>()
        .map_err(py_error)?;
    let source = std::fs::read_to_string(&path).map_err(io_error)?;
    // A module may combine explicitly typed kernels, generic functions
    // and a configurable default. Re-link with the observed precision and
    // require an exact match against a compiled translation for each kernel.
    let built = option_env!("WARP_FLOAT");
    let mut precision = built;
    if source.contains("WP_FLOAT") {
        let globals = function.getattr("__globals__").map_err(py_error)?;
        if let Ok(value) = globals.get_item("WP_FLOAT") {
            let ty = dtype_name(function.py(), Some(&value)).map_err(py_error)?;
            precision = Some(match ty.as_str() {
                "float32" => "f32",
                "float64" => "f64",
                _ => return Err(format!("unsupported WP_FLOAT {ty}")),
            });
        }
    }
    let Ok(mut cache) = MODULES.get_or_init(Default::default).lock() else {
        return Err("module cache unavailable".into());
    };
    let canonical = std::fs::canonicalize(&path).map_err(io_error)?;
    let current = match cache.get(&path) {
        Some(entry) => entry.precision == precision && entry.current(&canonical, &source),
        None => false,
    };
    if !current {
        let roots = option_env!("WARP_IMPORT_ROOTS");
        let snapshot = canonical
            .to_str()
            .and_then(|file| {
                PRELINKED
                    .binary_search_by_key(&(file, precision), |m| m.0)
                    .ok()
            })
            .and_then(|slot| LinkedModule::restore(PRELINKED[slot].1, &source, roots));
        let linked = match snapshot {
            Some(module) => module,
            None => {
                let audit = warp_import::audit_with_sum_order(
                    std::path::Path::new(&path),
                    &source,
                    precision,
                    roots,
                    option_env!("WARP_ORDERED"),
                    option_env!("WARP_CHECKED"),
                    if cfg!(cpu_reference_sums) {
                        warp_import::SumOrder::Input
                    } else {
                        warp_import::SumOrder::Tree
                    },
                )?;
                LinkedModule::link(
                    audit,
                    built == precision,
                    |_| true,
                    |t| compiled_id(&t.binding_key()),
                )
            }
        };
        if cache.len() >= 256 {
            cache.clear();
        }
        cache.insert(
            path.clone(),
            CompiledModule {
                precision,
                source,
                path: canonical,
                linked,
                products: Default::default(),
            },
        );
    }
    linked_entry(&cache[&path].linked, function, key, choices)
}

fn linked_entry(
    linked: &LinkedModule,
    function: &Bound<'_, PyAny>,
    key: &str,
    choices: &mut Vec<RecordChoice>,
) -> Result<usize, String> {
    let code = function.getattr("__code__").map_err(py_error)?;
    if let Some(available) = linked.bindings.choices.get(key) {
        choices.clone_from(available);
    }
    if let Some((parameter, cases)) = linked.bindings.factories.get(key) {
        let names: Vec<String> = code
            .getattr("co_freevars")
            .and_then(|x| x.extract())
            .map_err(py_error)?;
        let index = names
            .iter()
            .position(|x| x == parameter)
            .ok_or("missing kernel factory parameter")?;
        let cell = function
            .getattr("__closure__")
            .and_then(|c| c.get_item(index))
            .and_then(|cell| cell.getattr("cell_contents"))
            .map_err(py_error)?;
        let value = cell.extract::<i32>().map_err(py_error)?;
        return cases
            .get(&value)
            .copied()
            .ok_or_else(|| format!("no compiled specialization for {parameter}={value}"));
    }
    if key.contains('.') {
        // Local bindings may only supply Warp and statically linked modules.
        // Never substitute a module-level value for a captured Python scalar.
        let names: Vec<String> = code.getattr("co_freevars")
            .and_then(|v| v.extract()).map_err(py_error)?;
        for (index, name) in names.iter().enumerate() {
            let value = function.getattr("__closure__")
                .and_then(|c| c.get_item(index))
                .and_then(|cell| cell.getattr("cell_contents")).map_err(py_error)?;
            if matches!(name.as_str(), "wp" | "warp")
                && value.is(&function.py().import("warp").map_err(py_error)?) {
                continue;
            }
            if value.is_instance_of::<PyModule>() {
                if let Ok(file) = value.getattr("__file__").and_then(|p| p.extract::<std::path::PathBuf>()) {
                    if let Ok(path_on_disk) = file.canonicalize() {
                        if linked.dependencies.iter().any(|d| d.path == path_on_disk) {
                            continue;
                        }
                    }
                }
            }
            return Err(format!("unsupported kernel capture {name}"));
        }
    }
    match linked.bindings.registry.get(key) {
        Some(result) => result.clone(),
        None => Err("expected a module-level @wp.kernel".into()),
    }
}
fn io_error(e: std::io::Error) -> String {
    format!("cannot read kernel source: {e}")
}
fn py_error(e: PyErr) -> String {
    e.to_string()
}

fn decorate(function: &Bound<'_, PyAny>) -> PyResult<Kernel> {
    let key: String = function.getattr("__name__")?.extract()?;
    // A nested definition sharing a top-level name cannot use that
    // kernel's registry entry, even if both decorate with wp.kernel.
    let qualified: String = function.getattr("__qualname__")?.extract()?;
    let mut choices = Vec::new();
    let nested = qualified.contains(".<locals>.");
    let key = if nested {
        qualified.replace(".<locals>.", ".")
    } else {
        key
    };
    #[allow(unused_mut)]
    let mut generated = None;
    let compiled = if qualified == key || nested {
        #[cfg(feature = "portable")]
        if option_env!("WARP_SOURCES").is_none() {
            match generated::Declaration::module(function, &key, &mut choices) {
                Ok(plan) => {
                    generated = Some(plan);
                    Err("portable kernel has no static entry point".into())
                }
                Err(reason) => Err(format!("{key}: {reason}")),
            }
        } else {
            inspect_kernel(function, &key, &mut choices)
        }
        #[cfg(not(feature = "portable"))]
        inspect_kernel(function, &key, &mut choices)
    } else {
        Err(format!("unsupported nested or class kernel {qualified}"))
    };
    Ok(Kernel {
        generated,
        source_module: function.getattr("__module__")?.extract()?,
        source_path: function
            .getattr("__code__")?
            .getattr("co_filename")?
            .extract()?,
        key,
        compiled,
        constraints: Vec::new(),
        choices,
        record: None,
        meta: std::sync::OnceLock::new(),
    })
}

#[pyclass]
struct Decorator;
#[pymethods]
impl Decorator {
    fn __call__(&self, function: &Bound<'_, PyAny>) -> PyResult<Py<Kernel>> {
        let wrapped = Py::new(function.py(), decorate(function)?)?;
        // wp.func(other_kernel.func) needs the original declaration.
        // Launch dispatch still resolves the compiled source identity.
        wrapped.bind(function.py()).setattr("func", function)?;
        Ok(wrapped)
    }
}
#[pyfunction(signature=(function=None,*,enable_backward=false,grid_stride=None,module=None))]
fn kernel(
    py: Python<'_>,
    function: Option<&Bound<'_, PyAny>>,
    enable_backward: bool,
    grid_stride: Option<bool>,
    module: Option<&str>,
) -> PyResult<Py<PyAny>> {
    // Both modes map to a full launch with one logical thread per element.
    let _ = grid_stride;
    // Ahead-of-time compilation groups kernels by source identity.
    // Warp's native module name does not change a supported kernel's launch.
    if module == Some("") {
        return Err(value_error("kernel module name must be nonempty"));
    }
    let _ = enable_backward;
    if let Some(f) = function {
        Ok(Decorator.__call__(f)?.into_any())
    } else {
        Ok(Py::new(py, Decorator)?.into_any())
    }
}

/// Checked tile operations run a whole tile in one logical invocation.
/// An explicit trailing lane coordinate is therefore always zero.
#[pyfunction(signature=(kernel,dim,inputs=None,outputs=None,device=None,*,block_dim=256))]
fn launch_tiled(
    kernel: &Kernel,
    dim: &Bound<'_, PyAny>,
    inputs: Option<Vec<Bound<'_, PyAny>>>,
    outputs: Option<Vec<Bound<'_, PyAny>>>,
    device: Option<&Bound<'_, PyAny>>,
    block_dim: usize,
) -> PyResult<Option<Py<PyAny>>> {
    let mut dims = shape(dim)?;
    let rank = if let Some(source) = &kernel.generated {
        source
            .rank
            .ok_or_else(|| unsupported("missing generated tile signature"))?
    } else {
        let id = *kernel
            .compiled
            .as_ref()
            .map_err(|e| unsupported(e.clone()))?;
        signature(id)
            .ok_or_else(|| value_error("missing tile signature"))?
            .rank
    };
    if rank == dims.len() + 1 {
        dims.push(1);
    }
    let logical = pyo3::types::PyTuple::new(dim.py(), dims)?;
    launch(kernel, logical.as_any(), inputs, outputs, device, Some(block_dim), false, false, false, None, None)
}

#[pyfunction(signature=(kernel,dim,inputs=None,outputs=None,device=None,*,block_dim=None,record_tape=false,record_cmd=false,adjoint=false,adj_inputs=None,adj_outputs=None))]
#[allow(clippy::too_many_arguments)]
fn launch(
    kernel: &Kernel,
    dim: &Bound<'_, PyAny>,
    inputs: Option<Vec<Bound<'_, PyAny>>>,
    outputs: Option<Vec<Bound<'_, PyAny>>>,
    device: Option<&Bound<'_, PyAny>>,
    block_dim: Option<usize>,
    record_tape: bool,
    record_cmd: bool,
    adjoint: bool,
    adj_inputs: Option<Vec<Bound<'_, PyAny>>>,
    adj_outputs: Option<Vec<Bound<'_, PyAny>>>,
) -> PyResult<Option<Py<PyAny>>> {
    if record_tape {
        return Err(unsupported("automatic tape capture is unavailable"));
    }
    if !adjoint && (adj_inputs.is_some() || adj_outputs.is_some()) {
        return Err(value_error("adjoint arguments require adjoint=True"));
    }
    let dims = shape(dim)?;
    let mut args = inputs.unwrap_or_default();
    let split = args.len();
    args.extend(outputs.unwrap_or_default());
    if adjoint {
        graph::outside("explicit adjoint")?;
        if !dim.py().import("warp")?.getattr("config")?.getattr("enable_backward")?.is_truthy()? {
            return Err(unsupported("backward kernels disabled by warp.config"));
        }
        let mut grads = adj_inputs.unwrap_or_default();
        if grads.len() != split || adj_outputs.as_ref().map_or(0, Vec::len) != args.len()-split {
            return Err(value_error("adjoint arguments must match primal arguments"));
        }
        grads.extend(adj_outputs.unwrap_or_default());
        if let Some(source) = &kernel.generated {
            return generated::launch(
                source,
                kernel,
                dims,
                &args,
                Some(&grads),
                device,
                record_cmd,
                block_dim,
            );
        }
        let (contract, call) = binding::Contract::new(kernel, device, block_dim, &dims, &args)?;
        let product = adjoint::Product::new(&contract, &grads)?;
        if record_cmd {
            return Ok(Some(Py::new(dim.py(), graph::Launch::adjoint(contract, dims, args, product))?.into_any()));
        }
        product.run(&contract, &dims, &call.flat)?;
        return Ok(None);
    }
    if let Some(transfer) = kernel
        .compiled
        .as_ref()
        .ok()
        .and_then(|id| signature(*id))
        .and_then(|s| s.transfer)
        .or_else(|| {
            kernel
                .generated
                .as_ref()?
                .transfer
                .as_ref()
                .map(|(a, b, c)| (*a, *b, c.as_str()))
        })
    {
        if record_cmd {
            return Err(unsupported("mutable record handle command"));
        }
        let op = records::Transfer::new(kernel, transfer, dims, args, device, block_dim)?;
        if graph::active() {
            graph::transfer(op)?;
        } else {
            op.run(dim.py())?;
        }
        return Ok(None);
    }
    if let Some(source) = &kernel.generated {
        return generated::launch(
            source, kernel, dims, &args, None, device, record_cmd, block_dim,
        );
    }
    let (contract, call) = binding::Contract::new(kernel, device, block_dim, &dims, &args)?;
    if record_cmd {
        return Ok(Some(Py::new(dim.py(), graph::Launch::new(contract, dims, args))?.into_any()));
    }
    if graph::active() {
        graph::record(Rc::new(contract), dims, call)?;
    } else {
        contract.run(&dims, &call.flat, &call.plan)?;
    }
    Ok(None)
}

fn execute(
    id: usize,
    selected: &Device,
    dims: &[usize],
    args: &[Bound<'_, PyAny>],
    plan: &binding::StoragePlan,
) -> PyResult<()> {
    let staged = plan.prepare(args)?;
    dispatch(id, selected, dims, staged.as_deref().unwrap_or(args), plan)
}

#[pyfunction(signature=(device=None))]
fn launch_count(device: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    Ok(open(&device_name(device)?)?.launches())
}

#[pymodule]
fn warp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    api::register(m)?;
    events::register(m)?;
    m.add_class::<spatial::HashGrid>()?;
    m.add_class::<spatial::NeighbourGrid>()?;
    m.add_function(wrap_pyfunction!(spatial::mesh_positions, m)?)?;
    m.add_class::<spatial::Mesh>()?;
    m.add_class::<spatial::Volume>()?;
    context::register(m)?;
    utils::register(m)?;
    trace::register(m)?;
    profile::register(m)?;
    let np = m.py().import("numpy")?;
    for name in ["float64", "float32", "int32", "uint32"] {
        m.add(name, np.getattr(name)?)?;
    }
    m.add_class::<Array>()?;
    m.add_class::<Kernel>()?;
    m.add_class::<DeviceInfo>()?;
    m.add_function(wrap_pyfunction!(init, m)?)?;
    m.add_function(wrap_pyfunction!(kernel, m)?)?;
    m.add_function(wrap_pyfunction!(launch, m)?)?;
    m.add_function(wrap_pyfunction!(launch_tiled, m)?)?;
    m.add_function(wrap_pyfunction!(get_device, m)?)?;
    m.add_function(wrap_pyfunction!(launch_count, m)?)?;
    m.add_function(wrap_pyfunction!(zeros, m)?)?;
    m.add_function(wrap_pyfunction!(zeros_like, m)?)?;
    graph::register(m)?;
    m.add_function(wrap_pyfunction!(empty, m)?)?;
    m.add_function(wrap_pyfunction!(empty_like, m)?)?;
    m.add("cpu_reference_sums", cfg!(cpu_reference_sums))?;
    m.add("from_numpy", m.getattr("array")?)?;
    Ok(())
}
