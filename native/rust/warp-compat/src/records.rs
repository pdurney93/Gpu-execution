// SPDX-License-Identifier: AGPL-3.0-only
//! Snapshot simple numerical records at upload. Keep the columns private.
//! No Python objects or foreign struct layouts are interpreted by shaders.
use super::*;
use pyo3::types::{PyDict, PyList};

pub(super) struct Columns {
    value: Option<Py<PyAny>>,
    class: Py<PyAny>,
    fields: HashMap<String, Py<Array>>,
}

impl Array {
    pub(super) fn records(
        class: &Bound<'_, PyAny>,
        data: Option<&Bound<'_, PyAny>>,
        target: String,
    ) -> PyResult<Self> {
        let py = class.py();
        let name = class.getattr("__name__")?.extract::<String>()?;
        let mut columns = Columns {
            value: None,
            class: class.clone().unbind(),
            fields: HashMap::new(),
        };
        let mut count = 0;
        if let Some(rows) = data {
            graph::outside("record array upload")?;
            count = rows.len()?;
            array_size(&[count])?;
            let kinds = class.getattr("__warp_columns__")?;
            let types = kinds.cast::<PyDict>()?;
            if types.is_empty() || types.len() > 32 {
                return Err(unsupported("expected 1 to 32 numerical scalar fields"));
            }
            let mut items = Vec::new();
            items
                .try_reserve_exact(count)
                .map_err(|_| value_error("record count exceeds available memory"))?;
            for i in 0..count {
                let row = rows.get_item(i)?;
                if !row.get_type().is(class) {
                    return Err(value_error("mismatched Warp record type"));
                }
                items.push(row);
            }
            for (field, kind) in types.iter() {
                let key = field.extract::<String>()?;
                let dtype = kind.extract::<String>()?;
                let ty = match dtype.as_str() {
                    "float32" => "f32",
                    "float64" => "f64",
                    "int32" => "i32",
                    "uint32" => "u32",
                    "int16" => "i16",
                    "uint16" => "u16",
                    "uint8" => "u8",
                    _ => return Err(unsupported("unsupported record field dtype")),
                };
                let values = PyList::empty(py);
                for row in &items {
                    let value = row.getattr(key.as_str())?;
                    values.append(binding::scalar(ty, &value)?)?;
                }
                let column = Self::allocate(
                    py,
                    vec![count],
                    dtype,
                    target.clone(),
                    Some(values.as_any()),
                    true,
                )?;
                columns.fields.insert(key, Py::new(py, column)?);
            }
        }
        Ok(Self {
            gradient: None,
            retain_grad: false,
            host_view: Default::default(),
            revision: Default::default(),
            window: None,
            storage: Rc::new(RefCell::new(Storage::Records(columns))),
            dims: vec![count],
            dtype_name: format!("[{name}]"),
            target,
        })
    }
    pub(super) fn column<'py>(
        &self,
        py: Python<'py>,
        class: &str,
        key: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let data = self.data()?;
        let Storage::Records(columns) = &*data else {
            return Err(value_error("expected a Warp record array"));
        };
        if self.dtype_name != format!("[{class}]") || self.dims.len() != 1 {
            return Err(value_error("record array dtype or rank mismatch"));
        }
        let field = columns
            .fields
            .get(key)
            .ok_or_else(|| value_error("missing record array column"))?;
        Ok(field.bind(py).clone().into_any())
    }
    pub(super) fn record_dtype<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        if let Storage::Records(columns) = &*self.data()? {
            return Ok(Some(columns.class.bind(py).clone()));
        }
        Ok(None)
    }
}

// A one-element record containing device arrays is a descriptor, never
// shader-visible Python memory. Snapshot scalar fields at capture, retain
// array identities, and resolve reads at replay (after earlier writers).
pub(super) struct Transfer {
    kernel: Kernel,
    pub target: String,
    block: Option<usize>,
    dims: Vec<usize>,
    args: Vec<Py<PyAny>>,
    handle: Py<Array>,
    slot: usize,
    source: Option<usize>,
}
impl Transfer {
    pub fn new(
        kernel: &Kernel,
        (slot, source, class): (usize, Option<usize>, &str),
        dims: Vec<usize>,
        mut args: Vec<Bound<'_, PyAny>>,
        device: Option<&Bound<'_, PyAny>>,
        block: Option<usize>,
    ) -> PyResult<Self> {
        let arg = args
            .get(slot)
            .ok_or_else(|| value_error("missing record handle"))?;
        let py = arg.py();
        let handle = arg.extract::<Py<Array>>()?;
        let a = handle.bind(py).try_borrow()?;
        if a.dims != [1]
            || a.dtype_name != format!("[{class}]")
            || device.is_some() && device_name(device)? != a.target
        {
            return Err(value_error("record handle type, length or device mismatch"));
        }
        let target = a.target.clone();
        if let Some(src) = source {
            let record = args
                .get(src)
                .ok_or_else(|| value_error("missing descriptor"))?;
            if !a
                .record_dtype(py)?
                .is_some_and(|c| record.get_type().is(&c))
            {
                return Err(value_error("record handle source type mismatch"));
            }
            args[src] = py.import("copy")?.call_method1("copy", (record,))?;
            args.remove(slot);
        }
        drop(a);
        Ok(Self {
            kernel: kernel.clone(),
            target,
            block,
            dims,
            args: args.into_iter().map(Bound::unbind).collect(),
            handle,
            slot,
            source,
        })
    }
    pub fn run(&self, py: Python<'_>) -> PyResult<()> {
        let a = self.handle.bind(py).try_borrow()?;
        let mut args: Vec<_> = self.args.iter().map(|x| x.bind(py).clone()).collect();
        if self.source.is_none() {
            let data = a.data()?;
            let Storage::Records(columns) = &*data else {
                return Err(value_error("expected record handle"));
            };
            args[self.slot] = columns
                .value
                .as_ref()
                .ok_or_else(|| value_error("uninitialized record handle"))?
                .bind(py)
                .clone();
        }
        let device = self.target.as_str().into_pyobject(py)?;
        if let Some(source) = &self.kernel.generated {
            generated::launch(
                source,
                &self.kernel,
                self.dims.clone(),
                &args,
                None,
                Some(device.as_any()),
                false,
                self.block,
            )?;
        } else {
            let (contract, call) = binding::Contract::new(
                &self.kernel,
                Some(device.as_any()),
                self.block,
                &self.dims,
                &args,
            )?;
            contract.run(&self.dims, &call.flat, &call.plan)?;
        }
        if let Some(src) = self.source {
            if !self.dims.contains(&0) {
                let mut data = a.storage.try_borrow_mut().map_err(alias_error)?;
                let Storage::Records(columns) = &mut *data else {
                    return Err(value_error("expected record handle"));
                };
                columns.value = Some(self.args[src].clone_ref(py));
            }
        }
        Ok(())
    }
}

impl Array {
    pub(super) fn record_view(&self, py: Python<'_>, dtype: &Bound<'_, PyAny>) -> PyResult<Array> {
        let class = self
            .record_dtype(py)?
            .ok_or_else(|| value_error("expected record array"))?;
        if !class.is(dtype) || !class.hasattr("__warp_columns__")? {
            return Err(unsupported(
                "record views require the original numeric type",
            ));
        }
        Ok(Self {
            storage: self.storage.clone(),
            gradient: None,
            retain_grad: false,
            host_view: self.host_view.clone(),
            revision: self.revision.clone(),
            window: None,
            dims: self.dims.clone(),
            dtype_name: self.dtype_name.clone(),
            target: self.target.clone(),
        })
    }
    pub(super) fn like_records(&self, py: Python<'_>, target: String) -> PyResult<Self> {
        let data = self.data()?;
        let Storage::Records(cols) = &*data else {
            return Err(value_error("expected records"));
        };
        if cols.fields.is_empty() {
            return Err(unsupported("opaque record allocation"));
        }
        let mut fields = HashMap::new();
        for (name, field) in &cols.fields {
            let a = field.bind(py).try_borrow()?;
            let value = Self::allocate(
                py,
                a.dims.clone(),
                a.dtype_name.clone(),
                target.clone(),
                None,
                true,
            )?;
            fields.insert(name.clone(), Py::new(py, value)?);
        }
        let storage = Storage::Records(Columns {
            value: None,
            class: cols.class.clone_ref(py),
            fields,
        });
        Ok(Self {
            storage: Rc::new(RefCell::new(storage)),
            gradient: None,
            retain_grad: false,
            host_view: Default::default(),
            revision: Default::default(),
            window: None,
            dims: self.dims.clone(),
            dtype_name: self.dtype_name.clone(),
            target,
        })
    }
    pub(super) fn field_view(
        &self,
        py: Python<'_>,
        offset: usize,
        dtype: &str,
        dims: &[usize],
        strides: Option<&[usize]>,
    ) -> PyResult<Array> {
        let data = self.data()?;
        let Storage::Records(cols) = &*data else {
            return Err(value_error("expected records"));
        };
        let class = cols.class.bind(py);
        let stride = class.getattr("__warp_stride__")?.extract::<usize>()?;
        if dims != self.dims || strides != Some(&[stride][..]) {
            return Err(value_error("record views must select a full field"));
        }
        let layout = class.getattr("ctype")?;
        for (key, v) in &cols.fields {
            if layout
                .getattr(key.as_str())?
                .getattr("offset")?
                .extract::<usize>()?
                == offset
            {
                let a = v.bind(py).try_borrow()?;
                if a.dtype_name == dtype {
                    return a.reshaped(dims.to_vec());
                }
            }
        }
        Err(value_error("invalid field offset or type"))
    }
}
impl Columns {
    pub(super) fn clear(&self, py: Python<'_>) -> PyResult<()> {
        if self.fields.is_empty() {
            return Err(unsupported("opaque record clear"));
        }
        for column in self.fields.values() {
            column.bind(py).try_borrow_mut()?.zero_(py)?;
        }
        Ok(())
    }
}
