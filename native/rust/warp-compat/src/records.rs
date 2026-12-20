// SPDX-License-Identifier: AGPL-3.0-only
//! Snapshot simple numerical records at upload. Keep the columns private.
//! No Python objects or foreign struct layouts are interpreted by shaders.
use super::*;
use pyo3::types::{PyDict, PyList};

pub(super) struct Columns {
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
            host_view: Default::default(),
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
