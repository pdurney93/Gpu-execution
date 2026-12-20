// SPDX-License-Identifier: AGPL-3.0-only
//! Contiguous leading-axis views. Keep a persistent, device-local binding
//! for unaligned offsets. Pull the selected interval before a command and
//! publish only its writable intervals. No host transfer on Vulkan.
use super::*;
use pyo3::types::{PySlice, PySliceMethods};

pub(super) struct Window {
    root: Array,
    start: usize,
}
#[derive(Clone, Copy)]
pub(super) struct Interval {
    owner: usize,
    start: usize,
    end: usize,
}
impl Interval {
    pub fn overlaps(&self, other: &Self) -> bool {
        self.owner == other.owner && self.start < other.end && other.start < self.end
    }
    pub fn identity(&self) -> (&'static str, usize, usize) {
        ("opaque-buffer", self.owner, self.start)
    }
}
impl Array {
    pub(super) fn interval(&self) -> Interval {
        let (root, start) = if let Some(view) = &self.window {
            (&view.root, view.start)
        } else {
            (self, 0)
        };
        Interval {
            owner: Rc::as_ptr(&root.storage) as usize,
            start,
            end: start + self.size(),
        }
    }
    pub(super) fn select(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        if matches!(&*self.data()?, Storage::Annotation) {
            return Err(value_error("cannot slice a type annotation"));
        }
        let length = self.dims[0] as isize;
        let (first, shape) = if let Ok(slice) = key.downcast::<PySlice>() {
            let range = slice.indices(length)?;
            if range.step != 1 {
                return Err(unsupported("only contiguous slices are implemented"));
            }
            let mut dims = self.dims.clone();
            dims[0] = range.slicelength;
            (range.start as usize, dims)
        } else {
            let i = key.extract::<isize>()?;
            let i = if i < 0 { i + length } else { i };
            if i < 0 || i >= length {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "row index out of bounds",
                ));
            }
            if self.dims.len() == 1 {
                return Err(unsupported(
                    "host scalar indexing is unavailable, use numpy() for readback",
                ));
            }
            (i as usize, self.dims[1..].to_vec())
        };
        let offset = first * self.dims[1..].iter().product::<usize>();
        let (parent, base) = if let Some(view) = &self.window {
            (&view.root, view.start)
        } else {
            (self, 0)
        };
        let mut root = parent.reshaped(parent.dims.clone())?;
        root.dtype_name = self.dtype_name.clone();
        let mut result = Self::allocate(
            key.py(),
            shape,
            self.dtype_name.clone(),
            self.target.clone(),
            None,
            false,
        )?;
        result.window = Some(Rc::new(Window {
            root,
            start: base + offset,
        }));
        Ok(result)
    }
}
impl Window {
    pub fn numpy<'py>(&self, py: Python<'py>, child: &Array) -> PyResult<Bound<'py, PyAny>> {
        let lanes = width(&child.dtype_name);
        let start = self.start * lanes;
        let end = start + child.size() * lanes;
        let sl = PySlice::new(py, start as isize, end as isize, 1);
        self.root
            .numpy(py)?
            .call_method0("ravel")?
            .call_method1("view", (base(&child.dtype_name),))?
            .get_item(sl)?
            .call_method1("reshape", (child.numpy_shape(py)?,))
    }
    pub fn transfer(&self, py: Python<'_>, child: &Array, store: bool) -> PyResult<()> {
        self.root.import_view(py)?;
        let lanes = width(&child.dtype_name);
        let n = child.size() * lanes;
        let offset = self.start * lanes;
        {
            let mut root = self.root.data_mut()?;
            let mut scratch = child.data_mut()?;
            macro_rules! copy {
                ($r:ident,$s:ident) => {{
                    if store {
                        $r.copy_from($s, offset, 0, n)
                    } else {
                        $s.copy_from($r, 0, offset, n)
                    }
                }};
            }
            match (&mut *root, &mut *scratch) {
                (Storage::F64(r), Storage::F64(s)) => copy!(r, s),
                (Storage::F32(r), Storage::F32(s)) => copy!(r, s),
                (Storage::I32(r), Storage::I32(s)) => copy!(r, s),
                (Storage::I64(r), Storage::I64(s)) => copy!(r, s),
                (Storage::U32(r), Storage::U32(s)) => copy!(r, s),
                (Storage::U16(r), Storage::U16(s)) => copy!(r, s),
                (Storage::U8(r), Storage::U8(s)) => copy!(r, s),
                _ => return Err(value_error("window storage type mismatch")),
            }
            .map_err(value_error)?;
        }
        if store {
            self.root.export_view(py)?;
        }
        Ok(())
    }
    pub fn retyped(&self, ty: &str) -> PyResult<Rc<Self>> {
        let mut root = self.root.reshaped(self.root.dims.clone())?;
        root.dtype_name = ty.to_owned();
        Ok(Rc::new(Self {
            root,
            start: self.start,
        }))
    }
}
