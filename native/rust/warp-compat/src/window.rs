// SPDX-License-Identifier: AGPL-3.0-only
//! Shared rectangular slices and permutations. The root stays authoritative.
//! Synchronize a packed device-local window at command boundaries only.
use super::*;
use pyo3::types::{PySlice, PySliceMethods};

pub(super) struct Window {
    root: Array,
    // Keep allocation-relative byte intervals across lane packing and
    // reinterpretation. Strides remain in the current view's records.
    start: usize,
    steps: Option<Vec<usize>>,
    span: usize,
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
fn dense(dims: &[usize]) -> Vec<usize> {
    let mut steps = vec![1; dims.len()];
    for i in (1..dims.len()).rev() {
        steps[i - 1] = dims[i].saturating_mul(steps[i]);
    }
    steps
}
impl Array {
    pub(super) fn allocation_root(&self) -> PyResult<Option<Self>> {
        self.window
            .as_ref()
            .map(|v| v.root.reshaped(v.root.dims.clone()))
            .transpose()
    }
    pub(super) fn host_mirror(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        let root = self.window.as_ref().map_or(self, |view| &view.root);
        root.host_view.get(py)
    }
    pub(super) fn interval(&self) -> Interval {
        let (root, start, span) = if let Some(view) = &self.window {
            (&view.root, view.start, view.span)
        } else {
            // Opaque records have no reinterpretation or slicing API.
            let bytes = element_bytes(&self.dtype_name).unwrap_or(1);
            (self, 0, self.size().saturating_mul(bytes))
        };
        Interval {
            owner: Rc::as_ptr(&root.storage) as usize,
            start,
            end: start + span,
        }
    }
    pub(super) fn contained_offset(&self, writer: &Self) -> Option<usize> {
        let outer = self.interval();
        let inner = writer.interval();
        if outer.owner != inner.owner || outer.start > inner.start || inner.end > outer.end
            || self.dtype_name != writer.dtype_name
            || self.steps() != dense(&self.dims) || writer.steps() != dense(&writer.dims)
        {
            return None;
        }
        let scalar = element_bytes(base(&self.dtype_name)).ok()?;
        let delta = inner.start - outer.start;
        delta.is_multiple_of(scalar).then_some(delta / scalar)
    }
    pub(super) fn steps(&self) -> Vec<usize> {
        if let Some(view) = &self.window {
            if let Some(steps) = &view.steps {
                return steps.clone();
            }
        }
        dense(&self.dims)
    }
    fn root_with_scalar_type(&self, name: &str) -> PyResult<Self> {
        let mut root = self.reshaped(self.dims.clone())?;
        let bytes = self
            .size()
            .checked_mul(element_bytes(&self.dtype_name)?)
            .ok_or_else(too_large)?;
        let scalar = element_bytes(base(name))?;
        if !bytes.is_multiple_of(scalar) {
            return Err(value_error(
                "allocation cannot be reinterpreted at the requested scalar size",
            ));
        }
        root.dtype_name = base(name).to_owned();
        root.dims = vec![bytes / scalar];
        array_size(&root.dims)?;
        Ok(root)
    }
    fn rectangle(
        &self,
        py: Python<'_>,
        shape: Vec<usize>,
        steps: Vec<usize>,
        offset: usize,
    ) -> PyResult<Self> {
        if matches!(&*self.data()?, Storage::Records(_)) {
            return Err(unsupported("record arrays do not support views"));
        }
        if matches!(&*self.data()?, Storage::Annotation) {
            return Err(value_error("a type annotation has no view"));
        }
        let (parent, base) = if let Some(view) = &self.window {
            (&view.root, view.start)
        } else {
            (self, 0)
        };
        let root = parent.root_with_scalar_type(&self.dtype_name)?;
        let capacity = root
            .size()
            .checked_mul(element_bytes(&root.dtype_name)?)
            .ok_or_else(too_large)?;
        let bytes = element_bytes(&self.dtype_name)?;
        let delta = offset.checked_mul(bytes).ok_or_else(too_large)?;
        let mut start = base.checked_add(delta).ok_or_else(too_large)?;
        let mut span = 0usize;
        if shape.contains(&0) {
            start = start.min(capacity);
        } else {
            span = 1;
            for (&dim, &step) in shape.iter().zip(&steps) {
                let delta = (dim - 1).checked_mul(step).ok_or_else(too_large)?;
                span = span.checked_add(delta).ok_or_else(too_large)?;
            }
            span = span.checked_mul(bytes).ok_or_else(too_large)?;
            if start > capacity || span > capacity - start {
                return Err(value_error("view exceeds allocation"));
            }
        }
        let steps = if steps == dense(&shape) {
            None
        } else {
            Some(steps)
        };
        let mut result = Self::allocate(
            py,
            shape,
            self.dtype_name.clone(),
            self.target.clone(),
            None,
            false,
        )?;
        result.window = Some(Rc::new(Window {
            root,
            start,
            steps,
            span,
        }));
        Ok(result)
    }
    pub(super) fn permuted(&self, py: Python<'_>, axes: Option<Vec<usize>>) -> PyResult<Self> {
        let n = self.dims.len();
        if n == 1 {
            return self.reshaped(self.dims.clone());
        }
        let order = axes.unwrap_or((0..n).rev().collect());
        let mut valid = order.clone();
        valid.sort_unstable();
        if valid.iter().copied().ne(0..n) {
            return Err(value_error("transpose axes must permute all dimensions"));
        }
        let prior = self.steps();
        let mut shape = Vec::new();
        let mut steps = Vec::new();
        for axis in order {
            shape.push(self.dims[axis]);
            steps.push(prior[axis]);
        }
        self.rectangle(py, shape, steps, 0)
    }
    pub(super) fn select(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        let axes = if let Ok(tuple) = key.cast::<PyTuple>() {
            tuple.iter().collect::<Vec<_>>()
        } else {
            vec![key.clone()]
        };
        if axes.len() > self.dims.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err("too many indices"));
        }
        let strides = self.steps();
        let mut offset = 0usize;
        let mut shape = vec![];
        let mut steps = vec![];
        for (axis, (&dim, &stride)) in self.dims.iter().zip(&strides).enumerate() {
            let Some(part) = axes.get(axis) else {
                shape.push(dim);
                steps.push(stride);
                continue;
            };
            let Ok(length) = isize::try_from(dim) else {
                return Err(too_large());
            };
            let first = if let Ok(slice) = part.cast::<PySlice>() {
                let range = slice.indices(length)?;
                if range.step <= 0 {
                    return Err(unsupported("only positive slice steps are implemented"));
                }
                shape.push(range.slicelength);
                steps.push(
                    stride
                        .checked_mul(range.step as usize)
                        .ok_or_else(too_large)?,
                );
                range.start as usize
            } else {
                let i = part.extract::<isize>()?;
                let i = if i < 0 { i + length } else { i };
                if i < 0 || i >= length {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "index outside axis {axis}"
                    )));
                }
                i as usize
            };
            let delta = first.checked_mul(stride).ok_or_else(too_large)?;
            offset = offset.checked_add(delta).ok_or_else(too_large)?;
        }
        if shape.is_empty() {
            return Err(unsupported(
                "host scalar indexing is unavailable, use numpy() for readback",
            ));
        }
        self.rectangle(key.py(), shape, steps, offset)
    }
}
impl Window {
    pub fn contiguous(&self) -> bool {
        self.steps.is_none()
    }
    pub fn numpy<'py>(&self, py: Python<'py>, child: &Array) -> PyResult<Bound<'py, PyAny>> {
        let bytes = element_bytes(&child.dtype_name)?;
        let mut strides = Vec::new();
        for step in child.steps() {
            strides.push(step.checked_mul(bytes).ok_or_else(too_large)?);
        }
        if width(&child.dtype_name) > 1 {
            strides.push(bytes / width(&child.dtype_name));
        }
        let root = self.root.numpy(py)?.call_method0("ravel")?;
        let offset = self.start;
        py.import("numpy")?.getattr("ndarray")?.call1((
            child.numpy_shape(py)?,
            base(&child.dtype_name),
            root,
            offset,
            PyTuple::new(py, strides)?,
        ))
    }
    pub fn transfer(&self, py: Python<'_>, child: &Array, store: bool) -> PyResult<()> {
        self.root.import_view(py)?;
        let lanes = width(&child.dtype_name);
        let n = child.size().checked_mul(lanes).ok_or_else(too_large)?;
        if n == 0 {
            return Ok(());
        }
        let scalar = element_bytes(base(&child.dtype_name))?;
        if !self.start.is_multiple_of(scalar) {
            return Err(value_error("misaligned view offset"));
        }
        let offset = self.start / scalar;
        let layout = if let Some(steps) = &self.steps {
            Some(
                gpu_execution::StridedLayout::at_scalar_offset(&child.dims, steps, offset, lanes)
                    .map_err(value_error)?,
            )
        } else {
            None
        };
        {
            let mut root = self.root.data_mut()?;
            let mut scratch = child.data_mut()?;
            macro_rules! copy {
                ($r:ident,$s:ident) => {{
                    if let Some(plan) = layout {
                        if store {
                            $r.copy_strided($s, plan, true)
                        } else {
                            $s.copy_strided($r, plan, false)
                        }
                    } else if store {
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
                (Storage::U64(r), Storage::U64(s)) => copy!(r, s),
                (Storage::U32(r), Storage::U32(s)) => copy!(r, s),
                (Storage::I16(r), Storage::I16(s)) => copy!(r, s),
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
        let root = self.root.root_with_scalar_type(ty)?;
        if !self.start.is_multiple_of(element_bytes(base(ty))?) {
            return Err(value_error("misaligned view offset"));
        }
        Ok(Rc::new(Self {
            root,
            start: self.start,
            steps: self.steps.clone(),
            span: self.span,
        }))
    }
}
