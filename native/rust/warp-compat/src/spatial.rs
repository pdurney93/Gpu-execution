// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use gpu_execution::warp_spatial::Resource;

fn positions(py: Python<'_>, points: &Array) -> PyResult<Vec<f32>> {
    check_device("cpu")?;
    if points.target != "cpu" || points.dims.len() != 1
        || base(&points.dtype_name) != "float32" || width(&points.dtype_name) != 3
    {
        return Err(value_error("expected a 1D CPU vec3f array"));
    }
    points.prepare(py)?;
    typed(&points.snapshot(py)?)
}

#[pyclass(unsendable, module = "warp")]
pub(super) struct HashGrid {
    dims: [i32; 3],
    resource: Option<Resource>,
}

#[pymethods]
impl HashGrid {
    #[new]
    #[pyo3(signature = (dim_x, dim_y, dim_z, device=None))]
    fn new(dim_x: i32, dim_y: i32, dim_z: i32, device: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if device_name(device)? != "cpu" || dim_x.min(dim_y).min(dim_z) <= 0 {
            return Err(value_error("HashGrid requires CPU and positive dimensions"));
        }
        Ok(Self { dims: [dim_x, dim_y, dim_z], resource: None })
    }

    fn build(&mut self, py: Python<'_>, points: &Array, radius: f32) -> PyResult<()> {
        let data = positions(py, points)?;
        self.resource = Some(Resource::grid(self.dims, &data, radius).map_err(value_error)?);
        Ok(())
    }

    #[getter]
    fn id(&self) -> PyResult<u64> {
        self.resource.as_ref().map(Resource::id).ok_or_else(|| value_error("build HashGrid first"))
    }
}

/// Immutable snapshot of CPU triangle geometry.
#[pyclass(unsendable, module = "warp")]
pub(super) struct Mesh {
    resource: Resource,
}

#[pymethods]
impl Mesh {
    #[new]
    fn new(py: Python<'_>, points: &Array, indices: &Array) -> PyResult<Self> {
        let data = positions(py, points)?;
        if indices.target != "cpu" || indices.dims.len() != 1 || indices.dtype_name != "int32" {
            return Err(value_error("expected a 1D CPU int32 index array"));
        }
        indices.prepare(py)?;
        let faces = typed::<i32>(&indices.snapshot(py)?)?;
        let resource = Resource::mesh(&data, &faces).map_err(value_error)?;
        Ok(Self { resource })
    }

    #[getter]
    fn id(&self) -> u64 { self.resource.id() }
}

/// Platform extension. Snapshot the points on their current device.
#[pyclass(unsendable, module = "warp")]
pub(super) struct NeighbourGrid {
    grid: gpu_execution::NeighbourGrid,
    target: String,
}

#[pymethods]
impl NeighbourGrid {
    #[new]
    fn new(py: Python<'_>, points: &Array, dims: [i32; 3], radius: f32) -> PyResult<Self> {
        graph::outside("NeighbourGrid build")?;
        check_device(&points.target)?;
        if points.dims.len() != 1 || width(&points.dtype_name) != 3
            || base(&points.dtype_name) != "float32"
        {
            return Err(value_error("expected a 1D vec3f point array"));
        }
        points.prepare(py)?;
        let storage = points.data()?;
        let Storage::F32(xyz) = &*storage else {
            return Err(value_error("expected float32 storage"));
        };
        let grid = gpu_execution::NeighbourGrid::build(xyz, dims, radius).map_err(value_error)?;
        Ok(Self { grid, target: points.target.clone() })
    }

    fn nearest(&self, py: Python<'_>) -> PyResult<Array> {
        graph::outside("NeighbourGrid search")?;
        let result = Array::allocate_storage(
            py, vec![self.grid.point_count()], "int32".into(), self.target.clone(), None, false,
        )?;
        {
            let mut storage = result.data_mut()?;
            let Storage::I32(ids) = &mut *storage else {
                return Err(value_error("expected int32 storage"));
            };
            self.grid.nearest(ids).map_err(value_error)?;
        }
        Ok(result)
    }
}

/// Evaluate one triangle position per face ID on the input device.
#[pyfunction]
pub(super) fn mesh_positions(
    py: Python<'_>, points: &Array, indices: &Array, faces: &Array, uv: &Array,
) -> PyResult<Array> {
    graph::outside("mesh_positions")?;
    check_device(&points.target)?;
    for (array, kind, lanes) in [
        (points, "float32", 3), (indices, "int32", 1),
        (faces, "int32", 1), (uv, "float32", 2),
    ] {
        if array.target != points.target || array.dims.len() != 1
            || base(&array.dtype_name) != kind || width(&array.dtype_name) != lanes
        {
            return Err(value_error("expected vec3f, int32, int32 and vec2f arrays on one device"));
        }
        array.prepare(py)?;
    }
    let result = Array::allocate_storage(
        py, faces.dims.clone(), points.dtype_name.clone(), points.target.clone(), None, false,
    )?;
    {
        let p = points.data()?;
        let t = indices.data()?;
        let f = faces.data()?;
        let w = uv.data()?;
        let mut out = result.data_mut()?;
        let (Storage::F32(p), Storage::I32(t), Storage::I32(f), Storage::F32(w), Storage::F32(out)) =
            (&*p, &*t, &*f, &*w, &mut *out) else {
                return Err(value_error("incompatible mesh storage views"));
            };
        gpu_execution::mesh_positions(p, t, f, w, out).map_err(value_error)?;
    }
    Ok(result)
}
