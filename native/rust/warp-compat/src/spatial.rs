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
