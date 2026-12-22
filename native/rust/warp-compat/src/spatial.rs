// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use gpu_execution::{resident::Resident, warp_spatial::Resource};

enum Geometry {
    Cpu(Resource),
    Device(Resident),
}
impl Geometry {
    fn id(&self) -> u64 {
        match self {
            Self::Cpu(r) => r.id(),
            Self::Device(r) => r.id(),
        }
    }
}

fn validate_points(py: Python<'_>, points: &Array) -> PyResult<()> {
    if points.dims.len() != 1
        || base(&points.dtype_name) != "float32"
        || width(&points.dtype_name) != 3
    {
        return Err(value_error("expected vec3f positions"));
    }
    check_device(&points.target)?;
    points.prepare(py)
}

fn positions(py: Python<'_>, points: &Array) -> PyResult<Vec<f32>> {
    check_device("cpu")?;
    if points.target != "cpu"
        || points.dims.len() != 1
        || base(&points.dtype_name) != "float32"
        || width(&points.dtype_name) != 3
    {
        return Err(value_error("expected a 1D CPU vec3f array"));
    }
    points.prepare(py)?;
    typed(&points.snapshot(py)?)
}

#[pyclass(unsendable, module = "warp")]
pub(super) struct HashGrid {
    dims: [i32; 3],
    target: String,
    resource: Option<Geometry>,
}

#[pymethods]
impl HashGrid {
    #[new]
    #[pyo3(signature = (dim_x, dim_y, dim_z, device=None))]
    fn new(
        dim_x: i32,
        dim_y: i32,
        dim_z: i32,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target = device_name(device)?;
        check_device(&target)?;
        if dim_x.min(dim_y).min(dim_z) <= 0 {
            return Err(value_error("HashGrid requires positive dimensions"));
        }
        Ok(Self {
            target,
            dims: [dim_x, dim_y, dim_z],
            resource: None,
        })
    }

    fn build(&mut self, py: Python<'_>, points: &Array, radius: f32) -> PyResult<()> {
        graph::outside("HashGrid build")?;
        if points.target != self.target {
            return Err(value_error("foreign grid positions"));
        }
        self.resource = Some(if self.target == "cpu" {
            Geometry::Cpu(
                Resource::grid(self.dims, &positions(py, points)?, radius).map_err(value_error)?,
            )
        } else {
            validate_points(py, points)?;
            let storage = points.data()?;
            let Storage::F32(xyz) = &*storage else {
                return Err(value_error("expected vec3f"));
            };
            Geometry::Device(Resident::grid(xyz, self.dims, radius).map_err(value_error)?)
        });
        Ok(())
    }

    #[getter]
    fn id(&self) -> PyResult<u64> {
        self.resource
            .as_ref()
            .map(Geometry::id)
            .ok_or_else(|| value_error("build HashGrid first"))
    }
}

/// Immutable snapshot on the source device.
#[pyclass(unsendable, module = "warp")]
pub(super) struct Mesh {
    resource: Geometry,
}

#[pymethods]
impl Mesh {
    #[new]
    fn new(py: Python<'_>, points: &Array, indices: &Array) -> PyResult<Self> {
        graph::outside("Mesh build")?;
        if indices.target != points.target
            || indices.dims.len() != 1
            || indices.dtype_name != "int32"
        {
            return Err(value_error("expected same-device 1D int32 indices"));
        }
        indices.prepare(py)?;
        if points.target != "cpu" {
            validate_points(py, points)?;
            let vertices = points.data()?;
            let faces = indices.data()?;
            let (Storage::F32(xyz), Storage::I32(tri)) = (&*vertices, &*faces) else {
                return Err(value_error("expected vec3f vertices and int32 indices"));
            };
            let mesh = Resident::mesh(xyz, tri).map_err(value_error)?;
            return Ok(Self {
                resource: Geometry::Device(mesh),
            });
        }
        let data = positions(py, points)?;
        let faces = typed::<i32>(&indices.snapshot(py)?)?;
        let resource = Resource::mesh(&data, &faces).map_err(value_error)?;
        Ok(Self {
            resource: Geometry::Cpu(resource),
        })
    }

    #[getter]
    fn id(&self) -> u64 {
        self.resource.id()
    }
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
        if points.dims.len() != 1
            || width(&points.dtype_name) != 3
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
        Ok(Self {
            grid,
            target: points.target.clone(),
        })
    }

    fn nearest(&self, py: Python<'_>) -> PyResult<Array> {
        graph::outside("NeighbourGrid search")?;
        let result = Array::allocate_storage(
            py,
            vec![self.grid.point_count()],
            "int32".into(),
            self.target.clone(),
            None,
            false,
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
    py: Python<'_>,
    points: &Array,
    indices: &Array,
    faces: &Array,
    uv: &Array,
) -> PyResult<Array> {
    graph::outside("mesh_positions")?;
    check_device(&points.target)?;
    for (array, kind, lanes) in [
        (points, "float32", 3),
        (indices, "int32", 1),
        (faces, "int32", 1),
        (uv, "float32", 2),
    ] {
        if array.target != points.target
            || array.dims.len() != 1
            || base(&array.dtype_name) != kind
            || width(&array.dtype_name) != lanes
        {
            return Err(value_error(
                "expected vec3f, int32, int32 and vec2f arrays on one device",
            ));
        }
        array.prepare(py)?;
    }
    let result = Array::allocate_storage(
        py,
        faces.dims.clone(),
        points.dtype_name.clone(),
        points.target.clone(),
        None,
        false,
    )?;
    {
        let p = points.data()?;
        let t = indices.data()?;
        let f = faces.data()?;
        let w = uv.data()?;
        let mut out = result.data_mut()?;
        let (Storage::F32(p), Storage::I32(t), Storage::I32(f), Storage::F32(w), Storage::F32(out)) =
            (&*p, &*t, &*f, &*w, &mut *out)
        else {
            return Err(value_error("incompatible mesh storage views"));
        };
        gpu_execution::mesh_positions(p, t, f, w, out).map_err(value_error)?;
    }
    Ok(result)
}

/// Single-grid NanoVDB float volumes, uncompressed or ZIP compressed.
#[pyclass(unsendable, module = "warp")]
pub(super) struct Volume {
    resource: Geometry,
}

fn decode_volume(py: Python<'_>, data: &[u8]) -> PyResult<Vec<u8>> {
    let invalid = || value_error("invalid or unsupported NanoVDB float grid");
    let word = |i: usize| -> PyResult<u32> {
        Ok(u32::from_le_bytes(
            data.get(i..i + 4).ok_or_else(invalid)?.try_into().unwrap(),
        ))
    };
    if !matches!(data.get(..8), Some(b"NanoVDB0" | b"NanoVDB2"))
        || word(8)? >> 21 != 32
        || word(12)? & 65535 != 1
        || word(20)? != 0
        || word(28)? != 0
    {
        return Err(invalid());
    }
    let size = word(16)? as usize;
    let offset = 192usize
        .checked_add(word(152)? as usize)
        .ok_or_else(invalid)?;
    let payload = data.get(offset..).ok_or_else(invalid)?;
    if size > (1 << 28) || payload.len() != word(24)? as usize {
        return Err(invalid());
    }
    let mut output = Vec::new();
    match word(12)? >> 16 {
        0 => output.extend_from_slice(payload),
        1 => {
            let zlib = py.import("zlib")?;
            let mut rest = payload;
            while !rest.is_empty() {
                let length =
                    u64::from_le_bytes(rest.get(..8).ok_or_else(invalid)?.try_into().unwrap());
                let len = usize::try_from(length).map_err(|_| invalid())?;
                rest = &rest[8..];
                let chunk = rest.get(..len).ok_or_else(invalid)?;
                let stream = zlib.call_method0("decompressobj")?;
                let bytes = stream.call_method1(
                    "decompress",
                    (
                        pyo3::types::PyBytes::new(py, chunk),
                        size - output.len() + 1,
                    ),
                )?;
                if !stream.getattr("eof")?.is_truthy()?
                    || stream.getattr("unused_data")?.is_truthy()?
                {
                    return Err(invalid());
                }
                output.extend_from_slice(bytes.cast::<pyo3::types::PyBytes>()?.as_bytes());
                if output.len() > size {
                    return Err(invalid());
                }
                rest = &rest[len..];
            }
        }
        _ => return Err(invalid()),
    }
    if output.len() != size {
        return Err(invalid());
    }
    Ok(output)
}

#[pymethods]
impl Volume {
    #[classattr]
    const LINEAR: i32 = 1;
    #[classattr]
    const CLOSEST: i32 = 0;

    #[staticmethod]
    #[pyo3(signature=(file_or_buffer, device=None))]
    fn load_from_nvdb(
        file_or_buffer: &Bound<'_, PyAny>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target = device_name(device)?;
        let data = if file_or_buffer.hasattr("read")? {
            file_or_buffer.call_method0("read")?
        } else {
            file_or_buffer.clone()
        };
        let bytes = data.cast::<pyo3::types::PyBytes>()?;
        let grid = decode_volume(data.py(), bytes.as_bytes())?;
        Ok(Self {
            resource: if target == "cpu" {
                Geometry::Cpu(Resource::volume(&grid).map_err(value_error)?)
            } else {
                Geometry::Device(Resident::volume(&open(&target)?, &grid).map_err(value_error)?)
            },
        })
    }

    #[getter]
    fn id(&self) -> u64 {
        self.resource.id()
    }
}
