// SPDX-License-Identifier: AGPL-3.0-only
use crate::{kernel, Buffer, Result};

#[kernel]
fn interpolate(
    i: usize,
    #[range_input(_point_len)] points: &[f32],
    #[range_input(_index_len)] indices: &[i32],
    #[range_input(_count)] faces: &[i32],
    #[range_input(_uv_len)] uv: &[f32],
    output: &mut [f32],
    _point_len: i32, _index_len: i32, _count: i32, _uv_len: i32,
) {
    let j = i / 3usize;
    let axis = i % 3usize;
    let tri = (faces[j] as usize) * 3usize;
    let a = (indices[tri] as usize) * 3usize + axis;
    let b = (indices[tri + 1usize] as usize) * 3usize + axis;
    let c = (indices[tri + 2usize] as usize) * 3usize + axis;
    let u = uv[j * 2usize];
    let v = uv[j * 2usize + 1usize];
    output[i] = points[a] * u + points[b] * v + points[c] * (1.0f32 - u - v);
}

/// Evaluate interleaved xyz for face IDs and (u,v) pairs. Validate both
/// indirect reads before dispatch. The device caches bounds by buffer version.
pub fn mesh_positions(
    points: &Buffer<f32>, indices: &Buffer<i32>, faces: &Buffer<i32>,
    uv: &Buffer<f32>, output: &mut Buffer<f32>,
) -> Result<()> {
    let d = points.device();
    d.require(false, 5)?;
    let n = faces.len();
    if !points.len().is_multiple_of(3) || !indices.len().is_multiple_of(3)
        || points.len() > i32::MAX as usize || indices.len() > i32::MAX as usize
        || n > i32::MAX as usize / 3
    {
        return Err("expected int32-addressable xyz and triangle triples".into());
    }
    indices.check(d, 0, false, "indices")?;
    faces.check(d, n, true, "faces")?;
    uv.check(d, 2 * n, true, "barycentric coordinates")?;
    output.check(d, 3 * n, true, "mesh positions")?;
    if n == 0 { return Ok(()); }
    if indices.is_empty() || points.is_empty() {
        return Err("cannot query an empty mesh".into());
    }
    indices.validate_indices(d, indices.len(), points.len() / 3, false)?;
    faces.validate_indices(d, n, indices.len() / 3, false)?;
    interpolate(d, 3 * n, points, indices, faces, uv, output,
        points.len() as i32, indices.len() as i32, n as i32, uv.len() as i32)
}
