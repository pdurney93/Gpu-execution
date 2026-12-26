// SPDX-License-Identifier: AGPL-3.0-only
//! Owned, device-resident positions and a stable cell index. Unlike the
//! checked interpreter's CPU cursors, these kernels need no pointer tokens.
use crate::{kernel, Buffer, GroupedRows, Result};
use std::sync::Arc;

#[kernel]
fn cell_keys(i: usize, xyz: &[f32], keys: &mut [i32], scale: f32, nx: i32, ny: i32, nz: i32) {
    let x = xyz[i * 3usize] * scale;
    let y = xyz[i * 3usize + 1usize] * scale;
    let z = xyz[i * 3usize + 2usize] * scale;
    // Limit cell roundoff. Invalid keys fail the grouping validation before
    // an index is published. A double-width cell leaves a half-cell margin.
    let mut key = nx - nx - 1i32;
    if x.abs() <= 1048576.0f32 && y.abs() <= 1048576.0f32 && z.abs() <= 1048576.0f32 {
        let cx = ((x.floor() as i32) % nx + nx) % nx;
        let cy = ((y.floor() as i32) % ny + ny) % ny;
        let cz = ((z.floor() as i32) % nz + nz) % nz;
        key = (cz * ny + cy) * nx + cx;
    }
    keys[i] = key;
}

#[kernel]
fn nearest_ids(
    i: usize,
    xyz: &[f32],
    keys: &[i32],
    #[range_input(_offset_count)] offsets: &[i32],
    members: &[i32],
    ids: &mut [i32],
    nx: i32,
    ny: i32,
    nz: i32,
    radius_sq: f32,
    _offset_count: i32,
) {
    let key = keys[i];
    let cx = key % nx;
    let cy = (key / nx) % ny;
    let cz = key / (nx * ny);
    let x = xyz[i * 3usize];
    let y = xyz[i * 3usize + 1usize];
    let z = xyz[i * 3usize + 2usize];
    let mut best = nx - nx - 1i32;
    let mut distance = radius_sq;
    for k in 0..27 {
        let a = (k as i32) % 3i32;
        let b = ((k as i32) / 3i32) % 3i32;
        let c = (k as i32) / 9i32;
        // For dimensions smaller than three, scan each wrapped bucket once.
        if a < nx && b < ny && c < nz {
            let col = (cx + nx - 1i32 + a) % nx;
            let row = (cy + ny - 1i32 + b) % ny;
            let layer = (cz + nz - 1i32 + c) % nz;
            let cell = ((layer * ny + row) * nx + col) as usize;
            let mut slot = offsets[cell];
            let end = offsets[cell + 1usize];
            while slot < end {
                let id = members[slot as usize];
                let j = id as usize;
                if j != i {
                    let dx = x - xyz[j * 3usize];
                    let dy = y - xyz[j * 3usize + 1usize];
                    let dz = z - xyz[j * 3usize + 2usize];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < distance || (d2 == distance && (best < 0i32 || id < best)) {
                        best = id;
                        distance = d2;
                    }
                }
                slot += 1i32;
            }
        }
    }
    ids[i] = best;
}

pub struct NeighbourGrid {
    xyz: Buffer<f32>,
    keys: Buffer<i32>,
    rows: Arc<GroupedRows>,
    dims: [i32; 3],
    radius: f32,
}

impl NeighbourGrid {
    /// Snapshot interleaved xyz triples on their original device. Grouping
    /// reads scalar status and scan totals, never the positions or member list.
    pub fn build(xyz: &Buffer<f32>, dims: [i32; 3], radius: f32) -> Result<Self> {
        let d = xyz.device();
        d.require(false, 5)?;
        let [nx, ny, nz] = dims;
        let cells = nx.checked_mul(ny).and_then(|xy| xy.checked_mul(nz));
        if dims.iter().any(|&n| n <= 0 || n > (i32::MAX - 1) / 2)
            || !matches!(cells, Some(1..=2147483646))
            || !xyz.len().is_multiple_of(3)
            || xyz.len() > i32::MAX as usize
            || radius <= 0.0
            || !(radius * radius).is_normal()
        {
            return Err("invalid grid dimensions, point count or radius".into());
        }
        let n = xyz.len() / 3;
        let mut points = d.empty::<f32>(xyz.len())?;
        points.copy_from(xyz, 0, 0, xyz.len())?;
        let mut keys = d.empty::<i32>(n)?;
        if n != 0 {
            cell_keys(d, n, &points, &mut keys, 0.5 / radius, nx, ny, nz)?;
        }
        let rows = keys.grouped_rows(None, n, cells.unwrap() as usize, false)?;
        Ok(Self {
            xyz: points,
            keys,
            rows,
            dims,
            radius,
        })
    }

    pub fn point_count(&self) -> usize {
        self.keys.len()
    }

    /// Inclusive radius, exclude self, break equal distances by original
    /// point ID. A missing neighbour is -1. No host readback during search.
    pub fn nearest(&self, ids: &mut Buffer<i32>) -> Result<()> {
        let d = self.xyz.device();
        let n = self.point_count();
        d.require(false, 5)?;
        ids.check(d, n, true, "nearest point IDs")?;
        if n == 0 {
            return Ok(());
        }
        let [nx, ny, nz] = self.dims;
        nearest_ids(
            d,
            n,
            &self.xyz,
            &self.keys,
            self.rows.offsets(),
            self.rows.members(),
            ids,
            nx,
            ny,
            nz,
            self.radius * self.radius,
            self.rows.offsets().len() as i32,
        )
    }
}

/// Warp uses a 2^20 cell origin and full cell width, whereas nearest()
/// uses a wider cell to protect its inclusive distance test from rounding.
#[kernel]
fn warp_keys(i: usize, xyz: &[f32], keys: &mut [i32], scale: f32, nx: i32, ny: i32, nz: i32) {
    let x = (xyz[i * 3usize] * scale).floor();
    let y = (xyz[i * 3usize + 1usize] * scale).floor();
    let z = (xyz[i * 3usize + 2usize] * scale).floor();
    let mut cell = nx - nx - 1i32;
    if x > -1048576.0f32
        && y > -1048576.0f32
        && z > -1048576.0f32
        && x < 1073741824.0f32
        && y < 1073741824.0f32
        && z < 1073741824.0f32
    {
        let cx = (x as i32 + 1048576i32) % nx;
        let cy = (y as i32 + 1048576i32) % ny;
        let cz = (z as i32 + 1048576i32) % nz;
        cell = (cz * ny + cy) * nx + cx;
    }
    keys[i] = cell;
}

pub(crate) fn warp_cells(
    xyz: &Buffer<f32>,
    dims: [i32; 3],
    width: f32,
) -> Result<Arc<GroupedRows>> {
    let [nx, ny, nz] = dims;
    let cells = nx
        .checked_mul(ny)
        .and_then(|xy| xy.checked_mul(nz))
        .unwrap_or(0);
    if !xyz.len().is_multiple_of(3)
        || xyz.len() > i32::MAX as usize
        || dims.iter().any(|&n| n <= 0)
        || !(1..=1073741824).contains(&cells)
        || !width.is_finite()
        || width <= 0.
        || !width.recip().is_finite()
    {
        return Err("invalid grid width, dimensions or point count".into());
    }
    let n = xyz.len() / 3;
    let device = xyz.device();
    let mut keys = device.empty::<i32>(n)?;
    if n > 0 {
        warp_keys(device, n, xyz, &mut keys, width.recip(), nx, ny, nz)?;
    }
    keys.grouped_rows(None, n, cells as usize, false)
}
