// SPDX-License-Identifier: AGPL-3.0-only
//! Inclined reconstruction on the unmodified native DEM. Axis 0 is x.
//! Storage is per coarse cell, relief remains in native raster order.
use crate::{land::Terrain, Field, Result};

fn limited(a: Option<f64>, b: Option<f64>, fallback: f64) -> f64 {
    match (a, b) {
        (Some(x), Some(y)) if x * y > 0. => x.abs().min(y.abs()).copysign(x),
        (Some(_), Some(_)) => 0.,
        (Some(x), None) | (None, Some(x)) => x,
        _ => fallback,
    }
}

pub struct Raster {
    /// Coarse rows, coarse columns, native pixels along one cell edge.
    pub shape: [usize; 3],
    pub elevation: Field,
    pub active: Vec<bool>,
    pub manning: Field,
    /// All x faces followed by all y faces. Interior, closed, outlet = 0, 1, 2.
    pub boundaries: [Vec<i64>; 2],
}
impl Terrain {
    pub fn from_dem(r: Raster, dx: f64, maximum_dt: f64, cfl: f64) -> Result<Self> {
        let [ny, nx, f] = r.shape;
        let n = nx.checked_mul(ny).ok_or("coarse shape overflow")?;
        let m = f.checked_mul(f).ok_or("factor overflow")?;
        let size = n.checked_mul(m).ok_or("DEM size overflow")?;
        ensure!(
            size > 0
                && size == r.elevation.len()
                && r.active.len() == n
                && r.manning.len() == n
                && r.boundaries[0].len() == n + ny
                && r.boundaries[1].len() == n + nx,
            "invalid DEM or face dimensions"
        );
        ensure!(
            dx > 0.
                && dx.is_finite()
                && maximum_dt > 0.
                && maximum_dt.is_finite()
                && cfl > 0.
                && cfl <= 0.4
                && r.elevation.iter().all(|v| v.is_finite())
                && r.manning.iter().all(|&v| v > 0. && v.is_finite()),
            "invalid terrain or routing controls"
        );
        let offset: Field = (0..f)
            .map(|j| (j as f64 + 0.5 - f as f64 / 2.) * dx / f as f64)
            .collect();
        let ss: f64 = offset.iter().map(|x| x * x).sum();
        let pixel = |i: usize, y: usize, x: usize| ((i / nx) * f + y) * nx * f + (i % nx) * f + x;
        let mut centre = vec![0.; n];
        let mut grad = vec![[0.; 2]; n];
        let mut noise = vec![1.0_f64; n];
        let mut sums = vec![[0.; 2]; f];
        for i in 0..n {
            sums.fill([0.; 2]);
            for y in 0..f {
                let mut row = 0.;
                for x in 0..f {
                    let z = r.elevation[pixel(i, y, x)];
                    row += z;
                    sums[x][0] += z;
                    noise[i] = noise[i].max(z.abs());
                }
                sums[y][1] = row;
                centre[i] += row;
            }
            centre[i] /= m as f64;
            if f > 1 && r.active[i] {
                for axis in 0..2 {
                    grad[i][axis] = sums
                        .iter()
                        .zip(&offset)
                        .map(|(a, &d)| a[axis] / f as f64 * d)
                        .sum::<f64>()
                        / ss;
                }
            }
        }
        // Replace the local tilt where one-sided or minmod slopes exist.
        let mut plane = vec![0.; size];
        let mut relief = vec![0.; size];
        let mut levels = vec![0.; size];
        let mut breaks = vec![0.; size];
        for i in 0..n {
            if r.active[i] {
                for (axis, (p, len, step)) in
                    [(i % nx, nx, 1), (i / nx, ny, nx)].into_iter().enumerate()
                {
                    let back =
                        (p > 0 && r.active[i - step]).then(|| (centre[i] - centre[i - step]) / dx);
                    let next = (p + 1 < len && r.active[i + step])
                        .then(|| (centre[i + step] - centre[i]) / dx);
                    grad[i][axis] = limited(back, next, grad[i][axis]);
                }
            }
            let z = &mut levels[i * m..(i + 1) * m];
            for y in 0..f {
                for x in 0..f {
                    let j = pixel(i, y, x);
                    plane[j] = centre[i] + grad[i][0] * offset[x] + grad[i][1] * offset[y];
                    let dz = r.elevation[j] - plane[j];
                    relief[j] = if dz.abs() <= 32. * f64::EPSILON * noise[i] {
                        0.
                    } else {
                        dz
                    };
                    z[y * f + x] = relief[j];
                }
            }
            z.sort_unstable_by(f64::total_cmp);
            let mut sum = 0.;
            for (j, &h) in z.iter().enumerate() {
                breaks[i * m + j] = (j as f64 * h - sum) / m as f64;
                sum += h;
            }
        }
        let mut lanes = Vec::with_capacity((2 * n + nx + ny) * f);
        for axis in 0..2 {
            let horizontal = axis == 0;
            let width = if horizontal { nx + 1 } else { nx };
            let stride = if horizontal { 1 } else { nx };
            let len = if horizontal { nx } else { ny };
            for (e, &code) in r.boundaries[axis].iter().enumerate() {
                let (y, x) = (e / width, e % width);
                let p = if horizontal { x } else { y };
                let a = y * nx + x;
                let left = if p == 0 { a } else { a - stride };
                let right = if p == len { left } else { a };
                ensure!(
                    match code {
                        0 => p > 0 && p < len && r.active[left] && r.active[right],
                        1 => true,
                        2 => (p == 0 || p == len) && r.active[left],
                        _ => false,
                    },
                    "invalid surface connectivity or boundary"
                );
                let s = if left == right {
                    -grad[left][axis]
                } else {
                    (centre[left] - centre[right]) / dx
                };
                let t = -0.5 * (grad[left][1 - axis] + grad[right][1 - axis]);
                let norm = s.hypot(t);
                let allowed = code == 0 || (code == 2 && (if p == 0 { s < 0. } else { s >= 0. }));
                let c = if allowed && norm > 0. {
                    s / norm.sqrt() / r.manning[left].max(r.manning[right])
                } else {
                    0.
                };
                for j in 0..f {
                    let edge = |i, v| {
                        if horizontal {
                            pixel(i, j, v)
                        } else {
                            pixel(i, v, j)
                        }
                    };
                    let l = edge(left, if p == 0 { 0 } else { f - 1 });
                    let h = edge(right, if p == len { f - 1 } else { 0 });
                    let (zl, zr) = (r.elevation[l], r.elevation[h]);
                    let sill = match (r.active[left], r.active[right]) {
                        (true, false) => zl,
                        (false, true) => zr,
                        _ => zl.max(zr),
                    };
                    lanes.push([c, sill, plane[if s >= 0. { l } else { h }]]);
                }
            }
        }
        let terrain = Self {
            nx,
            ny,
            factor: f,
            dx,
            maximum_dt,
            cfl,
            relief,
            levels,
            breaks,
            lanes,
        };
        terrain.validate()?;
        Ok(terrain)
    }
}
