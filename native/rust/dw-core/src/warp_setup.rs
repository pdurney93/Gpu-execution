// SPDX-License-Identifier: AGPL-3.0-only
//! Populate Warp's host layouts without constructing a second solver.
//! Inputs use DIS order. No device pointers or caller buffers are retained.
use crate::{Field, Result};

fn cells(shape: &[usize]) -> Result<usize> {
    let n = shape
        .iter()
        .try_fold(1_usize, |n, &m| n.checked_mul(m))
        .unwrap_or(0);
    ensure!(n > 0 && n <= i32::MAX as usize, "invalid Warp grid size");
    Ok(n)
}

pub struct Planar<'a> {
    pub shape: [usize; 2],
    pub t: &'a [f64],
    pub active: &'a [i32],
    pub fixed: &'a [i32],
    pub ghb: Option<(&'a [i32], &'a [f64])>,
    pub storage: Option<&'a [f64]>,
}

pub struct Coarse {
    pub fields: [Field; 4],
    pub masks: [Vec<i32>; 3],
    pub storage: Option<Field>,
}

impl Planar<'_> {
    fn check(&self) -> Result<usize> {
        let n = cells(&self.shape)?;
        ensure!(
            self.t.len() == n
                && self.active.len() == n
                && self.fixed.len() == n
                && self.ghb.is_none_or(|(m, f)| m.len() == n && f.len() == n)
                && self.storage.is_none_or(|s| s.len() == n),
            "incorrect planar field length"
        );
        Ok(n)
    }

    /// Preserve the host summation order (east, west, south, north, GHB, storage).
    pub fn diagonal(&self) -> Result<Field> {
        let n = self.check()?;
        let nx = self.shape[1];
        let mut inv = vec![1.; n];
        for (i, out) in inv.iter_mut().enumerate() {
            if self.active[i] == 0 || self.fixed[i] != 0 {
                continue;
            }
            let t = self.t[i];
            let mut sum = 0.;
            if t.is_finite() && t > 0. {
                let mut add = |j: usize| {
                    let u = self.t[j];
                    if self.active[j] != 0 && u.is_finite() && u > 0. {
                        sum += 2. * t * u / (t + u);
                    }
                };
                if i % nx + 1 < nx {
                    add(i + 1);
                }
                if i % nx > 0 {
                    add(i - 1);
                }
                if i + nx < n {
                    add(i + nx);
                }
                if i >= nx {
                    add(i - nx);
                }
                if let Some((mask, f)) = self.ghb {
                    if mask[i] != 0 && f[i].is_finite() && f[i] > 0. {
                        sum += t * f[i];
                    }
                }
            }
            if let Some(s) = self.storage {
                if s[i].is_finite() && s[i] > 0. {
                    sum += s[i];
                }
            }
            if sum > 0. && sum.is_finite() {
                *out = 1. / sum;
            }
        }
        Ok(inv)
    }

    /// Valid edge cells count towards recharge; only positive active T enters
    /// the harmonic mean. Coarse Dirichlet and GHB heads are correction values.
    pub fn coarse(&self, recharge: &[f64], width: Option<&[f64]>) -> Result<Coarse> {
        let n = self.check()?;
        ensure!(
            recharge.len() == n
                && width.is_none_or(|w| w.len() == n)
                && width.is_some() == self.ghb.is_some(),
            "incorrect coarse input"
        );
        let [ny, nx] = self.shape;
        let cx = nx.div_ceil(2);
        let count = cx * ny.div_ceil(2);
        let mut c = Coarse {
            fields: std::array::from_fn(|_| vec![0.; count]),
            masks: std::array::from_fn(|_| vec![0; count]),
            storage: self.storage.map(|_| vec![0.; count]),
        };
        for j in 0..count {
            let x = 2 * (j % cx);
            let y = 2 * (j / cx);
            let (mut a, mut valid, mut nt, mut ng, mut nf) = (0, 0, 0, 0, 0);
            // NumPy reduces each contiguous pair, then combines the two
            // rows. With one coarse column all four values are contiguous.
            // The order matters for nearly cancelling signed cell sources.
            let mut sums = [[0.; 5]; 2];
            let mut fixed = false;
            for r in y..ny.min(y + 2) {
                let [it, q, w, f, s] = &mut sums[usize::from(cx > 1 && r != y)];
                for col in x..nx.min(x + 2) {
                    let i = r * nx + col;
                    valid += 1;
                    a += i32::from(self.active[i] != 0);
                    fixed |= self.fixed[i] != 0;
                    *q += recharge[i];
                    if self.active[i] != 0 && self.t[i].is_finite() && self.t[i] > 0. {
                        *it += 1. / self.t[i];
                        nt += 1;
                    }
                    if let (Some((mask, factor)), Some(width)) = (self.ghb, width) {
                        if mask[i] != 0 {
                            *w += width[i];
                            ng += 1;
                            if factor[i] > 0. && factor[i].is_finite() {
                                *f += factor[i];
                                nf += 1;
                            }
                        }
                    }
                    if let Some(sd) = self.storage {
                        *s += sd[i];
                    }
                }
            }
            if 2 * a < valid {
                continue;
            }
            let [it, q, w, f, s] = std::array::from_fn(|k| sums[0][k] + sums[1][k]);
            c.masks[0][j] = 1;
            c.masks[1][j] = i32::from(fixed);
            if it > 0. {
                c.fields[0][j] = f64::from(nt) / it;
            }
            c.fields[1][j] = q / f64::from(valid);
            if !fixed {
                if ng > 0 {
                    c.masks[2][j] = 1;
                    c.fields[2][j] = w / f64::from(ng);
                    if nf > 0 {
                        c.fields[3][j] = f / f64::from(nf);
                    }
                }
                if let Some(sd) = &mut c.storage {
                    sd[j] = s;
                }
            }
        }
        Ok(c)
    }
}

fn neighbours([nz, ny, nx]: [usize; 3], i: usize) -> [Option<usize>; 3] {
    [
        (i % nx + 1 < nx).then_some(i + 1),
        (i / nx % ny + 1 < ny).then_some(i + nx),
        (i / (nx * ny) + 1 < nz).then_some(i + nx * ny),
    ]
}

/// Dense NPF arrays use -1 for a missing face. Long vertical links are
/// filled separately from the already checked pass-through table.
pub fn links(shape: [usize; 3], active: &[i32]) -> Result<[Vec<i32>; 2]> {
    let n = cells(&shape)?;
    ensure!(active.len() == n, "incorrect activity length");
    let (mut left, mut right) = (vec![-1; 3 * n], vec![-1; 3 * n]);
    for i in 0..n {
        if active[i] == 0 {
            continue;
        }
        for (axis, next) in neighbours(shape, i).into_iter().enumerate() {
            if let Some(j) = next.filter(|&j| active[j] != 0) {
                right[3 * i + axis] = j as i32;
                left[3 * j + axis] = i as i32;
            }
        }
    }
    Ok([left, right])
}

pub struct Packed {
    pub adjacency: Vec<i32>,
    pub colours: [Vec<i32>; 2],
    pub coarse_rows: Vec<i32>,
    pub parent: Vec<i32>,
}

/// Missing packed neighbours must point at the current row for race-free
/// red/black smoothing. Compact parent IDs follow increasing DIS index.
pub fn packed(shape: [usize; 3], rows: &[i32], slots: &[i32], coarsen: bool) -> Result<Packed> {
    let n = cells(&shape)?;
    let [nz, ny, nx] = shape;
    ensure!(slots.len() == n && rows.len() <= n, "incorrect slot count");
    let axes = if nz == 1 { 2 } else { 3 };
    let mut p = Packed {
        adjacency: Vec::with_capacity(rows.len() * axes * 2),
        colours: [vec![], vec![]],
        coarse_rows: vec![],
        parent: vec![],
    };
    let coarse = shape.map(|m| m.div_ceil(2));
    let mut map = if coarsen {
        vec![-1; cells(&coarse)?]
    } else {
        vec![]
    };
    for (k, &row) in rows.iter().enumerate() {
        let i = row as usize;
        ensure!(i < n && slots[i] == k as i32, "invalid packed row");
        p.adjacency.extend(std::iter::repeat_n(k as i32, axes * 2));
        let (x, y, z) = (i % nx, i / nx % ny, i / (nx * ny));
        p.colours[(x + y + z) & 1].push(k as i32);
        if coarsen {
            let j = crate::linear::parent_cell(i, nx, ny, coarse[2], coarse[1]);
            map[j] = 0;
            p.parent.push(j as i32);
        }
    }
    for (k, &row) in rows.iter().enumerate() {
        for (a, next) in neighbours(shape, row as usize).into_iter().enumerate() {
            if let Some(j) = next.filter(|&j| slots[j] >= 0) {
                let other = slots[j] as usize;
                ensure!(
                    other < rows.len() && rows[other] as usize == j,
                    "invalid packed slot"
                );
                p.adjacency[2 * axes * k + a] = other as i32;
                p.adjacency[2 * axes * other + axes + a] = k as i32;
            }
        }
    }
    for (j, slot) in map.iter_mut().enumerate() {
        if *slot >= 0 {
            *slot = p.coarse_rows.len() as i32;
            p.coarse_rows.push(j as i32);
        }
    }
    for j in &mut p.parent {
        *j = map[*j as usize];
    }
    Ok(p)
}

/// Saturated reciprocal faces for a layered DIS grid. Return None for
/// exponents that require the existing extended-precision reference path.
/// The order and endpoints of long vertical connections follow DIS order.
pub fn layered(
    shape: [usize; 3],
    active: &[i32],
    height: &[f64],
    fields: [&[f64]; 3],
    dx: &[f64],
    dy: &[f64],
    links: [&[i64]; 2],
) -> Result<Option<[Field; 6]>> {
    let n = cells(&shape)?;
    let [_, ny, nx] = shape;
    ensure!(
        active.len() == n
            && height.len() == n
            && dx.len() == nx
            && dy.len() == ny
            && fields.iter().all(|v| v.len() == n)
            && links[0].len() == links[1].len(),
        "incorrect layered input"
    );
    // With this bound both half-resistances, their reciprocals and the
    // face area stay normal in binary64 even at opposite ends of the range.
    let safe = |&v: &f64| (1.0e-55..=1.0e55).contains(&v);
    if !height.iter().chain(dx).chain(dy).all(safe) {
        return Ok(None);
    }
    for v in fields {
        for (i, &k) in v.iter().enumerate() {
            ensure!(
                k.is_finite() && (active[i] == 0 || k > 0.),
                "Positive finite active Cartesian conductivity required"
            );
            if active[i] != 0 && !safe(&k) {
                return Ok(None);
            }
        }
    }
    let mut faces: [Field; 6] = std::array::from_fn(|_| vec![0.; n]);
    let mut connect = |i: usize, j: usize, d: usize| {
        let half = |p: usize| {
            crate::flow::half_resistance(d, dx[p % nx], dy[p / nx % ny], height[p], fields[d][p])
        };
        let span = match d {
            0 => dy[i / nx % ny],
            1 => dx[i % nx],
            _ => dx[i % nx] * dy[i / nx % ny],
        };
        let c = span / (half(i) + half(j));
        faces[2 * d][i] = c;
        faces[2 * d + 1][j] = c;
    };
    for i in 0..n {
        if active[i] == 0 {
            continue;
        }
        for (d, j) in neighbours(shape, i).into_iter().enumerate() {
            if let Some(j) = j.filter(|&j| active[j] != 0) {
                connect(i, j, d);
            }
        }
    }
    for (&a, &b) in links[0].iter().zip(links[1]) {
        let (i, j) = (a as usize, b as usize);
        ensure!(
            i < n
                && j < n
                && j > i + nx * ny
                && (j - i).is_multiple_of(nx * ny)
                && active[i] != 0
                && active[j] != 0,
            "invalid pass-through endpoints"
        );
        connect(i, j, 2);
    }
    Ok(Some(faces))
}

/// The uppermost active cell owns a column even if it is prescribed. A
/// prescribed receiver excludes the entire column from recharge.
pub fn receivers(shape: [usize; 3], active: &[i32], fixed: &[i32]) -> Result<Vec<i64>> {
    let n = cells(&shape)?;
    ensure!(
        active.len() == n && fixed.len() == n,
        "incorrect receiver grid"
    );
    let stride = shape[1] * shape[2];
    let mut ids = Vec::with_capacity(stride);
    for col in 0..stride {
        if let Some(i) = (col..n).step_by(stride).find(|&i| active[i] != 0) {
            if fixed[i] == 0 {
                ids.push(i as i64);
            }
        }
    }
    Ok(ids)
}
