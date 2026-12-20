// SPDX-License-Identifier: AGPL-3.0-only
//! Conservative soil-volume projection between rectilinear grids in metres.
//! Each stored coefficient is the fraction of the source pixel's area.
use crate::{Field, Model, Result};

fn axis(source: &[f64], target: &[f64]) -> Result<Vec<Vec<(usize, f64)>>> {
    for v in [source, target] {
        ensure!(
            v.len() >= 2
                && v.iter().all(|x| x.is_finite())
                && v.windows(2)
                    .all(|a| a[1] > a[0] && (a[1] - a[0]).is_finite()),
            "invalid grid edges"
        );
    }
    let mut links = vec![Vec::new(); source.len() - 1];
    let (mut i, mut j) = (0, 0);
    while i + 1 < source.len() && j + 1 < target.len() {
        let a = source[i + 1];
        let b = target[j + 1];
        let width = a.min(b) - source[i].max(target[j]);
        if width > 0. {
            links[i].push((j, width / (a - source[i])));
        }
        i += usize::from(a <= b);
        j += usize::from(b <= a);
    }
    Ok(links)
}

pub struct Projection {
    links: Vec<(usize, usize, f64)>,
    active: Vec<bool>,
    receivers: Vec<bool>,
}
impl Projection {
    pub fn new(edges: [&[f64]; 4], active: Vec<bool>, receivers: Vec<bool>) -> Result<Self> {
        let [x, y, u, v] = edges;
        let cols = axis(x, u)?;
        let rows = axis(y, v)?;
        ensure!(
            cols.len().checked_mul(rows.len()) == Some(active.len())
                && (u.len() - 1).checked_mul(v.len() - 1) == Some(receivers.len()),
            "mask shape does not match grid"
        );
        let mut links = Vec::new();
        for (iy, ys) in rows.iter().enumerate() {
            for (ix, xs) in cols.iter().enumerate() {
                let pixel = iy * cols.len() + ix;
                let mut coverage = 0.;
                for &(row, dy) in ys {
                    for &(col, dx) in xs {
                        let column = row * (u.len() - 1) + col;
                        let w = dy * dx;
                        ensure!(w > 0. && w.is_finite(), "invalid overlap");
                        links.push((column, pixel, w));
                        coverage += w;
                    }
                }
                ensure!(
                    !active[pixel] || (coverage - 1.).abs() <= 1e-12,
                    "groundwater footprint must cover every active soil cell"
                );
            }
        }
        Ok(Self {
            links,
            active,
            receivers,
        })
    }
    pub fn volumes(&self, source: &[f64]) -> Result<Field> {
        ensure!(
            source.len() == self.active.len()
                && source
                    .iter()
                    .zip(&self.active)
                    .all(|(&v, &a)| v.is_finite() && v >= 0. && (a || v == 0.)),
            "invalid soil recharge volume"
        );
        let mut result = vec![0.; self.receivers.len()];
        for &(col, p, w) in &self.links {
            result[col] += w * source[p];
        }
        ensure!(
            result
                .iter()
                .zip(&self.receivers)
                .all(|(&v, &a)| v.is_finite() && (a || v == 0.)),
            "recharge delivered to inactive or prescribed-head receiver"
        );
        Ok(result)
    }
    /// Transpose of the geometric weights. Mask checks constrain the
    /// admissible forward volumes, not the signed cotangent.
    pub fn transpose(&self, target: &[f64]) -> Result<Field> {
        ensure!(
            target.len() == self.receivers.len() && target.iter().all(|x| x.is_finite()),
            "invalid projection weights"
        );
        let mut result = vec![0.; self.active.len()];
        for &(col, p, w) in &self.links {
            result[p] += w * target[col];
        }
        ensure!(
            result.iter().all(|x| x.is_finite()),
            "nonfinite projection pullback"
        );
        Ok(result)
    }
    pub fn clear(
        &self,
        model: &Model,
        head: &[f64],
        convertible: &[bool],
        z: &[f64],
        roots: &[f64],
        minimum: f64,
    ) -> Result<bool> {
        ensure!(
            head.len() == model.size()
                && convertible.len() == head.len()
                && z.len() == self.active.len()
                && roots.len() == z.len()
                && self.receivers.len() == model.receivers.len()
                && minimum.is_finite()
                && z.iter().chain(roots).chain(head).all(|x| x.is_finite()),
            "invalid clearance fields"
        );
        for &(col, p, _) in &self.links {
            let i = model.receivers[col];
            if i < head.len()
                && self.active[p]
                && convertible[i]
                && head[i] >= z[p] - minimum.max(roots[p])
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
impl Model {
    pub fn recharge_receivers(&self) -> Vec<bool> {
        self.receivers
            .iter()
            .map(|&i| i < self.size() && self.grid.status[i] == 1)
            .collect()
    }
    pub fn column_values(&self, field: &[f64]) -> Result<Field> {
        ensure!(
            field.len() == self.size() && field.iter().all(|v| v.is_finite()),
            "invalid column field"
        );
        Ok(self
            .receivers
            .iter()
            .map(|&i| field.get(i).copied().unwrap_or(0.))
            .collect())
    }
}
