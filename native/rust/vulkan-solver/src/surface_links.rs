// SPDX-License-Identifier: AGPL-3.0-only
//! The opening, pump, curve and history rows share the Rust CPU wire format.
//! Build a signed incidence graph once. No atomic additions are needed for
//! a shared donor. Pump endpoints have exclusive ownership.
use crate::{Params, Result};
use std::collections::BTreeMap;

pub struct SurfaceLinks {
    pub count: usize,
    pub pumps: usize,
    pub points: usize,
    pub fields: Vec<f64>,
}

fn index(value: f64, bound: usize) -> Result<usize> {
    if value.fract() != 0. || value < 0. || value >= bound as f64 {
        return Err("invalid hydraulic structure index".into());
    }
    Ok(value as usize)
}
fn endpoint(value: f64, mask: &[i32]) -> Result<usize> {
    let cell = index(value, mask.len())?;
    if mask[cell] != 1 {
        return Err("inactive hydraulic structure endpoint".into());
    }
    Ok(cell)
}
fn order(a: &(f64, i32), b: &(f64, i32)) -> std::cmp::Ordering {
    // Values were checked for finiteness. Equal sills use descending side.
    b.0.partial_cmp(&a.0).unwrap().then(b.1.cmp(&a.1))
}
fn nonfinite(x: &f64) -> bool {
    !x.is_finite()
}
fn negative(x: &f64) -> bool {
    *x < 0.
}
fn invalid_history(row: &[f64]) -> bool {
    row[1..6].iter().any(negative) || row[5].fract() != 0.
}

fn check_opening(row: &[f64]) -> Result<()> {
    let kind = index(row[2], 5)?;
    index(row[14], 2)?;
    if row[0] == row[1]
        || row[15] <= 0.
        || row[7..11].iter().any(negative)
        || (matches!(kind, 2 | 3) && (row[12] <= 0. || row[13] <= 0.))
        || (!matches!(kind, 2 | 3)
            && (row[3] <= 0. || row[4] <= 0. || (kind == 0 && row[3] != row[4])))
    {
        return Err("invalid opening properties".into());
    }

    Ok(())
}

/// Rewrite continuous controls, preserving all categorical inputs and endpoints.
/// The incidence order can change when two sills cross in a forward trial.
pub(crate) fn replacement(
    prepared: &[f64],
    cells: usize,
    count: usize,
    values: &[f64],
) -> Result<Vec<f64>> {
    if count == 0 || values.len() != 12 * count || values.iter().any(nonfinite) {
        return Err("invalid hydraulic opening control table".into());
    }
    let mut next = prepared.to_vec();
    let (openings, graph) = next.split_at_mut(16 * count);
    let mut resort = false;
    for (row, control) in openings.chunks_exact_mut(16).zip(values.chunks_exact(12)) {
        let kind = row[2] as u8;
        let old = [row[5], row[6]];
        row[3..7].copy_from_slice(&control[..4]);
        row[7] = control[6];
        row[8] = control[5];
        row[9..11].copy_from_slice(&control[7..9]);
        row[11] = control[4];
        row[12] = control[10];
        row[13] = control[9];
        row[15] = control[11];
        match kind {
            0 => row[4] = row[3],
            2 | 3 => {
                row[5] = row[11];
                row[6] = row[11];
            }
            4 => row[6] = row[5],
            _ => {}
        }
        check_opening(row)?;
        resort |= old != [row[5], row[6]];
    }
    if resort {
        let (offsets, sides) = graph[cells..].split_at_mut(cells + 1);
        let mut order_by_sill = Vec::new();
        for pair in offsets.windows(2) {
            let incident = &mut sides[pair[0] as usize..pair[1] as usize];
            if incident.len() < 2 {
                continue;
            }
            order_by_sill.clear();
            for &side in incident.iter() {
                let index = 16 * (side.abs() as usize - 1) + 5 + usize::from(side < 0.);
                order_by_sill.push((openings[index], side as i32));
            }
            order_by_sill.sort_unstable_by(order);
            for (dst, (_, side)) in incident.iter_mut().zip(&order_by_sill) {
                *dst = f64::from(*side);
            }
        }
    }
    Ok(next)
}

impl SurfaceLinks {
    pub fn length(count: usize, pumps: usize, points: usize, cells: usize) -> Result<usize> {
        if count > 1_000_000 || pumps > cells || points > 4_000_000 || count + pumps == 0 {
            return Err("invalid hydraulic structure counts".into());
        }
        Ok(23 * count + 21 * pumps + 2 * points)
    }

    pub(crate) fn bind(
        &self,
        mask: &[i32],
        widths: &[f64],
        dx_dy: &[f64],
        p: &mut Params,
        end: &mut usize,
    ) -> Result<Vec<f64>> {
        let (n, m) = (self.count, self.pumps);
        if self.fields.len() != Self::length(n, m, self.points, mask.len())?
            || self.fields.iter().any(nonfinite)
        {
            return Err("invalid hydraulic structure fields".into());
        }
        let (openings, rest) = self.fields.split_at(16 * n);
        let (pumps, rest) = rest.split_at(12 * m);
        let (points, rest) = rest.split_at(2 * self.points);
        let (history, rest) = rest.split_at(7 * n);
        let (pump_history, enabled) = rest.split_at(8 * m);
        let mut packed = openings.to_vec();
        let mut cells: BTreeMap<usize, Vec<(f64, i32)>> = BTreeMap::new();
        for (j, row) in openings.chunks_exact(16).enumerate() {
            check_opening(row)?;
            let side = j as i32 + 1;
            cells
                .entry(endpoint(row[0], mask)?)
                .or_default()
                .push((row[5], side));
            cells
                .entry(endpoint(row[1], mask)?)
                .or_default()
                .push((row[6], -side));
        }
        if n > 0 {
            if history.chunks_exact(7).any(invalid_history) {
                return Err("invalid hydraulic structure history".into());
            }
            p[29] = i32::try_from(*end)?;
            p[30] = n as i32;
            p[27] = cells.len() as i32;
            let offset = 16 * n + cells.len();
            packed.resize(offset + cells.len() + 1, 0.);
            let mut incidents = 0;
            for (i, (&cell, sides)) in cells.iter_mut().enumerate() {
                packed[16 * n + i] = cell as f64;
                sides.sort_unstable_by(order);
                for &(_, side) in sides.iter() {
                    let j = side.unsigned_abs() as usize - 1;
                    packed[16 * j + usize::from(side < 0)] = i as f64;
                    packed.push(f64::from(side));
                }
                incidents += sides.len();
                packed[offset + i + 1] = incidents as f64;
            }
            packed.extend_from_slice(history);
            packed.resize(packed.len() + 3 * n + 3 * cells.len(), 0.);
        }
        if m > 0 {
            let nx = p[1] as usize;
            for (i, row) in pumps.chunks_exact(12).enumerate() {
                for side in 0..2 {
                    if side == 1 && row[side] == -1. {
                        continue;
                    }
                    let k = endpoint(row[side], mask)?;
                    if cells.insert(k, Vec::new()).is_some() {
                        return Err("pump endpoint already in use".into());
                    }
                    let area = if widths.is_empty() {
                        dx_dy[0] * dx_dy[1]
                    } else {
                        widths[k % nx] * widths[nx + k / nx]
                    };
                    if area <= 0. || area != row[2 + side] {
                        return Err("invalid pump area".into());
                    }
                }
                let first = index(row[10], self.points)?;
                let last = index(row[11], self.points)?;
                if row[6] < 0.
                    || row[6] > row[5]
                    || row[7] <= 0.
                    || row[8] <= 0.
                    || row[9] != 0. && row[9] <= row[6]
                    || last < first
                {
                    return Err("invalid pump limits".into());
                }
                if first != last {
                    if points[2 * first..2 * first + 2] != [0., row[8]]
                        || points[2 * last..2 * last + 2] != [row[7], 0.]
                    {
                        return Err("invalid pump curve endpoints".into());
                    }
                    for j in first..last {
                        let k = 2 * j;
                        if points[k] >= points[k + 2]
                            || points[k + 1] <= 0.
                            || points[k + 1] < points[k + 3]
                        {
                            return Err("invalid pump curve segment".into());
                        }
                    }
                }
                index(enabled[i], 2)?;
                index(pump_history[8 * i + 7], 2)?;
            }
            p[25] = i32::try_from(*end + packed.len())?;
            p[26] = m as i32;
            packed.extend_from_slice(pumps);
            packed.extend_from_slice(pump_history);
            packed.extend_from_slice(enabled);
            packed.resize(packed.len() + m, 0.);
            packed.extend_from_slice(points);
        }
        *end += packed.len();
        i32::try_from(*end)?;
        Ok(packed)
    }
}
