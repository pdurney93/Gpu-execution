// SPDX-License-Identifier: AGPL-3.0-only
//! Bind FloodWarp LeafCycle maps once. Only the subface weights, summed
//! coarse weights and diagonals change during a hydraulic interval.
use crate::{Commands, Params, Result};

fn take<'a>(input: &mut &'a [i32], count: usize, limit: usize) -> Result<&'a [i32]> {
    let (part, tail) = input
        .split_at_checked(count)
        .ok_or("short leaf pressure table")?;
    if part.iter().any(|&i| i as usize >= limit) {
        return Err("invalid leaf pressure index".into());
    }
    *input = tail;
    Ok(part)
}
fn offsets<'a>(input: &mut &'a [i32], count: usize, limit: usize) -> Result<&'a [i32]> {
    let part = take(input, count + 1, limit + 1)?;
    if part[0] != 0 || part[count] != limit as i32 || !part.is_sorted() {
        return Err("invalid leaf pressure offsets".into());
    }
    Ok(part)
}

#[derive(Default)]
pub struct Projection {
    levels: Vec<(usize, usize)>,
    pub areas: Vec<(usize, Vec<f64>)>,
    pub absolute: f64,
}
impl Projection {
    pub fn bind(
        mut data: &[i32],
        ids: &mut Vec<i32>,
        fields: &mut usize,
        sites: &[f64],
        p: &mut Params,
    ) -> Result<Self> {
        let mut plan = Self::default();
        if data.is_empty() {
            return Ok(plan);
        }
        let count = take(&mut data, 1, 4)?[0] as usize;
        if count == 0 {
            return Err("expected leaf pressure levels".into());
        }
        let (n, m) = (p[0] as usize, p[1] as usize);
        let mut prev = (n, p[2] as usize);
        for _ in 0..count {
            let r = take(&mut data, 1, prev.0 + 1)?[0] as usize;
            let e = take(&mut data, 1, prev.1 + 1)?[0] as usize;
            if r == 0 {
                return Err("empty pressure mask".into());
            }
            plan.levels.push((r, e));
            prev = (r, e);
        }
        let (rows, edges) = plan.levels[0];
        let cells = take(&mut data, rows, n)?;
        let faces = take(&mut data, edges, p[2] as usize)?;
        p[4] = rows as i32;
        p[6] = ids.len() as i32;
        ids.resize(ids.len() + n, -1);
        for (i, &k) in cells.iter().enumerate() {
            ids[p[6] as usize + k as usize] = i as i32;
        }
        p[7] = ids.len() as i32;
        ids.extend(cells);
        p[8] = ids.len() as i32;
        ids.resize(ids.len() + m, -1);
        let left = 2 * n + 1 + m + p[2] as usize;
        for (i, &k) in faces.iter().enumerate() {
            for side in [left, left + m] {
                if ids[p[6] as usize + ids[side + k as usize] as usize] < 0 {
                    return Err("pressure edge outside mask".into());
                }
            }
            ids[p[8] as usize + k as usize] = i as i32;
        }
        if !cells.windows(2).all(|p| p[0] < p[1]) || !faces.windows(2).all(|p| p[0] < p[1]) {
            return Err("unordered leaf mask".into());
        }
        p[9] = ids.len() as i32;
        ids.extend(faces);
        p[10] = edges as i32;
        p[11] = *fields as i32;
        *fields += 4 * rows + rows.div_ceil(256);
        p[12] = ids.len() as i32;
        ids.resize(ids.len() + count * 12, 0);
        p[14] = count as i32 - 1;
        let mut area: Vec<f64> = cells.iter().map(|&k| sites[k as usize * 9 + 2]).collect();
        plan.absolute = 1e-24 * rows as f64 * area.iter().copied().fold(1., f64::min).powi(2);
        for (j, &(r, e)) in plan.levels.iter().enumerate() {
            let mut desc = [0; 12];
            desc[0] = r as i32;
            desc[1] = e as i32;
            desc[2] = ids.len() as i32;
            ids.extend(offsets(&mut data, r, 2 * e)?);
            desc[3] = ids.len() as i32;
            ids.extend(take(&mut data, 2 * e, r)?);
            desc[4] = ids.len() as i32;
            ids.extend(take(&mut data, 2 * e, e)?);
            desc[5] = *fields as i32;
            *fields += 5 * r + e;
            let mut sums = Vec::new();
            if let Some(&(nr, ne)) = plan.levels.get(j + 1) {
                desc[6] = ids.len() as i32;
                let parents = take(&mut data, r, nr)?;
                ids.extend(parents);
                sums.resize(nr, 0.);
                for (&parent, &a) in parents.iter().zip(&area) {
                    sums[parent as usize] += a;
                }
                if sums.contains(&0.) {
                    return Err("empty pressure aggregate".into());
                }
                desc[7] = ids.len() as i32;
                ids.extend(offsets(&mut data, nr, r)?);
                desc[8] = ids.len() as i32;
                ids.extend(take(&mut data, r, r)?);
                let links = take(&mut data, 1, e + 1)?[0] as usize;
                desc[9] = ids.len() as i32;
                ids.extend(offsets(&mut data, ne, links)?);
                desc[10] = ids.len() as i32;
                ids.extend(take(&mut data, links, e)?);
            }
            plan.areas.push((desc[5] as usize, area));
            area = sums;
            let start = p[12] as usize + 12 * j;
            ids[start..start + 12].copy_from_slice(&desc);
        }
        if !data.is_empty() {
            return Err("unexpected leaf pressure data".into());
        }
        Ok(plan)
    }

    pub unsafe fn record(&self, cmd: &mut Commands, p: Params) {
        if self.levels.is_empty() {
            return;
        }
        let mut q = p;
        let rows = p[4];
        cmd.launch("lf_gr_system", p, rows);
        // A derivative load uses the converged primal operator unchanged.
        if p[30] < 3 {
            for (j, &(r, e)) in self.levels.iter().enumerate().skip(1) {
                q[13] = j as i32;
                if e > 0 {
                    cmd.launch("lf_gr_links", q, e as i32);
                }
                cmd.launch("lf_gr_refresh", q, r as i32);
            }
        }
        cmd.launch("lf_gr_init", p, 256);
        // Continue an unfinished solve in the next recorded trial slot.
        // All hydraulic mutations wait for the recomputed physical residual.
        for _ in 0..9 {
            // Single-level Jacobi and rho are fused into system/update
            // and init/next, retaining the same residual checks.
            if self.levels.len() > 1 {
                for (j, &(r, _)) in self.levels.iter().enumerate() {
                    q[13] = j as i32;
                    if j > 0 {
                        cmd.launch("lf_gr_restrict", q, r as i32);
                    }
                    cmd.launch("lf_gr_smooth", q, r as i32);
                }
                for j in (0..self.levels.len() - 1).rev() {
                    q[13] = j as i32;
                    let r = self.levels[j].0 as i32;
                    cmd.launch("lf_gr_prolong", q, r);
                    cmd.launch("lf_gr_post", q, r);
                }
                cmd.launch("lf_gr_dot", p, rows);
                cmd.launch("lf_gr_beta", p, 256);
            }
            cmd.launch("lf_gr_direction", p, rows);
            cmd.launch("lf_gr_action", p, rows);
            cmd.launch("lf_gr_alpha", p, 256);
            cmd.launch("lf_gr_update", p, rows);
            cmd.launch("lf_gr_next", p, 256);
        }
        cmd.launch("lf_gr_residual", p, rows);
        cmd.launch("lf_gr_check", p, 256);
        if p[30] < 3 && p[10] > 0 {
            cmd.launch("lf_gr_correct", p, p[10]);
        }
    }
}
