// SPDX-License-Identifier: AGPL-3.0-only
//! DWVK000J storage balances. Two ten-double records per reservoir,
//! followed by contiguous contacts and optional stage-volume-area knots.
//! The five-double output slots share the existing sparse row gather.
use crate::{schedule::Schedule, Result};

pub fn validate(data: &[f64], rows: usize, count: usize, transient: bool) -> Result<()> {
    let slots = data.as_chunks::<10>().0;
    if count == 0 || count > slots.len() / 2 || !data.iter().all(|v| v.is_finite()) {
        return Err("invalid lake record count or values".into());
    }
    let mut cursor = 2 * count;
    for i in 0..count {
        let [start, end, status, _, _, rain, runoff, inflow, withdrawal, evap] = slots[2 * i];
        let [_, dt, flag, tol, limit, option, first, last, _, _] = slots[2 * i + 1];
        if start != cursor as f64
            || end.fract() != 0.
            || end <= start
            || end > slots.len() as f64
            || ![-1., 0., 1.].contains(&status)
            || dt <= 0.
            || flag != u8::from(transient) as f64
            || tol <= 0.
            || !(1. ..=10000.).contains(&limit)
            || limit.fract() != 0.
            || ![-1., 0., 1.].contains(&option)
            || rain < 0.
            || runoff + inflow < 0.
            || withdrawal < 0.
            || evap < 0.
            || first.fract() != 0.
            || last.fract() != 0.
            || first < end
            || last < first
            || last > slots.len() as f64
        {
            return Err("invalid lake geometry, timestep or forcing".into());
        }
        for &[row, top, bot, area, cond, full, _, _, _, _] in &slots[cursor..end as usize] {
            if row < -1.
                || row >= rows as f64
                || row.fract() != 0.
                || top < bot
                || area < 0.
                || cond < 0.
                || ![0., 1.].contains(&full)
            {
                return Err("invalid lake contact".into());
            }
        }
        cursor = end as usize;
    }
    for i in 0..count {
        let first = slots[2 * i + 1][6] as usize;
        let last = slots[2 * i + 1][7] as usize;
        if first != cursor
            || slots[first..last].iter().any(|r| r[1] < 0. || r[2] < 0.)
            || slots[first..last]
                .windows(2)
                .any(|w| w[1][0] <= w[0][0] || w[1][1] < w[0][1])
        {
            return Err("invalid lake volume table".into());
        }
        cursor = last;
    }
    if cursor != slots.len() {
        return Err("unused lake records".into());
    }
    Ok(())
}

pub fn bind(s: &Schedule, n: usize, indices: &mut Vec<i32>) -> Result<()> {
    let base = indices.len() + s.reaches;
    i32::try_from(base + n)?;
    indices.resize(base + n, -1);
    let mut reference = None;
    for step in &s.steps {
        let start = step.prescribed as usize + s.fixed - s.upload;
        let records = s.forcing[start..start + s.reaches * 10].as_chunks::<10>().0;
        let end = records[2 * s.lakes - 2][1] as usize;
        let rows = &records[2 * s.lakes..end];
        if let Some(first) = reference {
            let first: &[[f64; 10]] = first;
            if rows.len() != first.len() || rows.iter().zip(first).any(|(a, b)| a[0] != b[0]) {
                return Err("lake contact mapping changed".into());
            }
        } else {
            for (k, row) in records.iter().enumerate().take(end).skip(2 * s.lakes) {
                if row[0] >= 0. {
                    let r = base + row[0] as usize;
                    indices[base - 1 - k] = indices[r];
                    indices[r] = k as i32;
                }
            }
            reference = Some(rows);
        }
    }
    Ok(())
}
