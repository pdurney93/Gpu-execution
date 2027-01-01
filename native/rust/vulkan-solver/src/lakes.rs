// SPDX-License-Identifier: AGPL-3.0-only
//! DWVK000J storage balances. Two ten-double records per reservoir,
//! followed by contiguous contacts and optional stage-volume-area knots.
//! The five-double output slots share the existing sparse row gather.
use crate::{schedule::Schedule, Result};

pub fn validate(
    data: &[f64],
    rows: usize,
    count: usize,
    transient: bool,
) -> Result<(usize, usize)> {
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
    // Reconstruct both lists from source records before a shader can
    // traverse them. No user-supplied pointer is trusted.
    let header = slots[1][9];
    if header != 0. && (header != cursor as f64 || cursor >= slots.len()) {
        return Err("invalid routing header".into());
    }
    let (n, m) = if header != 0. {
        (
            index(slots[cursor][0], slots.len() + 1)?,
            index(slots[cursor][1], slots.len() + 1)?,
        )
    } else {
        (0, 0)
    };
    let first = cursor + usize::from(header != 0.);
    let stream = first + m;
    let metadata = stream + n;
    let rights = metadata + n;
    if rights > slots.len() || (header == 0. && rights != slots.len()) {
        return Err("invalid routing lengths".into());
    }
    crate::streams::validate(&data[10 * stream..10 * metadata], rows)?;
    let mut levels = 1;
    for i in 0..count {
        levels = levels.max(1 + index(slots[2 * i + 1][8], slots.len())?);
    }
    for i in 0..n {
        let level = index(slots[metadata + i][0], slots.len())?;
        if slots[stream + i][1] == 0. && slots[metadata + i - 1][0] != level as f64 {
            return Err("split channel dependency".into());
        }
        levels = levels.max(1 + level);
    }
    let mut lake = vec![[0.; 3]; count];
    let mut channels = vec![[0.; 2]; n];
    let mut outlets = vec![0.; m];
    for k in (rights..slots.len()).rev() {
        let [src, dst, rule, value, next, receive, ..] = slots[k];
        let a = index(src, metadata)?;
        let b = index(dst, metadata)?;
        index(rule, 4)?;
        if value < 0. || (rule == 0. && value > 1.) {
            return Err("invalid mover request".into());
        }
        let (send, receipt) = if a >= stream && b < 2 * count && b % 2 == 0 {
            let i = a - stream;
            if (i + 1 < n && slots[a + 1][1] == 0.)
                || slots[b][2] == 0.
                || slots[metadata + i][0] >= slots[b + 1][8]
            {
                return Err("invalid stream to lake priority".into());
            }
            (&mut channels[i][0], &mut lake[b / 2][2])
        } else if (first..stream).contains(&a) && b >= stream {
            let i = index(slots[a][0], count)?;
            if slots[a][1] != -1. || slots[2 * i + 1][8] >= slots[metadata + b - stream][0] {
                return Err("invalid lake to stream priority".into());
            }
            (&mut outlets[a - first], &mut channels[b - stream][1])
        } else {
            return Err("invalid mover endpoints".into());
        };
        if next != *send || receive != *receipt {
            return Err("invalid mover order".into());
        }
        *send = k as f64;
        *receipt = k as f64;
    }
    for k in (first..stream).rev() {
        let [src, dst, kind, _, factor, limit, next, receive, send, _] = slots[k];
        let a = index(src, count)?;
        index(kind, 3)?;
        if (kind != 0. && factor > 0.)
            || limit < 0.
            || next != lake[a][0]
            || send != outlets[k - first]
        {
            return Err("invalid lake outlet".into());
        }
        lake[a][0] = k as f64;
        if dst != -1. {
            let b = index(dst, count)?;
            if receive != lake[b][1] || slots[2 * a + 1][8] >= slots[2 * b + 1][8] {
                return Err("invalid internal lake dependency".into());
            }
            lake[b][1] = k as f64;
        }
    }
    for (i, expected) in lake.iter().enumerate() {
        if slots[slots[2 * i][0] as usize][6..9] != *expected {
            return Err("invalid reservoir links".into());
        }
    }
    for (i, expected) in channels.iter().enumerate() {
        if slots[metadata + i][1..3] != *expected {
            return Err("invalid channel links".into());
        }
    }
    Ok((levels, n))
}

fn index(value: f64, bound: usize) -> Result<usize> {
    if value < 0. || value.fract() != 0. || value >= bound as f64 {
        return Err("invalid routing index".into());
    }
    Ok(value as usize)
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
        let header = records[1][9] as usize;
        let stream = if header > 0 {
            header + 1 + records[header][1] as usize
        } else {
            end
        };
        let channels = if header > 0 {
            records[header][0] as usize
        } else {
            0
        };
        let rows: Vec<_> = (2 * s.lakes..end)
            .chain(stream..stream + channels)
            .map(|k| (k, records[k][0] as i32))
            .collect();
        if let Some(first) = &reference {
            if &rows != first {
                return Err("lake contact mapping changed".into());
            }
        } else {
            for &(k, row) in &rows {
                if row >= 0 {
                    let r = base + row as usize;
                    indices[base - 1 - k] = indices[r];
                    indices[r] = k as i32;
                }
            }
            reference = Some(rows);
        }
    }
    Ok(())
}
