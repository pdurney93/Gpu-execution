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
    soils: usize,
    soil_start: usize,
    soil_stride: usize,
) -> Result<(usize, usize, usize, bool)> {
    let slots = data.as_chunks::<10>().0;
    if (count == 0 && soils == 0) || count > soil_start / 2 || !data.iter().all(|v| v.is_finite()) {
        return Err("invalid lake record count or values".into());
    }
    if soils > 0 {
        crate::uzf::validate(slots, rows, transient, soil_start, soils, soil_stride)?;
    }
    let all = slots;
    let slots = &all[..soil_start];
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
    let header = if count > 0 { slots[1][9] } else { 0. };
    let extended = header != 0. || count == 0;
    if extended && (header != cursor as f64 || cursor >= slots.len()) {
        return Err("invalid routing header".into());
    }
    let (n, m) = if extended {
        (
            index(slots[cursor][0], slots.len() + 1)?,
            index(slots[cursor][1], slots.len() + 1)?,
        )
    } else {
        (0, 0)
    };
    let first = cursor + usize::from(extended);
    let stream = first + m;
    let metadata = stream + n;
    let storing = extended && index(slots[cursor][4], 2)? == 1;
    let memory = metadata + n;
    let edges = memory + if storing { n } else { 0 };
    let ne = if extended {
        index(slots[cursor][2], slots.len() + 1)?
    } else {
        0
    };
    let np = if extended {
        index(slots[cursor][3], slots.len() + 1)?
    } else {
        0
    };
    let providers = edges + ne;
    let rights = providers + np;
    if rights > slots.len() || (!extended && rights != slots.len()) {
        return Err("invalid routing lengths".into());
    }
    if storing {
        if n == 0 {
            return Err("missing mixed storage channels".into());
        }
        for &[length, width, dt, weight, up, down, potential, limit, ..] in &slots[memory..edges] {
            if length <= 0.
                || width <= 0.
                || dt < 0.
                || (dt > 0.) != transient
                || !(0.0..=1.).contains(&weight)
                || up < 0.
                || down < 0.
                || potential < 0.
                || !(1.0..=i32::MAX as f64).contains(&limit)
                || limit.fract() != 0.
            {
                return Err("invalid mixed channel storage controls".into());
            }
        }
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
    let mut adjacency = vec![[0.; 2]; n];
    for k in (edges..providers).rev() {
        let [src, dst, kind, amount, send, receive, ..] = slots[k];
        let i = index(src, n)?;
        let j = index(dst, n)?;
        index(kind, 5)?;
        if i >= j
            || slots[metadata + i][0] != slots[metadata + j][0]
            || send != adjacency[i][0]
            || receive != adjacency[j][1]
            || (amount < 0. && amount != -1.)
            || ((kind == 0. || kind == 2.) && amount > 1.)
        {
            return Err("invalid channel dependency".into());
        }
        adjacency[i][0] = k as f64;
        adjacency[j][1] = k as f64;
    }
    let mut group = 0;
    let mut owners = Vec::new();
    for (i, expected) in adjacency.iter().enumerate() {
        if slots[stream + i][1] != 0. {
            group += 1;
        }
        owners.push(group);
        if slots[metadata + i][3..5] != *expected {
            return Err("channel adjacency mismatch".into());
        }
    }
    for row in &slots[edges..providers] {
        if owners[row[0] as usize] != owners[row[1] as usize] {
            return Err("invalid routing chain".into());
        }
    }
    let mut boundary = vec![0.; np];
    let mut lake = vec![[0.; 3]; count];
    let mut channels = vec![[0.; 2]; n];
    let mut outlets = vec![0.; m];
    let mut soil_links = vec![[0.; 2]; soils];
    for k in (rights..slots.len()).rev() {
        let [src, dst, rule, value, next, receive, ..] = slots[k];
        let a = index(src, all.len())?;
        let b = index(dst, all.len())?;
        index(rule, 4)?;
        if value < 0. || (rule == 0. && value > 1.) {
            return Err("invalid mover request".into());
        }
        let (send, receipt) = if (providers..rights).contains(&a) {
            let dst = if (stream..metadata).contains(&b) {
                &mut channels[b - stream][1]
            } else if b < 2 * count && b % 2 == 0 && slots[b][2] != 0. {
                &mut lake[b / 2][2]
            } else if b > soil_start
                && b <= soil_start + 4 * soils
                && (b - soil_start - 1) % 4 == 0
                && all[b][3] == 1.
            {
                &mut soil_links[(b - soil_start - 1) / 4][1]
            } else {
                return Err("invalid boundary receipt".into());
            };
            (&mut boundary[a - providers], dst)
        } else if a > soil_start && a <= soil_start + 4 * soils && (a - soil_start - 1) % 4 == 0 {
            let soil = (a - soil_start - 1) / 4;
            let receipt = if (stream..metadata).contains(&b) {
                &mut channels[b - stream][1]
            } else if b < 2 * count && b % 2 == 0 && slots[b][2] != 0. {
                &mut lake[b / 2][2]
            } else {
                return Err("invalid UZF receiver".into());
            };
            (&mut soil_links[soil][0], receipt)
        } else if (stream..metadata).contains(&a) && b < 2 * count && b % 2 == 0 {
            let i = a - stream;
            if (i + 1 < n && slots[a + 1][1] == 0.)
                || slots[b][2] == 0.
                || slots[metadata + i][0] >= slots[b + 1][8]
            {
                return Err("invalid stream to lake priority".into());
            }
            (&mut channels[i][0], &mut lake[b / 2][2])
        } else if (first..stream).contains(&a) && (stream..metadata).contains(&b) {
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
    for (i, link) in boundary.iter().enumerate() {
        let [row, kind, c, _, _, send, ..] = slots[providers + i];
        if ![3., 4., 5., 6.].contains(&kind)
            || (row < 0. && kind != 5.)
            || row.fract() != 0.
            || row < -1.
            || row >= rows as f64
            || c < 0.
            || send != *link
        {
            return Err("invalid boundary transfer".into());
        }
    }
    for (i, links) in soil_links.iter().enumerate() {
        if all[soil_start + 3 + 4 * i][6..8] != *links {
            return Err("invalid UZF rights".into());
        }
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
    Ok((levels, n, np, storing))
}

fn index(value: f64, bound: usize) -> Result<usize> {
    if value < 0. || value.fract() != 0. || value >= bound as f64 {
        return Err("invalid routing index".into());
    }
    Ok(value as usize)
}

fn records(s: &Schedule, step: usize) -> &[[f64; 10]] {
    let start = s.steps[step].prescribed as usize + s.fixed - s.upload;
    s.forcing[start..start + s.reaches * 10].as_chunks::<10>().0
}

// Every contact contributes its record number and its free-row destination
// to the device linked lists. Forcing, thresholds and conductance can vary.
fn contacts(s: &Schedule, data: &[[f64; 10]]) -> impl Iterator<Item = usize> {
    let end = if s.lakes == 0 {
        0
    } else {
        data[2 * s.lakes - 2][1] as usize
    };
    let header = if s.lakes == 0 { 0 } else { data[1][9] as usize };
    let stream = if s.lakes == 0 || header > 0 {
        header + 1 + data[header][1] as usize
    } else {
        end
    };
    let channels = if s.lakes == 0 || header > 0 {
        data[header][0] as usize
    } else {
        0
    };

    let first_soil = s.soil_start + 1;
    (2 * s.lakes..end)
        .chain(stream..stream + channels)
        .chain((first_soil..first_soil + 4 * s.soils).step_by(4))
}

fn check_contacts(s: &Schedule, step: usize, reference: &Schedule) -> Result<()> {
    let expected = records(reference, 0);
    let current = records(s, step);
    let mut old = contacts(reference, expected);
    for k in contacts(s, current) {
        if old.next() != Some(k) || expected[k][0] != current[k][0] {
            return Err("lake contact mapping changed, build a new plan".into());
        }
    }
    if old.next().is_some() {
        return Err("lake contact mapping changed, build a new plan".into());
    }
    Ok(())
}

fn layout(s: &mut Schedule, doubles: &mut usize) -> Result<()> {
    let mut history = None;
    for step in 0..s.steps.len() {
        if step != 0 {
            check_contacts(s, step, s)?;
        }
        let records = records(s, step);
        if s.soils > 0 {
            let start = s.soil_start;
            let capacity = records[start][1] as usize;
            let et = records[start + 1][9];
            let length = s.soils * (capacity + 3);
            let compact =
                et > 0. && records[start + 1][2] as usize == start + 1 + 4 * s.soils + length;
            let controls = (capacity, et, compact);
            if let Some(first) = history {
                if controls != first {
                    return Err("UZF wave stride changed within trajectory".into());
                }
            } else {
                history = Some(controls);
                if s.soil_stride > 0 {
                    // Negative offsets distinguish the rolling layout from
                    // the original and compact per-period wave tables.
                    s.soil_scratch = -i32::try_from(*doubles)?;
                    *doubles += (if et > 0. { 12 } else { 8 }) * length;
                    i32::try_from(*doubles)?;
                } else if compact {
                    // The uptake retry buffer belongs to the active trial.
                    // A later period never reads the previous step's copy.
                    s.soil_scratch = i32::try_from(*doubles)?;
                    *doubles += 4 * length;
                    i32::try_from(*doubles)?;
                }
            }
        }
    }
    Ok(())
}

pub fn bind(s: &mut Schedule, n: usize, indices: &mut Vec<i32>, doubles: &mut usize) -> Result<()> {
    layout(s, doubles)?;
    let base = indices.len() + s.reaches;
    i32::try_from(base + n)?;
    indices.resize(base + n, -1);
    let data = records(s, 0);
    for k in contacts(s, data) {
        let row = data[k][0] as i32;
        if row >= 0 {
            let r = base + row as usize;
            indices[base - 1 - k] = indices[r];
            indices[r] = k as i32;
        }
    }
    Ok(())
}

/// Validate each new period against the installed contact order. No part of
/// the previous grid, stored trajectory or index buffer changes on failure.
pub fn rebind(s: &mut Schedule, old: &Schedule, doubles: &mut usize) -> Result<()> {
    layout(s, doubles)?;
    check_contacts(s, 0, old)
}
