// SPDX-License-Identifier: AGPL-3.0-only
//! DWVK0007 chains and DWVK000C topologically ordered networks.
//! Each work item owns one connected group. A free row gathers its
//! incident reaches without any floating-point atomic updates.
use crate::{model::Params, schedule::Schedule, Result};

pub const WIDTH: usize = 10;
pub const OUTPUTS: usize = 5;
// Four instantaneous derivatives and two routing scratch values. A
// storage reach adds four history derivatives, an inlet update flag
// and the two endpoint directions or cotangents.
pub fn derivative_width(wave: bool) -> usize {
    if wave {
        13
    } else {
        6
    }
}

pub fn output_width(wave: bool) -> usize {
    if wave {
        OUTPUTS + 3
    } else {
        OUTPUTS
    }
}

pub fn validate(records: &[f64], rows: usize) -> Result<()> {
    for (k, &[row, root, _, thickness, bed, manning, inflow, _, tol, limit]) in
        records.as_chunks::<WIDTH>().0.iter().enumerate()
    {
        if row < 0.
            || row >= rows as f64
            || row.fract() != 0.
            || !(root == 1. || (k > 0 && root == 0.))
            || thickness <= 0.
            || bed < 0.
            || (limit > 0. && (manning <= 0. || tol <= 0.))
            || (limit == 0. && (manning < 0. || tol < 0.))
            || inflow < 0.
            || limit.fract() != 0.
            || !(0. ..=10000.).contains(&limit)
        {
            return Err("invalid routed reach".into());
        }
    }
    Ok(())
}

/// Store both directions of a reach network. Offsets are absolute
/// i32 indices. Fixed fractions retain their original FP64 bit patterns.
/// For scheduled allocations a negative high word encodes the rule
/// and the low word addresses a value relative to the reach table.
pub fn network(
    file: &mut impl crate::Source,
    count: usize,
    reaches: usize,
    indices: &mut Vec<i32>,
    controls: usize,
) -> Result<i32> {
    if count == 0
        || 16 * count > file.remaining()? as usize
        || reaches > file.remaining()? as usize / 80
    {
        return Err("invalid channel topology size".into());
    }
    i32::try_from(indices.len() + 1 + 2 * (reaches + 1 + 3 * count))?;
    let mut incoming = vec![Vec::new(); reaches];
    let mut outgoing = vec![Vec::new(); reaches];
    let mut totals = vec![0.; reaches];
    i32::try_from(controls + count)?;
    for edge in 0..count {
        let mut buf = [0; 16];
        file.read_exact(&mut buf)?;
        let a = u32::from_le_bytes(buf[..4].try_into()?) as usize;
        let b = u32::from_le_bytes(buf[4..8].try_into()?) as usize;
        let f = f64::from_le_bytes(buf[8..].try_into()?);
        if a >= b || b >= reaches {
            return Err("invalid channel routing order".into());
        }
        let pair = if controls == 0 {
            if !(0.0..=1.).contains(&f) {
                return Err("invalid channel fraction".into());
            }
            totals[a] += f;
            // Canonicalise -0.0 so the high bit denotes scheduled edges only.
            let bits = f.abs().to_bits();
            [bits as i32, (bits >> 32) as i32]
        } else {
            if !(0.0..=8.).contains(&f) || f.fract() != 0. {
                return Err("invalid channel allocation priority".into());
            }
            [(controls + edge) as i32, -1 - f as i32]
        };
        incoming[b].push((a, pair));
        outgoing[a].push((b, pair));
    }
    if controls == 0 {
        for (edges, total) in outgoing.iter().zip(totals) {
            if !edges.is_empty() && (total - 1.).abs() > 1.0e-12 {
                return Err("channel split fractions must sum to one".into());
            }
        }
    }
    let start = indices.len() + 1;
    indices.push((start + reaches + 1 + 3 * count) as i32);
    for graph in [incoming, outgoing] {
        let base = indices.len();
        indices.resize(base + reaches + 1, 0);
        for (i, edges) in graph.into_iter().enumerate() {
            indices[base + i] = indices.len() as i32;
            for (other, [low, high]) in edges {
                indices.extend([other as i32, low, high]);
            }
        }
        indices[base + reaches] = indices.len() as i32;
    }
    Ok(start as i32)
}

/// Offsets count station triples within this step's bounded section plane.
/// Empty slices use rectangular hydraulics. Unused capacity is padding.
pub fn check_sections(reaches: usize, table: &[f64]) -> Result<()> {
    let (offsets, entries) = table.split_at(reaches + 1);
    let points = entries.as_chunks::<3>().0;
    if offsets[0] != 0. {
        return Err("invalid section origin".into());
    }
    let mut first = 0;
    for &end in &offsets[1..] {
        if end.fract() != 0. || end < first as f64 || end > points.len() as f64 {
            return Err("invalid station offset".into());
        }
        let last = end as usize;
        if last == first {
            continue;
        }
        let mut bottom = false;
        let mut previous = -1.;
        for &[station, height, multiplier] in &points[first..last] {
            if station < 0. || station < previous || height < 0. || multiplier <= 0. {
                return Err("invalid channel station".into());
            }
            bottom |= height == 0.;
            previous = station;
        }
        if !bottom || points[first][0] >= previous {
            return Err("channel section needs a width and bed datum".into());
        }
        first = last;
    }
    Ok(())
}

pub fn check_allocations(
    indices: &[i32],
    network: usize,
    reaches: usize,
    table: &[f64],
) -> Result<()> {
    let graph = indices[network - 1] as usize;
    for row in graph..graph + reaches {
        let mut total = 0.;
        let mut split = false;
        let mut mover = false;
        for edge in (indices[row] as usize..indices[row + 1] as usize).step_by(3) {
            let kind = -1 - indices[edge + 2];
            if mover && (1..=4).contains(&kind) {
                return Err("channel diversions must precede mover allocations".into());
            }
            mover |= kind >= 5;
            let value = table[indices[edge + 1] as usize];
            // Disabled destinations receive no allocation and do not
            // contribute to the normalization of active split fractions.
            if value == -1. {
                continue;
            }
            if value < 0. || (matches!(kind, 0 | 2 | 6) && value > 1.) {
                return Err("invalid channel allocation setting".into());
            }
            if kind == 0 {
                total += value;
                split = true;
            }
        }
        if split && (total - 1.).abs() > 1.0e-12 {
            return Err("ordinary channel fractions must sum to one".into());
        }
    }
    Ok(())
}

pub fn bind(
    schedule: &mut Schedule,
    p: &Params,
    indices: &mut Vec<i32>,
    input: &[f64],
) -> Result<()> {
    let n = p[0] as usize;
    let slots = indices.len() + schedule.reaches;
    i32::try_from(slots + n)?;
    indices.resize(slots + n, -1);
    let fixed_profile = std::env::var("DW_VK_PRESCRIBED_STAGE").as_deref() == Ok("1");
    // A prescribed stage is a property of the entire bound schedule.
    // Validate explicit legacy requests, but also recognize the same
    // fixed depth records under the common forward controls.
    let mut fixed_stages = fixed_profile || std::env::var_os("DW_VK_ROUTED_FLOW").is_some();
    let mut anchored = vec![true; n];
    for (step, record) in schedule.steps.iter().enumerate() {
        // A shared address is a bit-identical plane in this schedule.
        if step == 0 || record.ghb != schedule.steps[step - 1].ghb {
            let ghb = record.ghb as usize - schedule.upload;
            for (r, anchor) in anchored.iter_mut().enumerate() {
                *anchor &= schedule.forcing[ghb + r] > 0.;
            }
        }
        let streams = record.prescribed as usize + schedule.fixed - schedule.upload;
        let mut group = 0;
        for k in 0..schedule.reaches {
            if schedule.forcing[streams + WIDTH * k + 9] != 0. {
                if fixed_profile {
                    return Err("prescribed-stage profile requires fixed stages throughout".into());
                }
                fixed_stages = false;
            }
            let r = schedule.forcing[streams + WIDTH * k] as usize;
            if schedule.forcing[streams + WIDTH * k + 1] != 0. {
                group = k;
            }
            if schedule.network != 0 {
                let pos = schedule.network as usize + k;
                for link in (indices[pos] as usize..indices[pos + 1] as usize).step_by(3) {
                    if (indices[link] as usize) < group {
                        return Err("connection crosses independent routing groups".into());
                    }
                }
            }
            if step == 0 {
                indices[slots - 1 - k] = indices[slots + r];
                indices[slots + r] = k as i32;
            } else {
                let first =
                    schedule.steps[0].prescribed as usize + schedule.fixed - schedule.upload;
                if schedule.forcing[first + WIDTH * k] != r as f64 {
                    return Err("stream mapping changed".into());
                }
            }
        }
    }

    // Prove restraint even if every unconfined horizontal face closes.
    // Count only persistent GHB rows, vertical faces and fully confined
    // horizontal faces. Stream and storage tangents are never anchors here.
    let height = &schedule.forcing[2 * n + schedule.fixed..3 * n + 2 * schedule.fixed];
    let mut grounded = vec![false; n];
    let mut stack = Vec::new();
    fn neighbour(
        i: usize,
        k: usize,
        p: &Params,
        indices: &[i32],
        input: &[f64],
        height: &[f64],
    ) -> i32 {
        let n = p[0] as usize;
        let slot = k * n + i;
        let j = indices[p[2] as usize + slot];
        if j == -1 || input[p[3] as usize + slot] <= 0. {
            return -1;
        }
        let other = if j >= 0 {
            indices[n + j as usize] as usize
        } else {
            n + (-2 - j) as usize
        };
        if !height.is_empty()
            && k % 3 != 2
            && (height[indices[n + i] as usize] > 0. || height[other] > 0.)
        {
            return -1;
        }
        j
    }
    // First prove restraint without any convertible horizontal face.
    // If that is impossible, prove it on the complete positive stencil
    // and require every such face in every GPU residual evaluation.
    // An unrestrained saturated component still fails before upload.
    let components = loop {
        grounded.fill(false);
        let height = if schedule.require_open_faces {
            &[][..]
        } else {
            height
        };
        let mut complete = true;
        let mut components = 0;
        for root in 0..n {
            if grounded[root] {
                continue;
            }
            components += 1;
            let mut restrained = false;
            grounded[root] = true;
            stack.push(root);
            while let Some(i) = stack.pop() {
                restrained |= anchored[indices[n + i] as usize];
                for k in 0..6 {
                    let j = neighbour(i, k, p, indices, input, height);
                    if j < -1 {
                        restrained = true;
                    } else if j >= 0 && !grounded[j as usize] {
                        grounded[j as usize] = true;
                        stack.push(j as usize);
                    }
                }
            }
            if !restrained {
                complete = false;
                break;
            }
        }
        if complete {
            break components;
        }
        if schedule.require_open_faces {
            return Err("cannot prove grounding for streamed component".into());
        }
        schedule.require_open_faces = true;
    };
    // A connected permanent graph remains connected if any wet horizontal
    // faces close. With no prescribed heads, the GHB share alone is a
    // lower bound on the mean restraint from GHB, storage and packages.
    // The application independently checks the full instantaneous mean.
    if fixed_stages && !schedule.require_open_faces && components == 1 && schedule.fixed == 0 {
        let mut previous = None;
        for step in &mut schedule.steps {
            if let Some((address, bits)) = previous {
                if step.ghb == address {
                    step.shared_ghb_bits = bits;
                    continue;
                }
            }
            let start = step.ghb as usize - schedule.upload;
            let mean = schedule.forcing[start..start + n].iter().sum::<f64>() / n as f64;
            if !mean.is_finite() {
                return Err("nonfinite GHB restraint".into());
            }
            step.shared_ghb_bits = mean.to_bits();
            previous = Some((step.ghb, step.shared_ghb_bits));
        }
    }
    Ok(())
}
