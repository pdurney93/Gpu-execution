// SPDX-License-Identifier: AGPL-3.0-only
//! DWVK0007. A work item owns one chain. A free row has at most one
//! reach, so neither exchange nor the derivative requires a scatter.
use crate::{model::Params, schedule::Schedule, Result};

pub const WIDTH: usize = 10;
pub const OUTPUTS: usize = 5;

pub fn validate(records: &[f64], rows: usize) -> Result<()> {
    let mut seen = vec![false; rows];
    for (k, &[row, root, _, thickness, bed, manning, inflow, _, tol, limit]) in
        records.as_chunks::<WIDTH>().0.iter().enumerate()
    {
        if row < 0.
            || row >= rows as f64
            || row.fract() != 0.
            || std::mem::replace(&mut seen[row as usize], true)
            || !(root == 1. || (k > 0 && root == 0.))
            || thickness <= 0.
            || bed < 0.
            || (limit > 0. && (manning <= 0. || tol <= 0.))
            || (limit == 0. && (manning < 0. || tol < 0.))
            || inflow < 0.
            || limit.fract() != 0.
            || !(0. ..=10000.).contains(&limit)
        {
            return Err("invalid routed reach or duplicate groundwater cell".into());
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
    let slots = indices.len();
    i32::try_from(slots + n)?;
    indices.resize(slots + n, -1);
    let fixed_profile = std::env::var("DW_VK_PRESCRIBED_STAGE").as_deref() == Ok("1");
    let mut anchored = vec![true; n];
    for (step, record) in schedule.steps.iter().enumerate() {
        let ghb = record.ghb as usize - schedule.upload;
        for (r, anchor) in anchored.iter_mut().enumerate() {
            *anchor &= schedule.forcing[ghb + r] > 0.;
        }
        let streams = record.prescribed as usize + schedule.fixed - schedule.upload;
        for k in 0..schedule.reaches {
            if fixed_profile && schedule.forcing[streams + WIDTH * k + 9] != 0. {
                return Err("prescribed-stage profile requires fixed stages throughout".into());
            }
            let r = schedule.forcing[streams + WIDTH * k] as usize;
            if step != 0 && indices[slots + r] != k as i32 {
                return Err("stream mapping changed".into());
            }
            indices[slots + r] = k as i32;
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
        if k % 3 != 2 && (height[indices[n + i] as usize] > 0. || height[other] > 0.) {
            return -1;
        }
        j
    }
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
            return Err("cannot prove permanent grounding for streamed component".into());
        }
    }
    // A connected permanent graph remains connected if any wet horizontal
    // faces close. With no prescribed heads, the GHB share alone is a
    // lower bound on the mean restraint from GHB, storage and packages.
    // The application independently checks the full instantaneous mean.
    if fixed_profile && components == 1 && schedule.fixed == 0 {
        for step in &mut schedule.steps {
            let start = step.ghb as usize - schedule.upload;
            let mean = schedule.forcing[start..start + n].iter().sum::<f64>() / n as f64;
            if !mean.is_finite() {
                return Err("nonfinite GHB restraint".into());
            }
            step.shared_ghb_bits = mean.to_bits();
        }
    }
    Ok(())
}
