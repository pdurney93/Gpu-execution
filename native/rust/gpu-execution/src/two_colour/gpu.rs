// SPDX-License-Identifier: AGPL-3.0-only
use super::{Operator, Transfer};
use crate::{accelerator::count, Buffer, Result, LANES};
use cubecl::prelude::*;

#[cube]
fn adjacent(
    t: usize,
    links: &[i32],
    fields: &[f64],
    x: &mut [f64],
    #[comptime] width: usize,
) -> f64 {
    let mut sum = 0.0f64;
    let mut partial = 0.0f64;
    #[unroll]
    for k in 0usize..width {
        if k % 4usize == 0usize {
            sum += partial;
            partial = 0.0f64;
        }
        let pos = k * x.len() + t;
        let j = links[pos];
        if j >= 0i32 {
            partial += fields[pos] * x[j as usize];
        }
    }
    sum + partial
}

// The constructor proves that each invocation writes one distinct row
// and reads only the opposite colour. The queue orders successive colours.
#[cube(launch)]
fn sweep(
    links: &[i32],
    fields: &[f64],
    b: &[f64],
    x: &mut [f64],
    base: u32,
    size: u32,
    #[comptime] width: usize,
    #[comptime] first: bool,
) {
    let i = ABSOLUTE_POS;
    if i < size as usize {
        let t = i + base as usize;
        let mut rhs = b[t];
        if !comptime!(first) {
            rhs += adjacent(t, links, fields, x, width);
        }
        x[t] = rhs * fields[(width + 1usize) * x.len() + t];
    }
}

#[cube(launch)]
fn residual(
    links: &[i32],
    fields: &[f64],
    b: &[f64],
    x: &mut [f64],
    r: &mut [f64],
    #[comptime] width: usize,
) {
    let t = ABSOLUTE_POS;
    if t < r.len() {
        r[t] = b[t] + adjacent(t, links, fields, x, width) - fields[width * x.len() + t] * x[t];
    }
}

#[cube(launch)]
fn gather(children: &[i32], r: &[f64], rhs: &mut [f64], #[comptime] width: usize) {
    let i = ABSOLUTE_POS;
    if i < rhs.len() {
        let mut sum = 0.0f64;
        #[unroll]
        for k in 0usize..width {
            let j = children[k * rhs.len() + i];
            if j >= 0i32 {
                sum += r[j as usize];
            }
        }
        rhs[i] = sum;
    }
}

#[cube(launch)]
fn prolong(parent: &[i32], coarse: &[f64], x: &mut [f64], gain: f64) {
    let i = ABSOLUTE_POS;
    if i < parent.len() {
        x[i] += gain * coarse[parent[i] as usize];
    }
}

fn relax(
    op: &Operator,
    b: &Buffer<f64>,
    x: &mut Buffer<f64>,
    red: bool,
    first: bool,
) -> Result<()> {
    let (base, n) = if red {
        (0, op.red)
    } else {
        (op.red, op.n - op.red)
    };
    if n == 0 {
        return Ok(());
    }
    let d = b.device();
    let gpu = d.accelerator().ok_or("missing Vulkan session")?;
    sweep::launch(
        &gpu.client,
        count(n),
        CubeDim::new_1d(LANES),
        op.links.arg(),
        op.fields.arg(),
        b.arg(),
        x.arg(),
        base as u32,
        n as u32,
        op.width,
        first,
    );
    d.submitted();
    Ok(())
}

pub(super) fn visit(
    levels: &mut [(Operator, Option<Transfer>)],
    pairs: usize,
    b: &Buffer<f64>,
    x: &mut Buffer<f64>,
) -> Result<()> {
    let ((op, transfer), rest) = levels.split_first_mut().unwrap();
    x.invalidate();
    relax(op, b, x, true, true)?;
    if let Some(plan) = transfer {
        relax(op, b, x, false, false)?;
        let d = b.device();
        let gpu = d.accelerator().ok_or("missing Vulkan session")?;
        let lanes = CubeDim::new_1d(LANES);
        if op.red > 0 {
            plan.residual.invalidate();
            residual::launch(
                &gpu.client,
                count(op.red),
                lanes,
                op.links.arg(),
                op.fields.arg(),
                b.arg(),
                x.arg(),
                plan.residual.arg(),
                op.width,
            );
            d.submitted();
        }
        plan.rhs.invalidate();
        gather::launch(
            &gpu.client,
            count(plan.rhs.len()),
            lanes,
            plan.children.arg(),
            plan.residual.arg(),
            plan.rhs.arg(),
            plan.children.len() / plan.rhs.len(),
        );
        d.submitted();
        visit(rest, pairs, &plan.rhs, &mut plan.correction)?;
        if op.red > 0 {
            prolong::launch(
                &gpu.client,
                count(op.red),
                lanes,
                plan.parent.arg(),
                plan.correction.arg(),
                x.arg(),
                plan.gain,
            );
            d.submitted();
        }
        relax(op, b, x, false, false)?;
        relax(op, b, x, true, false)?;
    } else {
        for _ in 0..pairs {
            relax(op, b, x, false, false)?;
            relax(op, b, x, true, false)?;
        }
    }
    Ok(())
}
