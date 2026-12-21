// SPDX-License-Identifier: AGPL-3.0-only
//! Compare per-step and batched synchronization on an identical CSR iteration.
use gpu_execution::{kernel, Device, Result, Target};
use serde_json::json;
use std::{env, mem, time::Instant};

#[kernel]
fn advance(
    i: usize,
    #[csr_offsets(true)] offsets: &[i32],
    columns: &[i32],
    #[csr_values(offsets, true)] weights: &[f32],
    #[segmented(offsets, columns)] current: &[f32],
    bias: &[f32],
    next: &mut [f32],
) {
    let mut entry = offsets[i];
    let end = offsets[i + 1usize];
    let mut value = bias[i];
    while entry < end {
        let j = columns[entry as usize] as usize;
        value += current[j] * weights[entry as usize];
        entry += 1i32;
    }
    next[i] = value;
}

fn solution(i: usize) -> f32 {
    ((i % 31) as f32 - 15.0) / 16.0
}

fn main() -> Result<()> {
    let start = Instant::now();
    let mut args = env::args().skip(1);
    let selector = args.next().unwrap_or("cpu".into());
    let rows = args
        .next()
        .unwrap_or("100003".into())
        .parse::<usize>()
        .map_err(|_| "invalid row count")?;
    if !(4..=10_000_000).contains(&rows) || args.next().is_some() {
        return Err("usage: csr_iteration TARGET [ROWS 4..10000000]".into());
    }
    let target = selector.parse::<Target>()?;
    let device = Device::open(target)?;
    let setup = start.elapsed().as_secs_f64();

    // x(k+1) = A x(k) + b, where A has row sum 1/2 and b = (I-A)s.
    // Starting at s+1 makes x(k)=s+2^-k. Up to 16 iterations, all
    // operands and partial sums fit exactly in a binary32 significand.
    const STEPS: usize = 16;
    let construction = Instant::now();
    let mut starts = vec![0i32];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let mut initial = Vec::with_capacity(rows);
    let mut rhs = Vec::with_capacity(rows);
    for i in 0..rows {
        let count = 1usize << (i % 3);
        let weight = 0.5 / count as f32;
        let mut b = solution(i);
        for k in 0..count {
            let j = (i * 131 + k + 17) % rows;
            indices.push(j as i32);
            values.push(weight);
            b -= solution(j) * weight;
        }
        starts.push(indices.len() as i32);
        initial.push(solution(i) + 1.0);
        rhs.push(b);
    }
    let construction_s = construction.elapsed().as_secs_f64();
    let upload = Instant::now();
    let offsets = device.from_vec(starts)?;
    let columns = device.from_vec(indices)?;
    let weights = device.from_vec(values)?;
    let bias = device.from_vec(rhs)?;
    let mut current = device.upload(&initial)?;
    let mut next = device.empty(rows)?;
    device.synchronize()?;
    let upload_s = upload.elapsed().as_secs_f64();

    let cold = Instant::now();
    let before = device.stats();
    advance(
        &device, rows, &offsets, &columns, &weights, &current, &bias, &mut next,
    )?;
    device.synchronize()?;
    let first_s = cold.elapsed().as_secs_f64();
    let warmed = device.stats();
    let mut runs = vec![];
    for per_step in [true, false] {
        current.write(&initial)?;
        device.synchronize()?;
        let base = device.stats();
        let timer = Instant::now();
        for step in 1..=STEPS {
            advance(
                &device, rows, &offsets, &columns, &weights, &current, &bias, &mut next,
            )?;
            mem::swap(&mut current, &mut next);
            if per_step || step == STEPS {
                device.synchronize()?;
            }
        }
        let elapsed = timer.elapsed().as_secs_f64();
        let end = device.stats();
        let read = Instant::now();
        let field = current.read()?;
        let read_s = read.elapsed().as_secs_f64();
        for (i, &actual) in field.iter().enumerate() {
            let expected = solution(i) + 1.0 / (1usize << STEPS) as f32;
            if actual != expected {
                return Err(format!("row {i} expected {expected}, got {actual}"));
            }
        }
        let dispatches = end.dispatches - base.dispatches;
        let syncs = end.synchronizations - base.synchronizations;
        if dispatches != STEPS
            || syncs != if per_step { STEPS } else { 1 }
            || end.validation_dispatches != base.validation_dispatches
            || end.h2d_count != base.h2d_count
            || end.d2h_count != base.d2h_count
        {
            return Err("unexpected dispatch, validation, synchronization or host transfer".into());
        }
        runs.push(json!({
            "synchronize_each_step": per_step, "execution_s": elapsed,
            "dispatches": dispatches, "synchronizations": syncs, "max_abs_error": 0.0,
            "timed_h2d_bytes": end.h2d_bytes - base.h2d_bytes,
            "timed_d2h_bytes": end.d2h_bytes - base.d2h_bytes,
            "timed_d2d_bytes": end.d2d_bytes - base.d2d_bytes, "readback_s": read_s,
            "readback_bytes": device.stats().d2h_bytes - end.d2h_bytes
        }));
    }
    println!(
        "{}",
        json!({
            "workload": "csr_fixed_point", "execution": "native", "precision": "f32",
            "device": selector, "adapter": device.adapter(), "software_vulkan": target == Target::VulkanSoftware,
            "debug": cfg!(debug_assertions), "rows": rows, "entries": columns.len(), "steps": STEPS,
            "setup_s": setup, "construction_s": construction_s, "upload_s": upload_s,
            "upload_bytes": before.h2d_bytes, "first_dispatch_and_sync_s": first_s,
            "cold_validation_dispatches": warmed.validation_dispatches - before.validation_dispatches,
            "cold_readback_bytes": warmed.d2h_bytes - before.d2h_bytes,
            "peak_buffer_bytes": device.stats().peak_bytes, "runs": runs,
            "end_to_end_s": start.elapsed().as_secs_f64()
        })
    );
    Ok(())
}
