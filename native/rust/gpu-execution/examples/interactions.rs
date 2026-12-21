// SPDX-License-Identifier: AGPL-3.0-only
//! All-pairs harmonic forces with a symmetric 3x3 stiffness matrix.
//! Each worker owns one vector. Zero self-displacements need no branch.
use gpu_execution::{kernel, Device, DeviceStats, Result, Target};
use serde_json::{json, Value};
use std::{env, time::Instant};

#[kernel]
fn forces(
    i: usize,
    #[vectors(3)] positions: &[f32],
    #[vectors(3)] output: &mut [f32],
    #[extent(0)] count: i32,
) {
    let row = i * 3usize;
    let x = positions[row];
    let y = positions[row + 1usize];
    let z = positions[row + 2usize];
    let mut fx = 0.0f32;
    let mut fy = 0.0f32;
    let mut fz = 0.0f32;
    let mut j = 0i32;
    while j < count {
        let other = j as usize * 3usize;
        let dx = positions[other] - x;
        let dy = positions[other + 1usize] - y;
        let dz = positions[other + 2usize] - z;
        fx += dx + 0.5f32 * dy;
        fy += 0.5f32 * dx + 2.0f32 * dy - 0.25f32 * dz;
        fz += dz - 0.25f32 * dy;
        j += 1i32;
    }
    output[row] = fx;
    output[row + 1usize] = fy;
    output[row + 2usize] = fz;
}

// Independent O(N) solution using K (sum_j x_j - N x_i), evaluated in
// integer units of 1/128. Each FP32 partial sum is exact for N <= 16384
// because 62 * 11 * 16384 < 2^24, including every intermediate.
fn verify(x: &[f32], force: &[f32]) -> Result<()> {
    if force.len() != x.len() {
        return Err("incomplete force field".into());
    }
    let n = (x.len() / 3) as i64;
    let mut sums = [0i64; 3];
    for (i, value) in x.iter().enumerate() {
        sums[i % 3] += (*value * 32.0) as i64;
    }
    let matrix = [[4, 2, 0], [2, 8, -1], [0, -1, 4]];
    let mut net = [0i64; 3];
    for (i, particle) in x.chunks_exact(3).enumerate() {
        for axis in 0..3 {
            let mut expected = 0;
            for k in 0..3 {
                expected += matrix[axis][k] * (sums[k] - n * (particle[k] * 32.0) as i64);
            }
            let actual = force[3 * i + axis];
            if actual != expected as f32 / 128.0 {
                return Err(format!(
                    "particle {i} axis {axis}: {actual}, expected {expected}/128"
                ));
            }
            net[axis] += (actual * 128.0) as i64;
        }
    }
    if net != [0; 3] {
        return Err("nonzero total internal force".into());
    }
    Ok(())
}

fn counters(a: DeviceStats, b: DeviceStats) -> Value {
    json!({
        "dispatches": b.dispatches - a.dispatches,
        "synchronizations": b.synchronizations - a.synchronizations,
        "h2d_bytes": b.h2d_bytes - a.h2d_bytes,
        "d2h_bytes": b.d2h_bytes - a.d2h_bytes,
        "d2d_bytes": b.d2d_bytes - a.d2d_bytes,
    })
}

fn size(value: Option<String>, default: usize) -> Result<usize> {
    match value {
        Some(text) => text.parse().map_err(|_| "expected an integer".into()),
        None => Ok(default),
    }
}

fn main() -> Result<()> {
    let start = Instant::now();
    let mut args = env::args().skip(1);
    let selector = args.next().unwrap_or("cpu".into());
    let n = size(args.next(), 1025)?;
    let repeats = size(args.next(), 10)?;
    if !(2..=16_384).contains(&n) || repeats == 0 || args.next().is_some() {
        return Err("usage: interactions TARGET [PARTICLES 2..16384] [POSITIVE_REPEATS]".into());
    }
    let target: Target = selector.parse()?;
    let device = Device::open(target)?;
    let mut positions = Vec::with_capacity(n * 3);
    for i in 0..n {
        for value in [i % 63, (i * 17) % 59, (i * 23) % 61] {
            positions.push((value as f32 - 31.0) / 32.0);
        }
    }
    let mut output = device.empty(positions.len())?;
    let setup = start.elapsed().as_secs_f64();
    let before = device.stats();
    let timer = Instant::now();
    let input = device.upload(&positions)?;
    device.synchronize()?;
    let upload = timer.elapsed().as_secs_f64();
    let uploaded = device.stats();
    let timer = Instant::now();
    forces(&device, n, &input, &mut output)?;
    device.synchronize()?;
    let first = timer.elapsed().as_secs_f64();
    let warm = device.stats();
    let timer = Instant::now();
    for _ in 0..repeats {
        forces(&device, n, &input, &mut output)?;
    }
    device.synchronize()?;
    let elapsed = timer.elapsed().as_secs_f64();
    let finished = device.stats();
    let timer = Instant::now();
    let field = output.read()?;
    let read = timer.elapsed().as_secs_f64();
    let total = start.elapsed().as_secs_f64();
    verify(&positions, &field)?;
    if finished.h2d_count != warm.h2d_count
        || finished.d2h_count != warm.d2h_count
        || finished.synchronizations != warm.synchronizations + 1
        || (target != Target::Cpu && finished.dispatches - warm.dispatches != repeats)
    {
        return Err("unexpected dispatch, synchronization or host transfer in timed batch".into());
    }
    println!(
        "{}",
        json!({
            "workload": "harmonic_particles", "precision": "f32", "particles": n,
            "repeats": repeats, "device": selector, "adapter": device.adapter(),
            "software_vulkan": target == Target::VulkanSoftware, "debug": cfg!(debug_assertions),
            "execution": if target == Target::Cpu {"native_cpu"} else {"native_accelerator"},
            "setup_s": setup, "upload_s": upload, "first_launch_and_sync_s": first,
            "steady_batch_s": elapsed, "steady_iteration_s": elapsed / repeats as f64,
            "readback_s": read, "end_to_end_s": total, "max_abs_error": 0.0,
            "directed_pairs_per_s": (n * (n - 1)) as f64 * repeats as f64 / elapsed,
            "peak_buffer_bytes": device.stats().peak_bytes,
            "upload": counters(before, uploaded), "cold": counters(uploaded, warm),
            "steady": counters(warm, finished), "readback": counters(finished, device.stats())
        })
    );
    Ok(())
}
