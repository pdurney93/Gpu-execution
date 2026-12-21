// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Modified from NVIDIA Warp v1.17.0 (Apache-2.0), warp/examples/core/example_wave.py.
// Rust port with resident buffers, interleaved vertices and headless field output.
// See native/third_party_licenses/NVIDIA-Warp-Apache-2.0.txt.
use gpu_execution::{kernel, Device};
use std::{
    env,
    error::Error,
    fs::File,
    io::{BufWriter, Write},
};

const WIDTH: usize = 128;
const HEIGHT: usize = 128;
const POINTS: usize = WIDTH * HEIGHT;
const SUBSTEPS: usize = 16;
const DT: f64 = (1.0 / 60.0) / SUBSTEPS as f64;
const SPACING: f64 = 0.1;

#[kernel]
fn displace(
    i: usize,
    current: &mut [f32],
    previous: &mut [f32],
    width: i32,
    cx: f32,
    cy: f32,
    radius: f32,
    magnitude: f32,
    phase: f32,
) {
    let dx = (i as i32 % width) as f32 - cx;
    let dy = (i as i32 / width) as f32 - cy;
    if dx * dx + dy * dy < radius * radius {
        let value = magnitude * phase.sin();
        current[i] = value;
        previous[i] = value;
    }
}

#[kernel]
fn solve(
    i: usize,
    previous: &mut [f32],
    current: &[f32],
    width: i32,
    height: i32,
    inv_cell: f32,
    speed: f32,
    damping: f32,
    dt: f32,
) {
    let x = i as i32 % width;
    let y = i as i32 / width;
    let left = y * width + (x - 1i32).max(0i32);
    let right = y * width + (x + 1i32).min(width - 1i32);
    let down = (y - 1i32).max(0i32) * width + x;
    let up = (y + 1i32).min(height - 1i32) * width + x;
    let h = current[i];
    let old = previous[i];
    let ddx = current[right as usize] - 2.0f32 * h + current[left as usize];
    let ddy = current[up as usize] - 2.0f32 * h + current[down as usize];
    let laplacian = (ddx + ddy) * inv_cell * inv_cell;
    previous[i] = 2.0f32 * h - old + dt * dt * (speed * laplacian - damping * (h - old));
}

#[kernel]
fn update(i: usize, heights: &[f32], #[vectors(3)] vertices: &mut [f32]) {
    vertices[3usize * i + 1usize] = heights[i];
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1).peekable();
    let (substeps, unit) = if args.peek().map(String::as_str) == Some("--single-step") {
        args.next();
        (1, "step")
    } else {
        (SUBSTEPS, "frame")
    };
    let target = args.next().unwrap_or("cpu".into());
    let device = Device::open(target.parse()?)?;
    let output = args.next();
    let mut frames = Vec::new();
    for arg in args {
        let frame = arg.parse::<usize>()?;
        if frame <= frames.last().copied().unwrap_or(0) {
            return Err("expected increasing, positive frame numbers".into());
        }
        frames.push(frame);
    }
    if frames.is_empty() {
        frames.push(1);
    }
    let mut grid0 = device.zeros::<f32>(POINTS)?;
    let mut grid1 = device.zeros::<f32>(POINTS)?;
    let mut vertices = Vec::with_capacity(3 * POINTS);
    for z in 0..HEIGHT {
        for x in 0..WIDTH {
            vertices.extend([
                (x as f64 * SPACING) as f32,
                0.0,
                (z as f64 * SPACING) as f32,
            ]);
        }
    }
    let mut mesh = device.upload(&vertices)?;
    let mut time = 0.0f64;
    let mut frame = 0;
    for checkpoint in frames {
        while frame < checkpoint {
            for _ in 0..substeps {
                let cx = WIDTH as f64 / 2.0 + time.sin() * WIDTH as f64 / 3.0;
                let cy = HEIGHT as f64 / 2.0 + time.cos() * HEIGHT as f64 / 3.0;
                displace(
                    &device,
                    POINTS,
                    &mut grid0,
                    &mut grid1,
                    WIDTH as i32,
                    cx as f32,
                    cy as f32,
                    10.0,
                    0.5,
                    -std::f32::consts::FRAC_PI_2,
                )?;
                solve(
                    &device,
                    POINTS,
                    &mut grid0,
                    &grid1,
                    WIDTH as i32,
                    HEIGHT as i32,
                    (1.0 / SPACING) as f32,
                    1.0,
                    0.0,
                    DT as f32,
                )?;
                std::mem::swap(&mut grid0, &mut grid1);
                time += DT;
            }
            update(&device, POINTS, &grid0, &mut mesh)?;
            frame += 1;
        }
        let h = grid0.read()?;
        let old = grid1.read()?;
        let xyz = mesh.read()?;
        let mut snapshot = if let Some(dir) = &output {
            let path = std::path::Path::new(dir).join(format!("{unit}-{frame}.f32"));
            Some(BufWriter::new(File::create_new(path)?))
        } else {
            None
        };
        for &value in h.iter().chain(&old).chain(&xyz) {
            if !value.is_finite() {
                return Err("non-finite wave field".into());
            }
            if let Some(writer) = &mut snapshot {
                writer.write_all(&value.to_le_bytes())?;
            }
        }
        if let Some(writer) = &mut snapshot {
            writer.flush()?;
        }
        assert_eq!(xyz.len(), 3 * POINTS);
        for i in 0..POINTS {
            assert_eq!(xyz[3 * i], vertices[3 * i]);
            assert_eq!(xyz[3 * i + 1], h[i]);
            assert_eq!(xyz[3 * i + 2], vertices[3 * i + 2]);
        }
        let mut norm = 0.0;
        for value in h {
            norm += f64::from(value).powi(2);
        }
        if norm == 0.0 {
            return Err("missing displacement".into());
        }
        println!(
            "{} {unit} {frame}, time {time:.6}, sum(h²) {norm:.9}, {} launches, {:?}",
            device.adapter(),
            device.launches(),
            device.stats()
        );
    }
    Ok(())
}
