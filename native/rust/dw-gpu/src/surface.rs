// SPDX-License-Identifier: AGPL-3.0-only
//! Local-inertia surface flow. One thread per cell, two positive faces.
//! Separate passes keep all donor fluxes consistent without floating atomics.
// CubeCL kernels support remainder but do not lower usize::is_multiple_of.
#![allow(clippy::too_many_arguments, clippy::manual_is_multiple_of)]
type Buffer = gpu_execution::accelerator::RawBuffer<f64>;
use crate::{kernels::LANES, Gpu};
use cubecl::prelude::*;
use dw_core::surface::{LocalInertia, SurfaceBackend, SurfaceState};

#[cube]
fn face(
    h: &[f64],
    z: &[f64],
    n2: &[f64],
    i: usize,
    j: usize,
    old: f64,
    transverse: f64,
    dx: f64,
    dt: f64,
    #[comptime] rounded: bool,
) -> f64 {
    let mut result = 0.0f64;
    if n2[i] >= 0.0 && n2[j] >= 0.0 {
        let left = z[i] + h[i];
        let right = z[j] + h[j];
        let depth = f64::max(left, right) - f64::max(z[i], z[j]);
        if depth >= 1.0e-4 {
            let speed = f64::sqrt(old * old + transverse * transverse);
            // No reliance on GLSL pow (single precision). The fractional
            // part of the recorded exponent is exactly sum(4^-k, k=1..11).
            let mut root = 1.0f64;
            if rounded {
                #[unroll]
                for _ in 0..11 {
                    root = f64::sqrt(f64::sqrt(depth * root));
                }
            } else {
                // Seed the cube root at h^(5/16) then refine in FP64.
                let half = f64::sqrt(depth);
                let eighth = f64::sqrt(f64::sqrt(half));
                root = f64::sqrt(half * eighth);
                #[unroll]
                for _ in 0..6 {
                    root = (2.0 * root + depth / (root * root)) / 3.0;
                }
            }
            let resistance = (n2[i] + n2[j]) * 0.5;
            let friction = 9.80665f64 * resistance * dt * speed / (depth * depth * root);
            result = (old - 9.80665f64 * depth * dt * ((right - left) / dx)) / (1.0 + friction);
        }
    }
    result
}

#[cube(launch)]
pub fn li_momentum(
    h: &[f64],
    z: &[f64],
    n2: &[f64],
    old: &[f64],
    q: &mut [f64],
    width: u32,
    dx: f64,
    dy: f64,
    dt: f64,
    #[comptime] rounded: bool,
) {
    let i = ABSOLUTE_POS;
    let w = width as usize;
    let n = h.len();
    if i < n {
        let mut x = 0.0f64;
        let mut y = 0.0f64;
        if i % w + 1 < w {
            let mut t = old[n + i] + old[n + i + 1];
            if i >= w {
                t += old[n + i - w] + old[n + i + 1 - w];
            }
            x = face(h, z, n2, i, i + 1, old[i], t * 0.25, dx, dt, rounded);
        }
        if i + w < n {
            let mut t = old[i] + old[i + w];
            if i % w > 0 {
                t += old[i - 1] + old[i + w - 1];
            }
            y = face(h, z, n2, i, i + w, old[n + i], t * 0.25, dy, dt, rounded);
        }
        q[i] = x;
        q[n + i] = y;
    }
}

#[cube(launch)]
pub fn li_limit(h: &[f64], q: &[f64], lim: &mut [f64], width: u32, dx: f64, dy: f64, dt: f64) {
    let i = ABSOLUTE_POS;
    let w = width as usize;
    let n = h.len();
    if i < n {
        let mut outward = f64::max(q[i], 0.0) * dy + f64::max(q[n + i], 0.0) * dx;
        if i % w > 0 {
            outward += f64::max(-q[i - 1], 0.0) * dy;
        }
        if i >= w {
            outward += f64::max(-q[n + i - w], 0.0) * dx;
        }
        let mut a = 1.0f64;
        if outward > 0.0 {
            a = f64::min(a, h[i] * dx * dy / (dt * outward + 1.0e-12));
        }
        lim[i] = a;
    }
}

#[cube]
fn limit(q: f64, lim: &[f64], i: usize, j: usize) -> f64 {
    let mut factor = lim[i];
    if q < 0.0 {
        factor = lim[j];
    }
    q * factor
}

#[cube(launch)]
pub fn li_update(
    h: &[f64],
    q: &[f64],
    lim: &[f64],
    depth: &mut [f64],
    out: &mut [f64],
    width: u32,
    dx: f64,
    dy: f64,
    dt: f64,
) {
    let i = ABSOLUTE_POS;
    let w = width as usize;
    let n = h.len();
    if i < n {
        let mut west = 0.0f64;
        let mut north = 0.0f64;
        if i % w > 0 {
            west = limit(q[i - 1], lim, i - 1, i);
        }
        if i >= w {
            north = limit(q[n + i - w], lim, i - w, i);
        }
        let east = limit(q[i], lim, i, i + 1);
        let south = limit(q[n + i], lim, i, i + w);
        out[i] = east;
        out[n + i] = south;
        depth[i] = h[i] + dt * ((west - east) / dx + (north - south) / dy);
    }
}

impl SurfaceBackend for Gpu {
    fn advance_surface(&mut self, s: LocalInertia<'_>) -> dw_core::Result<SurfaceState> {
        s.validate()?;
        let n = s.depth.len();
        if 2 * n > self.device.max_len {
            return Err("surface face planes exceed the adapter buffer limit".into());
        }
        let client = &self.device.client;
        let upload = |v: &[f64]| {
            let b = Buffer::new(client, v.len());
            b.write(client, v);
            b
        };
        let h = upload(s.depth);
        let z = upload(s.bed);
        let n2 = upload(s.resistance);
        let old = upload(s.previous);
        let q = Buffer::new(client, 2 * n);
        let lim = Buffer::new(client, n);
        let depth = Buffer::new(client, n);
        let out = Buffer::new(client, 2 * n);
        let dim = CubeDim::new_1d(LANES);
        let w = s.width as u32;
        li_momentum::launch(
            client,
            h.count(),
            dim,
            h.arg(),
            z.arg(),
            n2.arg(),
            old.arg(),
            q.arg(),
            w,
            s.dx,
            s.dy,
            s.dt,
            s.floodwarp_exponent,
        );
        li_limit::launch(
            client,
            h.count(),
            dim,
            h.arg(),
            q.arg(),
            lim.arg(),
            w,
            s.dx,
            s.dy,
            s.dt,
        );
        li_update::launch(
            client,
            h.count(),
            dim,
            h.arg(),
            q.arg(),
            lim.arg(),
            depth.arg(),
            out.arg(),
            w,
            s.dx,
            s.dy,
            s.dt,
        );
        let read = |b: Buffer| -> dw_core::Result<Vec<f64>> {
            let bytes = client
                .read_one(b.handle())
                .map_err(|e| format!("surface readback failed: {e:?}"))?;
            Ok(f64::from_bytes(&bytes).to_vec())
        };
        let state = SurfaceState {
            depth: read(depth)?,
            discharge: read(out)?,
        };
        self.systems += 1;
        self.batches += 1;
        Ok(state)
    }
}
