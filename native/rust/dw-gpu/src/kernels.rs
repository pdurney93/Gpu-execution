// SPDX-License-Identifier: AGPL-3.0-only
//! FP64 kernels on flat, row-major buffers. A zero diagonal denotes a
//! constrained row. No warp size assumptions, floating atomics or scatters.
#![allow(clippy::too_many_arguments)]
use cubecl::prelude::*;

pub use gpu_execution::LANES;

#[cube]
fn apply(east: &[f64], south: &[f64], d: &[f64], x: &[f64], w: usize, i: usize) -> f64 {
    let mut ax = d[i] * x[i];
    if east[i] > 0.0 {
        ax -= east[i] * x[i + 1];
    }
    if i > 0 {
        ax -= east[i - 1] * x[i - 1];
    }
    if i >= w {
        ax -= south[i - w] * x[i - w];
    }
    if south[i] > 0.0 {
        ax -= south[i] * x[i + w];
    }
    ax
}

#[cube(launch)]
pub fn first_sweep(d: &[f64], b: &[f64], x: &mut [f64], weight: f64) {
    let i = ABSOLUTE_POS;
    if i < d.len() {
        let mut value = 0.0f64;
        if d[i] > 0.0 {
            value = weight * (1.0 / d[i]) * b[i];
        }
        x[i] = value;
    }
}

pub const PRODUCT: u32 = 0;
pub const RESIDUAL: u32 = 1;
pub const SMOOTH: u32 = 2;

#[cube(launch)]
pub fn stencil(
    east: &[f64],
    south: &[f64],
    d: &[f64],
    x: &[f64],
    b: &[f64],
    out: &mut [f64],
    width: u32,
    weight: f64,
    #[comptime] op: u32,
) {
    let i = ABSOLUTE_POS;
    if i < d.len() {
        let mut value = 0.0f64;
        if d[i] > 0.0 {
            let ax = apply(east, south, d, x, width as usize, i);
            if comptime!(op == PRODUCT) {
                value = ax;
            } else if comptime!(op == RESIDUAL) {
                value = b[i] - ax;
            } else {
                value = x[i] + weight * (1.0 / d[i]) * (b[i] - ax);
            }
        } else if comptime!(op == SMOOTH) {
            value = x[i];
        }
        out[i] = value;
    }
}

// Transpose of bilinear prolongation. The odd final fine cell of an
// even-sized dimension contributes twice to the repeated coarse edge.
#[cube]
fn row_dot(r: &[f64], w: usize, y: usize, x: usize) -> f64 {
    let i = y * w + x;
    let mut v = r[i];
    if x > 0 {
        v += 0.5 * r[i - 1];
    }
    if x + 1 < w {
        if x + 2 == w {
            v += r[i + 1];
        } else {
            v += 0.5 * r[i + 1];
        }
    }
    v
}

#[cube(launch)]
pub fn restrict(d: &[f64], r: &[f64], b: &mut [f64], width: u32, #[comptime] transpose: bool) {
    let i = ABSOLUTE_POS;
    if i < b.len() {
        let w = width as usize;
        let cw = w.div_ceil(2);
        let x = (i % cw) * 2;
        let y = (i / cw) * 2;
        let h = r.len() / w;
        let mut total = 0.0f64;
        if comptime!(transpose) {
            total = row_dot(r, w, y, x);
            if y > 0 {
                total += 0.5 * row_dot(r, w, y - 1, x);
            }
            if y + 1 < h {
                let below = row_dot(r, w, y + 1, x);
                if y + 2 == h {
                    total += below;
                } else {
                    total += 0.5 * below;
                }
            }
        } else {
            let mut count = 0.0f64;
            #[unroll]
            for dy in 0..2usize {
                #[unroll]
                for dx in 0..2usize {
                    if x + dx < w && y + dy < h {
                        let j = (y + dy) * w + x + dx;
                        if d[j] > 0.0 {
                            total += r[j];
                            count += 1.0;
                        }
                    }
                }
            }
            if count > 0.0 {
                total /= count;
            }
        }
        b[i] = total;
    }
}

#[cube(launch)]
pub fn prolong(d: &[f64], c: &[f64], x: &mut [f64], width: u32) {
    let i = ABSOLUTE_POS;
    if i < d.len() && d[i] > 0.0 {
        let w = width as usize;
        let cw = w.div_ceil(2);
        let row = i / w;
        let col = i % w;
        let j = row / 2;
        let k = col / 2;
        let below = usize::min(j + 1, c.len() / cw - 1);
        let right = usize::min(k + 1, cw - 1);
        let fy = (row % 2) as f64 * 0.5;
        let fx = (col % 2) as f64 * 0.5;
        x[i] += (1.0 - fx) * (1.0 - fy) * c[j * cw + k]
            + fx * (1.0 - fy) * c[j * cw + right]
            + (1.0 - fx) * fy * c[below * cw + k]
            + fx * fy * c[below * cw + right];
    }
}

// Every lane participates, including those beyond the end of a short grid.
#[cube]
fn sum(scratch: &mut [f64], value: f64) -> f64 {
    // CubeCL 0.11.4 lowers Shared<[f64]> to an invalid workgroup
    // pointer-to-pointer in SPIR-V. Use a disjoint storage span per group.
    let base = CUBE_POS * CUBE_DIM as usize;
    let lane = UNIT_POS as usize;
    scratch[base + lane] = value;
    sync_storage();
    let mut stride = CUBE_DIM as usize / 2;
    while stride > 0 {
        if lane < stride {
            scratch[base + lane] += scratch[base + lane + stride];
        }
        sync_storage();
        stride /= 2;
    }
    let result = scratch[base];
    sync_storage();
    result
}

// The small bottom grid runs as one workgroup. Only p is read across
// lanes. Publish it to storage before each stencil and finish all reads
// before replacing it. x, r and ap each have a single owner per element.
#[cube(launch)]
pub fn coarse(
    east: &[f64],
    south: &[f64],
    d: &[f64],
    x: &mut [f64],
    r: &mut [f64],
    p: &mut [f64],
    ap: &mut [f64],
    scratch: &mut [f64],
    width: u32,
    iterations: u32,
) {
    let lane = UNIT_POS as usize;
    let step = CUBE_DIM as usize;
    let mut local = 0.0f64;
    for i in range_stepped(lane, d.len(), step) {
        let mut v = 0.0f64;
        if d[i] > 0.0 {
            v = (1.0 / d[i]) * r[i];
            local += v * r[i];
        }
        p[i] = v;
    }
    let mut rho = sum(scratch, local);
    for _iteration in 0..iterations {
        sync_storage();
        let mut curvature = 0.0f64;
        for i in range_stepped(lane, d.len(), step) {
            if d[i] > 0.0 {
                let y = apply(east, south, d, &*p, width as usize, i);
                ap[i] = y;
                curvature += y * p[i];
            }
        }
        let pap = sum(scratch, curvature);
        sync_storage();
        let mut alpha = 0.0f64;
        if rho > 0.0 && pap > 1.0e-30 {
            alpha = rho / pap;
        }
        let mut next = 0.0f64;
        for i in range_stepped(lane, d.len(), step) {
            if d[i] > 0.0 {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                let z = (1.0 / d[i]) * r[i];
                ap[i] = z;
                next += r[i] * z;
            }
        }
        let new_rho = sum(scratch, next);
        let mut beta = 0.0f64;
        if rho > 0.0 && new_rho > 0.0 {
            beta = new_rho / rho;
        }
        rho = new_rho;
        for i in range_stepped(lane, d.len(), step) {
            if d[i] > 0.0 {
                p[i] = ap[i] + beta * p[i];
            }
        }
    }
}

// Two-stage dot products keep direction updates on the device. Blocks
// are reduced in a fixed tree without a dependence on subgroup width.
#[cube(launch)]
pub fn products(
    p: &[f64],
    ap: &[f64],
    r: &[f64],
    blocks: &mut [f64],
    scratch: &mut [f64],
    #[comptime] project: bool,
) {
    let mut pap = 0.0f64;
    let mut numerator = 0.0f64;
    let mut nonzero = 0.0f64;
    for i in range_stepped(ABSOLUTE_POS, p.len(), CUBE_COUNT * CUBE_DIM as usize) {
        pap += p[i] * ap[i];
        if comptime!(!project) {
            numerator += p[i] * r[i];
            if r[i] != 0.0 {
                nonzero = 1.0;
            }
        }
    }
    let a = sum(scratch, pap);
    let b = sum(scratch, numerator);
    let c = sum(scratch, nonzero);
    if UNIT_POS == 0 {
        let j = CUBE_POS * 3;
        blocks[j] = a;
        blocks[j + 1] = b;
        blocks[j + 2] = c;
    }
}

pub const PROJECT: u32 = 0;
pub const STEP: u32 = 1;
pub const COMBINE: u32 = 2;

// state = [scale, previous p.Ap, sticky curvature error]. K uses a
// separate state so a nested solve cannot destroy the FCG recurrence.
#[cube(launch)]
pub fn scale(
    blocks: &[f64],
    state: &mut [f64],
    scratch: &mut [f64],
    groups: u32,
    #[comptime] op: u32,
) {
    let mut a = 0.0f64;
    let mut b = 0.0f64;
    let mut c = 0.0f64;
    for k in range_stepped(UNIT_POS as usize, groups as usize, CUBE_DIM as usize) {
        a += blocks[3 * k];
        b += blocks[3 * k + 1];
        c += blocks[3 * k + 2];
    }
    let pap = sum(scratch, a);
    let num = sum(scratch, b);
    let nonzero = sum(scratch, c);
    if UNIT_POS == 0 {
        let mut factor = 0.0f64;
        if comptime!(op == PROJECT) {
            if state[1] > 0.0 {
                factor = -pap / state[1];
            }
        } else if comptime!(op == COMBINE) {
            if pap > 1.0e-30 && num > 0.0 {
                factor = num / pap;
            }
        } else {
            state[1] = pap;
            if pap > 0.0 && pap <= f64::MAX {
                factor = num / pap;
            } else if pap != 0.0 || nonzero != 0.0 {
                state[2] = 1.0;
            }
        }
        state[0] = factor;
    }
}

#[cube(launch)]
pub fn update(x: &mut [f64], y: &[f64], state: &[f64], #[comptime] project: bool) {
    let i = ABSOLUTE_POS;
    if i < x.len() {
        if comptime!(project) {
            x[i] = y[i] + state[0] * x[i];
        } else {
            x[i] += state[0] * y[i];
        }
    }
}

// General nonsymmetric matrix, with one row per thread. Repeated entries
// are summed in producer order. Column scaling is right preconditioning.
#[cube(launch)]
pub fn csr_product(
    offsets: &[i32],
    columns: &[i32],
    values: &[f64],
    inverse: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    let i = ABSOLUTE_POS;
    if i < x.len() {
        let mut ax = 0.0f64;
        for p in (offsets[i] as usize)..(offsets[i + 1] as usize) {
            let j = columns[p] as usize;
            ax += values[p] * (x[j] * inverse[j]);
        }
        y[i] = ax;
    }
}

#[cube(launch)]
pub fn normalize(x: &mut [f64], factor: f64) {
    let i = ABSOLUTE_POS;
    if i < x.len() {
        x[i] *= factor;
    }
}

#[cube(launch)]
pub fn axpy(x: &mut [f64], v: &[f64], inverse: &[f64], alpha: f64, #[comptime] precondition: bool) {
    let i = ABSOLUTE_POS;
    if i < x.len() {
        let mut value = v[i];
        if comptime!(precondition) {
            value *= inverse[i];
        }
        x[i] += alpha * value;
    }
}

#[cube(launch)]
pub fn dot_blocks(a: &[f64], b: &[f64], blocks: &mut [f64], scratch: &mut [f64]) {
    let mut partial = 0.0f64;
    for i in range_stepped(ABSOLUTE_POS, a.len(), CUBE_COUNT * CUBE_DIM as usize) {
        partial += a[i] * b[i];
    }
    let result = sum(scratch, partial);
    if UNIT_POS == 0 {
        blocks[CUBE_POS] = result;
    }
}
