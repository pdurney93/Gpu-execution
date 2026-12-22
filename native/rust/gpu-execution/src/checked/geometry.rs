// SPDX-License-Identifier: AGPL-3.0-only
//! Device geometry operations. Input and output registers may overlap.
use cubecl::prelude::*;
use execution_ir::op;

#[cube]
fn voxel(input: &[f64], start: usize, x: u32, y: u32, z: u32) -> f32 {
    let mut value = input[start + 2usize] as f32;
    let mut child = 0usize;
    for i in 0..input[start + 1usize] as usize {
        let tile = start + 19usize + i * 5usize;
        if input[tile] as u32 == (x >> 12u32)
            && input[tile + 1usize] as u32 == (y >> 12u32)
            && input[tile + 2usize] as u32 == (z >> 12u32)
        {
            value = input[tile + 3usize] as f32;
            child = input[tile + 4usize] as usize;
        }
    }
    if child > 0usize {
        let slot = ((x >> 7u32) & 31u32) * 1024u32
            + ((y >> 7u32) & 31u32) * 32u32
            + ((z >> 7u32) & 31u32) * 1u32;
        let at = start + child + 2usize * (slot as usize);
        value = input[at] as f32;
        child = input[at + 1usize] as usize;
    }
    if child > 0usize {
        let slot = ((x >> 3u32) & 15u32) * 256u32
            + ((y >> 3u32) & 15u32) * 16u32
            + ((z >> 3u32) & 15u32) * 1u32;
        let at = start + child + 2usize * (slot as usize);
        value = input[at] as f32;
        child = input[at + 1usize] as usize;
    }
    if child > 0usize {
        let slot = ((x >> 0u32) & 7u32) * 64u32
            + ((y >> 0u32) & 7u32) * 8u32
            + ((z >> 0u32) & 7u32) * 1u32;
        let at = start + child + (slot as usize);
        value = input[at] as f32;
    }
    value
}

#[cube]
pub(super) fn volume(
    inst: u32,
    input: &[f64],
    start: usize,
    regs: &mut [f64],
    first: usize,
    target: usize,
    count: usize,
) -> i32 {
    let x = regs[first + 1usize * count] as f32;
    let y = regs[first + 2usize * count] as f32;
    let z = regs[first + 3usize * count] as f32;
    let mut error = 8i32;
    if inst == op::VOLUME_WORLD_TO_INDEX {
        let sx = x - input[start + 16usize] as f32;
        let sy = y - input[start + 17usize] as f32;
        let sz = z - input[start + 18usize] as f32;
        for k in 0..3usize {
            let row = start + 7usize + 3usize * k;
            let v = sx * input[row] as f32
                + sy * input[row + 1usize] as f32
                + sz * input[row + 2usize] as f32;
            regs[target + k * count] = v as f64;
        }
        error = 0i32;
    } else if inst == op::VOLUME_SAMPLE_GRAD_F
        && x.abs() < 2147483648.0f32
        && y.abs() < 2147483648.0f32
        && z.abs() < 2147483648.0f32
    {
        let mode = regs[first + 4usize * count];
        let mut value = 0.0f32;
        let mut gx = 0.0f32;
        let mut gy = 0.0f32;
        let mut gz = 0.0f32;
        if mode == 1.0f64 || mode == 0.0f64 {
            let mut bx = x.floor();
            let mut by = y.floor();
            let mut bz = z.floor();
            let mut samples = 8u32;
            if mode == 0.0f64 {
                bx = if x < 0.0f32 {
                    (x - 0.5f32).ceil()
                } else {
                    (x + 0.5f32).floor()
                };
                by = if y < 0.0f32 {
                    (y - 0.5f32).ceil()
                } else {
                    (y + 0.5f32).floor()
                };
                bz = if z < 0.0f32 {
                    (z - 0.5f32).ceil()
                } else {
                    (z + 0.5f32).floor()
                };
                samples = 1u32;
            }
            for k in 0..samples {
                let ix = (k >> 2u32) & 1u32;
                let iy = (k >> 1u32) & 1u32;
                let iz = (k >> 0u32) & 1u32;
                let v = voxel(
                    input,
                    start,
                    cell_bits(bx) + ix,
                    cell_bits(by) + iy,
                    cell_bits(bz) + iz,
                );
                if mode == 0.0f64 {
                    value = v;
                } else {
                    let wx = if ix == 0u32 {
                        1.0f32 - (x - bx)
                    } else {
                        x - bx
                    };
                    let wy = if iy == 0u32 {
                        1.0f32 - (y - by)
                    } else {
                        y - by
                    };
                    let wz = if iz == 0u32 {
                        1.0f32 - (z - bz)
                    } else {
                        z - bz
                    };
                    value += wx * wy * wz * v;
                    gx += (2.0f32 * ix as f32 - 1.0f32) * wy * wz * v;
                    gy += (2.0f32 * iy as f32 - 1.0f32) * wx * wz * v;
                    gz += (2.0f32 * iz as f32 - 1.0f32) * wx * wy * v;
                }
            }
            regs[target] = value as f64;
            regs[target + 1usize * count] = gx as f64;
            regs[target + 2usize * count] = gy as f64;
            regs[target + 3usize * count] = gz as f64;
            error = 0i32;
        }
    }
    error
}
// Closest-feature regions and angle-weighted normals follow Warp 1.17
// intersect.h and mesh.h. Skip slivers before normalizing.
#[cube]
pub(super) fn point(
    input: &[f64],
    data: usize,
    n: usize,
    regs: &mut [f64],
    first: usize,
    target: usize,
    count: usize,
) {
    let points = data + 3usize * n;
    let limit = regs[first + 4usize * count] as f32;
    let mut best = limit;
    let mut face_id = 0usize;
    let mut bv = 0.0f32;
    let mut bw = 0.0f32;
    let mut nx = 0.0f32;
    let mut ny = 0.0f32;
    let mut nz = 0.0f32;
    let mut dx = 0.0f32;
    let mut dy = 0.0f32;
    let mut dz = 0.0f32;
    let mut total = 0.0f32;
    for f in 0..n {
        let tri = data + 3usize * f;
        let p = points + 3usize * (input[tri] as usize);
        let q = points + 3usize * (input[tri + 1usize] as usize);
        let r = points + 3usize * (input[tri + 2usize] as usize);
        let mut ab = 0.0f32;
        let mut ac = 0.0f32;
        let mut bc = 0.0f32;
        for k in 0..3usize {
            let a = input[p + k] as f32;
            let b = input[q + k] as f32;
            let c = input[r + k] as f32;
            ab += (b - a) * (b - a);
            ac += (c - a) * (c - a);
            bc += (c - b) * (c - b);
        }
        total += ab.sqrt() + ac.sqrt() + bc.sqrt();
    }
    let eps = total / ((3usize * n).max(1usize) as f32) * 0.001f32;
    let eps2 = eps * eps;
    for f in 0..n {
        let tri = data + 3usize * f;
        let p = points + 3usize * (input[tri] as usize);
        let q = points + 3usize * (input[tri + 1usize] as usize);
        let r = points + 3usize * (input[tri + 2usize] as usize);
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut d4 = 0.0f32;
        let mut d5 = 0.0f32;
        let mut d6 = 0.0f32;
        let mut ab = 0.0f32;
        let mut ac = 0.0f32;
        let mut bc = 0.0f32;
        for k in 0..3usize {
            let a = input[p + k] as f32;
            let b = input[q + k] as f32;
            let c = input[r + k] as f32;
            let x = regs[first + (1usize + k) * count] as f32;
            d1 += (b - a) * (x - a);
            d2 += (c - a) * (x - a);
            d3 += (b - a) * (x - b);
            d4 += (c - a) * (x - b);
            d5 += (b - a) * (x - c);
            d6 += (c - a) * (x - c);
            ab += (b - a) * (b - a);
            ac += (c - a) * (c - a);
            bc += (c - b) * (c - b);
        }
        let ex = (input[q] - input[p]) as f32;
        let ey = (input[q + 1usize] - input[p + 1usize]) as f32;
        let ez = (input[q + 2usize] - input[p + 2usize]) as f32;
        let fx = (input[r] - input[p]) as f32;
        let fy = (input[r + 1usize] - input[p + 1usize]) as f32;
        let fz = (input[r + 2usize] - input[p + 2usize]) as f32;
        let ax = ey * fz - ez * fy;
        let ay = ez * fx - ex * fz;
        let az = ex * fy - ey * fx;
        let area = (ax * ax + ay * ay + az * az).sqrt();
        if area > 0.0f32 && area >= (ab + ac + bc) * 0.000001f32 {
            let va = d3 * d6 - d5 * d4;
            let vb = d5 * d2 - d1 * d6;
            let vc = d1 * d4 - d3 * d2;
            let mut v = 0.0f32;
            let mut w = 0.0f32;
            if d1 <= 0.0f32 && d2 <= 0.0f32 {
                v = 0.0f32;
            } else if d3 >= 0.0f32 && d4 <= d3 {
                v = 1.0f32;
            } else if vc <= 0.0f32 && d1 >= 0.0f32 && d3 <= 0.0f32 {
                v = d1 / (d1 - d3);
            } else if d6 >= 0.0f32 && d5 <= d6 {
                w = 1.0f32;
            } else if vb <= 0.0f32 && d2 >= 0.0f32 && d6 <= 0.0f32 {
                w = d2 / (d2 - d6);
            } else if va <= 0.0f32 && d4 >= d3 && d5 >= d6 {
                w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                v = 1.0f32 - w;
            } else {
                let inv = 1.0f32 / (va + vb + vc);
                v = vb * inv;
                w = vc * inv;
            }
            let u = 1.0f32 - v - w;
            w = 1.0f32 - u - v;
            let mut dsq = 0.0f32;
            let mut pa = 0.0f32;
            let mut pb = 0.0f32;
            let mut pc = 0.0f32;
            let mut e0 = 0.0f32;
            let mut e1 = 0.0f32;
            let mut e2 = 0.0f32;
            let mut rx = 0.0f32;
            let mut ry = 0.0f32;
            let mut rz = 0.0f32;
            for k in 0..3usize {
                let a = input[p + k] as f32;
                let b = input[q + k] as f32;
                let c = input[r + k] as f32;
                let h = u * a + v * b + w * c;
                let delta = regs[first + (k + 1usize) * count] as f32 - h;
                if k == 0usize {
                    rx = delta;
                } else if k == 1usize {
                    ry = delta;
                } else {
                    rz = delta;
                }
                dsq += delta * delta;
                pa += (h - a) * (h - a);
                pb += (h - b) * (h - b);
                pc += (h - c) * (h - c);
                e0 += (b - a) * (h - a);
                e1 += (c - a) * (h - a);
                e2 += (c - b) * (h - b);
            }
            let dist = dsq.sqrt();
            if dist < best + eps {
                let mut weight = 6.28318530718f32;
                if pa < eps2 || pb < eps2 || pc < eps2 {
                    let mut cosine = (ab + ac - bc) / (2.0f32 * (ab * ac).sqrt());
                    if pa >= eps2 && pb < eps2 {
                        cosine = (ab + bc - ac) / (2.0f32 * (ab * bc).sqrt());
                    } else if pa >= eps2 {
                        cosine = (ac + bc - ab) / (2.0f32 * (ac * bc).sqrt());
                    }
                    weight = crate::math::acos64(cosine as f64) as f32;
                } else if pa * ab - e0 * e0 < eps2 * ab
                    || pa * ac - e1 * e1 < eps2 * ac
                    || pb * bc - e2 * e2 < eps2 * bc
                {
                    weight = 3.14159265359f32;
                }
                if dist <= best - eps {
                    nx = 0.0f32;
                    ny = 0.0f32;
                    nz = 0.0f32;
                }
                nx += weight * (ax / area);
                ny += weight * (ay / area);
                nz += weight * (az / area);
                if dist < best {
                    best = dist;
                    face_id = f;
                    bv = v;
                    bw = w;
                    dx = rx;
                    dy = ry;
                    dz = rz;
                }
            }
        }
    }
    for k in 0..5usize {
        regs[target + k * count] = 0.0f64;
    }
    if best < limit {
        regs[target] = 1.0f64;
        regs[target + count] = if nx * dx + ny * dy + nz * dz > 0.0f32 {
            1.0f64
        } else {
            -1.0f64
        };
        regs[target + 2usize * count] = face_id as f64;
        regs[target + 3usize * count] = (1.0f32 - bv - bw) as f64;
        regs[target + 4usize * count] = bv as f64;
    }
}

// A direct floating-point to unsigned conversion clamps negative cells
// on some shader backends. Form the exact two's-complement key explicitly.
#[cube]
fn cell_bits(x: f32) -> u32 {
    let mut bits = x as f64;
    if x < 0.0f32 {
        bits += 4294967296.0f64;
    }
    bits as u32
}

// Separating axis theorem for two triangles. Include the in-plane edge
// normals so parallel coplanar triangles also have a separation test.
#[cube]
pub(super) fn intersects(regs: &mut [f64], first: usize, count: usize) -> f64 {
    let mut hit = 1.0f64;
    let mut axis = 0usize;
    while axis < 17usize && hit > 0.0f64 {
        let mut a = axis / 3usize;
        let mut b = 3usize + axis % 3usize;
        if axis >= 9usize {
            a = if axis == 10usize || axis >= 14usize {
                3usize
            } else {
                0usize
            };
            b = a + 1usize;
        }
        let ap = first + 3usize * a * count;
        let aq = first + 3usize * (a / 3usize * 3usize + (a + 1usize) % 3usize) * count;
        let bp = first + 3usize * b * count;
        let bq = first + 3usize * (b / 3usize * 3usize + (b + 1usize) % 3usize) * count;
        let ax = regs[aq] - regs[ap];
        let ay = regs[aq + count] - regs[ap + count];
        let az = regs[aq + 2usize * count] - regs[ap + 2usize * count];
        let bx = regs[bq] - regs[bp];
        let by = regs[bq + count] - regs[bp + count];
        let bz = regs[bq + 2usize * count] - regs[bp + 2usize * count];
        let mut x = ay * bz - az * by;
        let mut y = az * bx - ax * bz;
        let mut z = ax * by - ay * bx;
        if axis >= 11usize {
            let edge = axis - 11usize;
            let p = first + 3usize * edge * count;
            let q = first + 3usize * (edge / 3usize * 3usize + (edge + 1usize) % 3usize) * count;
            let ex = regs[q] - regs[p];
            let ey = regs[q + count] - regs[p + count];
            let ez = regs[q + 2usize * count] - regs[p + 2usize * count];
            let nx = y * ez - z * ey;
            let ny = z * ex - x * ez;
            let nz = x * ey - y * ex;
            x = nx;
            y = ny;
            z = nz;
        }
        let mut amin = 1.0e250f64;
        let mut amax = 0.0f64;
        let mut bmin = 1.0e250f64;
        let mut bmax = 0.0f64;
        for k in 0..6usize {
            let p = first + 3usize * k * count;
            let d = x * (regs[p] - regs[first])
                + y * (regs[p + count] - regs[first + count])
                + z * (regs[p + 2usize * count] - regs[first + 2usize * count]);
            if k < 3usize {
                amin = amin.min(d);
                amax = amax.max(d);
            } else {
                bmin = bmin.min(d);
                bmax = if k == 3usize { d } else { bmax.max(d) };
            }
        }
        if amin > bmax || bmin > amax {
            hit = 0.0f64;
        }
        axis += 1usize;
    }
    hit
}

#[cube]
pub(super) fn next_face(
    input: &[f64],
    data: usize,
    n: usize,
    regs: &mut [f64],
    scratch: usize,
    count: usize,
) -> f64 {
    let points = data + 3usize * n;
    let mut f = regs[scratch + 6usize * count] as usize;
    let mut result = 0.0f64;
    result -= 1.0f64;
    while f < n && result < 0.0f64 {
        let tri = data + 3usize * f;
        let p = points + 3usize * (input[tri] as usize);
        let q = points + 3usize * (input[tri + 1usize] as usize);
        let r = points + 3usize * (input[tri + 2usize] as usize);
        let mut overlap = true;
        for k in 0..3usize {
            let lo = input[p + k].min(input[q + k]).min(input[r + k]);
            let hi = input[p + k].max(input[q + k]).max(input[r + k]);
            if hi < regs[scratch + k * count] || lo > regs[scratch + (3usize + k) * count] {
                overlap = false;
            }
        }
        if overlap {
            result = f as f64;
        }
        f += 1usize;
    }
    regs[scratch + 6usize * count] = f as f64;
    result
}
