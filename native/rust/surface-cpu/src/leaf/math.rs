// SPDX-License-Identifier: AGPL-3.0-only
//! FloodWarp local_fv1.py and local_fv2.py, including partial exterior sides.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;

pub type Slope = [f64; 4];

#[derive(Default, Clone, Copy)]
pub struct Base {
    pub q: Q,
    pub lost: f64,
}

#[derive(Default, Clone, Copy)]
pub struct Prediction {
    pub q: Q,
    pub slopes: [Slope; 2],
}

#[derive(Clone, Copy, Default)]
pub struct Interface {
    pub face: Face,
    pub limit: f64,
}

fn limited(a: f64, b: f64, mc: bool) -> f64 {
    if a * b <= 0. {
        return 0.;
    }
    let m = a.abs().min(b.abs());
    if mc {
        (2. * m).min(0.5 * (a + b).abs()).copysign(a)
    } else {
        m.copysign(a)
    }
}

fn slope(a: Slope, b: Slope, mc: bool) -> Slope {
    let mut z = limited(a[1], b[1], mc);
    let mut h = limited(a[0] + a[1], b[0] + b[1], mc);
    let bound = a[1].abs().min(b[1].abs());
    if z.abs() > bound {
        h *= bound / z.abs();
        z = bound.copysign(z);
    }
    [h, z, limited(a[2], b[2], mc), limited(a[3], b[3], mc)]
}

pub(super) fn compression(q: Q, other: Q, link: &Link, axis: usize, g: f64) -> bool {
    let (l, r) = if link.side() == 0 {
        (q, other)
    } else {
        (other, q)
    };
    compresses(l, r, axis, g)
}

#[inline]
fn compresses(l: Q, r: Q, axis: usize, g: f64) -> bool {
    let (a, b) = (l[0], r[0]);
    let (x, y) = (l[axis + 1], r[axis + 1]);
    if x * b <= y * a || (a - b).abs() <= 0.04 * a.min(b) {
        return false;
    }
    let (fl, fr) = (g * a * a * a, g * b * b * b);
    (b > a && x > 0. && x * x > 0.64 * fl && (y <= 0. || y * y < 1.5625 * fr))
        || (a > b && y < 0. && y * y > 0.64 * fr && (x >= 0. || x * x < 1.5625 * fl))
}

impl Mesh {
    pub fn source(&self, i: usize, q: Q, dt: f64) -> Base {
        let cell = &self.sites[i];
        let c = &cell.control;
        let p = &self.physics;
        let h = q[0];
        if c.rain == 0. && c.sink == 0. {
            if h <= p.dry {
                return Base {
                    q: [h, 0., 0.],
                    lost: 0.,
                };
            }
            let mut out = q;
            if c.n != 0. && (q[1] != 0. || q[2] != 0.) {
                let scale = 0.25 * dt * p.gravity * c.n * c.n;
                let power = h.powf(7. / 3.);
                for _ in 0..2 {
                    let divisor = 1. + scale * (out[1] * out[1] + out[2] * out[2]).sqrt() / power;
                    out[1] /= divisor;
                    out[2] /= divisor;
                }
            }
            return Base { q: out, lost: 0. };
        }
        let before = p.drag(q, c.n, 0.25 * dt);
        let (wet, lost) = p.source(
            before,
            0.,
            &Control {
                rain: c.rain,
                sink: c.sink,
                n: c.n,
                ..Control::default()
            },
            0.,
            0.5 * dt,
            &mut crate::hancock::Capacity::default(),
        );
        Base {
            q: p.drag(wet, c.n, 0.25 * dt),
            lost: lost * cell.area,
        }
    }

    pub fn cell_cap(&self, i: usize, q: Q) -> f64 {
        let h = q[0];
        if h <= self.physics.dry {
            return 1e300;
        }
        let wave = (self.physics.gravity * h).sqrt();
        let w = self.sites[i].width;
        0.45 * self.cfl / ((q[1].abs() / h + wave) / w[0]).max((q[2].abs() / h + wave) / w[1])
    }

    pub fn reconstruct(&self, i: usize, base: &[Base], set: &Active, dt: f64) -> Prediction {
        let s = &self.sites[i];
        let q = base[set.cell[i]].q;
        let flat = Prediction {
            q,
            slopes: [[0.; 4]; 2],
        };
        let h = q[0];
        let mut complete = s.complete;
        if h <= self.physics.dry || complete == 0 {
            return flat;
        }
        let (u, v) = (q[1] / h, q[2] / h);
        let g = self.physics.gravity;
        let mut mc = self.rule != 0;
        let mut d = [[0.; 4]; 4];
        if s.aligned[0] != u32::MAX {
            let mut neighbours = [[0.; 3]; 4];
            for (j, &id) in s.aligned.iter().enumerate() {
                neighbours[j] = base[set.cell[id as usize]].q;
            }
            let dry = self.physics.dry;
            if self.rule == 2 {
                let [west, east, south, north] = neighbours;
                mc = !((west[0] > dry && compresses(west, q, 0, g))
                    || (east[0] > dry && compresses(q, east, 0, g))
                    || (south[0] > dry && compresses(south, q, 1, g))
                    || (north[0] > dry && compresses(q, north, 1, g)));
            }
            for axis in 0..2 {
                let l = 2 * axis;
                let r = l + 1;
                let (a, b) = (neighbours[l], neighbours[r]);
                if a[0] <= dry || b[0] <= dry {
                    complete &= !(1 << axis);
                    continue;
                }
                d[l] = [
                    h - a[0],
                    s.bed - self.sites[s.aligned[l] as usize].bed,
                    u - a[1] / a[0],
                    v - a[2] / a[0],
                ];
                d[r] = [
                    b[0] - h,
                    self.sites[s.aligned[r] as usize].bed - s.bed,
                    b[1] / b[0] - u,
                    b[2] / b[0] - v,
                ];
            }
        } else {
            for link in self.row(i) {
                if link.other() == NONE {
                    continue;
                }
                let axis = link.axis();
                let j = link.other();
                let other = base[set.cell[j]].q;
                if other[0] <= self.physics.dry {
                    complete &= !(1 << axis);
                    continue;
                }
                if self.rule == 2 && mc && compression(q, other, link, axis, g) {
                    mc = false;
                }
                let k = 2 * axis + 1 - link.side();
                let jump = [
                    other[0] - h,
                    self.sites[j].bed - s.bed,
                    other[1] / other[0] - u,
                    other[2] / other[0] - v,
                ];
                for t in 0..4 {
                    d[k][t] += link.metric * jump[t];
                }
            }
        }
        if complete == 0 {
            return flat;
        }
        let skew = s.skew;
        if complete == 3 && skew != [0.; 4] {
            let kx = 0.5 * (skew[0] + skew[1]);
            let ky = 0.5 * (skew[2] + skew[3]);
            let inv = 1. / (1. - kx * ky);
            for t in 0..4 {
                let x = 0.5 * (d[0][t] + d[1][t]);
                let y = 0.5 * (d[2][t] + d[3][t]);
                let gx = inv * (x - kx * y);
                let gy = inv * (y - ky * x);
                d[0][t] -= skew[0] * gy;
                d[1][t] -= skew[1] * gy;
                d[2][t] -= skew[2] * gx;
                d[3][t] -= skew[3] * gx;
            }
        }
        let x = if complete & 1 != 0 {
            slope(d[0], d[1], mc)
        } else {
            [0.; 4]
        };
        let y = if complete & 2 != 0 {
            slope(d[2], d[3], mc)
        } else {
            [0.; 4]
        };
        let (hx, hy) = (x[0] - x[1], y[0] - y[1]);
        let (tx, ty) = (0.5 * dt / s.width[0], 0.5 * dt / s.width[1]);
        let dh = -tx * (u * hx + h * x[2]) - ty * (v * hy + h * y[3]);
        let du = -tx * (u * x[2] + g * x[0]) - ty * v * y[2];
        let dv = -tx * u * x[3] - ty * (v * y[3] + g * y[0]);
        let mid = [h + dh, q[1] + (u * dh + h * du), q[2] + (v * dh + h * dv)];
        if h.min(mid[0]) <= self.physics.dry + 0.5 * (hx.abs() + hy.abs()) || !finite(mid) {
            return flat;
        }
        Prediction {
            q: mid,
            slopes: [x, y],
        }
    }
}

pub(super) fn delta(p: &Prediction, a: f64, b: f64) -> Slope {
    let mut d = [0.; 4];
    for j in 0..4 {
        d[j] = a * p.slopes[0][j] + b * p.slopes[1][j];
    }
    d
}

pub(super) fn cut(q: Q, d: Slope, rise: f64, axis: usize, dry: f64) -> Q {
    let dh = d[0] - d[1];
    let h = q[0] + dh;
    let depth = (h - rise.max(0.)).max(0.);
    if h <= dry || q[0] <= dry {
        return [depth, 0., 0.];
    }
    let r = 1. / q[0];
    [
        depth,
        (q[1 + axis] + (q[0] - dh) * d[2 + axis]) * r,
        (q[2 - axis] + (q[0] - dh) * d[3 - axis]) * r,
    ]
}

fn correction(q: Q, d: Slope, h: f64, g: f64) -> f64 {
    g * (0.5 * h * h - d[0] * (q[0] + 0.5 * (d[0] - d[1])))
}

// Match the outgoing invariant to the prescribed unit discharge. The
// critical closure also handles entry onto initially dry ground.
fn inflow(q: f64, sign: f64, inside: Q, g: f64) -> (Q, f64) {
    let wave = (g * inside[0]).sqrt();
    let invariant = sign * inside[1] - 2. * wave;
    let critical = (g * q).powf(1. / 3.);
    let mut c = critical;
    if invariant < -critical {
        c = critical.max(-invariant / 2.);
        for _ in 0..6 {
            let speed = g * q / (c * c);
            c -= (2. * c - speed + invariant) / (2. + 2. * speed / c);
        }
    }
    let h = c * c / g;
    let u = q / h;
    (
        [sign * q, q * u + 0.5 * g * h * h, 0.],
        (wave + inside[1].abs()).max(c + u),
    )
}

fn normal(factor: f64, sign: f64, inside: Q, g: f64) -> (Q, f64) {
    let mut h = inside[0];
    if h <= 0. {
        return ([0.; 3], 0.);
    }
    let mut u = sign * inside[1];
    let wave = (g * h).sqrt();
    let mut fastest = wave + u.abs();
    if u < wave {
        let invariant = u + 2. * wave;
        if invariant <= 0. {
            u = 0.;
        } else {
            let critical = invariant / 3.;
            let mut c = invariant / 2.;
            for _ in 0..5 {
                // local_fv1 computes these two literal quotients in
                // float32 and then widens them for its FP64 Newton solve.
                let exponent = f64::from(2.0_f32 / 3.0);
                let gradient = f64::from(4.0_f32 / 3.0);
                let speed = factor * (c * c / g).powf(exponent);
                c = critical.max(c - (speed + 2. * c - invariant) / (2. + gradient * speed / c));
            }
            h = c * c / g;
            u = (invariant - 2. * c).max(0.);
            fastest = fastest.max(c + u);
        }
    }
    let q = sign * h * u;
    ([q, h * u * u + 0.5 * g * h * h, q * inside[2]], fastest)
}

impl Mesh {
    pub fn interface(&self, k: usize, mid: &[Prediction], set: &Active) -> Interface {
        let f = &self.edges[k];
        let [a, b] = f.ends;
        let i = if a == NONE { b } else { a };
        let j = if b == NONE { a } else { b };
        let l = &mid[set.cell[i]];
        let r = &mid[set.cell[j]];
        if f.kind <= 2 && l.q[0] == 0. && r.q[0] == 0. {
            return Interface {
                limit: 1e300,
                face: Face::default(),
            };
        }
        let g = self.physics.gravity;
        let dry = self.physics.dry;
        let [x, y, xx, yy] = f.offset;
        let dl = delta(l, x, y);
        let dr = delta(r, xx, yy);
        let jump = if f.kind == 0 {
            (self.sites[j].bed - self.sites[i].bed) + (dr[1] - dl[1])
        } else {
            0.
        };
        let mut left = cut(l.q, dl, jump, f.axis, dry);
        let mut right = cut(r.q, dr, -jump, f.axis, dry);
        let inside = if a == NONE { right } else { left };
        if f.kind != 0 {
            let mut ghost = inside;
            if f.kind == 1 {
                ghost[1] = -ghost[1];
            }
            if f.kind == 3 {
                let h =
                    (f.value - self.sites[i].bed - if a == NONE { dr[1] } else { dl[1] }).max(0.);
                ghost = [h, 0., 0.];
                if h > dry && inside[0] > dry {
                    for t in 1..3 {
                        ghost[t] = (inside[t] * inside[0] / inside[0]) * h * (1. / h);
                    }
                }
            }
            if a == NONE {
                left = ghost;
            } else {
                right = ghost;
            }
        }
        let pressure = [
            correction(l.q, dl, left[0], g),
            correction(r.q, dr, right[0], g),
        ];
        let sign = if a == NONE { 1. } else { -1. };
        let (mut flux, speed) = match f.kind {
            4 => inflow(f.value, sign, inside, g),
            5 => normal(f.value, -sign, inside, g),
            _ => {
                let (face, speed) = self.physics.hll(left, right);
                (face.flux, speed)
            }
        };
        if f.kind == 1 {
            flux = [0., flux[1], 0.];
        }
        if f.kind == 2 && sign * flux[0] > 0. {
            flux = [0., pressure[usize::from(a == NONE)], 0.];
        }
        if f.axis == 1 {
            flux.swap(1, 2);
        }
        let limit = if !finite(flux) || !speed.is_finite() {
            0.
        } else if speed > 0. {
            0.5 * self.cfl * f.width / speed
        } else {
            1e300
        };
        Interface {
            face: Face { flux, pressure },
            limit,
        }
    }
}
