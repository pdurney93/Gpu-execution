// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from FloodWarp fv1_plus_kernels.py, fv2_kernels.py and surface.comp.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use crate::model::*;

pub type Slope = [f64; 4];

pub trait PredictorMath {
    fn limit(dl: Slope, dr: Slope, mc: bool) -> Slope;

    #[inline(always)]
    fn rates([h,u,v]:Q, x:Slope, y:Slope, [dx,dy]:[f64;2], g:f64, c:f64) -> (Q,[f64;2]) {
        let (hx,hy)=(x[0]-x[1],y[0]-y[1]);
        let dh = u * (hx / dx) + v * (hy / dy) + h * (x[2] / dx + y[3] / dy);
        let du = u * x[2] / dx + v * y[2] / dy + g * x[0] / dx;
        let dv = u * x[3] / dx + v * y[3] / dy + g * y[0] / dy;
        ([dh,du,dv],[(u.abs()+c)/dx,(v.abs()+c)/dy])
    }
}

pub struct Portable;

impl PredictorMath for Portable {
    #[inline(always)]
    fn limit(dl: Slope, dr: Slope, mc: bool) -> Slope {
        let mut grad = [0.; 4];
        for i in 0..4 {
            let (l, r) = (dl[i], dr[i]);
            let mag = if l.abs() < r.abs() { l.abs() } else { r.abs() };
            let centered = 0.5 * (l + r).abs();
            let limited = if 2. * mag < centered {
                2. * mag
            } else {
                centered
            };
            let increment = if mc { limited } else { mag };
            grad[i] = if (l > 0.) == (r > 0.) {
                increment.copysign(l)
            } else {
                0.
            };
        }
        grad
    }
}

#[derive(Default, Clone, Copy)]
pub struct First {
    pub q: Q,
    pub inverse: f64,
    pub taken: f64,
}

#[derive(Default, Clone, Copy)]
pub struct Trace {
    pub mid: Q,
    pub inverse: f64,
    pub slopes: [Slope; 2],
}

#[derive(Default, Clone, Copy)]
pub struct Face {
    pub flux: Q,
    pub pressure: [f64; 2],
}

fn decay(x: f64) -> f64 {
    if x < 1. / 256. {
        1. - x * (1. - x * (0.5 - x * (1. / 6. - x * (1. / 24. - x / 120.))))
    } else {
        (-x).exp()
    }
}

/// Adjacent cells in a strip may share the exact soil history and
/// material. Reuse capacity only on the supply-independent branch.
/// The cache lives for one half step in one strip, so dt is constant.
#[derive(Default)]
pub struct Capacity {
    history: f64,
    depth: f64,
    excess: f64,
    base: f64,
    demand: f64,
    rate: f64,
}

impl Capacity {
    #[inline(always)]
    fn rate(&mut self, c: &Control, history: f64, supply: f64, half: f64) -> f64 {
        let base = c.sink + c.cond;
        if c.f0 == c.cond {
            return base;
        }
        let excess = c.f0 - c.cond;
        // Non-constant exponential profiles always have positive fd.
        if self.history == history
            && self.depth == c.fd
            && self.excess == excess
            && self.base == base
            && supply >= self.demand
        {
            return self.rate;
        }
        let initial = excess * (-history / c.fd).exp();
        let demand = half * (base + initial);
        let mid = 0.5 * supply.min(demand);
        let rate = base + initial * decay(mid / c.fd);
        if supply >= demand {
            *self = Self {
                history,
                depth: c.fd,
                excess,
                base,
                demand,
                rate,
            };
        }
        rate
    }
}

/// The two mesh layouts share the same mass exchange and Riemann flux.
#[derive(Clone, Copy)]
pub struct Physics {
    pub gravity: f64,
    pub dry: f64,
    pub mixed: bool,
}

impl Physics {
    #[inline]
    pub fn drag(&self, mut q: Q, n: f64, half: f64) -> Q {
        let [h, x, y] = q;
        if h <= self.dry {
            return [h, 0., 0.];
        }
        if n != 0. && (x != 0. || y != 0.) {
            let power = if self.mixed && (8.881784197001252e-16..=1.125899906842624e15).contains(&h)
            {
                (h as f32).powf(7. / 3.) as f64
            } else {
                h.powf(7. / 3.)
            };
            let divisor = 1. + half * self.gravity * n * n * (x * x + y * y).sqrt() / power;
            q[1] /= divisor;
            q[2] /= divisor;
        }
        q
    }

    #[inline]
    pub fn source(
        &self,
        q: Q,
        history: f64,
        c: &Control,
        rate: f64,
        half: f64,
        capacity: &mut Capacity,
    ) -> (Q, f64) {
        let add = half * (c.rain + c.mult * rate);
        let supply = q[0] + add;
        if supply == 0. {
            return ([0.; 3], 0.);
        }
        let loss = capacity.rate(c, history, supply, half);
        let taken = supply.min(half * loss);
        let h = supply - taken;
        if h <= self.dry || q[0] == 0. {
            return ([h, 0., 0.], taken);
        }
        if taken == 0. || (q[1] == 0. && q[2] == 0.) {
            return ([h, q[1], q[2]], taken);
        }
        let delta = add - taken;
        let mut inv = 2. / (q[0] + h);
        if delta.abs() > 1.0e-5 * q[0] {
            let r = delta / (q[0] + h);
            if r.abs() < 0.01 {
                let rr = r * r;
                inv *= 1. + rr * (1. / 3. + rr * (0.2 + rr / 7.));
            } else {
                inv = (h / q[0]).ln() / delta;
            }
        }
        let scale = decay(taken * inv);
        ([h, q[1] * scale, q[2] * scale], taken)
    }

    #[inline]
    pub fn hll(&self, l: Q, r: Q) -> (Face, f64) {
        self.contact(l, r, false)
    }

    #[inline]
    fn contact(&self, mut l: Q, mut r: Q, low_froude: bool) -> (Face, f64) {
        let (hl, hr) = (l[0], r[0]);
        let (u, v) = if hl > self.dry {
            (l[1], l[2])
        } else {
            (0., 0.)
        };
        let (w, z) = if hr > self.dry {
            (r[1], r[2])
        } else {
            (0., 0.)
        };
        let (cl, cr) = ((self.gravity * hl).sqrt(), (self.gravity * hr).sqrt());
        let (sl, sr) = if hl > self.dry && hr <= self.dry {
            (u - cl, u + 2. * cl)
        } else if hr > self.dry && hl <= self.dry {
            (w - 2. * cr, w + cr)
        } else {
            ((u - cl).min(w - cr), (u + cl).max(w + cr))
        };
        let pressure = [0.5 * self.gravity * hl * hl, 0.5 * self.gravity * hr * hr];
        l[1] *= hl;
        l[2] *= hl;
        r[1] *= hr;
        r[2] *= hr;
        let fl = [l[1], l[1] * u + pressure[0], l[1] * v];
        let fr = [r[1], r[1] * w + pressure[1], r[1] * z];
        let flux = if sl >= 0. {
            fl
        } else if sr <= 0. {
            fr
        } else {
            let mut f = [0.; 3];
            for j in 0..2 {
                f[j] = (sr * fl[j] - sl * fr[j] + sl * sr * (r[j] - l[j])) / (sr - sl);
            }
            let (dl, dr) = (hl * (u - sl), hr * (sr - w));
            if dl + dr > 0. {
                f[2] = f[0] * if sr * dl + sl * dr >= 0. { v } else { z };
            } else {
                f[2] = (sr * fl[2] - sl * fr[2] + sl * sr * (r[2] - l[2])) / (sr - sl);
            }
            if low_froude && hl > self.dry && hr > self.dry {
                let theta = (u.abs() / cl).max(w.abs() / cr).min(1.);
                let penalty = -sl * sr / (sr - sl) * 0.5 * (hl + hr);
                f[1] += (1. - theta) * penalty * (w - u);
            }
            f
        };
        (Face { flux, pressure }, sl.abs().max(sr.abs()))
    }
}

impl Grid {
    // As in FloodWarp full_swe_kernels.stage_boundary_state, but the
    // reconstructed trace carries normal and tangential velocities.
    fn stage_state(&self, q: Q, h: f64, out: f64) -> Option<Q> {
        let [hi, u, v] = q;
        if matches!(self.stage, Stage::Characteristic) {
            if hi <= self.dry {
                return (h <= self.dry).then_some([0.; 3]);
            }
            let un = out * u;
            let ci = (self.gravity * hi).sqrt();
            if un >= ci {
                return Some(q);
            }
            if un <= -ci {
                return None;
            }
            let invariant = un + 2. * ci;
            let cb = (self.gravity * h).sqrt().max(invariant / 3.);
            let hb = cb * cb / self.gravity;
            let ub = invariant - 2. * cb;
            if ub <= -cb {
                return None;
            }
            if hb <= self.dry {
                return Some([hb, 0., 0.]);
            }
            return Some([hb, out * ub, if ub >= 0. { v } else { 0. }]);
        }
        if h <= self.dry || hi <= self.dry {
            return Some([h, 0., 0.]);
        }
        if matches!(self.stage, Stage::Discharge) {
            return Some([h, hi * u / h, hi * v / h]);
        }
        Some([h, u, v])
    }

    #[inline]
    fn physics(&self) -> Physics {
        Physics {
            gravity: self.gravity,
            dry: self.dry,
            mixed: self.mixed,
        }
    }

    #[inline]
    pub fn drag(&self, q: Q, n: f64, half: f64) -> Q {
        self.physics().drag(q, n, half)
    }

    #[inline]
    pub fn source(
        &self,
        q: Q,
        history: f64,
        c: &Control,
        rate: f64,
        half: f64,
        capacity: &mut Capacity,
    ) -> (Q, f64) {
        self.physics().source(q, history, c, rate, half, capacity)
    }

    #[inline]
    pub(crate) fn shock(&self, first: &[First], a: usize, b: usize, axis: usize) -> bool {
        let (l, r) = (first[a].q[0], first[b].q[0]);
        if l <= self.dry || r <= self.dry || (l - r).abs() <= 0.04 * l.min(r) {
            return false;
        }
        let (u, w) = (first[a].q[axis + 1], first[b].q[axis + 1]);
        if u * r <= w * l {
            return false;
        }
        let fl = self.gravity * l * l * l;
        let fr = self.gravity * r * r * r;
        (r > l && u > 0. && u * u > 0.64 * fl && (w <= 0. || w * w < 1.5625 * fr))
            || (l > r && w < 0. && w * w > 0.64 * fr && (u >= 0. || u * u < 1.5625 * fl))
    }

    #[inline(always)]
    fn slope<L: PredictorMath>(&self, first: &[First], k: usize, axis: usize, mask: &[u8]) -> Slope {
        let stride = self.width(axis);
        let (a, b) = (k - stride, k + stride);
        let geo = &self.geo;
        let (left, right) = (geo[a].live, geo[b].live);
        let h = first[k].q[0];
        let (mut dl, mut dr, compress);
        if left && right {
            if first[a].q[0] <= self.dry || first[b].q[0] <= self.dry {
                return [0.; 4];
            }
            dl = difference(first, geo, a, k);
            dr = difference(first, geo, k, b);
            if self.graded {
                scale(&mut dl, geo, k, a, k, axis);
                scale(&mut dr, geo, k, k, b, axis);
            }
            compress = self.limiter == 0
                && if mask.is_empty() {
                    self.shock(first, a, b, axis)
                        || self.shock(first, a - stride, k, axis)
                        || self.shock(first, k, b + stride, axis)
                } else {
                    ((mask[a] | mask[k] | mask[b]) & (1 << axis)) != 0
                };
        } else {
            let near = if left { a } else { b };
            let face = if left { b } else { k };
            if self.constant_free
                || left == right
                || geo[face].kind[axis] != 2
                || first[near].q[0] <= self.dry
            {
                return [0.; 4];
            }
            let (lo, hi, far) = if left {
                (a, k, a - stride)
            } else {
                (k, b, b + stride)
            };
            dl = difference(first, geo, lo, hi);
            if self.graded {
                scale(&mut dl, geo, k, lo, hi, axis);
            }
            dl[2] = 0.;
            dl[3] = 0.;
            dr = dl;
            if geo[far].live && first[far].q[0] > self.dry {
                let (p, q) = if left { (far, near) } else { (near, far) };
                dr = difference(first, geo, p, q);
                if self.graded {
                    scale(&mut dr, geo, k, p, q, axis);
                }
                compress = self.limiter == 0 && self.shock(first, lo.min(far), hi.max(far), axis);
            } else {
                compress = false;
            }
        }
        let mc = self.limiter != 2 && !compress;
        let mut grad = L::limit(dl, dr, mc);
        let bound = dl[1].abs().min(dr[1].abs());
        if grad[1].abs() > bound {
            let factor = bound / grad[1].abs();
            grad[0] *= factor;
            grad[1] *= factor;
        }
        if (grad[0] - grad[1]).abs() >= 2. * h {
            [0.; 4]
        } else {
            grad
        }
    }

    #[inline(always)]
    pub fn predict<L: PredictorMath>(
        &self,
        first: &[First],
        k: usize,
        half: f64,
        speed: &mut [f64; 2],
        mask: &[u8],
    ) -> Trace {
        let First { q, inverse, .. } = first[k];
        let h = q[0];
        if h <= self.dry {
            return Trace {
                mid: q,
                ..Trace::default()
            };
        }
        let [dx, dy] = self.geo[k].size;
        let (u, v) = (q[1] * inverse, q[2] * inverse);
        let c = (self.gravity * h).sqrt();
        let x = self.slope::<L>(first, k, 0, mask);
        let y = self.slope::<L>(first, k, 1, mask);
        let (hx, hy) = (x[0] - x[1], y[0] - y[1]);
        let ([depth, east, north], rate) = L::rates([h,u,v],x,y,[dx,dy],self.gravity,c);
        speed[0] = speed[0].max(rate[0]);
        speed[1] = speed[1].max(rate[1]);
        let (dh,du,dv)=(-half*depth,-half*east,-half*north);
        let mid = [h + dh, q[1] + (u * dh + h * du), q[2] + (v * dh + h * dv)];
        if !finite(mid) {
            speed[0] = f64::INFINITY;
        }
        if mid[0] <= self.dry + 0.5 * hx.abs().max(hy.abs()) {
            Trace {
                mid: q,
                inverse,
                ..Trace::default()
            }
        } else {
            Trace {
                mid,
                inverse: 1. / mid[0],
                slopes: [x, y],
            }
        }
    }

    #[inline]
    fn trace(&self, cell: &Trace, axis: usize, side: f64, rise: f64) -> Q {
        let grad = cell.slopes[axis];
        let q = cell.mid;
        let delta = side * (grad[0] - grad[1]);
        let original = q[0] + delta;
        let h = (original - rise.max(0.)).max(0.);
        if original <= self.dry || q[0] <= self.dry {
            return [h, 0., 0.];
        }
        let shift = side * (q[0] - delta);
        [
            h,
            (q[1 + axis] + shift * grad[2 + axis]) * cell.inverse,
            (q[2 - axis] + shift * grad[3 - axis]) * cell.inverse,
        ]
    }

    pub fn face(&self, mid: &[Trace], b: usize, axis: usize, stage: f64, speed: &mut f64) -> Face {
        self.riemann::<false>(mid, b, axis, stage, speed)
    }

    #[inline(always)]
    pub fn riemann<const INTERIOR: bool>(
        &self,
        mid: &[Trace],
        b: usize,
        axis: usize,
        stage: f64,
        speed: &mut f64,
    ) -> Face {
        let a = b - self.width(axis);
        let (l, r) = (&self.geo[a], &self.geo[b]);
        let kind = r.kind[axis];
        if mid[a].mid[0] == 0. && mid[b].mid[0] == 0. && (INTERIOR || kind != 3 || l.live == r.live)
        {
            return Face::default();
        }
        let (left, right);
        if INTERIOR || l.live && r.live {
            let rise = (r.bed - l.bed) - 0.5 * (mid[a].slopes[axis][1] + mid[b].slopes[axis][1]);
            left = self.trace(&mid[a], axis, 0.5, rise);
            right = self.trace(&mid[b], axis, -0.5, -rise);
        } else {
            let (k, side) = if l.live { (a, 0.5) } else { (b, -0.5) };
            let inside = self.trace(&mid[k], axis, side, 0.);
            let mut ghost = inside;
            if kind <= 1 {
                ghost[1] = -ghost[1];
            }
            if kind == 3 {
                let depth = ((stage - self.geo[k].bed) - side * mid[k].slopes[axis][1]).max(0.);
                let Some(state) = self.stage_state(inside, depth, 2. * side) else {
                    *speed = f64::INFINITY;
                    return Face::default();
                };
                ghost = state;
            }
            (left, right) = if l.live {
                (inside, ghost)
            } else {
                (ghost, inside)
            };
        }
        let (mut face, wave) = self.physics().contact(left, right, self.low_froude);
        *speed = speed.max(wave / l.size[axis].min(r.size[axis]));
        if !INTERIOR && l.live != r.live {
            if kind <= 1 {
                face.flux[0] = 0.;
                face.flux[2] = 0.;
            } else if kind == 2
                && (if l.live {
                    face.flux[0] < 0.
                } else {
                    face.flux[0] > 0.
                })
            {
                face.flux = [0., face.pressure[usize::from(r.live)], 0.];
            }
        }
        if axis == 1 {
            face.flux.swap(1, 2);
        }
        if !finite(face.flux) || !wave.is_finite() {
            *speed = f64::INFINITY;
        }
        face
    }
}

#[inline(always)]
fn difference(f: &[First], g: &[Geometry], a: usize, b: usize) -> Slope {
    let (l, r) = (f[a], f[b]);
    let dz = g[b].bed - g[a].bed;
    [
        (r.q[0] - l.q[0]) + dz,
        dz,
        r.q[1] * r.inverse - l.q[1] * l.inverse,
        r.q[2] * r.inverse - l.q[2] * l.inverse,
    ]
}

fn scale(v: &mut Slope, g: &[Geometry], k: usize, a: usize, b: usize, axis: usize) {
    let factor = 2. * g[k].size[axis] / (g[a].size[axis] + g[b].size[axis]);
    for value in v {
        *value *= factor;
    }
}

pub fn finite(q: Q) -> bool {
    q[0].is_finite() && q[1].is_finite() && q[2].is_finite()
}
