// SPDX-License-Identifier: AGPL-3.0-only
// FloodWarp hancock_pressure.py and surface_gravity.glsl.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use crate::band::Band;
use crate::execute::Block;
use crate::hancock::{Face, First, Trace};
use crate::model::*;
use crate::pressure::{Layout, Stats, System};
use std::time::Instant;

pub struct Gravity {
    pub stats: Stats,
    pub ready: bool,
    pub layout: Layout,
    pub(crate) system: System,
    sites: Vec<usize>,
    pub(crate) links: Vec<[f64; 2]>,
    pub(crate) delta: Vec<f64>,
    pub(crate) velocity: Vec<[f64; 2]>,
    pub(crate) band: Band,
    packed: bool,
}

fn smooth(g: &Grid, f: &[First], a: usize, b: usize) -> bool {
    let h = f[a].q[0].min(f[b].q[0]);
    let dz = g.geo[b].bed - g.geo[a].bed;
    h > g.dry && dz.abs() < h && ((f[b].q[0] - f[a].q[0]) + dz).abs() < 0.05 * h
}

fn jump(g: &Grid, f: &[First], a: usize, b: usize) -> f64 {
    (f[b].q[0] - f[a].q[0]) + (g.geo[b].bed - g.geo[a].bed)
}

fn exposure(g: &Grid, f: &[First], k: usize, axis: usize) -> f64 {
    let d = g.width(axis);
    let other = k + d;
    let h = f[k].q[0];
    let boundary = if g.geo[k].kind[axis] >= 2 || g.geo[other].kind[axis] >= 2 {
        h
    } else {
        0.
    };
    if !g.geo[other].live {
        return boundary;
    }
    let right = f[other].q[0];
    if !smooth(g, f, k, other) {
        let dz = g.geo[other].bed - g.geo[k].bed;
        return boundary.max(h - dz.max(0.)).max(right + dz.min(0.));
    }
    if f[k - d].q[0] <= g.dry {
        return boundary;
    }
    let curvature = (jump(g, f, k, other) - jump(g, f, k - d, k)).abs();
    boundary.max(h.min(right).min(f[k - d].q[0]).min(125. * curvature))
}

impl Gravity {
    pub fn new(g: &Grid, layout: Layout, local: bool, polynomial: bool, linearize: bool) -> Self {
        let n = g.geo.len();
        Self {
            ready: false,
            stats: Stats::default(),
            layout,
            system: System::new(n, polynomial),
            sites: Vec::with_capacity(n),
            links: vec![[0.; 2]; n],
            delta: vec![0.; n],
            velocity: vec![[0.; 2]; if linearize { n } else { 0 }],
            band: Band::new(g, local, linearize),
            packed: false,
        }
    }

    pub fn action(&mut self, g: &Grid, command: &str, values: &[f64]) -> Result<Vec<f64>> {
        if !self.ready {
            return Err("requires a projected final step on the current hydraulic state".into());
        }
        if command == "pressure_system" {
            return Ok(self.system.fields(g, &self.delta));
        }
        self.system
            .action(g, &self.delta, values, command == "pressure_vjp")
    }

    pub fn bytes(&self) -> usize {
        self.system.bytes()
            + self.delta.len() * 24
            + self.velocity.len() * 16
            + self.sites.capacity() * std::mem::size_of::<usize>()
            + self.band.bytes()
    }

    // Return the gravity/advective cap only when the upstream fourfold
    // acoustic gain, Froude and exposure gates select a projection trial.
    pub fn screen(&mut self, g: &Grid, f: &[First], blocks: &[Block]) -> Option<f64> {
        self.ready = false;
        let mut hmax = 0.0_f64;
        let mut front = 0.0_f64;
        let mut vmax = 0.0_f64;
        let mut wet = 0;
        for &k in &self.sites {
            self.links[k] = [0.; 2];
        }
        self.sites.clear();
        self.band.clear();
        for (block, b) in blocks.iter().enumerate() {
            if !b.run {
                continue;
            }
            for k in block * BLOCK..(block + 1) * BLOCK {
                if !g.geo[k].live {
                    continue;
                }
                let q = f[k].q;
                let speed = (q[1].abs() + q[2].abs()) * f[k].inverse;
                if speed * speed > 0.25 * g.gravity * q[0] {
                    return None;
                }
                let depth = exposure(g, f, k, 0).max(exposure(g, f, k, 1));
                hmax = hmax.max(q[0]);
                front = front.max(g.gravity * depth).max(0.25 * speed * speed);
                vmax = vmax.max(speed);
                self.sites.push(k);
                self.band.expose(k, depth);
                wet += usize::from(q[0] > 0.);
            }
        }
        let dx = g.geo[g.at(0, 0)].size[0];
        let cap = 0.5 * g.cfl * dx / g.max_dt;
        if hmax <= g.dry || g.gravity * hmax < 16. * cap * cap {
            return None;
        }
        if g.gravity * hmax < 16. * front && !self.band.select(g, f, hmax) {
            return None;
        }
        self.packed = match self.layout {
            Layout::Dense => false,
            Layout::Packed => true,
            Layout::Auto => wet * 4 < g.nx * g.ny * 3,
        };
        Some(dx / (vmax / g.cfl).max(0.5 * (g.gravity * hmax).sqrt()))
    }

    pub fn face_count(&self, g: &Grid) -> u64 {
        let mut count = 0;
        for &k in &self.sites {
            count += 2 + u64::from(!g.geo[k - 1].live) + u64::from(!g.geo[k - g.stride].live);
        }
        count
    }

    pub fn project(
        &mut self,
        g: &Grid,
        s: &State,
        f: &mut [First],
        mid: &mut [Trace],
        faces: &mut [[Face; 2]],
        t: Trial,
        mut bound: f64,
    ) -> f64 {
        if t.dt > bound {
            return bound;
        }
        let begin = Instant::now();
        let dx = g.geo[g.at(0, 0)].size[0];
        let tau = 0.5 * t.dt / dx;
        bound = self.band.subcycle(g, f, mid, faces, t, bound);
        if t.dt > bound {
            return bound;
        }
        let mut signal = 0.0_f64;
        for &k in &self.sites {
            self.delta[k] = 0.;
            for axis in 0..2 {
                let d = g.width(axis);
                let b = k + d;
                self.links[k][axis] = 0.;
                if self.band.contains(k) {
                    continue;
                }
                if !g.geo[k - d].live {
                    self.explicit(g, s, mid, faces, t, k, axis, &mut signal);
                }
                if self.band.contains(b) {
                    continue;
                }
                if g.geo[b].live && smooth(g, f, k, b) && mid[k].mid[0].min(mid[b].mid[0]) > g.dry {
                    let h = 0.5 * (mid[k].mid[0] + mid[b].mid[0]);
                    let scale = tau * g.gravity * h;
                    let sa = mid[k].slopes[axis][0];
                    let sb = mid[b].slopes[axis][0];
                    let m = 0.5 * (mid[k].mid[axis + 1] + mid[b].mid[axis + 1])
                        + 0.5 * tau * g.gravity * (f[k].q[0] * sa + f[b].q[0] * sb);
                    let eta = jump(g, f, k, b);
                    let residual = eta - 0.5 * (sa + sb);
                    self.links[k][axis] = tau * scale;
                    faces[b][axis] = Face {
                        flux: [m - 0.5 * (m / h).abs() * residual - scale * eta, 0., 0.],
                        pressure: [0.; 2],
                    };
                } else {
                    self.explicit(g, s, mid, faces, t, b, axis, &mut signal);
                }
            }
        }
        if signal > 0. {
            bound = bound.min(0.5 * g.cfl / signal);
        }
        if t.dt > bound {
            return bound;
        }
        self.system.reset(self.packed);
        for &k in &self.sites {
            if self.band.contains(k) {
                continue;
            }
            let rhs = (t.dt / dx)
                * ((faces[k][0].flux[0] - faces[k + 1][0].flux[0])
                    + (faces[k][1].flux[0] - faces[k + g.stride][1].flux[0]));
            let weights = [
                self.links[k - 1][0],
                self.links[k][0],
                self.links[k - g.stride][1],
                self.links[k][1],
            ];
            self.system.add(k, weights, rhs);
        }
        self.system.connect(g.stride);
        self.stats.prepare_s += begin.elapsed().as_secs_f64();
        let ratio = self
            .system
            .solve(g.nx * g.ny, &mut self.delta, &mut self.stats);
        if !ratio.is_finite() || ratio > 1.01 {
            self.stats.retries += 1;
            return bound.min(0.5 * t.dt);
        }
        for &k in &self.sites {
            if self.band.contains(k) {
                continue;
            }
            let h = f[k].q[0] + 0.5 * self.delta[k];
            let mut v = [0.; 2];
            if f[k].q[0] > g.dry && h > g.dry {
                for axis in 0..2 {
                    let d = g.width(axis);
                    let mut force = 0.;
                    for a in [k, k - d] {
                        let link = self.links[a][axis];
                        if link != 0. {
                            force += link
                                * (jump(g, f, a, a + d)
                                    + 0.5 * (self.delta[a + d] - self.delta[a]));
                        }
                    }
                    let kick = 0.5 * t.dt * g.gravity * f[k].q[0] / dx;
                    v[axis] = (mid[k].mid[axis + 1] + kick * mid[k].slopes[axis][0]
                        - force * dx / t.dt)
                        / h;
                }
            }
            let speed = v[0].abs() + v[1].abs();
            if speed > 0. {
                bound = bound.min(dx * g.cfl / speed);
            }
            if h < 0. || !(h + speed).is_finite() {
                bound = bound.min(t.dt * 0.5);
            }
            // The linearized path also needs the provisional momenta on
            // explicit links. Preserve them only if an action was requested.
            if self.velocity.is_empty() {
                mid[k].mid[1] = v[0];
                mid[k].mid[2] = v[1];
            } else {
                self.velocity[k] = v;
            }
        }
        if t.dt > bound {
            return bound;
        }
        for &a in &self.sites {
            if self.band.contains(a) {
                continue;
            }
            let left = f[a].q[0] + 0.5 * self.delta[a];
            for axis in 0..2 {
                let d = g.width(axis);
                let b = a + d;
                for face in [a, b] {
                    if g.geo[face - d].live != g.geo[face].live && g.geo[face].kind[axis] <= 1 {
                        let wall = &mut faces[face][axis];
                        wall.flux[axis + 1] = 0.5 * g.gravity * left * left;
                        wall.pressure = [0.5 * g.gravity * mid[a].mid[0] * mid[a].mid[0]; 2];
                    }
                }
                let link = self.links[a][axis];
                if link == 0. {
                    continue;
                }
                let diff = self.delta[b] - self.delta[a];
                let water = faces[b][axis].flux[0] - link * (dx / t.dt) * diff;
                let (donor, side) = if water >= 0. { (a, 0.5) } else { (b, -0.5) };
                let mut flux = [water, 0., 0.];
                for i in 1..3 {
                    let speed = if self.velocity.is_empty() {
                        mid[donor].mid[i]
                    } else {
                        self.velocity[donor][i - 1]
                    };
                    flux[i] = water * (speed + side * mid[donor].slopes[axis][i + 1]);
                }
                let right = f[b].q[0] + 0.5 * self.delta[b];
                let p = 0.25 * g.gravity * (left * left + right * right);
                flux[axis + 1] += p;
                let ha = mid[a].mid[0] + 0.5 * mid[a].slopes[axis][0];
                let hb = mid[b].mid[0] - 0.5 * mid[b].slopes[axis][0];
                let force = 0.25 * g.gravity * (left + right) * (jump(g, f, a, b) + 0.5 * diff);
                faces[b][axis] = Face {
                    flux,
                    pressure: [
                        p - force + 0.5 * g.gravity * (ha - left) * (ha + left),
                        p + force + 0.5 * g.gravity * (hb - right) * (hb + right),
                    ],
                };
            }
        }
        self.ready = true;
        self.stats.steps += 1;
        self.stats.worst = self.stats.worst.max(ratio.sqrt());
        let count = self.band.len();
        if count > 0 {
            self.stats.local += 1;
            self.stats.local_cells += count;
            self.stats.max_local = self.stats.max_local.max(count);
        }
        bound
    }

    fn explicit(
        &self,
        g: &Grid,
        s: &State,
        mid: &[Trace],
        faces: &mut [[Face; 2]],
        t: Trial,
        b: usize,
        axis: usize,
        signal: &mut f64,
    ) {
        let a = b - g.width(axis);
        faces[b][axis] = if g.geo[a].live != g.geo[b].live && g.geo[b].kind[axis] <= 1 {
            Face::default()
        } else {
            g.face(
                mid,
                b,
                axis,
                t.stage[axis].unwrap_or(s.controls[b].stage[axis]),
                signal,
            )
        };
    }
}
