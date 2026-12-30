// SPDX-License-Identifier: AGPL-3.0-only
// FloodWarp hancock_pressure.py and surface_gravity.glsl.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
mod flux;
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
        // A fast flow or insufficient acoustic gain disqualifies the
        // entire projection. Test both before touching pressure scratch.
        for b in blocks {
            hmax = hmax.max(b.speed[0]);
            vmax = vmax.max(b.speed[1]);
        }
        let dx = g.geo[g.at(0, 0)].size[0];
        let cap = 0.5 * g.cfl * dx / g.max_dt;
        if !vmax.is_finite() || hmax <= g.dry || g.gravity * hmax < 16. * cap * cap {
            return None;
        }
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
                let depth = exposure(g, f, k, 0).max(exposure(g, f, k, 1));
                front = front.max(g.gravity * depth).max(0.25 * speed * speed);
                self.sites.push(k);
                self.band.expose(k, depth);
                wet += usize::from(q[0] > 0.);
            }
        }
        if g.gravity * hmax < 16. * front && !self.band.select(g, f, hmax, &self.sites) {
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
        blocks: &mut [Block],
        parallel: bool,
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
        let signal = flux::Provisional {
            g,
            state: s,
            first: f,
            mid,
            band: &self.band,
            trial: t,
            tau,
        }
        .evaluate(blocks, parallel, faces, &mut self.links);
        if signal > 0. {
            bound = bound.min(0.5 * g.cfl / signal);
        }
        if t.dt > bound {
            return bound;
        }
        self.system.reset(self.packed);
        for &k in &self.sites {
            self.delta[k] = 0.;
            if self.band.contains(k) {
                continue;
            }
            let rhs = (t.dt / dx)
                * ((faces[k][0].flux[0] - faces[k + 1][0].flux[0])
                    + (faces[k][1].flux[0] - faces[k + g.stride][1].flux[0]));
            let weights = [
                self.links[k][0],
                self.links[k + 1][0],
                self.links[k][1],
                self.links[k + g.stride][1],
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
        bound = flux::Correction {
            g,
            first: f,
            links: &self.links,
            delta: &self.delta,
            band: &self.band,
            dx,
            dt: t.dt,
        }
        .update(blocks, parallel, mid, &mut self.velocity, faces, bound);
        if t.dt > bound {
            return bound;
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
}
