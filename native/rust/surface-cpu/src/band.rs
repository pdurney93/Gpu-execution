// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from FloodWarp hancock_local.py, Copyright (C) 2026 Lincoln
// Agritech Ltd. Developed by Patrick Durney.
use crate::hancock::{finite, Face, First, Trace};
use crate::model::*;

#[derive(Default)]
pub(crate) struct Entry {
    pub k: usize,
    initial: First,
    force: [f64; 2],
    remaining: f64,
    sum: [[Face; 2]; 2],
}

pub struct Band {
    exposed: Vec<f64>,
    mask: Vec<u8>,
    pub(crate) cells: Vec<Entry>,
    pub(crate) states: Vec<Q>,
    record: bool,
    capacity: usize,
}

impl Band {
    pub fn new(g: &Grid, local: bool, record: bool) -> Self {
        let n = if local { g.geo.len() } else { 0 };
        let mut live = 0;
        for cell in &g.geo[..n] {
            live += usize::from(cell.live);
        }
        Self {
            exposed: vec![0.; n],
            mask: vec![0; n],
            cells: Vec::with_capacity(live / 4),
            states: Vec::new(),
            record,
            capacity: live / 4,
        }
    }

    pub fn bytes(&self) -> usize {
        self.exposed.len() * 9
            + self.states.capacity() * std::mem::size_of::<Q>()
            + self.cells.capacity() * std::mem::size_of::<Entry>()
    }

    pub fn clear(&mut self) {
        for entry in &self.cells {
            self.mask[entry.k] = 0;
        }
        self.cells.clear();
        self.states.clear();
    }

    pub fn contains(&self, k: usize) -> bool {
        !self.cells.is_empty() && self.mask[k] != 0
    }

    pub fn expose(&mut self, k: usize, h: f64) {
        if self.capacity != 0 {
            self.exposed[k] = h;
        }
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn select(&mut self, g: &Grid, f: &[First], hmax: f64, sites:&[usize]) -> bool {
        if self.capacity == 0 {
            return false;
        }
        // A five-cell Chebyshev halo. Bound the work by the permitted
        // band size and stop as soon as an unsafe member is encountered.
        // Only these sites have exposure values for this trial.
        for &site in sites {
                if self.exposed[site] * 16. <= hmax {
                    continue;
                }
                let x = site % g.stride - 1;
                let y = site / g.stride - 1;
                for row in y.saturating_sub(5)..=(y + 5).min(g.ny - 1) {
                    for col in x.saturating_sub(5)..=(x + 5).min(g.nx - 1) {
                        let k = g.at(col, row);
                        if !g.geo[k].live || self.mask[k] != 0 {
                            continue;
                        }
                        if self.cells.len() >= self.capacity || f[k].q[0] <= 2. * g.dry {
                            return false;
                        }
                        for axis in 0..2 {
                            let d = g.width(axis);
                            if g.geo[k].kind[axis] == 3 || g.geo[k + d].kind[axis] == 3 {
                                return false;
                            }
                            for other in [k - d, k + d] {
                                if g.geo[other].live && f[other].q[0] <= 2. * g.dry {
                                    return false;
                                }
                            }
                        }
                        self.mask[k] = 1;
                        self.cells.push(Entry {
                            k,
                            initial: f[k],
                            remaining: f[k].q[0],
                            ..Entry::default()
                        });
                    }
                }
        }
        !self.cells.is_empty()
    }

    pub fn subcycle(
        &mut self,
        g: &Grid,
        first: &mut [First],
        mid: &mut [Trace],
        faces: &mut [[Face; 2]],
        t: Trial,
        mut bound: f64,
    ) -> f64 {
        if self.cells.is_empty() {
            return bound;
        }
        let dt = t.dt / 10.;
        let scale = dt / g.geo[g.at(0, 0)].size[0];
        if self.record {
            self.states.reserve(10 * self.cells.len());
        }
        for _ in 0..10 {
            let mut rate = [0.; 2];
            for entry in &self.cells {
                let k = entry.k;
                if self.record {
                    self.states.push(first[k].q);
                }
                mid[k] = g.predict::<crate::hancock::Portable>(first, k, 0.5 * dt, &mut rate, &[]);
            }
            for entry in &mut self.cells {
                let k = entry.k;
                for axis in 0..2 {
                    let d = g.width(axis);
                    for side in 0..2 {
                        let face = k + side * d;
                        if side == 1 && self.mask[face] != 0 {
                            continue;
                        }
                        // Stage boundaries are excluded by select().
                        let value = g.face(mid, face, axis, 0., &mut rate[axis]);
                        faces[face][axis] = value;
                        let sum = &mut entry.sum[axis][side];
                        for i in 0..3 {
                            sum.flux[i] += value.flux[i];
                        }
                        for i in 0..2 {
                            sum.pressure[i] += value.pressure[i];
                        }
                    }
                }
            }
            let high = rate[0].max(rate[1]);
            if high > 0. {
                bound = bound.min(10. * (0.5 * g.cfl / high));
            }
            for entry in &mut self.cells {
                let k = entry.k;
                let mut q = first[k].q;
                let mut outflow = 0.;
                for axis in 0..2 {
                    let high = k + g.width(axis);
                    let mut lo = faces[k][axis].flux;
                    let mut hi = faces[high][axis].flux;
                    lo[axis + 1] -= faces[k][axis].pressure[1];
                    hi[axis + 1] -= faces[high][axis].pressure[0];
                    for j in 0..3 {
                        q[j] += scale * (lo[j] - hi[j]);
                    }
                    outflow += hi[0].max(0.) - lo[0].min(0.);
                }
                for axis in 0..2 {
                    let force = mid[k].mid[0] * mid[k].slopes[axis][0];
                    entry.force[axis] += force;
                    q[axis + 1] -= scale * g.gravity * force;
                }
                entry.remaining -= scale * outflow;
                let speed = q[1].abs() + q[2].abs();
                if entry.remaining <= 0.
                    || q[0] <= g.dry
                    || !finite(q)
                    || speed * speed > 0.64 * g.gravity * q[0] * q[0] * q[0]
                {
                    bound = bound.min(t.dt * 0.5);
                } else {
                    first[k].q = q;
                    first[k].inverse = 1. / q[0];
                }
            }
            if t.dt > bound {
                break;
            }
        }
        for entry in &self.cells {
            let k = entry.k;
            first[k] = entry.initial;
            if t.dt > bound {
                continue;
            }
            mid[k].mid = entry.initial.q;
            for axis in 0..2 {
                mid[k].slopes[axis] = [0.1 / entry.initial.q[0] * entry.force[axis], 0., 0., 0.];
                for side in 0..2 {
                    let face = k + side * g.width(axis);
                    if side == 1 && self.mask[face] != 0 {
                        continue;
                    }
                    let mut value = entry.sum[axis][side];
                    for component in &mut value.flux {
                        *component *= 0.1;
                    }
                    for component in &mut value.pressure {
                        *component *= 0.1;
                    }
                    faces[face][axis] = value;
                }
            }
        }
        bound
    }
}
