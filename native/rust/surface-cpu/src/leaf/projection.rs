// SPDX-License-Identifier: AGPL-3.0-only
//! Selective gravity on local faces, following FloodWarp local_pressure.py.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;
use cycle::Cycle;

#[derive(Default, Clone, Copy)]
pub struct Statistics {
    pub solves: usize,
    pub iterations: usize,
    pub ratio: f64,
    pub assembly: f64,
    pub solve: f64,
    pub correction: f64,
}

// The topology and spans are immutable. Keep row incidences in the
// original positive-then-negative order. Only the active face address
// changes as the wet front moves. The protocol caps faces at 24 million.
struct Entry {
    face: u32,
    weight: u32,
    signed_span: f64,
}

struct Equation {
    start: usize,
    end: usize,
    area: f64,
}

pub struct Projection {
    pub stats: Statistics,
    pub ids: Vec<usize>,
    pub levels: usize,
    pub auto: bool,
    pub warm: bool,
    pub previous_dt: f64,
    pub(super) row: Vec<usize>,
    edge: Vec<usize>,
    equations: Vec<Equation>,
    entries: Vec<Entry>,
    pub(super) faces: Vec<usize>,
    pub(super) cycle: Cycle,
    // Allocated only on workers dedicated to a fixed trajectory.
    pub(super) candidate: Vec<Face>,
    pub(super) loaded: Vec<bool>,
}

impl Projection {
    pub fn new(mesh: &Mesh, ids: Vec<usize>, parents: &[Vec<usize>], auto: bool) -> Result<Self> {
        let mut row = vec![NONE; mesh.sites.len()];
        let mut area = Vec::with_capacity(ids.len());
        for (j, &i) in ids.iter().enumerate() {
            if i >= row.len() || row[i] != NONE {
                return Err("invalid local pressure graph".into());
            }
            row[i] = j;
            area.push(mesh.sites[i].area);
        }
        let mut faces = Vec::new();
        let mut pairs = Vec::new();
        let mut edge = vec![NONE; mesh.interior];
        for (k, f) in mesh.edges[..mesh.interior].iter().enumerate() {
            let [a, b] = f.ends;
            if row[a] != NONE && row[b] != NONE {
                edge[k] = faces.len();
                faces.push(k);
                pairs.push([row[a], row[b]]);
            }
        }
        let mut equations = Vec::with_capacity(ids.len());
        let mut entries = Vec::with_capacity(4 * ids.len());
        for &i in &ids {
            let start = entries.len();
            for link in mesh.row(i) {
                let k = link.face();
                let weight = edge.get(k).copied().unwrap_or(NONE);
                entries.push(Entry {
                    face: k as u32,
                    weight: weight as u32,
                    signed_span: if link.side() == 0 {
                        -link.span
                    } else {
                        link.span
                    },
                });
            }
            equations.push(Equation {
                start,
                end: entries.len(),
                area: mesh.sites[i].area,
            });
        }
        Ok(Self {
            equations,
            entries,
            stats: Statistics::default(),
            ids,
            levels: 1 + parents.len(),
            auto,
            warm: false,
            previous_dt: 0.,
            row,
            edge,
            faces,
            candidate: Vec::new(),
            loaded: Vec::new(),
            cycle: Cycle::new(area, &pairs, parents)?,
        })
    }

    pub fn cap(&self, m: &Mesh, i: usize, q: Q) -> f64 {
        let h = q[0];
        if self.row[i] == NONE || h <= m.physics.dry {
            return m.cell_cap(i, q);
        }
        let [dx, dy] = m.sites[i].width;
        let (u, v) = (q[1].abs() / h, q[2].abs() / h);
        let c = (m.physics.gravity * h).sqrt();
        let rate = ((u + c) / dx).max((v + c) / dy);
        m.cfl / (u / dx + v / dy).max(rate / 1.43)
    }

    pub fn project(
        &mut self,
        m: &Mesh,
        set: &Active,
        base: &[Base],
        mid: &[Prediction],
        dt: f64,
        faces: &mut [Interface],
    ) -> Result<f64> {
        let now = Instant::now();
        // Screen each potential pressure face before computing the
        // explicit fallback. The face CFL gate precedes the solve.
        let ctx = Candidates {
            mesh: m,
            set,
            base,
            mid,
            dt,
            row: &self.row,
            edge: &self.edge,
        };
        let bound = limited_pass(&ctx, faces, 0, candidate);
        if dt > bound {
            self.stats.assembly += now.elapsed().as_secs_f64();
            return Ok(bound);
        }
        let (weights, right) = self.cycle.system();
        let mut coupled = false;
        for (e, &k) in self.faces.iter().enumerate() {
            let j = set.edge[k];
            weights[e] = if faces[j].limit == f64::INFINITY {
                coupled = true;
                if !self.candidate.is_empty() {
                    self.candidate[e] = faces[j].face;
                }
                // The sign of the internal coefficient is positive.
                faces[j].face.flux[2]
            } else {
                0.
            };
        }
        if !coupled && self.loaded.is_empty() {
            // An entirely explicit stencil has diagonal area, zero RHS,
            // zero pressure increment and no correction faces. Still
            // build the full system for fixed-clock derivative workers.
            self.previous_dt = 0.;
            self.stats.assembly += now.elapsed().as_secs_f64();
            return Ok(bound);
        }
        for (j, eq) in self.equations.iter().enumerate() {
            let mut diagonal = eq.area;
            let mut rhs = 0.;
            for entry in &self.entries[eq.start..eq.end] {
                if entry.weight != u32::MAX {
                    diagonal += weights[entry.weight as usize];
                }
                let slot = set.edge[entry.face as usize];
                rhs += faces[slot].face.flux[0] * entry.signed_span;
            }
            let loaded = diagonal != eq.area;
            if !self.loaded.is_empty() {
                self.loaded[j] = loaded;
            }
            right[j] = if loaded { dt * rhs } else { 0. };
        }
        self.stats.assembly += now.elapsed().as_secs_f64();
        let now = Instant::now();
        let initial = if self.warm && self.previous_dt > 0. {
            dt / self.previous_dt
        } else {
            0.
        };
        let (iters, ratio) = self.cycle.solve(initial)?;
        self.previous_dt = dt;
        self.stats.solves += usize::from(iters > 0);
        self.stats.iterations += iters;
        self.stats.ratio = self.stats.ratio.max(ratio);
        self.stats.solve += now.elapsed().as_secs_f64();
        let now = Instant::now();
        for &k in &self.faces {
            let value = &mut faces[set.edge[k]];
            if value.limit != f64::INFINITY {
                continue;
            }
            let f = &m.edges[k];
            let [a, b] = f.ends;
            let axis = f.axis;
            let (da, db) = (self.cycle.delta[self.row[a]], self.cycle.delta[self.row[b]]);
            let face = &mut value.face;
            let water = face.flux[0] - face.flux[2] * (db - da) / (dt * f.span);
            let up = usize::from(water < 0.);
            let p = &mid[set.cell[f.ends[up]]];
            let d = math::delta(p, f.offset[2 * up], f.offset[2 * up + 1]);
            let u = p.q[1] / p.q[0] + d[2];
            let v = p.q[2] / p.q[0] + d[3];
            let mut flux = [water, water * u, water * v];
            let wa = m.sites[a].width[axis];
            let wb = m.sites[b].width[axis];
            let jump = face.pressure[0] + 0.5 * (db - da);
            let depth = (face.pressure[1] + 0.25 * (da + db)).max(0.);
            let force = m.physics.gravity * depth * jump / (wa + wb);
            flux[axis + 1] += face.flux[1];
            face.pressure = [-wa * force, wb * force];
            face.flux = flux;
        }
        self.stats.correction += now.elapsed().as_secs_f64();
        Ok(bound)
    }
}

struct Candidates<'a> {
    mesh: &'a Mesh,
    set: &'a Active,
    base: &'a [Base],
    mid: &'a [Prediction],
    dt: f64,
    row: &'a [usize],
    edge: &'a [usize],
}

fn candidate(ctx: &Candidates, j: usize) -> Interface {
    let m = ctx.mesh;
    let k = ctx.set.faces[j];
    let f = &m.edges[k];
    if k < m.interior && ctx.edge[k] != NONE {
        if let Some(implicit) = ctx.predict(f) {
            return implicit;
        }
    }
    let mut explicit = m.interface(k, ctx.mid, ctx.set);
    if k >= m.interior {
        let i = f.ends[0].min(f.ends[1]);
        let q = ctx.base[ctx.set.cell[i]].q;
        if ctx.row[i] != NONE && q[0] > m.physics.dry {
            let critical = q[0] * (m.physics.gravity * q[0]).sqrt();
            if f.kind == 1 {
                explicit.limit = 1e300;
            } else if f.kind >= 4
                && explicit.face.flux[0].abs() < critical
                && q[f.axis + 1].abs() < critical
            {
                explicit.limit *= 3.;
            }
        }
    }
    explicit
}

impl Candidates<'_> {
    fn predict(&self, f: &Edge) -> Option<Interface> {
        let m = self.mesh;
        let [a, b] = f.ends;
        let (i, j) = (self.set.cell[a], self.set.cell[b]);
        let (left, right) = (self.base[i].q, self.base[j].q);
        let (h, r) = (left[0], right[0]);
        let dz = m.sites[b].bed - m.sites[a].bed;
        let cut = (h - dz.max(0.)).min(r + dz.min(0.));
        if cut <= m.physics.dry {
            return None;
        }
        let (p, q) = (&self.mid[i], &self.mid[j]);
        let d = f.axis;
        let g = m.physics.gravity;
        let dr = f.offset;
        let mut jump = (r - h) + dz;
        jump += dr[3 - d] * q.slopes[1 - d][0] - dr[1 - d] * p.slopes[1 - d][0];
        if jump.abs() > 0.3 * cut
            || left[1 + d].abs() > h * (g * h).sqrt()
            || right[1 + d].abs() > r * (g * r).sqrt()
        {
            return None;
        }
        let (wa, wb) = (m.sites[a].width[d], m.sites[b].width[d]);
        let signal = (g * h.max(r)).sqrt() + (left[1 + d] / h).abs().max((right[1 + d] / r).abs());
        if self.dt * signal < 0.32 * wa.min(wb) {
            return None;
        }
        let depth = 0.5 * (h + r - dz.abs());
        let tau = 0.5 * self.dt;
        let (sa, sb) = (p.slopes[d][0], q.slopes[d][0]);
        let mut ua = (p.q[1 + d] + tau * g * h * sa / wa) / p.q[0];
        let mut ub = (q.q[1 + d] + tau * g * r * sb / wb) / q.q[0];
        let dl = math::delta(p, dr[0], dr[1]);
        let dh = math::delta(q, dr[2], dr[3]);
        ua += (1. - (dl[0] - dl[1]) / p.q[0]) * dl[2 + d];
        ub += (1. - (dh[0] - dh[1]) / q.q[0]) * dh[2 + d];
        let speed = (wb * ua + wa * ub) / (wa + wb);
        let residual = jump - 0.5 * (sa + sb);
        let scale = tau * g * depth / (0.5 * (wa + wb));
        let nu = (g * depth).sqrt().min(0.36 * wa.min(wb) / self.dt);
        let value = speed * depth - 0.5 * nu.max(speed.abs()) * residual - scale * jump;
        let momentum = -0.5 * (nu - speed.abs()).max(0.) * depth * (ub - ua);
        let weight = scale * tau * f.span;
        // The last temporary lane stores the coefficient until correction.
        Some(Interface {
            face: Face {
                flux: [value, momentum, weight],
                pressure: [jump, depth],
            },
            limit: f64::INFINITY,
        })
    }
}
