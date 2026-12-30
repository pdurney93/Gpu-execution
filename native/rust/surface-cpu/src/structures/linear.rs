// SPDX-License-Identifier: AGPL-3.0-only
//! Fixed-branch actions for passive transfers. Port of FloodWarp
//! hancock_structure_adjoint.py and the direct backend's surface_link_actions.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;
use crate::linear::Layout;

impl Opening {
    fn sill(&self, end: usize) -> usize {
        match self.kind {
            2 | 3 => 4,
            4 => 2,
            _ => 2 + end,
        }
    }
}

impl Network {
    pub fn bind(&mut self, records: &Records) {
        if Arc::ptr_eq(&self.links, &records.geometry) {
            return;
        }
        self.links = records.geometry.clone();
        for node in &mut self.nodes {
            for (sill, side) in &mut node.incident {
                *sill = self.links[side.unsigned_abs() as usize - 1].invert[usize::from(*side < 0)];
            }
            node.incident.sort_unstable_by(order);
        }
    }

    /// Validate the complete candidate before publishing any changes.
    pub fn replace(&mut self, records: &mut Records, fields: &[f64]) -> Result<()> {
        if self.links.is_empty() || fields.len() != 12 * self.links.len() {
            return Err("invalid hydraulic opening control table".into());
        }
        let mut next = self.links.as_ref().clone();
        for (p, x) in next.iter_mut().zip(fields.chunks_exact(12)) {
            for v in x {
                if !v.is_finite() {
                    return Err("invalid opening properties".into());
                }
            }
            p.width = x[0];
            p.height = if p.kind == 0 { x[0] } else { x[1] };
            p.crest = x[4];
            p.invert = match p.kind {
                2 | 3 => [p.crest; 2],
                4 => [x[2]; 2],
                _ => [x[2], x[3]],
            };
            p.manning = x[5];
            p.length = x[6];
            p.entrance = x[7];
            p.exit = x[8];
            p.coefficient = x[9];
            p.span = x[10];
            p.capacity = x[11];
            p.validate()?;
        }
        records.geometry = Arc::new(next);
        self.bind(records);
        Ok(())
    }

    pub fn scratch(&self) -> usize {
        2 * (self.links.len() + self.nodes.len())
    }

    pub(crate) fn differentiate<const REVERSE: bool>(
        &self,
        g: &Grid,
        l: Layout,
        dt: f64,
        v: &mut [f64],
    ) {
        let count = self.links.len();
        let x = Plan {
            net: self,
            g,
            l,
            dt,
            count,
            req: v.len() - self.scratch(),
            scale: v.len() - 2 * self.nodes.len(),
        };
        v[x.req..].fill(0.);
        if REVERSE {
            x.update::<true>(v);
            x.accept::<true>(v);
            x.budget::<true>(v);
            x.request::<true>(v);
        } else {
            x.request::<false>(v);
            x.budget::<false>(v);
            x.accept::<false>(v);
            x.update::<false>(v);
        }
    }
}

struct Plan<'a> {
    net: &'a Network,
    g: &'a Grid,
    l: Layout,
    dt: f64,
    count: usize,
    req: usize,
    scale: usize,
}

// Each row product has exactly the same coefficients in both directions.
fn add<const REVERSE: bool>(v: &mut [f64], out: usize, input: usize, weight: f64) {
    if REVERSE {
        v[input] += weight * v[out];
    } else {
        v[out] += weight * v[input];
    }
}

impl Plan<'_> {
    fn ctrl(&self, j: usize, m: usize) -> usize {
        self.l.link + self.count * m + j
    }

    fn request<const R: bool>(&self, v: &mut [f64]) {
        for (j, p) in self.net.links.iter().enumerate() {
            let mut level = [0.; 2];
            let mut clamped = [false; 2];
            let mut cell = [0; 2];
            for t in 0..2 {
                let node = p.ends[t];
                let k = self.net.nodes[node].cell;
                cell[t] = self.l.cell(k);
                let stage = self.g.geo[k].bed + self.net.budgets[node].before[0];
                level[t] = stage.max(p.invert[t]);
                clamped[t] = stage <= p.invert[t];
            }
            let a = self.net.nodes[p.ends[0]].area;
            let b = self.net.nodes[p.ends[1]].area;
            let room = if a == b {
                0.5 * a
            } else {
                1. / (1. / a + 1. / b)
            };
            let slope = if level[0] == level[1] {
                0.
            } else {
                room.copysign(level[0] - level[1])
            };
            let mut law = Law::default();
            let volume = self.dt * p.discharge::<true>(level, self.g.gravity, &mut law);
            let req = self.req + 2 * j;
            let free = volume.abs() < self.net.requests[j].head_room;
            if free {
                for m in 0..12 {
                    let field = match (p.kind, m) {
                        (0, 1) => 0,
                        (4, 3) => 2,
                        _ => m,
                    };
                    add::<R>(v, req, self.ctrl(j, field), self.dt * law.control[m]);
                }
            }
            for t in 0..2 {
                let dr = if t == 0 { slope } else { -slope };
                let dq = if free {
                    self.dt * law.stage[t]
                } else if volume == 0. {
                    0.
                } else {
                    volume.signum() * dr
                };
                if clamped[t] {
                    let id = self.ctrl(j, p.sill(t));
                    add::<R>(v, req, id, dq);
                    add::<R>(v, req + 1, id, dr);
                } else {
                    for id in [cell[t], self.l.field(4, cell[t])] {
                        add::<R>(v, req, id, dq);
                        add::<R>(v, req + 1, id, dr);
                    }
                }
            }
        }
    }

    fn budget<const R: bool>(&self, v: &mut [f64]) {
        for (slot, node) in self.net.nodes.iter().enumerate() {
            let b = self.net.budgets[slot];
            let h = self.l.cell(node.cell);
            let bed = self.l.field(4, h);
            let send = self.scale + 2 * slot;
            for (i, &(sill, id)) in node.incident.iter().enumerate() {
                let j = id.unsigned_abs() as usize - 1;
                let sign = id.signum() as f64;
                let value = sign * self.net.requests[j].requested;
                let req = self.req + 2 * j;
                if value > 0. && Some(i) <= b.prefix {
                    add::<R>(v, send, req, -sign * b.send / b.prefix_total);
                    if b.send_room == Some(i) {
                        add::<R>(v, send, req + 1, 1. / b.prefix_total);
                    } else if b.send_room.is_none() && b.prefix == Some(i) {
                        let available = self.g.geo[node.cell].bed + b.before[0] - sill;
                        let k = (1. - 2e-15) * node.area / b.prefix_total;
                        if b.before[0] < available.max(0.) {
                            add::<R>(v, send, h, k);
                        } else if available >= 0. {
                            add::<R>(v, send, h, k);
                            add::<R>(v, send, bed, k);
                            let field = self.net.links[j].sill(usize::from(id < 0));
                            add::<R>(v, send, self.ctrl(j, field), -k);
                        }
                    }
                } else if value < 0. && b.receive_room.is_some() {
                    add::<R>(v, send + 1, req, sign * b.receive / b.inflow);
                    if b.receive_room == Some(i) {
                        add::<R>(v, send + 1, req + 1, 1. / b.inflow);
                    }
                }
            }
        }
    }

    fn accept<const R: bool>(&self, v: &mut [f64]) {
        for (j, r) in self.net.requests.iter().enumerate() {
            let ends = self.net.links[j].ends;
            let src = usize::from(r.requested < 0.);
            let a = ends[src];
            let b = ends[1 - src];
            let give = self.net.budgets[a].send;
            let take = self.net.budgets[b].receive;
            let scale = self.scale + if give < take { 2 * a } else { 2 * b + 1 };
            let volume = self.ctrl(j, 12);
            let flow = self.ctrl(j, 13);
            if R {
                v[volume] += v[flow] / self.dt;
            } else {
                v[volume] = 0.;
            }
            add::<R>(v, volume, self.req + 2 * j, give.min(take));
            add::<R>(v, volume, scale, r.requested);
            // Gauges measure the last transfer only.
            if R {
                v[volume] = 0.;
                v[flow] = 0.;
            } else {
                v[flow] = v[volume] / self.dt;
            }
        }
    }

    fn update<const R: bool>(&self, v: &mut [f64]) {
        for (slot, node) in self.net.nodes.iter().enumerate() {
            let q = self.net.budgets[slot].before;
            let i = self.l.cell(node.cell);
            let hu = self.l.field(1, i);
            let hv = self.l.field(2, i);
            let mut incoming = 0.;
            let mut outgoing = 0.;
            let mut di = 0.;
            let mut du = 0.;
            for &(_, id) in &node.incident {
                let j = id.unsigned_abs() as usize - 1;
                let sign = id.signum() as f64;
                let value = sign * self.net.requests[j].actual;
                outgoing += value.max(0.);
                incoming -= value.min(0.);
                if !R {
                    if value >= 0. {
                        du += sign * v[self.ctrl(j, 12)];
                    }
                    if value <= 0. {
                        di -= sign * v[self.ctrl(j, 12)];
                    }
                }
            }
            let raw = q[0] - outgoing / node.area;
            let left = raw.max(0.);
            let debit = outgoing > 0. && q[0] > 0.;
            if left + incoming / node.area <= self.g.dry {
                v[hu] = 0.;
                v[hv] = 0.;
            }
            if R {
                let mut remain = v[i];
                let mut base = 0.;
                if debit {
                    let change = (v[hu] * q[1] + v[hv] * q[2]) / q[0];
                    remain += change;
                    base = -change * left / q[0];
                    v[hu] *= left / q[0];
                    v[hv] *= left / q[0];
                }
                if raw < 0. {
                    remain = 0.;
                }
                for &(_, id) in &node.incident {
                    let j = id.unsigned_abs() as usize - 1;
                    let sign = id.signum() as f64;
                    let value = sign * self.net.requests[j].actual;
                    if value >= 0. {
                        v[self.ctrl(j, 12)] -= sign * remain / node.area;
                    }
                    if value <= 0. {
                        v[self.ctrl(j, 12)] -= sign * v[i] / node.area;
                    }
                }
                v[i] = base + remain;
            } else {
                let delta = if raw < 0. { 0. } else { v[i] - du / node.area };
                if debit && left + incoming / node.area > self.g.dry {
                    let factor = left / q[0];
                    let shift = (delta - factor * v[i]) / q[0];
                    v[hu] = factor * v[hu] + q[1] * shift;
                    v[hv] = factor * v[hv] + q[2] * shift;
                }
                v[i] = delta + di / node.area;
            }
        }
    }
}
