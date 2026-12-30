// SPDX-License-Identifier: AGPL-3.0-only
//! Post-surface transfers from FloodWarp hancock_structures.py and
//! structure_kernels.py. Copyright (C) 2026 Lincoln Agritech Ltd.
//! Developed by Patrick Durney.
use crate::model::{Grid, Result, Water};
use crate::{integer, number};
use std::f64::consts::PI;
use std::io::BufRead;
use std::mem::size_of_val;
use std::sync::Arc;
mod linear;
mod pumps;
use pumps::Pump;

#[derive(Clone, Default)]
pub struct Records {
    links: Vec<[f64; 7]>,
    accepted: Vec<f64>,
    geometry: Arc<Vec<Opening>>,
    pub pumps: Vec<[f64; 8]>,
    pub enabled: Vec<f64>,
}

impl Records {
    pub fn geometry_storage(&self) -> (usize, usize) {
        (
            Arc::as_ptr(&self.geometry) as usize,
            size_of_val(self.geometry.as_slice()),
        )
    }
    pub fn len(&self) -> usize {
        self.links.len()
    }
    pub fn gauge(&self, index: usize) -> Result<f64> {
        if index < self.len() {
            Ok(self.accepted[index])
        } else if index < 2 * self.len() {
            Ok(self.links[index - self.len()][0])
        } else {
            Err("invalid gauge address".into())
        }
    }

    pub fn bytes(&self) -> usize {
        size_of_val(self.accepted.as_slice())
            + size_of_val(self.links.as_slice())
            + size_of_val(self.pumps.as_slice())
            + size_of_val(self.enabled.as_slice())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut buffer = Vec::with_capacity(7 * self.links.len() + 9 * self.pumps.len());
        buffer.extend_from_slice(self.links.as_flattened());
        buffer.extend_from_slice(self.pumps.as_flattened());
        buffer.extend_from_slice(&self.enabled);
        crate::encode(&buffer)
    }
}

#[derive(Default)]
struct Law {
    stage: [f64; 2],
    control: [f64; 12],
}

#[derive(Clone)]
struct Opening {
    ends: [usize; 2],
    kind: usize,
    width: f64,
    height: f64,
    invert: [f64; 2],
    length: f64,
    manning: f64,
    entrance: f64,
    exit: f64,
    crest: f64,
    span: f64,
    coefficient: f64,
    one_way: bool,
    capacity: f64,
}

impl Opening {
    fn validate(&self) -> Result<()> {
        let weir = matches!(self.kind, 2 | 3);
        if self.ends[0] == self.ends[1]
            || self.capacity <= 0.
            || self.length < 0.
            || self.manning < 0.
            || self.entrance < 0.
            || self.exit < 0.
            || (weir && (self.span <= 0. || self.coefficient <= 0.))
            || (!weir && (self.width <= 0. || self.height <= 0.))
            || (self.kind == 0 && self.width != self.height)
        {
            return Err("invalid opening properties".into());
        }
        Ok(())
    }

    fn discharge<const DERIV: bool>(&self, level: [f64; 2], gravity: f64, slope: &mut Law) -> f64 {
        let delta = level[0] - level[1];
        if delta == 0. || (self.one_way && delta < 0.) {
            return 0.;
        }
        let source = usize::from(delta < 0.);
        let sign = delta.signum();
        let high = level[source];
        let q = if self.kind == 2 || self.kind == 3 {
            let head = (high - self.crest).max(0.);
            if head == 0. {
                return 0.;
            }
            let ratio = (level[1 - source] - self.crest).max(0.) / head;
            let free = (1. - ratio.min(1.).powf(1.5)).max(0.);
            let correction = free.powf(0.385);
            let flow = self.coefficient * self.span * head.powf(1.5) * correction;
            if DERIV && free > 0. {
                let low = -0.385 * 1.5 * ratio.sqrt() * flow / (free * head);
                slope.stage[source] = sign * (1.5 * flow / head - ratio * low);
                slope.stage[1 - source] = sign * low;
                slope.control[4] = -slope.stage[0] - slope.stage[1];
                let scale = sign * head.powf(1.5) * correction;
                slope.control[9] = scale * self.span;
                slope.control[10] = scale * self.coefficient;
            }
            flow
        } else {
            let h = (high - self.invert[source]).max(0.).min(self.height);
            if h == 0. {
                return 0.;
            }
            let w = self.width;
            let mut da = [h, w];
            let mut dp = [1., 2.];
            let (area, perimeter) = if self.kind != 0 {
                (w * h, w + 2. * h)
            } else if h >= self.height {
                da = [0.5 * PI * w, 0.];
                dp = [PI, 0.];
                (0.25 * PI * w * w, PI * w)
            } else {
                let r = 0.5 * w;
                let angle = ((r - h) / r).clamp(-1., 1.).acos();
                if DERIV {
                    let half = ((w - h) * h).sqrt();
                    da = [r * angle - half, 2. * half];
                    dp = [angle - h / half, w / half];
                }
                (
                    r * r * angle - (r - h) * (2. * r * h - h * h).max(0.).sqrt(),
                    2. * r * angle,
                )
            };
            if area <= 1e-12 || perimeter <= 1e-12 {
                return 0.;
            }
            let radius = area / perimeter;
            let mut loss = 1. + self.entrance + self.exit;
            // Warp evaluates the literal division in WP_FLOAT(4.0 / 3.0)
            // in binary32 before widening it to the hydraulic precision.
            let exponent = f64::from(4.0_f32 / 3.0_f32);
            let power = radius.powf(exponent);
            let friction = 2. * gravity * self.manning * self.manning * self.length / power;
            loss += friction;
            let flow = area * (2. * gravity * delta.abs() / loss.max(1.)).sqrt();
            if DERIV {
                let dl = -0.5 * sign * flow / loss;
                let mut geom = [0.; 2];
                for i in 0..2 {
                    geom[i] = sign * flow / area * da[i]
                        - dl * friction * exponent * (da[i] / area - dp[i] / perimeter);
                }
                slope.control[0] = geom[0];
                let ds = 0.5 * flow / delta.abs();
                slope.stage = [ds, -ds];
                if self.height < high - self.invert[source] {
                    slope.control[1] = geom[1];
                } else {
                    slope.stage[source] += geom[1];
                    slope.control[2 + source] = -geom[1];
                }
                slope.control[5] = dl * 4. * gravity * self.manning * self.length / power;
                slope.control[6] = dl * 2. * gravity * self.manning * self.manning / power;
                slope.control[7] = dl;
                slope.control[8] = dl;
            }
            flow
        };
        if DERIV && q >= self.capacity {
            *slope = Law::default();
            slope.control[11] = sign;
        }
        q.min(self.capacity).copysign(delta)
    }
}

struct Endpoint {
    cell: usize,
    area: f64,
    // Same descending sill and signed link tie break as FloodWarp.
    incident: Vec<(f64, i32)>,
}

fn order(a: &(f64, i32), b: &(f64, i32)) -> std::cmp::Ordering {
    b.0.partial_cmp(&a.0).unwrap().then(b.1.cmp(&a.1))
}

fn index(r: &mut impl BufRead, limit: usize) -> Result<usize> {
    let v = number(r)?;
    if v >= limit as f64 || v < 0. || v.fract() != 0. {
        return Err("invalid hydraulic link index".into());
    }
    Ok(v as usize)
}

fn cell(g: &Grid, flat: usize) -> Result<usize> {
    if flat >= g.nx * g.ny {
        return Err("link endpoint outside raster".into());
    }
    let k = g.at(flat % g.nx, flat / g.nx);
    if !g.geo[k].live {
        return Err("inactive link endpoint".into());
    }
    Ok(k)
}

fn area(g: &Grid, k: usize) -> f64 {
    let [dx, dy] = g.geo[k].size;
    dx * dy
}

#[derive(Clone, Copy, Default)]
struct Request {
    head_room: f64,
    requested: f64,
    actual: f64,
}

/// Accepted binding constraints, needed by the tangent and its transpose.
/// Indices are local to a node's descending-sill incidence list.
#[derive(Clone, Copy, Default)]
struct Budget {
    before: [f64; 3],
    send: f64,
    receive: f64,
    prefix: Option<usize>,
    send_room: Option<usize>,
    receive_room: Option<usize>,
    prefix_total: f64,
    inflow: f64,
}

pub struct Network {
    nodes: Vec<Endpoint>,
    links: Arc<Vec<Opening>>,
    pumps: Vec<Pump>,
    points: Vec<[f64; 2]>,
    requests: Vec<Request>,
    budgets: Vec<Budget>,
}

impl Network {
    pub fn load(r: &mut impl BufRead, g: &Grid, records: &mut Records) -> Result<Self> {
        use std::collections::HashMap;
        let count = integer(r)?;
        let lifts = integer(r)?;
        let knots = integer(r)?;
        if count > 1_000_000 || lifts > g.nx * g.ny || knots > 4_000_000 || count + lifts == 0 {
            return Err("invalid hydraulic network size".into());
        }
        let mut slots = HashMap::new();
        let mut nodes: Vec<Endpoint> = Vec::new();
        let mut links = Vec::with_capacity(count);
        for j in 0..count {
            let mut ends = [0; 2];
            for end in &mut ends {
                let k = cell(g, index(r, g.nx * g.ny)?)?;
                let slot = *slots.entry(k).or_insert(nodes.len());
                if slot == nodes.len() {
                    nodes.push(Endpoint {
                        cell: k,
                        area: area(g, k),
                        incident: Vec::new(),
                    });
                }
                *end = slot;
            }
            let p = Opening {
                ends,
                kind: index(r, 5)?,
                width: number(r)?,
                height: number(r)?,
                invert: [number(r)?, number(r)?],
                length: number(r)?,
                manning: number(r)?,
                entrance: number(r)?,
                exit: number(r)?,
                crest: number(r)?,
                span: number(r)?,
                coefficient: number(r)?,
                one_way: index(r, 2)? == 1,
                capacity: number(r)?,
            };
            p.validate()?;
            let n = j as i32 + 1;
            nodes[ends[0]].incident.push((p.invert[0], n));
            nodes[ends[1]].incident.push((p.invert[1], -n));
            links.push(p);
        }
        for node in &mut nodes {
            node.incident.sort_unstable_by(order);
        }
        let mut pumps = Vec::with_capacity(lifts);
        for _ in 0..lifts {
            let pump = Pump::load(r, g, knots)?;
            for endpoint in [Some(pump.inlet), pump.outlet].into_iter().flatten() {
                if slots.insert(endpoint, usize::MAX).is_some() {
                    return Err("pump endpoint already in use".into());
                }
            }
            pumps.push(pump);
        }
        let mut points = Vec::with_capacity(knots);
        for _ in 0..knots {
            points.push([number(r)?, number(r)?]);
        }
        for p in &pumps {
            p.validate(&points)?;
        }
        let links = Arc::new(links);
        records.geometry = links.clone();
        records.accepted.resize(count, 0.);
        records.links.resize(count, [0.; 7]);
        records.pumps.resize(lifts, [0.; 8]);
        for v in records.links.as_flattened_mut() {
            *v = number(r)?;
        }
        for v in records.pumps.as_flattened_mut() {
            *v = number(r)?;
        }
        for _ in 0..lifts {
            records.enabled.push(index(r, 2)? as f64);
        }
        Ok(Self {
            budgets: vec![Budget::default(); nodes.len()],
            nodes,
            links,
            pumps,
            points,
            requests: vec![Request::default(); count],
        })
    }

    pub fn bytes(&self, records: &Records) -> usize {
        let mut bytes = size_of_val(self.links.as_slice())
            + size_of_val(self.pumps.as_slice())
            + size_of_val(self.points.as_slice())
            + size_of_val(self.nodes.as_slice())
            + size_of_val(self.budgets.as_slice())
            + size_of_val(self.requests.as_slice())
            + records.bytes();
        for n in &self.nodes {
            bytes += size_of_val(n.incident.as_slice());
        }
        bytes
    }

    pub fn mark(&self, blocks: &mut [crate::execute::Block]) {
        use crate::model::BLOCK;
        for n in &self.nodes {
            blocks[n.cell / BLOCK].always = true;
        }
        for p in &self.pumps {
            blocks[p.inlet / BLOCK].always = true;
            if let Some(k) = p.outlet {
                blocks[k / BLOCK].always = true;
            }
        }
    }

    pub fn exported(&self, records: &Records) -> f64 {
        let mut total = 0.;
        for (pump, record) in self.pumps.iter().zip(&records.pumps) {
            if pump.outlet.is_none() {
                total += record[1];
            }
        }
        total
    }

    pub fn apply(
        &mut self,
        g: &Grid,
        old: &[Water],
        updated: &mut [Water],
        records: &mut Records,
        dt: f64,
    ) -> Result<()> {
        for (j, p) in self.links.iter().enumerate() {
            let a = &self.nodes[p.ends[0]];
            let b = &self.nodes[p.ends[1]];
            let high = (g.geo[a.cell].bed + updated[a.cell].q[0]).max(p.invert[0]);
            let low = (g.geo[b.cell].bed + updated[b.cell].q[0]).max(p.invert[1]);
            let delta = (high - low).abs();
            let head_room = if a.area == b.area {
                delta * 0.5 * a.area
            } else {
                delta / (1. / a.area + 1. / b.area)
            };
            let volume = p.discharge::<false>([high, low], g.gravity, &mut Law::default()) * dt;
            if !volume.is_finite() || !head_room.is_finite() {
                return Err("non-finite structure request".into());
            }
            let row = &mut records.links[j];
            row[4] = row[4].max(delta);
            row[6] = volume;
            self.requests[j] = Request {
                head_room,
                requested: volume.abs().min(head_room).copysign(volume),
                actual: 0.,
            };
        }
        for (node, b) in self.nodes.iter().zip(&mut self.budgets) {
            *b = Budget {
                before: updated[node.cell].q,
                ..Budget::default()
            };
            let mut donor = None;
            let mut receiver = None;
            let mut give = 1e100_f64;
            let mut take = 1e100_f64;
            let mut outgoing = 0.;
            let mut incoming = 0.;
            let mut factor = 1_f64;
            let h = updated[node.cell].q[0];
            for (i, &(sill, id)) in node.incident.iter().enumerate() {
                let r = self.requests[id.unsigned_abs() as usize - 1];
                let signed = r.requested * id.signum() as f64;
                if signed > 0. {
                    if r.head_room <= give {
                        give = r.head_room;
                        donor = Some(i);
                    }
                    outgoing += signed;
                    let available = h.min((g.geo[node.cell].bed + h - sill).max(0.)) * node.area;
                    if outgoing >= available {
                        let candidate = (1. - 2e-15) * available / outgoing;
                        if candidate <= factor {
                            factor = candidate;
                            b.prefix = Some(i);
                            b.prefix_total = outgoing;
                        }
                    }
                } else if signed < 0. {
                    if r.head_room <= take {
                        take = r.head_room;
                        receiver = Some(i);
                    }
                    incoming -= signed;
                }
            }
            if outgoing > give && give / outgoing <= factor {
                factor = give / outgoing;
                b.send_room = donor;
                b.prefix = Some(node.incident.len() - 1);
                b.prefix_total = outgoing;
            }
            b.send = factor;
            b.receive = 1.;
            if incoming > take {
                b.receive = take / incoming;
                b.inflow = incoming;
                b.receive_room = receiver;
            }
        }
        for (j, r) in self.requests.iter_mut().enumerate() {
            let src = usize::from(r.requested < 0.);
            let ends = self.links[j].ends;
            let factor = self.budgets[ends[src]]
                .send
                .min(self.budgets[ends[1 - src]].receive);
            r.actual = r.requested * factor;
            records.accepted[j] = r.actual;
            let row = &mut records.links[j];
            row[0] = r.actual / dt;
            row[1] += r.actual.max(0.);
            row[2] -= r.actual.min(0.);
            row[3] = row[3].max(row[0].abs());
            if r.actual.abs() < row[6].abs() {
                row[5] += 1.;
            }
        }
        for node in &self.nodes {
            let mut incoming = 0.;
            let mut outgoing = 0.;
            for &(_, id) in &node.incident {
                let v = self.requests[id.unsigned_abs() as usize - 1].actual * id.signum() as f64;
                outgoing += v.max(0.);
                incoming -= v.min(0.);
            }
            let w = &mut updated[node.cell];
            let remaining = (w.q[0] - outgoing / node.area).max(0.);
            if outgoing > 0. && w.q[0] > 0. {
                let factor = remaining / w.q[0];
                w.q[1] *= factor;
                w.q[2] *= factor;
            }
            w.q[0] = remaining + incoming / node.area;
            if w.q[0] <= g.dry {
                w.q[1] = 0.;
                w.q[2] = 0.;
            }
            w.peak = old[node.cell].peak.max(w.q[0]);
            if !crate::hancock::finite(w.q) {
                return Err("non-finite structure endpoint".into());
            }
        }
        for (j, pump) in self.pumps.iter().enumerate() {
            pump.transfer(
                g,
                old,
                updated,
                records.enabled[j] != 0.,
                &mut records.pumps[j],
                &self.points,
                dt,
            )?;
        }
        Ok(())
    }
}
