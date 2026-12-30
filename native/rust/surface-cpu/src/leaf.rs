// SPDX-License-Identifier: AGPL-3.0-only
//! Explicit MUSCL-Hancock on FloodWarp's oriented local mesh. Shared
//! face values are computed once, then gathered in signed incidence order.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
mod commit;
mod cycle;
mod gauges;
mod linear;
mod math;
mod policy;
mod projection;
use policy::{Method, Survey};
mod subcycle;
use projection::Projection;
mod protocol;
use crate::hancock::{finite, Face, Physics};
use crate::model::{Control, Result, Q};
use math::{Base, Interface, Prediction};
pub use protocol::serve;
use rayon::prelude::*;
use std::time::Instant;

const NONE: usize = usize::MAX;

// The local formulation binds a constant rainfall and infiltration
// rate per interval. It has no structured stage or soil parameter planes.
#[derive(Default)]
struct Rates {
    n: f64,
    rain: f64,
    sink: f64,
}

struct Site {
    bed: f64,
    width: [f64; 2],
    area: f64,
    skew: [f64; 4],
    complete: usize,
    control: Rates,
    aligned: [u32; 4],
    boundary: bool,
    projected: bool,
}

struct Edge {
    ends: [usize; 2],
    axis: usize,
    span: f64,
    width: f64,
    offset: [f64; 4],
    kind: usize,
    value: f64,
}

// Up to 24 million faces and 4 million cells. Keep the two orientation
// bits beside the face number, so the incidence sweeps can read geometry
// without fetching a separate Edge for each cell neighbour.
#[derive(Clone, Copy, Default)]
struct Link {
    index: u32,
    neighbor: u32,
    span: f64,
    metric: f64,
}

impl Link {
    fn new(k: usize, edge: &Edge, side: usize) -> Self {
        Self {
            index: ((k << 2) | (edge.axis << 1) | side) as u32,
            neighbor: edge.ends[1 - side] as u32,
            span: edge.span,
            metric: 0.,
        }
    }

    fn face(&self) -> usize {
        (self.index >> 2) as usize
    }

    fn side(&self) -> usize {
        (self.index & 1) as usize
    }

    fn axis(&self) -> usize {
        ((self.index >> 1) & 1) as usize
    }

    fn other(&self) -> usize {
        if self.neighbor == u32::MAX {
            NONE
        } else {
            self.neighbor as usize
        }
    }
}

struct Mesh {
    physics: Physics,
    cfl: f64,
    minimum: f64,
    maximum: f64,
    rule: usize,
    interior: usize,
    sites: Vec<Site>,
    edges: Vec<Edge>,
    offsets: Vec<usize>,
    links: Vec<Link>,
}

impl Mesh {
    fn row(&self, i: usize) -> &[Link] {
        &self.links[self.offsets[i]..self.offsets[i + 1]]
    }
}

#[derive(Clone, Copy, Default)]
struct State {
    q: Q,
    totals: [f64; 4],
}

#[derive(Clone, Copy, Default)]
struct Update {
    q: Q,
    exchange: [f64; 4],
    cap: f64,
}

struct Active {
    ids: Vec<usize>,
    faces: Vec<usize>,
    cell: Vec<usize>,
    edge: Vec<usize>,
    seeds: Vec<usize>,
    core: Vec<bool>,
    compact: bool,
}

impl Active {
    fn new(n: usize, m: usize) -> Self {
        Self {
            ids: Vec::with_capacity(n),
            faces: Vec::with_capacity(m),
            cell: vec![NONE; n],
            edge: vec![NONE; m],
            seeds: Vec::with_capacity(n),
            core: vec![false; n],
            compact: false,
        }
    }

    fn add(&mut self, i: usize) {
        if i != NONE && self.cell[i] == NONE {
            self.cell[i] = self.ids.len();
            self.ids.push(i);
        }
    }

    fn seed(mesh: &Mesh, state: &[State], i: usize) -> bool {
        let site = &mesh.sites[i];
        state[i].q != [0.; 3] || site.control.rain > 0. || site.boundary || site.projected
    }

    // The production switch counts the two-ring stencil. The compact
    // CPU sweep only advances the first ring, rebuilding before another
    // trial can use a newly wet receiver. Count the dry fringe separately.
    fn footprint(&mut self, mesh: &Mesh) -> usize {
        if !self.compact {
            return self.ids.len();
        }
        self.seeds.clear();
        for &i in &self.ids {
            if self.core[i] {
                continue;
            }
            for link in mesh.row(i) {
                let j = link.other();
                if j != NONE && self.cell[j] == NONE {
                    self.cell[j] = NONE - 1;
                    self.seeds.push(j);
                }
            }
        }
        for &i in &self.seeds {
            self.cell[i] = NONE;
        }
        self.ids.len() + self.seeds.len()
    }

    fn rebuild(&mut self, mesh: &Mesh, state: &[State], sparse: bool, initial: bool) {
        self.seeds.clear();
        if sparse {
            if initial {
                for i in 0..state.len() {
                    if Self::seed(mesh, state, i) {
                        self.seeds.push(i);
                    }
                }
            } else {
                // The last commit touched only these IDs. A change of
                // forcing, upload or restored gauge window forces a full
                // scan. Reuse sorted indices only for an identical core.
                let mut same = self.compact;
                for &i in &self.ids {
                    let active = Self::seed(mesh, state, i);
                    same &= active == self.core[i];
                    if active {
                        self.seeds.push(i);
                    }
                }
                if same {
                    return;
                }
            }
        }
        let compact = sparse && self.seeds.len() * 10 < state.len() * 9;
        if !compact && !self.compact && self.ids.len() == state.len() {
            return;
        }
        self.compact = compact;
        for &i in &self.ids {
            self.cell[i] = NONE;
            self.core[i] = false;
        }
        for &k in &self.faces {
            self.edge[k] = NONE;
        }
        self.ids.clear();
        self.faces.clear();
        if !self.compact {
            self.ids.extend(0..state.len());
            self.faces.extend(0..mesh.edges.len());
            for (i, k) in self.cell.iter_mut().enumerate() {
                *k = i;
            }
            for (i, k) in self.edge.iter_mut().enumerate() {
                *k = i;
            }
            return;
        }
        // The receiving ring has zero initial depth and zero rain. Its
        // remaining faces join two dry traces. A newly wet receiver is a
        // seed before any subsequent trial, including after a failed CFL.
        for p in 0..self.seeds.len() {
            let i = self.seeds[p];
            self.add(i);
            self.core[i] = true;
            for link in mesh.row(i) {
                self.add(link.other());
                let k = link.face();
                if self.edge[k] == NONE {
                    self.edge[k] = self.faces.len();
                    self.faces.push(k);
                }
            }
        }
        self.ids.sort_unstable();
        self.faces.sort_unstable();
        for (p, &k) in self.ids.iter().enumerate() {
            self.cell[k] = p;
        }
        for (p, &k) in self.faces.iter().enumerate() {
            self.edge[k] = p;
        }
    }
}

const GRAIN: usize = 256;

// Keep named operations as concrete function items across the Rayon
// boundary. In particular no indirect call per face or dry cell.
fn chunk<C, T, F>((j, (slice, (ctx, skip, op))): (usize, (&mut [T], (&C, usize, F))))
where
    F: Fn(&C, usize) -> T,
{
    for (k, v) in slice.iter_mut().enumerate() {
        *v = op(ctx, skip + j * GRAIN + k);
    }
}

fn pass_at<C: Sync, T: Send, F>(ctx: &C, out: &mut [T], skip: usize, op: F)
where
    F: Fn(&C, usize) -> T + Copy + Send + Sync,
{
    let out = &mut out[skip..];
    let n = out.len();
    if n >= 4096 && rayon::current_num_threads() > 1 {
        out.par_chunks_mut(GRAIN)
            .zip(rayon::iter::repeat_n((ctx, skip, op), n.div_ceil(GRAIN)))
            .enumerate()
            .for_each(chunk::<C, T, F>);
    } else {
        chunk((0, (out, (ctx, skip, op))));
    }
}

fn pass<C: Sync, T: Send, F>(ctx: &C, out: &mut [T], op: F)
where
    F: Fn(&C, usize) -> T + Copy + Send + Sync,
{
    pass_at(ctx, out, 0, op);
}

// Reduce bounds while writing the block. The previous serial sweep
// reread every interface (or state update) after the parallel barrier.
// The sentinel matches the explicit and pressure screen implementations.
trait Limit {
    fn limit(&self) -> f64;
}

impl Limit for Interface {
    fn limit(&self) -> f64 {
        self.limit
    }
}

impl Limit for Update {
    fn limit(&self) -> f64 {
        self.cap
    }
}

fn no_limit() -> f64 {
    1e300
}

fn limit_chunk<C, T: Limit, F>(
    (j, (slice, (ctx, skip, op))): (usize, (&mut [T], (&C, usize, F))),
) -> f64
where
    F: Fn(&C, usize) -> T,
{
    let mut cap = no_limit();
    for (k, v) in slice.iter_mut().enumerate() {
        *v = op(ctx, skip + j * GRAIN + k);
        cap = cap.min(v.limit());
    }
    cap
}

fn limited_pass<C: Sync, T: Send + Limit, F>(ctx: &C, out: &mut [T], skip: usize, op: F) -> f64
where
    F: Fn(&C, usize) -> T + Copy + Send + Sync,
{
    let n = out.len();
    if n >= 4096 && rayon::current_num_threads() > 1 {
        out.par_chunks_mut(GRAIN)
            .zip(rayon::iter::repeat_n((ctx, skip, op), n.div_ceil(GRAIN)))
            .enumerate()
            .map(limit_chunk::<C, T, F>)
            .reduce(no_limit, f64::min)
    } else {
        limit_chunk((0, (out, (ctx, skip, op))))
    }
}

fn start(&(mesh, active, state, dt): &(&Mesh, &Active, &[State], f64), p: usize) -> Base {
    let i = active.ids[p];
    mesh.source(i, state[i].q, dt)
}

fn reconstruct(&(mesh, active, base, dt): &(&Mesh, &Active, &[Base], f64), p: usize) -> Prediction {
    mesh.reconstruct(active.ids[p], base, active, dt)
}

fn interface(&(mesh, active, mid): &(&Mesh, &Active, &[Prediction]), p: usize) -> Interface {
    mesh.interface(active.faces[p], mid, active)
}

struct Fluxes<'a> {
    mesh: &'a Mesh,
    set: &'a Active,
    base: &'a [Base],
    dt: f64,
}

fn draining(&(ctx, faces): &(&Fluxes, &[Interface]), p: usize) -> f64 {
    let i = ctx.set.ids[p];
    let mut outgoing = 0.;
    for link in ctx.mesh.row(i) {
        let j = ctx.set.edge[link.face()];
        if j == NONE {
            continue;
        }
        let q = faces[j].face.flux[0] * link.span;
        outgoing += (if link.side() == 0 { q } else { -q }).max(0.);
    }
    if outgoing > 0. {
        (ctx.base[p].q[0] * ctx.mesh.sites[i].area / (ctx.dt * outgoing)).min(1.)
    } else {
        1.
    }
}

impl Limit for f64 {
    fn limit(&self) -> f64 {
        *self
    }
}

// Each donor budget is known before this pass. No later operation
// needs the candidate flux. Change only the affected oriented faces
// and leave both hydrostatic pressure offsets intact.
struct Scaling<'a> {
    mesh: &'a Mesh,
    set: &'a Active,
    donor: &'a [f64],
    first: usize,
}

fn scale_chunk((block, (faces, ctx)): (usize, (&mut [Interface], &Scaling))) {
    let start = ctx.first + block * GRAIN;
    for (p, site) in faces.iter_mut().enumerate() {
        let ends = ctx.mesh.edges[ctx.set.faces[start + p]].ends;
        let flux = &mut site.face.flux;
        let source = ends[usize::from(flux[0] < 0.)];
        if source != NONE {
            let scale = ctx.donor[ctx.set.cell[source]];
            if scale != 1. {
                for q in flux {
                    *q *= scale;
                }
            }
        }
    }
}

fn scale(mesh: &Mesh, set: &Active, donor: &[f64], first: usize, faces: &mut [Interface]) {
    let ctx = Scaling {
        mesh,
        set,
        donor,
        first,
    };
    let n = faces.len();
    if n >= 4096 && rayon::current_num_threads() > 1 {
        faces
            .par_chunks_mut(GRAIN)
            .zip(rayon::iter::repeat_n(&ctx, n.div_ceil(GRAIN)))
            .enumerate()
            .for_each(scale_chunk);
    } else {
        scale_chunk((0, (faces, &ctx)));
    }
}

fn update<const CHECK: bool>(
    &(ctx, faces, pressure): &(&Fluxes, &[Interface], Option<&Projection>),
    p: usize,
) -> Update {
    let mesh = ctx.mesh;
    let i = ctx.set.ids[p];
    let s = &mesh.sites[i];
    let mut q = ctx.base[p].q;
    let mut volume = q[0] * s.area;
    let mut demand = 0.;
    let mut incoming = 0.;
    let mut outgoing = 0.;
    for link in mesh.row(i) {
        let j = ctx.set.edge[link.face()];
        if j == NONE {
            continue;
        }
        let mut flux = faces[j].face.flux;
        let sign = if link.side() == 0 { -1. } else { 1. };
        let flow = flux[0] * link.span;
        if CHECK {
            demand += (-sign * flow).max(0.);
        }
        let change = sign * (flow * ctx.dt);
        volume += change;
        if link.face() >= mesh.interior {
            incoming += change.max(0.);
            outgoing += (-change).max(0.);
        }
        flux[link.axis() + 1] -= faces[j].face.pressure[link.side()];
        let factor = sign * ctx.dt * link.span / s.area;
        q[1] += factor * flux[1];
        q[2] += factor * flux[2];
    }
    if CHECK && demand > 0. && ctx.dt * demand > q[0] * s.area {
        // A negative sentinel wins even over an inadmissible trial.
        // Re-evaluate *all* budgets and incoming faces before committing.
        return Update {
            cap: -1.,
            ..Update::default()
        };
    }
    if volume < -1e-12 * s.area || !volume.is_finite() || !finite(q) {
        return Update::default();
    }
    q[0] = volume.max(0.) / s.area;
    if q[0] <= mesh.physics.dry {
        q[1] = 0.;
        q[2] = 0.;
    }
    let out = mesh.source(i, q, ctx.dt);
    let rain = ctx.dt * s.control.rain * s.area;
    let loss = ctx.base[p].lost + out.lost;
    if !finite(out.q) || !(rain + loss + incoming + outgoing).is_finite() {
        return Update::default();
    }
    Update {
        q: out.q,
        exchange: [rain, loss, incoming, outgoing],
        cap: match pressure {
            Some(p) => p.cap(mesh, i, out.q),
            None => mesh.cell_cap(i, out.q),
        },
    }
}

fn commit_cells((state, pending): (&mut [State], &[Update])) {
    for (dest, src) in state.iter_mut().zip(pending) {
        dest.q = src.q;
        for k in 0..4 {
            dest.totals[k] += src.exchange[k];
        }
    }
}

fn commit_faces(((volume, faces), (edges, dt)): ((&mut [f64], &[Interface]), (&[Edge], f64))) {
    for ((total, f), e) in volume.iter_mut().zip(faces).zip(edges) {
        *total += f.face.flux[0] * e.span * dt;
    }
}

fn commit_dense(
    mesh: &Mesh,
    dt: f64,
    pending: &[Update],
    faces: &[Interface],
    state: &mut [State],
    volume: &mut [f64],
) {
    if state.len() >= 16384 && rayon::current_num_threads() > 1 {
        state
            .par_chunks_mut(1024)
            .zip(pending.par_chunks(1024))
            .for_each(commit_cells);
        volume
            .par_chunks_mut(1024)
            .zip(faces.par_chunks(1024))
            .zip(
                mesh.edges
                    .par_chunks(1024)
                    .zip(rayon::iter::repeat_n(dt, mesh.edges.len().div_ceil(1024))),
            )
            .for_each(commit_faces);
    } else {
        commit_cells((state, pending));
        commit_faces(((volume, faces), (&mesh.edges, dt)));
    }
}

struct Engine {
    mesh: Mesh,
    saved: gauges::Backup,
    state: Vec<State>,
    active: Active,
    valid_ids: bool,
    base: Vec<Base>,
    mid: Vec<Prediction>,
    faces: Vec<Interface>,
    donor: Vec<f64>,
    pending: Vec<Update>,
    volume: Vec<f64>,
    exchange: Vec<[f64; 4]>,
    pressure: Option<Projection>,
    two: Option<subcycle::Subcycle>,
    schedules: Vec<[f64; 4]>,
    measured: bool,
    survey: Survey,
    feedback: bool,
    separate_fields: bool,
    recording: Option<Vec<f64>>,
    trajectory: Option<linear::Trajectory>,
}

impl Engine {
    fn new(mesh: Mesh) -> Self {
        let n = mesh.sites.len();
        let m = mesh.edges.len();
        Self {
            mesh,
            saved: gauges::Backup::default(),
            pressure: None,
            two: None,
            schedules: Vec::new(),
            measured: false,
            survey: Survey::default(),
            feedback: false,
            separate_fields: false,
            recording: None,
            trajectory: None,
            state: vec![State::default(); n],
            active: Active::new(n, m),
            valid_ids: false,
            base: vec![Base::default(); n],
            mid: vec![Prediction::default(); n],
            faces: vec![Interface::default(); m],
            donor: vec![1.; n],
            pending: vec![Update::default(); n],
            volume: vec![0.; m],
            exchange: vec![[0.; 4]; n],
        }
    }

    fn run(
        &mut self,
        duration: f64,
        limit: usize,
        sparse: bool,
        one: bool,
        fixed: bool,
        append: bool,
    ) -> Result<Vec<f64>> {
        if duration <= 0. || !duration.is_finite() || limit == 0 {
            return Err("invalid local interval".into());
        }
        let timer = Instant::now();
        let mesh = &self.mesh;
        let a = &mut self.active;
        let reuse = std::mem::take(&mut self.valid_ids);
        let automatic = !one && self.pressure.as_ref().is_some_and(automatic_pressure);
        if let Some(sub) = &mut self.two {
            if sparse {
                return Err("sparse requires single-rate hydraulics".into());
            }
            if !append {
                sub.steps = 0;
                sub.rejected = 0;
            }
            sub.suggestion = mesh.maximum;
        }
        if let Some(p) = &mut self.pressure {
            if !append {
                p.stats = projection::Statistics::default();
            }
            if sparse && (p.auto || one) {
                return Err("sparse pressure requires a fixed single-rate interval".into());
            }
        }
        self.schedules.clear();
        let measured = automatic && self.measured;
        // Gauge windows share a fixed forcing transaction. A fresh
        // transaction also clears samples from any failed attempt.
        if !append {
            self.survey = Survey::default();
        }
        let survey = &mut self.survey;
        let mut wide = false;
        let mut project = self.pressure.is_some() && !automatic;
        let mut two_rate = !one && self.two.is_some() && !automatic;
        let mut work = Instant::now();
        let mut lists = 0.;
        let mut packs = 0;
        let mut cells = 0u64;
        let mut faces = 0u64;
        let mut steps = 0;
        let mut elapsed = 0.;
        let mut remainder = 0.;
        let mut retries = 0;
        let mut rejected = 0;
        let mut cap = mesh.maximum;
        let mut unit_donors = true;
        let mut repack = true;
        let mut review = 0;
        let rain_all = automatic && mesh.sites.iter().all(raining);
        if !append {
            self.volume.fill(0.);
        }
        if one {
            self.exchange.fill([0.; 4]);
        }
        while elapsed < duration && steps < limit {
            let refresh_cap = repack;
            if repack {
                let start = Instant::now();
                a.rebuild(mesh, &self.state, sparse || automatic, steps == 0 && !reuse);
                if automatic {
                    let count = a.footprint(mesh);
                    let threshold = self.state.len() / if wide { 10 } else { 8 };
                    wide = count > threshold;
                    let method = if measured {
                        let compact = a.compact
                            && a.ids.len() * 5 < mesh.sites.len() * 4
                            && a.faces.len() * 5 < mesh.edges.len() * 4;
                        survey.prepare(wide, self.two.is_some(), compact);
                        survey.method
                    } else if wide {
                        Method::Implicit
                    } else {
                        Method::Compact
                    };
                    project = method.pressure();
                    two_rate = if measured {
                        method.two_rate()
                    } else {
                        project && self.two.is_some()
                    };
                    if method != Method::Compact && a.compact {
                        a.rebuild(mesh, &self.state, false, false);
                    }
                    let mode = method as usize as f64;
                    if self.schedules.last().map(schedule_mode) != Some(mode) {
                        self.schedules
                            .push([mode, steps as f64, elapsed, count as f64]);
                    }
                }
                packs += 1;
                lists += start.elapsed().as_secs_f64();
                repack = false;
                review = if rain_all {
                    usize::MAX
                } else {
                    steps + if project { 32 } else { 64 }
                };
            }
            let n = a.ids.len();
            let m = a.faces.len();
            if retries == 0 && two_rate {
                cap = self.two.as_ref().unwrap().propose(mesh, &self.state);
            } else if retries == 0 && refresh_cap {
                cap = mesh.maximum;
                for &i in &a.ids {
                    let q = self.state[i].q;
                    let limit = if project {
                        self.pressure.as_ref().unwrap().cap(mesh, i, q)
                    } else {
                        mesh.cell_cap(i, q)
                    };
                    cap = cap.min(limit);
                }
            }
            let dt = cap.min((duration - elapsed) + remainder);
            if dt <= 0. || !dt.is_finite() {
                return Err("invalid local timestep".into());
            }
            let bound = if two_rate {
                let stage = subcycle::Stage {
                    mesh,
                    state: &mut self.state,
                    base: &mut self.base,
                    mid: &mut self.mid,
                    faces: &mut self.faces,
                    donor: &mut self.donor,
                    pending: &mut self.pending,
                    volume: &mut self.volume,
                    pressure: if project {
                        self.pressure.as_mut()
                    } else {
                        None
                    },
                    feedback: self.feedback,
                    cells: &mut cells,
                    count: &mut faces,
                };
                self.two.as_mut().unwrap().trial(stage, dt)?
            } else {
                cells += n as u64;
                faces += m as u64;
                pass(
                    &(mesh, &*a, self.state.as_slice(), dt),
                    &mut self.base[..n],
                    start,
                );
                pass(
                    &(mesh, &*a, self.base.as_slice(), dt),
                    &mut self.mid[..n],
                    reconstruct,
                );
                if project {
                    self.pressure.as_mut().unwrap().project(
                        mesh,
                        a,
                        &self.base,
                        &self.mid,
                        dt,
                        &mut self.faces[..m],
                    )?
                } else {
                    limited_pass(
                        &(mesh, &*a, self.mid.as_slice()),
                        &mut self.faces[..m],
                        0,
                        interface,
                    )
                }
            };
            if dt > bound {
                retries += 1;
                rejected += 1;
                if retries >= 12 || fixed {
                    return Err("local face CFL retry limit exceeded".into());
                }
                cap = 0.95 * bound;
                continue;
            }
            retries = 0;
            let increment = dt - remainder;
            let mut end = elapsed + increment;
            remainder = (end - elapsed) - increment;
            if end <= elapsed {
                return Err("local clock did not advance".into());
            }
            if duration - end <= 8.881784197001252e-16 * duration {
                end = duration;
            }
            if dt < mesh.minimum && end < duration {
                return Err("local CFL below minimum_dt".into());
            }
            if fixed && end < duration {
                return Err("CFL restricted the requested interval".into());
            }
            if !two_rate {
                let fluxes = Fluxes {
                    mesh,
                    set: a,
                    base: &self.base,
                    dt,
                };
                // Check donor feasibility in the normal gather. Failure
                // discards every provisional update, including receivers
                // in other strips. No face or volume has been changed.
                let projection = if project {
                    self.pressure.as_ref()
                } else {
                    None
                };
                let mut next = if unit_donors {
                    limited_pass(
                        &(&fluxes, self.faces.as_slice(), projection),
                        &mut self.pending[..n],
                        0,
                        update::<true>,
                    )
                } else {
                    -1.
                };
                if next < 0. {
                    let factor = limited_pass(
                        &(&fluxes, self.faces.as_slice()),
                        &mut self.donor[..n],
                        0,
                        draining,
                    );
                    unit_donors = factor >= 1.;
                    if !unit_donors {
                        scale(mesh, a, &self.donor, 0, &mut self.faces[..m]);
                    }
                    next = limited_pass(
                        &(&fluxes, self.faces.as_slice(), projection),
                        &mut self.pending[..n],
                        0,
                        update::<false>,
                    );
                }
                cap = mesh.maximum.min(next);
                if cap <= 0. {
                    return Err("negative or non-finite local Hancock trial".into());
                }
                if !a.compact && !one {
                    commit_dense(
                        mesh,
                        dt,
                        &self.pending,
                        &self.faces,
                        &mut self.state,
                        &mut self.volume,
                    );
                } else if !one {
                    repack |= commit::sparse(
                        mesh,
                        a,
                        dt,
                        &self.pending,
                        &self.faces,
                        &mut self.state,
                        &mut self.volume,
                    );
                } else {
                    for (p, &i) in a.ids.iter().enumerate() {
                        let out = self.pending[p];
                        self.state[i].q = out.q;
                        self.exchange[i] = out.exchange;
                        for k in 0..4 {
                            self.state[i].totals[k] += out.exchange[k];
                        }
                    }
                    for (p, &k) in a.faces.iter().enumerate() {
                        self.volume[k] += self.faces[p].face.flux[0] * mesh.edges[k].span * dt;
                    }
                }
            }
            if let Some(clock) = &mut self.recording {
                clock.push(dt);
            }
            elapsed = end;
            steps += 1;
            if one {
                break;
            }
            if measured {
                let previous = survey.method;
                survey.sample(work.elapsed().as_secs_f64(), dt);
                work = Instant::now();
                if previous != survey.method {
                    repack = true;
                }
            }
            if (sparse || automatic) && steps >= review {
                repack = true;
            }
        }
        if elapsed < duration && !one {
            return Err("local step limit exceeded".into());
        }
        self.valid_ids = true;
        Ok(vec![
            elapsed,
            steps as f64,
            rejected as f64,
            cells as f64,
            faces as f64,
            packs as f64,
            lists,
            timer.elapsed().as_secs_f64(),
        ])
    }
}

fn automatic_pressure(p: &Projection) -> bool {
    p.auto
}

fn schedule_mode(s: &[f64; 4]) -> f64 {
    s[0]
}

fn raining(s: &Site) -> bool {
    s.control.rain > 0.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incoming_water_cannot_fund_simultaneous_outflow() {
        let mut mesh = Mesh {
            physics: Physics {
                gravity: 9.81,
                dry: 1e-6,
                mixed: false,
            },
            cfl: 0.8,
            minimum: 0.,
            maximum: 5.,
            rule: 0,
            interior: 2,
            sites: Vec::new(),
            edges: Vec::new(),
            links: Vec::new(),
            offsets: vec![0, 1, 3, 4],
        };
        for _ in 0..3 {
            mesh.sites.push(Site {
                bed: 0.,
                width: [1.; 2],
                area: 1.,
                skew: [0.; 4],
                complete: 0,
                control: Rates::default(),
                aligned: [u32::MAX; 4],
                boundary: false,
                projected: false,
            });
        }
        for i in 0..2 {
            mesh.edges.push(Edge {
                ends: [i, i + 1],
                axis: 0,
                span: 1.,
                width: 1.,
                offset: [0.; 4],
                kind: 0,
                value: 0.,
            });
        }
        for (j, side) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            mesh.links.push(Link::new(j, &mesh.edges[j], side));
        }
        let mut set = Active::new(3, 2);
        set.rebuild(&mesh, &[State::default(); 3], false, true);
        let mut base = [Base::default(); 3];
        base[0].q[0] = 1.;
        base[1].q[0] = 0.25;
        let flux = Fluxes {
            mesh: &mesh,
            set: &set,
            base: &base,
            dt: 1.,
        };
        let mut faces = [Interface::default(); 2];
        for v in &mut faces {
            v.face.flux[0] = 0.5;
        }
        let mut pending = [Update::default(); 3];
        let cap = limited_pass(&(&flux, &faces[..], None), &mut pending, 0, update::<true>);
        assert_eq!(cap, -1.);
        let mut donors = [1.; 3];
        assert_eq!(
            limited_pass(&(&flux, &faces[..]), &mut donors, 0, draining),
            0.5
        );
        scale(&mesh, &set, &donors, 0, &mut faces);
        assert!(limited_pass(&(&flux, &faces[..], None), &mut pending, 0, update::<false>) > 0.);
        assert_eq!(pending.map(depth), [0.5, 0.5, 0.25]);
    }

    fn depth(u: Update) -> f64 {
        u.q[0]
    }
}
