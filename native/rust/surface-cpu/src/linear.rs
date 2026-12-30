// SPDX-License-Identifier: AGPL-3.0-only
//! Resident actions on the fixed accepted Hancock clock. The host layout
//! follows Surface._derivative_layout for both direct backends.
mod algebra;
mod band;
mod face;
mod predict;
mod projected;
use crate::gravity::Gravity;
mod reverse;
mod source;
use crate::execute::Engine;
use crate::model::{Curve, Grid, Result, State, Trial, Water};
use algebra::{Jet, Local};

type Vector<const N: usize> = [Jet<N>; 3];
const MID: usize = 4;
const SX: usize = 7;
const FACE: usize = 15;
const DONOR: usize = 25;
const LIMITED: usize = 26;
const SCRATCH: usize = 32;

#[derive(Clone, Copy)]
struct Layout {
    n: usize,
    nx: usize,
    stride: usize,
    fx: usize,
    stage: usize,
    curves: [usize; 3],
    flux: usize,
    volume: usize,
    end: usize,
}

impl Layout {
    fn new(g: &Grid, s: &State) -> Self {
        let n = g.nx * g.ny;
        let fx = n + g.ny;
        let count = fx + n + g.nx;
        let stage = 12 * n;
        let mut curves = [0; 3];
        let mut flux = stage + count;
        for j in 0..3 {
            curves[j] = flux;
            flux += s.curves[j].time.len();
        }
        Self {
            n,
            nx: g.nx,
            stride: g.stride,
            fx,
            stage,
            curves,
            flux,
            volume: flux + count,
            end: flux + 2 * count,
        }
    }

    fn field(self, field: usize, i: usize) -> usize {
        field * self.n + i
    }
    fn cell(self, k: usize) -> usize {
        (k / self.stride - 1) * self.nx + k % self.stride - 1
    }
    fn face(self, k: usize, axis: usize) -> usize {
        self.cell(k)
            + if axis == 0 {
                k / self.stride - 1
            } else {
                self.fx
            }
    }
    fn work(self, k: usize) -> usize {
        self.end + k * SCRATCH
    }
}

#[derive(Clone, Copy)]
struct Interpolation(Option<(usize, f64)>);

impl Interpolation {
    fn new(curve: &Curve, base: usize, t: f64, offset: f64, rain: bool) -> Result<Self> {
        let mut bound = f64::INFINITY;
        if let Some(i) = curve.segment(t, rain, &mut bound)? {
            let fraction = ((t - curve.time[i]) + offset) / (curve.time[i + 1] - curve.time[i]);
            Ok(Self(Some((base + i, fraction))))
        } else {
            Ok(Self(None))
        }
    }
    fn sample<const N: usize>(self, map: &mut Local<N>, value: f64) -> Jet<N> {
        if let Some((k, w)) = self.0 {
            let mut v = (1. - w) * map.input(k, 0.) + w * map.input(k + 1, 0.);
            v.x = value;
            v
        } else {
            Jet::constant(value)
        }
    }
}

struct Step<'a> {
    engine: &'a Engine,
    layout: Layout,
    trial: Trial,
    rain: [Interpolation; 2],
    stage: [Interpolation; 2],
}

impl<'a> Step<'a> {
    fn new(engine: &'a Engine, layout: Layout, trial: Trial, t: f64) -> Result<Self> {
        let curves = &engine.state.curves;
        let [r, x, y] = layout.curves;
        let dt = trial.dt;
        let rain = [
            Interpolation::new(&curves[0], r, t, 0.25 * dt, true)?,
            Interpolation::new(&curves[0], r, t, 0.75 * dt, true)?,
        ];
        let stage = [
            Interpolation::new(&curves[1], x, t, 0.5 * dt, false)?,
            Interpolation::new(&curves[2], y, t, 0.5 * dt, false)?,
        ];
        Ok(Self {
            engine,
            layout,
            trial,
            rain,
            stage,
        })
    }

    fn cell_pass(&self, v: &mut [f64], op: fn(&Step, &mut [f64], usize, usize)) {
        let g = &self.engine.grid;
        for y in 0..g.ny {
            for x in 0..g.nx {
                let k = g.at(x, y);
                if g.geo[k].live {
                    op(self, v, y * g.nx + x, k);
                }
            }
        }
    }

    fn faces(&self, v: &mut [f64], op: fn(&Step, &mut [f64], usize, usize)) {
        for axis in 0..2 {
            self.face_pass(v, axis, op);
        }
    }

    fn face_pass(&self, v: &mut [f64], axis: usize, op: fn(&Step, &mut [f64], usize, usize)) {
        let g = &self.engine.grid;
        let d = g.width(axis);
        for y in 0..g.ny + axis {
            for x in 0..g.nx + 1 - axis {
                let k = g.at(x, y);
                if g.geo[k].live || g.geo[k - d].live {
                    op(self, v, k, axis);
                }
            }
        }
    }
}

fn drain<const N: usize>(s: &Step, v: &mut [f64], _: usize, k: usize) {
    face::donor::<N>(s, v, k);
}
fn reconstruct<const N: usize>(s: &Step, v: &mut [f64], _: usize, k: usize) {
    predict::evaluate::<N>(s, v, k);
}

pub struct Actions {
    layout: Layout,
    data: Vec<f64>,
    work: projected::Workspace,
    band: Vec<band::Record>,
    batch: reverse::Batch,
    replayed: usize,
    peak_slots: usize,
    reverse: bool,
}

impl Actions {
    pub fn new(e: &Engine) -> Self {
        let layout = Layout::new(&e.grid, &e.state);
        Self {
            layout,
            data: vec![0.; layout.end + SCRATCH * e.grid.geo.len()],
            work: projected::Workspace::new(e),
            band: Vec::new(),
            batch: reverse::Batch::default(),
            replayed: 0,
            peak_slots: 0,
            reverse: false,
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len() * 8
            + self.work.bytes()
            + self.batch.bytes()
            + self.band.capacity() * std::mem::size_of::<band::Record>()
    }
    pub fn len(&self) -> usize {
        self.layout.end
    }
    pub fn clear(&mut self, reverse: bool) {
        self.reverse = reverse;
        self.data.fill(0.);
    }
    pub fn range_mut(&mut self, first: usize, end: usize) -> &mut [f64] {
        &mut self.data[first..end]
    }
    pub fn direction(&mut self, values: &[f64]) {
        self.clear(false);
        self.data[..self.layout.end].copy_from_slice(values);
    }
    pub fn seed(&mut self, inputs: &[f64]) -> Result<()> {
        if !self.reverse {
            return Err("begin reverse before seeding".into());
        }
        for row in inputs.chunks_exact(2) {
            if row[0] < 0. || row[0].fract() != 0. || row[0] >= self.len() as f64 {
                return Err("bad hydraulic seed address".into());
            }
            self.data[row[0] as usize] += row[1];
        }
        Ok(())
    }
    pub fn field(&self, first: usize, count: usize) -> Result<&[f64]> {
        if first > self.len() || count > self.len() - first {
            return Err("bad derivative address".into());
        }
        Ok(&self.data[first..first + count])
    }
    pub fn tangent(&mut self, e: &mut Engine, t: f64, trial: Trial) -> Result<()> {
        if self.reverse {
            return Err("set direction before replaying tangent".into());
        }
        self.apply(e, trial, t, false)
    }

    fn apply(&mut self, e: &mut Engine, trial: Trial, t: f64, reverse: bool) -> Result<()> {
        // The linear system needs a mutable solve workspace while primal
        // fields stay read-only. Restore ownership on every return path.
        let mut gravity = e.gravity.take();
        let projection = match gravity.as_mut() {
            Some(p) if p.ready => Some(p),
            _ => None,
        };
        let result = self.propagate(e, trial, t, reverse, projection);
        e.gravity = gravity;
        result
    }

    fn propagate(
        &mut self,
        e: &mut Engine,
        trial: Trial,
        t: f64,
        reverse: bool,
        pressure: Option<&mut Gravity>,
    ) -> Result<()> {
        let l = self.layout;
        let s = Step::new(e, l, trial, t)?;
        let v = &mut self.data;
        if reverse {
            self.batch.run(&s, v, reverse::Pass::Finish);
            s.faces(v, reverse::accept);
            s.cell_pass(v, reverse::drain);
            if let Some(p) = pressure {
                self.work.apply(&s, v, p, true)?;
                self.subcycle(e, &p.band, trial, t, true)?;
            } else {
                self.batch.run(&s, v, reverse::Pass::Interface(0));
                self.batch.run(&s, v, reverse::Pass::Interface(1));
            }
            let s = Step::new(e, l, trial, t)?;
            self.batch.run(&s, &mut self.data, reverse::Pass::Trace);
            self.batch.run(&s, &mut self.data, reverse::Pass::Start);
        } else {
            s.cell_pass(v, source::start::<1>);
            if let Some(p) = pressure {
                for i in 0..l.n {
                    let k = e.grid.at(i % l.nx, i / l.nx);
                    if e.grid.geo[k].live && !p.band.contains(k) {
                        predict::evaluate::<1>(&s, v, k);
                    }
                }
                self.subcycle(e, &p.band, trial, t, false)?;
                let s = Step::new(e, l, trial, t)?;
                self.work.apply(&s, &mut self.data, p, false)?;
            } else {
                s.cell_pass(v, reconstruct::<1>);
                s.faces(v, face::evaluate::<1>);
            }
            let s = Step::new(e, l, trial, t)?;
            s.cell_pass(&mut self.data, drain::<1>);
            s.faces(&mut self.data, face::accept::<1>);
            s.cell_pass(&mut self.data, source::finish::<1>);
        }
        Ok(())
    }
}

impl Actions {
    fn replay(&mut self, e: &mut Engine, clock: &[f64], pull_last: bool) -> Result<()> {
        for (j, pair) in clock.chunks_exact(2).enumerate() {
            if e.state.time != pair[0] {
                return Err("inconsistent reverse clock".into());
            }
            let trial = e.state.trial(pair[1])?;
            if trial.dt != pair[1] || trial.dt > e.grid.max_dt {
                return Err("invalid reverse timestep".into());
            }
            let cap = e.attempt(trial)?;
            if trial.dt > cap {
                return Err("surface replay exceeds midpoint CFL limit".into());
            }
            if pull_last && j + 1 == clock.len() / 2 {
                self.apply(e, trial, pair[0], true)?;
            }
            self.replayed += 1;
            e.state.time += trial.dt;
        }
        Ok(())
    }

    // Recompute from a bounded binary checkpoint tree. Every leaf
    // regenerates the same primal branches with the production forward
    // kernel. No full time-by-cell tape is allocated.
    fn segment(
        &mut self,
        e: &mut Engine,
        water: &[Water],
        clock: &[f64],
        first: usize,
        budget: usize,
        used: usize,
    ) -> Result<()> {
        self.peak_slots = self.peak_slots.max(used);
        let count = clock.len() / 2;
        if budget == 0 || count - first <= 1 {
            for stop in (first + 1..=count).rev() {
                e.state.water.copy_from_slice(water);
                e.state.time = clock[0];
                self.replay(e, &clock[..2 * stop], true)?;
            }
            return Ok(());
        }
        let split = first + (count - first) / 2;
        e.state.water.copy_from_slice(water);
        e.state.time = clock[0];
        self.replay(e, &clock[..2 * split], false)?;
        let snapshot = e.state.water.clone();
        self.segment(e, &snapshot, &clock[2 * split..], 0, budget - 1, used + 1)?;
        drop(snapshot);
        self.segment(e, water, &clock[..2 * split], first, budget, used)
    }

    pub fn pullback(
        &mut self,
        e: &mut Engine,
        root: &State,
        clock: &[f64],
        first: usize,
        budget: usize,
    ) -> Result<[f64; 3]> {
        if !self.reverse
            || clock.is_empty()
            || first >= clock.len() / 2
            || root.time != clock[0]
            || budget > 32
        {
            return Err("invalid reverse segment or seed".into());
        }
        self.replayed = 0;
        self.peak_slots = 0;
        e.failed = true;
        e.restore(root);
        self.segment(e, &root.water, clock, first, budget, 0)?;
        if !self.data[..self.len()].iter().all(is_finite) {
            return Err("nonfinite hydraulic gradient".into());
        }
        let bytes = self.bytes()
            + e.allocated()
            + self.peak_slots * std::mem::size_of_val(root.water.as_slice());
        e.failed = false;
        Ok([self.replayed as f64, 1., bytes as f64])
    }
}

fn is_finite(v: &f64) -> bool {
    v.is_finite()
}
