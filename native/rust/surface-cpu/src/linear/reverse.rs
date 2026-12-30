// SPDX-License-Identifier: AGPL-3.0-only
//! A local transpose with no output cotangents is identically zero.
//! Test all outputs, including pressure offsets and accumulated volumes,
//! before constructing a local Jacobian. No sparsity tolerance is used.
use super::*;

#[inline]
fn empty<const N: usize>(v: &[f64], first: usize) -> bool {
    let mut zero = true;
    for x in &v[first..first + N] {
        zero &= *x == 0.;
    }
    zero
}

pub fn finish(s: &Step, v: &mut [f64], i: usize, k: usize) {
    let n = s.layout.n;
    if v[i] != 0. || v[n + i] != 0. || v[2 * n + i] != 0. || v[3 * n + i] != 0. {
        source::finish::<34>(s, v, i, k);
    }
}

// With all donor factors equal to one, the accepted face map is
// exactly the identity on the fixed branch. Finish has already written
// the cell contributions into FACE. Only external discharge and volume
// cotangents remain. Integrated volumes carry their seed into the past.
pub fn unscaled(s: &Step, v: &mut [f64]) {
    let g = &s.engine.grid;
    let l = s.layout;
    let mut id = 0;
    for axis in 0..2 {
        let stride = g.width(axis);
        for y in 0..g.ny + axis {
            let start = g.at(0, y);
            for x in 0..g.nx + 1 - axis {
                let q = v[l.flux + id];
                let volume = v[l.volume + id];
                if q != 0. || volume != 0. {
                    let k = start + x;
                    if g.geo[k].live || g.geo[k - stride].live {
                        let slot = l.work(k) + FACE + 5 * axis;
                        let factor = s.trial.dt * g.geo[k].size[1 - axis];
                        v[slot] = (v[slot] + q) + volume * factor;
                        v[l.flux + id] = 0.;
                    }
                }
                id += 1;
            }
        }
    }
}

pub fn accept(s: &Step, v: &mut [f64], k: usize, axis: usize) {
    let l = s.layout;
    let id = l.face(k, axis);
    if !empty::<3>(v, l.work(k) + LIMITED + 3 * axis)
        || v[l.flux + id] != 0.
        || v[l.volume + id] != 0.
    {
        face::accept::<5>(s, v, k, axis);
    }
}

pub fn drain(s: &Step, v: &mut [f64], _: usize, k: usize) {
    let id = s.layout.work(k) + DONOR;
    if v[id] != 0. {
        if s.engine.donor[k] < 1. {
            face::donor::<5>(s, v, k);
        } else {
            v[id] = 0.;
        }
    }
}

pub fn interface(s: &Step, v: &mut [f64], k: usize, axis: usize) {
    if !empty::<5>(v, s.layout.work(k) + FACE + 5 * axis) {
        face::evaluate::<16>(s, v, k, axis);
    }
}

pub fn trace(s: &Step, v: &mut [f64], _: usize, k: usize) {
    if !empty::<11>(v, s.layout.work(k) + MID) {
        predict::evaluate::<20>(s, v, k);
    }
}

pub fn start(s: &Step, v: &mut [f64], i: usize, k: usize) {
    if !empty::<4>(v, s.layout.work(k)) {
        source::start::<13>(s, v, i, k);
    }
}

// Disjoint outputs and read-only seeds during each parallel stage.
// Flush in geometric order before the next group reads any accumulator.
// A bounded wave limits temporary storage even on continental rasters.
use algebra::Changes;
use rayon::prelude::*;

const STRIP: usize = 512;
const STRIPS: usize = 96;

#[derive(Clone, Copy)]
pub enum Pass {
    Finish,
    Interface(usize),
    Trace,
    Start,
}

struct Job<'a> {
    step: &'a Step<'a>,
    field: &'a [f64],
    pass: Pass,
    width: usize,
    begin: usize,
    end: usize,
}

fn strip(((index, changes), job): ((usize, &mut Changes), &Job)) {
    let s = job.step;
    let v = job.field;
    let g = &s.engine.grid;
    let l = s.layout;
    let start = job.begin + index * STRIP;
    let mut pos = start;
    let end = (start + STRIP).min(job.end);
    while pos < end {
        let x = pos % job.width;
        let mut k = g.at(x, pos / job.width);
        let right = (pos + job.width - x).min(end);
        while pos < right {
            if let Pass::Interface(axis) = job.pass {
                if (g.geo[k].live || g.geo[k - g.width(axis)].live)
                    && !empty::<5>(v, l.work(k) + FACE + 5 * axis)
                {
                    face::evaluate_local(s, Local::<16>::ordered(v, changes), k, axis);
                }
            } else if g.geo[k].live {
                match job.pass {
                    Pass::Finish => {
                        let n = l.n;
                        if v[pos] != 0.
                            || v[n + pos] != 0.
                            || v[2 * n + pos] != 0.
                            || v[3 * n + pos] != 0.
                        {
                            source::finish_local(s, Local::<34>::ordered(v, changes), pos, k);
                        }
                    }
                    Pass::Trace if !empty::<11>(v, l.work(k) + MID) => {
                        predict::evaluate_local(s, Local::<20>::ordered(v, changes), k);
                    }
                    Pass::Start if !empty::<4>(v, l.work(k)) => {
                        source::start_local(s, Local::<13>::ordered(v, changes), pos, k);
                    }
                    _ => {}
                }
            }
            pos += 1;
            k += 1;
        }
    }
}

#[derive(Default)]
pub struct Batch {
    pending: Vec<Changes>,
}

impl Batch {
    pub fn bytes(&self) -> usize {
        self.pending.iter().map(Changes::bytes).sum()
    }

    pub fn run(&mut self, s: &Step, v: &mut [f64], pass: Pass) {
        let g = &s.engine.grid;
        if s.layout.n < 32768 || rayon::current_num_threads() == 1 {
            match pass {
                Pass::Finish => s.cell_pass(v, finish),
                Pass::Start => s.cell_pass(v, start),
                Pass::Trace => s.cell_pass(v, trace),
                Pass::Interface(axis) => s.face_pass(v, axis, interface),
            }
            return;
        }
        let (width, height) = match pass {
            Pass::Interface(axis) => (g.nx + 1 - axis, g.ny + axis),
            _ => (g.nx, g.ny),
        };
        self.pending.resize_with(STRIPS, Changes::default);
        let length = width * height;
        for begin in (0..length).step_by(STRIP * STRIPS) {
            let end = (begin + STRIP * STRIPS).min(length);
            let count = (end - begin).div_ceil(STRIP);
            let job = Job {
                step: s,
                field: v,
                pass,
                width,
                begin,
                end,
            };
            self.pending[..count]
                .par_iter_mut()
                .enumerate()
                .zip(rayon::iter::repeat_n(&job, count))
                .for_each(strip);
            for record in &mut self.pending[..count] {
                record.apply(v);
            }
        }
    }
}
