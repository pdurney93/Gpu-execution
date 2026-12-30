// SPDX-License-Identifier: AGPL-3.0-only
//! Differentiate ten fast updates in the accepted, frozen explicit band.
//! Each crossing face has one owner. Neighbouring outer traces are held
//! fixed in time and receive contributions from every inner substep.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;
use crate::band::Band;
use crate::hancock::{Portable, Trace};
use crate::model::Q;

#[derive(Clone, Default)]
pub struct Record {
    outer: Trace,
    direct: Q,
    force: [f64; 2],
    faces: [[[f64; 5]; 2]; 2],
}

fn slot(l: Layout, k: usize, axis: usize) -> usize {
    l.work(k) + FACE + 5 * axis
}

fn setup(e: &Engine, l: Layout, v: &mut [f64], band: &Band, work: &mut [Record], reverse: bool) {
    for (entry, r) in band.cells.iter().zip(work) {
        let k = entry.k;
        let b = l.work(k);
        *r = Record {
            outer: e.mid[k],
            ..Record::default()
        };
        r.direct.copy_from_slice(&v[b..b + 3]);
        if !reverse {
            continue;
        }
        // h0 and the two normalized mean bed forces enter the outer
        // corrector. There is no direct dependence on the final fast q.
        let h = e.first[k].q[0];
        r.direct[0] += v[b + MID];
        for axis in 0..2 {
            let seed = v[b + SX + 4 * axis];
            r.force[axis] = 0.1 * seed / h;
            r.direct[0] -= seed * r.outer.slopes[axis][0] / h;
            for side in 0..2 {
                let face = k + side * e.grid.width(axis);
                if side == 1 && band.contains(face) {
                    continue;
                }
                let id = slot(l, face, axis);
                for j in 0..5 {
                    r.faces[axis][side][j] = 0.1 * v[id + j];
                }
            }
        }
        v[b..b + 3].fill(0.);
        v[b + MID..b + FACE].fill(0.);
    }
}

fn interfaces(s: &Step, v: &mut [f64], band: &Band, work: &mut [Record], reverse: bool) {
    for (entry, r) in band.cells.iter().zip(work) {
        let k = entry.k;
        for axis in 0..2 {
            for side in 0..2 {
                let f = k + side * s.engine.grid.width(axis);
                if side == 1 && band.contains(f) {
                    continue;
                }
                let id = slot(s.layout, f, axis);
                if reverse {
                    v[id..id + 5].copy_from_slice(&r.faces[axis][side]);
                } else {
                    face::evaluate::<1>(s, v, f, axis);
                    for j in 0..5 {
                        r.faces[axis][side][j] += 0.1 * v[id + j];
                    }
                }
            }
        }
    }
}

fn update(s: &Step, v: &mut [f64], band: &Band, work: &mut [Record], reverse: bool) {
    let g = &s.engine.grid;
    let scale = s.trial.dt / g.geo[g.at(0, 0)].size[0];
    for (entry, r) in band.cells.iter().zip(work) {
        let k = entry.k;
        let b = s.layout.work(k);
        let data = &s.engine.mid[k];
        for axis in 0..2 {
            let lo = slot(s.layout, k, axis);
            let hi = slot(s.layout, k + g.width(axis), axis);
            let normal = axis + 1;
            let slope = b + SX + 4 * axis;
            if reverse {
                // q_next contributes identically to q and scatters to
                // the two signed fluxes and the matching pressure sides.
                for j in 0..3 {
                    let f = scale * v[b + j];
                    v[lo + j] += f;
                    v[hi + j] -= f;
                }
                let m = scale * v[b + normal];
                v[lo + 4] -= m;
                v[hi + 3] += m;
                let seed = r.force[axis] - g.gravity * m;
                v[b + MID] += seed * data.slopes[axis][0];
                v[slope] += seed * data.mid[0];
            } else {
                for j in 0..3 {
                    let mut diff = v[lo + j] - v[hi + j];
                    if j == normal {
                        diff += v[hi + 3] - v[lo + 4];
                    }
                    v[b + j] += scale * diff;
                }
                let force = data.mid[0] * v[slope] + data.slopes[axis][0] * v[b + MID];
                r.force[axis] += 0.1 * force;
                v[b + normal] -= scale * g.gravity * force;
            }
        }
    }
}

fn pull(s: &Step, v: &mut [f64], band: &Band) {
    for entry in &band.cells {
        let k = entry.k;
        for axis in 0..2 {
            reverse::interface(s, v, k, axis);
            let b = k + s.engine.grid.width(axis);
            if !band.contains(b) {
                reverse::interface(s, v, b, axis);
            }
        }
    }
    for entry in &band.cells {
        reverse::trace(s, v, 0, entry.k);
    }
}

fn finish(e: &mut Engine, l: Layout, v: &mut [f64], band: &Band, work: &[Record], reverse: bool) {
    for (j, (entry, r)) in band.cells.iter().zip(work).enumerate() {
        let k = entry.k;
        let b = l.work(k);
        let h = band.states[j][0];
        e.first[k].q = band.states[j];
        e.first[k].inverse = 1. / h;
        e.mid[k] = r.outer;
        if reverse {
            for i in 0..3 {
                v[b + i] += r.direct[i];
            }
            continue;
        }
        v[b..b + 3].copy_from_slice(&r.direct);
        v[b + MID..b + FACE].fill(0.);
        v[b + MID] = r.direct[0];
        for axis in 0..2 {
            v[b + SX + 4 * axis] = (r.force[axis] - r.direct[0] * r.outer.slopes[axis][0]) / h;
            for side in 0..2 {
                let face = k + side * e.grid.width(axis);
                if side == 1 && band.contains(face) {
                    continue;
                }
                let id = slot(l, face, axis);
                v[id..id + 5].copy_from_slice(&r.faces[axis][side]);
            }
        }
    }
}

impl Actions {
    pub(super) fn subcycle(
        &mut self,
        e: &mut Engine,
        band: &Band,
        mut trial: Trial,
        t: f64,
        reverse: bool,
    ) -> Result<()> {
        let n = band.len();
        if n == 0 {
            return Ok(());
        }
        if band.states.len() != 10 * n {
            return Err("missing accepted substep states".into());
        }
        self.band.resize(n, Record::default());
        let (work, v, l) = (&mut self.band, &mut self.data, self.layout);
        trial.dt /= 10.;
        setup(e, l, v, band, work, reverse);
        for stage in 0..10 {
            let start = n * if reverse { 9 - stage } else { stage };
            for (i, entry) in band.cells.iter().enumerate() {
                let f = &mut e.first[entry.k];
                f.q = band.states[start + i];
                f.inverse = 1. / f.q[0];
            }
            let mut rate = [0.; 2];
            for entry in &band.cells {
                e.mid[entry.k] =
                    e.grid
                        .predict::<Portable>(&e.first, entry.k, 0.5 * trial.dt, &mut rate, &[]);
            }
            let s = Step::new(e, l, trial, t)?;
            if !reverse {
                for entry in &band.cells {
                    predict::evaluate::<1>(&s, v, entry.k);
                }
            }
            interfaces(&s, v, band, work, reverse);
            update(&s, v, band, work, reverse);
            if reverse {
                pull(&s, v, band);
            }
        }
        finish(e, l, v, band, work, reverse);
        Ok(())
    }
}
