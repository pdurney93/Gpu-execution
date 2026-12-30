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
