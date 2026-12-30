// SPDX-License-Identifier: AGPL-3.0-only
//! Global pressure on the fixed accepted clock. Linearize the assembled
//! symmetric system, never the stopping rule or the number of iterations.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;

// During the pressure stage the donor slot holds delta, the first two
// face slots hold provisional discharge and link weight. Neither survives
// the final face correction. Explicit links keep all five HLL outputs.
fn side(s: &Step, k: usize, axis: usize) -> usize {
    s.layout.work(k) + FACE + 5 * axis
}

fn jump<const N: usize>(map: &mut Local<N>, s: &Step, a: usize, b: usize) -> Jet<N> {
    let l = s.layout;
    let e = s.engine;
    let ha = map.input(l.work(a), e.first[a].q[0]);
    let hb = map.input(l.work(b), e.first[b].q[0]);
    let za = map.input(l.field(4, l.cell(a)), e.grid.geo[a].bed);
    let zb = map.input(l.field(4, l.cell(b)), e.grid.geo[b].bed);
    (hb - ha) + (zb - za)
}

fn provisional<const N: usize>(s: &Step, v: &mut [f64], p: &Gravity, b: usize, axis: usize) {
    let e = s.engine;
    let g = &e.grid;
    let a = b - g.width(axis);
    let id = side(s, b, axis);
    if p.links[b][axis] == 0. {
        if g.geo[a].live != g.geo[b].live && g.geo[b].kind[axis] <= 1 {
            v[id] = 0.;
        } else if N == 1 {
            face::evaluate::<1>(s, v, b, axis);
        } else {
            reverse::interface(s, v, b, axis);
        }
        return;
    }
    let mut map = Local::<N>::new(v);
    let (i, j) = (s.layout.work(a), s.layout.work(b));
    let tau = 0.5 * s.trial.dt / g.geo[a].size[axis];
    let h = 0.5 * (map.input(i + MID, e.mid[a].mid[0]) + map.input(j + MID, e.mid[b].mid[0]));
    let sa = map.input(i + SX + 4 * axis, e.mid[a].slopes[axis][0]);
    let sb = map.input(j + SX + 4 * axis, e.mid[b].slopes[axis][0]);
    let ha = map.input(i, e.first[a].q[0]);
    let hb = map.input(j, e.first[b].q[0]);
    let ma = map.input(i + MID + axis + 1, e.mid[a].mid[axis + 1]);
    let mb = map.input(j + MID + axis + 1, e.mid[b].mid[axis + 1]);
    let m = 0.5 * (ma + mb) + 0.5 * tau * g.gravity * (ha * sa + hb * sb);
    let scale = tau * g.gravity * h;
    let eta = jump(&mut map, s, a, b);
    let u = m / h;
    let speed = if u.x < 0. {
        -u
    } else if u.x > 0. {
        u
    } else {
        Jet::constant(0.)
    };
    let q = m - 0.5 * speed * (eta - 0.5 * (sa + sb)) - scale * eta;
    map.output([id, id + 1], [q, tau * scale]);
}

fn velocity<const N: usize>(s: &Step, v: &mut [f64], p: &Gravity, k: usize, axis: usize) {
    let mut map = Local::<N>::new(v);
    let e = s.engine;
    let g = &e.grid;
    let d = g.width(axis);
    let dx = g.geo[k].size[axis];
    let dt = s.trial.dt;
    let i = s.layout.work(k);
    let out = i + MID + 1 + axis;
    let h0 = map.input(i, e.first[k].q[0]);
    let h = h0 + 0.5 * map.input(i + DONOR, p.delta[k]);
    let mut force = Jet::constant(0.);
    if h0.x <= g.dry || h.x <= g.dry {
        map.output([out], [force]);
        return;
    }
    for a in [k, k - d] {
        let b = a + d;
        if p.links[b][axis] != 0. {
            let link = map.input(side(s, b, axis) + 1, p.links[b][axis]);
            let diff = map.input(s.layout.work(b) + DONOR, p.delta[b])
                - map.input(s.layout.work(a) + DONOR, p.delta[a]);
            force = force + link * (jump(&mut map, s, a, b) + 0.5 * diff);
        }
    }
    let q = map.input(out, e.mid[k].mid[axis + 1]);
    let slope = map.input(i + SX + 4 * axis, e.mid[k].slopes[axis][0]);
    let kick = 0.5 * dt * g.gravity * h0 / dx;
    map.output([out], [(q + kick * slope - force * dx / dt) / h]);
}

fn correct<const N: usize>(s: &Step, v: &mut [f64], p: &Gravity, b: usize, axis: usize) {
    let e = s.engine;
    let g = &e.grid;
    let a = b - g.width(axis);
    let id = side(s, b, axis);
    let mut map = Local::<N>::new(v);
    let mut out = [Jet::constant(0.); 5];
    if g.geo[a].live != g.geo[b].live && g.geo[b].kind[axis] <= 1 {
        let k = if g.geo[a].live { a } else { b };
        let i = s.layout.work(k);
        let h = map.input(i, e.first[k].q[0]) + 0.5 * map.input(i + DONOR, p.delta[k]);
        let mid = map.input(i + MID, e.mid[k].mid[0]);
        out[axis + 1] = 0.5 * g.gravity * h * h;
        out[3] = 0.5 * g.gravity * mid * mid;
        out[4] = out[3];
    } else if p.links[b][axis] != 0. {
        let (i, j) = (s.layout.work(a), s.layout.work(b));
        let da = map.input(i + DONOR, p.delta[a]);
        let db = map.input(j + DONOR, p.delta[b]);
        let left = map.input(i, e.first[a].q[0]) + 0.5 * da;
        let right = map.input(j, e.first[b].q[0]) + 0.5 * db;
        let link = map.input(id + 1, p.links[b][axis]);
        let mut water = map.input(id, 0.) - link * (g.geo[a].size[axis] / s.trial.dt) * (db - da);
        water.x = e.faces[b][axis].flux[0];
        let (donor, sign) = if water.x >= 0. { (a, 0.5) } else { (b, -0.5) };
        out[0] = water;
        let origin = s.layout.work(donor);
        for j in 0..2 {
            let u = map.input(origin + MID + j + 1, p.velocity[donor][j]);
            let slope = map.input(
                origin + SX + 4 * axis + j + 2,
                e.mid[donor].slopes[axis][j + 2],
            );
            out[j + 1] = water * (u + sign * slope);
        }
        let pressure = 0.25 * g.gravity * (left * left + right * right);
        out[axis + 1] = out[axis + 1] + pressure;
        let ha = map.input(i + MID, e.mid[a].mid[0])
            + 0.5 * map.input(i + SX + 4 * axis, e.mid[a].slopes[axis][0]);
        let hb = map.input(j + MID, e.mid[b].mid[0])
            - 0.5 * map.input(j + SX + 4 * axis, e.mid[b].slopes[axis][0]);
        let force = 0.25 * g.gravity * (left + right) * (jump(&mut map, s, a, b) + 0.5 * (db - da));
        out[3] = pressure - force + 0.5 * g.gravity * (ha - left) * (ha + left);
        out[4] = pressure + force + 0.5 * g.gravity * (hb - right) * (hb + right);
    } else {
        return;
    }
    map.output([id, id + 1, id + 2, id + 3, id + 4], out);
}

pub struct Workspace {
    inputs: Vec<f64>,
    out: Vec<f64>,
    scratch: Vec<f64>,
    saved: Vec<f64>,
}

type FacePass = fn(&Step, &mut [f64], &Gravity, usize, usize);

fn faces(s: &Step, v: &mut [f64], p: &Gravity, op: FacePass) {
    let g = &s.engine.grid;
    for axis in 0..2 {
        let d = g.width(axis);
        for y in 0..g.ny + axis {
            for x in 0..g.nx + 1 - axis {
                let k = g.at(x, y);
                if (g.geo[k].live || g.geo[k - d].live)
                    && !p.band.contains(k)
                    && !p.band.contains(k - d)
                {
                    op(s, v, p, k, axis);
                }
            }
        }
    }
}

fn velocities<const N: usize>(s: &Step, v: &mut [f64], p: &Gravity) {
    let g = &s.engine.grid;
    for i in 0..s.layout.n {
        let k = g.at(i % g.nx, i / g.nx);
        if g.geo[k].live && !p.band.contains(k) {
            velocity::<N>(s, v, p, k, 0);
            velocity::<N>(s, v, p, k, 1);
        }
    }
}

impl Workspace {
    pub fn new(e: &Engine) -> Self {
        let n = if e.gravity.is_some() {
            e.grid.nx * e.grid.ny
        } else {
            0
        };
        Self {
            inputs: vec![0.; 3 * n],
            out: Vec::with_capacity(if n == 0 { 0 } else { 3 * n + 1 }),
            scratch: Vec::with_capacity(if n == 0 { 0 } else { e.grid.geo.len() }),
            saved: Vec::with_capacity(n),
        }
    }

    pub fn bytes(&self) -> usize {
        8 * (self.inputs.capacity()
            + self.out.capacity()
            + self.scratch.capacity()
            + self.saved.capacity())
    }

    pub fn apply(&mut self, s: &Step, v: &mut [f64], p: &mut Gravity, reverse: bool) -> Result<()> {
        if reverse {
            faces(s, v, p, correct::<20>);
            velocities::<18>(s, v, p);
        } else {
            faces(s, v, p, provisional::<1>);
        }
        let g = &s.engine.grid;
        let l = s.layout;
        let scale = s.trial.dt / g.geo[g.at(0, 0)].size[0];
        self.inputs.fill(0.);
        for i in 0..l.n {
            let k = g.at(i % g.nx, i / g.nx);
            if !g.geo[k].live || p.band.contains(k) {
                continue;
            }
            if reverse {
                self.inputs[i] = std::mem::take(&mut v[l.work(k) + DONOR]);
            } else {
                let mut divergence = 0.;
                for axis in 0..2 {
                    let b = k + g.width(axis);
                    divergence += v[side(s, k, axis)] - v[side(s, b, axis)];
                    if p.links[b][axis] != 0. {
                        self.inputs[(axis + 1) * l.n + i] = v[side(s, b, axis) + 1];
                    }
                }
                self.inputs[i] = scale * divergence;
            }
        }
        p.system.action_into(
            g,
            &p.delta,
            &self.inputs,
            reverse,
            &mut self.out,
            &mut self.scratch,
            &mut self.saved,
        )?;
        for i in 0..l.n {
            let k = g.at(i % g.nx, i / g.nx);
            if !g.geo[k].live || p.band.contains(k) {
                continue;
            }
            if reverse {
                for axis in 0..2 {
                    let b = k + g.width(axis);
                    v[side(s, k, axis)] += scale * self.out[i];
                    v[side(s, b, axis)] -= scale * self.out[i];
                    if p.links[b][axis] != 0. {
                        v[side(s, b, axis) + 1] += self.out[(axis + 1) * l.n + i];
                    }
                }
            } else {
                v[l.work(k) + DONOR] = self.out[i];
            }
        }
        if reverse {
            faces(s, v, p, provisional::<12>);
        } else {
            velocities::<1>(s, v, p);
            faces(s, v, p, correct::<1>);
        }
        Ok(())
    }
}
