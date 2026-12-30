// SPDX-License-Identifier: AGPL-3.0-only
//! FloodWarp local_subcycling.py. One slow trace at the outer midpoint,
//! a running gross donor budget and time-integrated crossing faces.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;

pub struct Subcycle {
    set: Active,
    pub fast: usize,
    owned: usize,
    halo: usize,
    available: Vec<f64>,
    integral: Vec<Face>,
    backup: Vec<State>,
    volume: Vec<f64>,
    pub steps: usize,
    pub rejected: usize,
    pub suggestion: f64,
    pub maximum: f64,
}

pub struct Stage<'a> {
    pub mesh: &'a Mesh,
    pub state: &'a mut [State],
    pub base: &'a mut [Base],
    pub mid: &'a mut [Prediction],
    pub faces: &'a mut [Interface],
    pub donor: &'a mut [f64],
    pub pending: &'a mut [Update],
    pub volume: &'a mut [f64],
    pub pressure: Option<&'a mut Projection>,
    pub feedback: bool,
    pub cells: &'a mut u64,
    pub count: &'a mut u64,
}

impl Subcycle {
    pub fn new(mesh: &Mesh, ids: Vec<usize>, pressure: Option<&Projection>) -> Result<Self> {
        let n = mesh.sites.len();
        let m = mesh.edges.len();
        let mut set = Active::new(n, m);
        let fast = ids.len();
        for i in ids {
            if i >= n || set.core[i] {
                return Err("invalid subcycle mask".into());
            }
            set.core[i] = true;
        }
        if let Some(p) = pressure {
            for &i in &p.ids {
                if !set.core[i] {
                    return Err("pressure rows must be fast cells".into());
                }
            }
        }
        // Crossing faces first, followed by the remaining fast faces and
        // the purely outer ones. The two endpoints occupy different ranges.
        let mut endpoint = vec![false; n];
        let mut labels = vec![2u8; m];
        let mut crossing = 0;
        let mut owned = 0;
        for (k, f) in mesh.edges.iter().enumerate() {
            let [a, b] = f.ends;
            if (a != NONE && set.core[a]) || (b != NONE && set.core[b]) {
                owned += 1;
                labels[k] = 1;
                if k < mesh.interior && set.core[a] != set.core[b] {
                    labels[k] = 0;
                    endpoint[a] = true;
                    endpoint[b] = true;
                    crossing += 1;
                }
            }
        }
        if crossing == 0 {
            return Err("two-rate regions must share a face".into());
        }
        for label in 0..3 {
            for (k, &v) in labels.iter().enumerate() {
                if v == label {
                    set.edge[k] = set.faces.len();
                    set.faces.push(k);
                }
            }
        }
        let mut halo = 0;
        let mut neighbours = 0;
        for (inner, border) in [(true, false), (true, true), (false, true), (false, false)] {
            for (i, &e) in endpoint.iter().enumerate() {
                if set.core[i] == inner && e == border {
                    set.add(i);
                    if inner && !border {
                        halo += 1;
                    }
                    if !inner && border {
                        neighbours += 1;
                    }
                }
            }
        }
        Ok(Self {
            set,
            fast,
            owned,
            halo,
            available: vec![0.; neighbours],
            integral: vec![Face::default(); crossing],
            backup: vec![State::default(); fast],
            volume: vec![0.; owned],
            steps: 0,
            rejected: 0,
            suggestion: mesh.maximum,
            maximum: mesh.maximum,
        })
    }

    fn signal(&self, m: &Mesh, state: &[State], scale: f64) -> f64 {
        let mut limit = 1e300_f64;
        for &k in &self.set.faces[..self.integral.len()] {
            let f = &m.edges[k];
            let [a, b] = f.ends;
            let (i, j) = if self.set.core[a] { (a, b) } else { (b, a) };
            let q = state[i].q;
            if q[0] > m.physics.dry {
                let mut wave = (m.physics.gravity * q[0]).sqrt();
                if state[j].q[0] <= m.physics.dry {
                    wave *= 2.;
                }
                let rate = wave + q[1 + f.axis].abs() / q[0];
                limit = limit.min(scale * m.cfl * m.sites[j].width[f.axis] / rate);
            }
        }
        limit
    }

    pub fn propose(&self, m: &Mesh, state: &[State]) -> f64 {
        let mut dt = m.maximum;
        for &i in &self.set.ids[self.fast..] {
            dt = dt.min(m.cell_cap(i, state[i].q));
        }
        dt.min(self.signal(m, state, 0.45))
    }

    pub fn trial(&mut self, w: Stage, dt: f64) -> Result<f64> {
        let m = w.mesh;
        let set = &self.set;
        let n = self.fast;
        let nf = self.owned;
        let crossing = self.integral.len();
        *w.cells += (set.ids.len() - n) as u64;
        *w.count += (set.faces.len() - nf) as u64;
        pass_at(&(m, set, &*w.state, dt), w.base, self.halo, start);
        pass_at(&(m, set, &*w.base, dt), w.mid, n, reconstruct);
        let mut limit = limited_pass(&(m, set, &*w.mid), &mut w.faces[nf..], nf, interface);
        if dt > limit {
            return Ok(limit);
        }
        w.faces[..crossing].fill(Interface::default());
        let slow = Fluxes {
            mesh: m,
            set,
            base: w.base,
            dt,
        };
        if limited_pass(&(&slow, &*w.faces), &mut w.donor[n..], n, draining) < 1. {
            scale(m, set, w.donor, nf, &mut w.faces[nf..]);
        }
        for (slot, remaining) in self.available.iter_mut().enumerate() {
            let p = n + slot;
            let i = set.ids[p];
            let mut value = w.base[p].q[0] * m.sites[i].area;
            for l in m.row(i) {
                let j = set.edge[l.face()];
                if j >= nf {
                    let rate = w.faces[j].face.flux[0] * l.span;
                    value -= dt * (if l.side() == 0 { rate } else { -rate }).max(0.);
                }
            }
            *remaining = value.max(0.);
        }
        self.integral.fill(Face::default());
        self.volume.fill(0.);
        for (p, &i) in set.ids[..n].iter().enumerate() {
            self.backup[p] = w.state[i];
        }
        let mut elapsed = 0.;
        let mut rem = 0.;
        let mut attempts = 0;
        let mut inner = 0;
        let mut cap = m.maximum;
        let mut pressure = w.pressure;
        if let Some(p) = &mut pressure {
            // No predictor state crosses an outer rejection, method
            // switch, restart or forcing boundary.
            p.previous_dt = 0.;
        }
        let saved = self.suggestion;
        // The first proposal uses the saved state. Subsequent proposals
        // are reduced with the fast update. A retry can only decrease dt.
        for &i in &set.ids[..n] {
            let q = w.state[i].q;
            let local = if let Some(p) = &pressure {
                p.cap(m, i, q)
            } else {
                m.cell_cap(i, q)
            };
            cap = cap.min(local);
        }
        while elapsed < dt {
            *w.cells += n as u64;
            *w.count += nf as u64;
            // Only reduce the proposal. Recompute the actual face limit
            // and retain the standard rejection and rollback checks.
            if w.feedback && attempts == 0 && cap > self.suggestion {
                cap = 0.95 * self.suggestion;
            }
            // An optional accuracy cap only shortens the fast proposal.
            // The outer trial and all face and interface gates still apply.
            let step = cap.min(self.maximum).min((dt - elapsed) + rem);
            if step <= 0. || !step.is_finite() {
                return Err("invalid fast CFL".into());
            }
            pass(&(m, set, &*w.state, step), &mut w.base[..n], start);
            pass(&(m, set, &*w.base, step), &mut w.mid[..n], reconstruct);
            let allowed = if let Some(p) = &mut pressure {
                p.project(m, set, w.base, w.mid, step, &mut w.faces[..nf])?
            } else {
                limited_pass(&(m, set, &*w.mid), &mut w.faces[..nf], 0, interface)
            };
            if step > allowed {
                attempts += 1;
                self.rejected += 1;
                if attempts >= 12 {
                    return Err("subcycle CFL retry limit exceeded".into());
                }
                cap = 0.95 * allowed;
                continue;
            }
            if w.feedback {
                self.suggestion = allowed;
            }
            let flux = Fluxes {
                mesh: m,
                set,
                base: w.base,
                dt: step,
            };
            let mut factor = limited_pass(&(&flux, &*w.faces), &mut w.donor[..n], 0, draining);
            for (slot, remaining) in self.available.iter_mut().enumerate() {
                let p = n + slot;
                let i = set.ids[p];
                let mut demand = 0.;
                for l in m.row(i) {
                    let j = set.edge[l.face()];
                    if j < crossing {
                        let r = w.faces[j].face.flux[0] * l.span;
                        demand += step * (if l.side() == 0 { r } else { -r }).max(0.);
                    }
                }
                w.donor[p] = if demand > *remaining {
                    *remaining / demand
                } else {
                    1.
                };
                factor = factor.min(w.donor[p]);
                *remaining = (*remaining - demand).max(0.);
            }
            if factor < 1. {
                scale(m, set, w.donor, 0, &mut w.faces[..nf]);
            }
            let next = limited_pass(
                &(&flux, &*w.faces, pressure.as_deref()),
                &mut w.pending[..n],
                0,
                update::<false>,
            );
            for (j, total) in self.integral.iter_mut().enumerate() {
                let face = w.faces[j].face;
                for a in 0..3 {
                    total.flux[a] += step * face.flux[a];
                }
                for a in 0..2 {
                    total.pressure[a] += step * face.pressure[a];
                }
            }
            for (j, &k) in set.faces[..nf].iter().enumerate() {
                self.volume[j] += w.faces[j].face.flux[0] * m.edges[k].span * step;
            }
            for (p, &i) in set.ids[..n].iter().enumerate() {
                commit(&mut w.state[i], w.pending[p])?;
            }
            let delta = step - rem;
            let end = elapsed + delta;
            rem = (end - elapsed) - delta;
            if end <= elapsed {
                return Err("subcycle clock did not advance".into());
            }
            elapsed = if dt - end <= 8.881784197001252e-16 * dt {
                dt
            } else {
                end
            };
            if step < m.minimum && elapsed < dt {
                return Err("fast CFL below minimum_dt".into());
            }
            inner += 1;
            attempts = 0;
            cap = m.maximum.min(next);
            limit = limit.min(self.signal(m, w.state, 0.5));
            if dt > limit {
                // The fast state is provisional until the last interface
                // signal is checked. No provisional volume has escaped.
                for (p, &i) in set.ids[..n].iter().enumerate() {
                    w.state[i] = self.backup[p];
                }
                self.suggestion = saved;
                return Ok(limit);
            }
        }
        self.steps += inner;
        for (j, total) in self.integral.iter().enumerate() {
            for a in 0..3 {
                w.faces[j].face.flux[a] = total.flux[a] / dt;
            }
            for a in 0..2 {
                w.faces[j].face.pressure[a] = total.pressure[a] / dt;
            }
        }
        let slow = Fluxes {
            mesh: m,
            set,
            base: w.base,
            dt,
        };
        pass_at(&(&slow, &*w.faces, None), w.pending, n, update::<false>);
        for p in n..set.ids.len() {
            commit(&mut w.state[set.ids[p]], w.pending[p])?;
        }
        for (j, &k) in set.faces.iter().enumerate() {
            w.volume[k] += if j < nf {
                self.volume[j]
            } else {
                w.faces[j].face.flux[0] * m.edges[k].span * dt
            };
        }
        Ok(limit)
    }
}

fn commit(state: &mut State, change: Update) -> Result<()> {
    if change.cap <= 0. {
        return Err("invalid local two-rate state".into());
    }
    state.q = change.q;
    for j in 0..4 {
        state.totals[j] += change.exchange[j];
    }
    Ok(())
}
