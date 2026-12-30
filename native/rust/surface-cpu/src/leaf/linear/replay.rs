// SPDX-License-Identifier: AGPL-3.0-only
//! The same accepted split source, MUSCL, face, donor and update passes
//! serve both actions. Only q is needed to recompute an earlier stencil.
use super::*;

#[derive(PartialEq, Eq, Copy, Clone)]
enum Pass {
    Primal,
    Prefix,
    Tangent,
    Reverse,
}

impl Trajectory {
    fn step(&mut self, e: &mut Engine, index: usize, pass_type: Pass) -> Result<()> {
        let dt = self.clock[index];
        let mesh = &e.mesh;
        // Checkpoints contain conserved fields, never a stale support.
        // Within an interval, only a previously packed cell could have
        // gained water. Rebinding any field requires a complete scan.
        e.active.rebuild(mesh, &e.state, true, !e.valid_ids);
        e.valid_ids = true;
        let a = &e.active;
        let (n, m) = (a.ids.len(), a.faces.len());
        let mut cap = mesh.maximum;
        for &i in &a.ids {
            let bound = match &e.pressure {
                Some(p) => p.cap(mesh, i, e.state[i].q),
                None => mesh.cell_cap(i, e.state[i].q),
            };
            cap = cap.min(bound);
        }
        if dt > cap {
            return Err("fixed replay exceeds the cell CFL limit".into());
        }
        pass(&(mesh, a, e.state.as_slice(), dt), &mut e.base[..n], start);
        pass(
            &(mesh, a, e.base.as_slice(), dt),
            &mut e.mid[..n],
            reconstruct,
        );
        let face_cap = if let Some(p) = &mut e.pressure {
            p.project(mesh, a, &e.base, &e.mid, dt, &mut e.faces[..m])?
        } else {
            limited_pass(
                &(mesh, a, e.mid.as_slice()),
                &mut e.faces[..m],
                0,
                interface,
            )
        };
        if dt > face_cap {
            return Err("fixed replay exceeds the face CFL limit".into());
        }
        let ctx = Fluxes {
            mesh,
            set: a,
            base: &e.base,
            dt,
        };
        let factor = limited_pass(&(&ctx, e.faces.as_slice()), &mut e.donor[..n], 0, draining);
        self.raw.clear();
        if factor < 1. {
            if matches!(pass_type, Pass::Tangent | Pass::Reverse) {
                self.raw.extend_from_slice(&e.faces[..m]);
            }
            scale(mesh, a, &e.donor, 0, &mut e.faces[..m]);
        }
        let bound = limited_pass(
            &(&ctx, e.faces.as_slice(), e.pressure.as_ref()),
            &mut e.pending[..n],
            0,
            update::<false>,
        );
        if bound <= 0. {
            return Err("negative or non-finite local replay".into());
        }
        self.steps += 1;
        let l = self.l;
        let v = &mut self.data;
        if pass_type == Pass::Tangent {
            for &i in &a.ids {
                cells::start::<1>(e, l, i, dt, v);
            }
            for &i in &a.ids {
                predict::apply::<1, false>(e, l, i, dt, v);
            }
            projected::predict::<false>(e, l, dt, v);
            if let Some(p) = &mut e.pressure {
                projected::solve::<false>(p, mesh, a, &e.faces, l, dt, v)?;
                projected::correct::<false>(e, l, dt, v);
            }
            if factor < 1. {
                cells::donors::<false>(e, l, &self.raw, dt, v);
            }
            cells::finish::<1, false>(e, l, dt, v);
        } else if pass_type == Pass::Reverse {
            cells::finish::<6, true>(e, l, dt, v);
            if factor < 1. {
                cells::donors::<true>(e, l, &self.raw, dt, v);
            }
            if e.pressure.is_some() {
                projected::correct::<true>(e, l, dt, v);
                projected::solve::<true>(
                    e.pressure.as_mut().unwrap(),
                    mesh,
                    a,
                    &e.faces,
                    l,
                    dt,
                    v,
                )?;
            }
            projected::predict::<true>(e, l, dt, v);
            for &i in &a.ids {
                predict::apply::<19, true>(e, l, i, dt, v);
            }
            for &i in &a.ids {
                cells::start::<6>(e, l, i, dt, v);
            }
            return Ok(());
        }
        // Cumulative ledgers are passive outputs. State checkpoints and
        // tangents use only q, so never integrate an unrelated prefix into
        // a ledger belonging to a different checkpoint.
        if pass_type == Pass::Primal {
            if a.compact {
                commit::sparse(
                    mesh,
                    a,
                    dt,
                    &e.pending,
                    &e.faces,
                    &mut e.state,
                    &mut e.volume,
                );
            } else {
                commit_dense(mesh, dt, &e.pending, &e.faces, &mut e.state, &mut e.volume);
            }
        } else {
            for (&i, result) in a.ids.iter().zip(&e.pending) {
                e.state[i].q = result.q;
            }
        }
        Ok(())
    }

    fn restore(&self, e: &mut Engine, depth: usize) {
        // The first reverse prefix starts directly at bind(). Every
        // subsequent restore follows a complete step, so e.active still
        // covers every cell that could hold water or momentum.
        if !e.valid_ids {
            debug_assert_eq!(depth, 0);
            return;
        }
        let n = self.l.n;
        let sparse = if depth == 0 {
            self.initial_ids.len() < n / 2
        } else {
            self.roots[depth - 1].values.len() != n
        };
        if !sparse {
            if depth == 0 {
                for (i, s) in e.state.iter_mut().enumerate() {
                    s.q = [self.trial[i], self.trial[n + i], self.trial[2 * n + i]];
                }
            } else {
                for (s, q) in e.state.iter_mut().zip(&self.roots[depth - 1].values) {
                    s.q = *q;
                }
            }
            e.valid_ids = false;
            return;
        }
        // Restored wet cells can be outside the current wet front.
        // Add only nonzero states. Each newly added index is necessarily
        // a new seed, so rebuild() will recompute the receiving halo.
        for &i in &e.active.ids {
            e.state[i].q = [0.; 3];
        }
        if depth == 0 {
            for &i in &self.initial_ids {
                e.state[i].q = [self.trial[i], self.trial[n + i], self.trial[2 * n + i]];
                e.active.add(i);
            }
        } else {
            let frame = &self.roots[depth - 1];
            for (&i, &q) in frame.ids.iter().zip(&frame.values) {
                e.state[i].q = q;
                e.active.add(i);
            }
        }
    }

    fn save(&mut self, e: &Engine, depth: usize) {
        if depth == self.roots.len() {
            self.roots.push(Frame::default());
        }
        let frame = &mut self.roots[depth];
        frame.ids.clear();
        frame.values.clear();
        if e.active.ids.len() < self.l.n / 2 {
            for &i in &e.active.ids {
                let q = e.state[i].q;
                if q != [0.; 3] {
                    frame.ids.push(i);
                    frame.values.push(q);
                }
            }
        } else {
            frame.values.reserve(self.l.n);
            for s in &e.state {
                frame.values.push(s.q);
            }
        }
    }

    fn reverse(
        &mut self,
        e: &mut Engine,
        begin: usize,
        mut end: usize,
        depth: usize,
        budget: usize,
        seed: &[f64],
        mut reuse: bool,
    ) -> Result<()> {
        while end > begin {
            if budget == 0 || end - begin == 1 {
                for stop in (begin + 1..=end).rev() {
                    self.restore(e, depth);
                    for i in begin..stop - 1 {
                        self.step(e, i, Pass::Prefix)?;
                    }
                    if let Ok(slot) = self.windows.binary_search_by_key(&stop, window_stop) {
                        let w = &self.windows[slot];
                        for j in w.begin..w.end {
                            self.data[self.codes[j]] += seed[j];
                        }
                    }
                    self.step(e, stop - 1, Pass::Reverse)?;
                }
                return Ok(());
            }
            let cut = begin + crate::linear::split(end - begin, budget);
            if !reuse {
                self.restore(e, depth);
                for i in begin..cut {
                    self.step(e, i, Pass::Prefix)?;
                }
                self.save(e, depth);
            }
            self.reverse(e, cut, end, depth + 1, budget - 1, seed, reuse)?;
            // Forward replay saved the rightmost chain of binomial
            // splits. All earlier subtrees reuse the released slots.
            reuse = false;
            end = cut;
        }
        Ok(())
    }

    pub(super) fn action(
        &mut self,
        e: &mut Engine,
        command: &str,
        budget: usize,
        weights: &[f64],
        mask: u8,
        reuse: bool,
    ) -> Result<Vec<f64>> {
        let start = Instant::now();
        self.bind(e, command == "leaf-vjp")?;
        let l = self.l;
        let mut report = vec![0.; 3];
        if command == "leaf-vjp" {
            if reuse {
                // Restoring a sparse frame must clear every initial wet
                // cell, including those that dried before that frame.
                e.active.rebuild(&e.mesh, &e.state, true, true);
                e.valid_ids = true;
            }
            self.reverse(e, 0, self.clock.len(), 0, budget, weights, reuse)?;
            // Keep validating the complete derivative below, even for an
            // optimisation that only requests a single control plane.
            let cells = (mask & 127).count_ones() as usize * l.n;
            let exterior = if mask & 128 != 0 { l.m - l.interior } else { 0 };
            report.reserve(cells + exterior);
            for plane in 0..8 {
                if mask & (1 << plane) != 0 {
                    let begin = l.address(plane * l.n);
                    let count = if plane == 7 { exterior } else { l.n };
                    report.extend_from_slice(&self.data[begin..begin + count]);
                }
            }
        } else {
            let tangent = command == "leaf-jvp";
            let kind = if tangent { Pass::Tangent } else { Pass::Primal };
            let mut index = 0;
            let mut depth = 0;
            let end = self.clock.len();
            let mut cut = if !tangent && budget > 0 && end > 1 {
                crate::linear::split(end, budget)
            } else {
                end
            };
            for w in 0..self.windows.len() {
                while index < self.windows[w].stop {
                    self.step(e, index, kind)?;
                    index += 1;
                    if index == cut && index < end {
                        self.save(e, depth);
                        depth += 1;
                        cut = if depth < budget && end - index > 1 {
                            index + crate::linear::split(end - index, budget - depth)
                        } else {
                            end
                        };
                    }
                }
                let row = &self.windows[w];
                for &id in &self.codes[row.begin..row.end] {
                    report.push(if tangent {
                        self.data[id]
                    } else {
                        sample(e, l, id)
                    });
                }
            }
        }
        report[0] = self.steps as f64;
        report[1] = start.elapsed().as_secs_f64();
        report[2] = self.bytes() as f64;
        if !report.iter().all(finite_value)
            || (command != "leaf-replay" && !self.data[..l.fields].iter().all(finite_value))
        {
            return Err("non-finite local action".into());
        }
        Ok(report)
    }
}

fn window_stop(w: &Window) -> usize {
    w.stop
}
