// SPDX-License-Identifier: AGPL-3.0-only
//! Reduced transient objective with bounded forward checkpoint storage.
//! The time varying control is the multiplier on the prescribed source
//! pattern. Accumulated derivatives include initial head and channel state.
use crate::{Field, Fields, Model, Result, Step};

pub struct HistoryResult {
    pub cost: f64,
    pub gradient: Fields,
    pub simulated: Field,
    pub replayed: usize,
    pub peak_checkpoints: usize,
    pub worst_rms: f64,
}
#[derive(Clone)]
struct Initial {
    head: Field,
    stream: Vec<[f64; 2]>,
}
struct Forward<'a> {
    start: &'a Step,
    periods: &'a [(f64, f64)],
    model: Model,
}
impl Forward<'_> {
    fn advance(&mut self, t: usize, old: &mut Initial) -> Result<()> {
        let (dt, factor) = self.periods[t];
        let mut step = self.start.clone();
        for q in &mut step.source {
            *q *= factor;
        }
        step.initial.clone_from(&old.head);
        step.previous.clone_from(&old.head);
        step.dt = dt;
        for (r, previous) in step.streams.reaches.iter_mut().zip(&old.stream) {
            if r.dt > 0. {
                r.dt = dt;
                r.old = *previous;
            }
        }
        self.model.solve(step, self.model.opts)?;
        let a = self.model.state()?;
        old.head.clone_from(&a.head);
        for (r, flows) in a.route.reaches.iter().zip(&mut old.stream) {
            *flows = [r.upstream, r.out];
        }
        Ok(())
    }
}
impl Model {
    /// Start with a validated transient template. Never mutate the caller's
    /// accepted head, channel or derivative workspace. Each tuple in periods is
    /// (days, source factor). Observation tuples hold time, cell, target, weight.
    pub fn history_gradient(
        &self,
        periods: &[(f64, f64)],
        observations: &[(usize, usize, f64, f64)],
        block: usize,
    ) -> Result<HistoryResult> {
        let start = self.step.as_ref().ok_or("missing transient template")?;
        ensure!(
            start.dt > 0. && !periods.is_empty() && block > 0,
            "a transient template and nonempty periods are required"
        );
        ensure!(
            periods
                .iter()
                .all(|&(dt, f)| dt.is_finite() && dt > 0. && f.is_finite()),
            "invalid period"
        );
        let mut obs = vec![vec![]; periods.len()];
        for (p, &(t, i, y, w)) in observations.iter().enumerate() {
            ensure!(
                t < periods.len()
                    && i < self.size()
                    && self.grid.status[i] > 0
                    && y.is_finite()
                    && w.is_finite()
                    && w >= 0.,
                "invalid observation"
            );
            obs[t].push((p, i, y, w));
        }
        let mut f = Forward {
            start,
            periods,
            model: self.workspace()?,
        };
        f.model.opts = self.opts;
        let mut old = Initial {
            head: start.previous.clone(),
            stream: start.streams.reaches.iter().map(|r| r.old).collect(),
        };
        let mut checkpoints = Vec::new();
        let mut result = HistoryResult {
            cost: 0.,
            gradient: Fields::new(),
            simulated: vec![0.; observations.len()],
            replayed: 0,
            peak_checkpoints: 0,
            worst_rms: 0.,
        };
        for t in 0..periods.len() {
            if t % block == 0 {
                checkpoints.push((t, old.clone()));
            }
            f.advance(t, &mut old)?;
            let a = f.model.state()?;
            result.worst_rms = result.worst_rms.max(a.physical);
            for &(p, i, y, w) in &obs[t] {
                let q = old.head[i];
                result.simulated[p] = q;
                result.cost += 0.5 * ((q - y) * w).powi(2);
            }
        }
        let n = self.size();
        let m = start.streams.reaches.len();
        let mut seed = vec![0.; n];
        let mut stream_seed = vec![0.; 4 * m];
        let mut factors = vec![0.; periods.len()];
        let mut initial_stream = vec![0.; 2 * m];
        let keys = [
            "conductivity",
            "previous",
            "source",
            "ss",
            "sy",
            "fixed",
            "ghb_head",
            "ghb_conductance",
            "sfr",
            "hfb",
            "stress",
        ]
        .map(String::from);
        while let Some((first, mut local)) = checkpoints.pop() {
            let end = periods.len().min(first.saturating_add(block));
            let mut window = Vec::new();
            for t in first..end {
                f.advance(t, &mut local)?;
                result.replayed += 1;
                for &(p, i, _, _) in &obs[t] {
                    ensure!(
                        local.head[i] == result.simulated[p],
                        "non-deterministic checkpoint replay"
                    );
                }
                // The last replayed state already has the correct hierarchy
                // and heads. Use it directly for the first reverse solve.
                if t + 1 < end {
                    window.push(f.model.checkpoint()?);
                }
            }
            result.peak_checkpoints = result
                .peak_checkpoints
                .max(checkpoints.len() + window.len() + 1);
            for t in (first..end).rev() {
                if t + 1 < end {
                    f.model.restore(&window.pop().unwrap())?;
                }
                for &(p, i, y, w) in &obs[t] {
                    seed[i] += (result.simulated[p] - y) * w * w;
                }
                let force = Fields::from([
                    ("head".to_string(), seed),
                    ("sfr".to_string(), stream_seed.clone()),
                ]);
                let mut g = f.model.action(&force, &keys, true)?.values;
                seed = g.remove("previous").unwrap();
                let mut streams = g.remove("sfr").unwrap();
                for (i, rs) in streams.chunks_mut(7).enumerate() {
                    stream_seed[4 * i + 3] = rs[5];
                    stream_seed[4 * i + 1] = rs[6];
                    initial_stream[2 * i] = rs[5];
                    initial_stream[2 * i + 1] = rs[6];
                    rs[5] = 0.;
                    rs[6] = 0.;
                }
                g.insert("sfr".into(), streams);
                let source = g.get_mut("source").unwrap();
                factors[t] = source.iter().zip(&start.source).map(|(a, b)| a * b).sum();
                for v in source {
                    *v *= periods[t].1;
                }
                for (key, v) in g {
                    let total = result
                        .gradient
                        .entry(key)
                        .or_insert_with(|| vec![0.; v.len()]);
                    for (a, x) in total.iter_mut().zip(v) {
                        *a += x;
                    }
                }
            }
        }
        result.gradient.insert("previous".into(), seed);
        result
            .gradient
            .insert("initial_stream".into(), initial_stream);
        result.gradient.insert("source_factors".into(), factors);
        ensure!(
            result.cost.is_finite() && result.gradient.values().flatten().all(|v| v.is_finite()),
            "non-finite trajectory gradient"
        );
        Ok(result)
    }
}
