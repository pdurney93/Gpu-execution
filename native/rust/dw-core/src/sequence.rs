// SPDX-License-Identifier: AGPL-3.0-only
//! Forward transient driver. A single call retains only output arrays, one
//! working step and, when necessary, the pre-run rollback checkpoint.
use crate::{
    setup::{Period, StressTable},
    Controls, Field, Model, Report, Result,
};
use std::time::Instant;

pub struct Schedule {
    pub times: Field,
    /// Each factor scales only the cell RHS, before recharge and wells.
    pub factors: Field,
    /// Empty for the template depth, otherwise `[time, row, column]`.
    pub depths: Field,
    /// Optional replacement (cell triples, signed rates) for every step.
    pub wells: Option<Vec<(Vec<i64>, Field)>>,
}
pub struct Diagnostics {
    pub report: Report,
    pub physical: f64,
    pub relative: f64,
    pub head_rms: f64,
    pub worst: f64,
    pub signed: f64,
    pub streams: Field,
    pub seconds: f64,
}
pub struct Trajectory {
    pub heads: Field,
    pub periods: Vec<Diagnostics>,
    pub order: Vec<usize>,
    pub last_recharge: Field,
}
impl Model {
    pub fn diagnostics(&self, report: Report, seconds: f64) -> Result<Diagnostics> {
        let a = self.state()?;
        let mut streams = Vec::with_capacity(a.route.reaches.len() * 6);
        for r in &a.route.reaches {
            streams.extend([r.depth, r.out, r.gain, r.upstream, r.release, r.courant]);
        }
        Ok(Diagnostics {
            report,
            physical: a.physical,
            relative: a.relative,
            head_rms: a.head_rms,
            worst: a.worst,
            signed: -a.signed,
            streams,
            seconds,
        })
    }

    /// Advance fixed stresses and stream geometry from the supplied previous
    /// heads and endpoint flows. A failed run leaves the prior solution intact.
    pub fn march(
        &mut self,
        p: Period,
        table: &StressTable,
        opts: Controls,
        schedule: Schedule,
    ) -> Result<Trajectory> {
        let saved = if self.accepted.is_some() {
            Some(self.checkpoint()?)
        } else {
            None
        };
        let result = self.march_inner(p, table, opts, schedule);
        if result.is_err() {
            if let Some(s) = saved {
                self.restore(&s)?;
            } else {
                self.accepted = None;
                self.step = None;
            }
        }
        result
    }
    fn march_inner(
        &mut self,
        mut p: Period,
        table: &StressTable,
        opts: Controls,
        schedule: Schedule,
    ) -> Result<Trajectory> {
        let mut start = Instant::now();
        let n = schedule.times.len();
        let width = self.receivers.len();
        ensure!(
            n > 0
                && schedule.times.iter().all(|t| t.is_finite() && *t > 0.)
                && schedule.factors.len() == n
                && schedule.factors.iter().all(|v| v.is_finite())
                && (schedule.depths.is_empty()
                    || n.checked_mul(width) == Some(schedule.depths.len()))
                && schedule.wells.as_ref().is_none_or(|v| v.len() == n),
            "invalid transient schedule"
        );
        let mut rhs = std::mem::take(&mut p.rhs);
        if rhs.is_empty() {
            rhs = vec![0.; self.size()];
        }
        if rhs.len() == 1 {
            rhs.resize(self.size(), rhs[0]);
        }
        let mut depth = std::mem::take(&mut p.depth);
        if depth.is_empty() {
            depth = vec![0.; width];
        }
        if depth.len() == 1 {
            depth.resize(width, depth[0]);
        }
        let wells = std::mem::take(&mut p.wells);
        let rates = std::mem::take(&mut p.rates);
        p.factor = None;
        p.dt = schedule.times[0];
        let prepared = self.prepare_period(p, table)?;
        let mut step = prepared.step;
        step.initial.clone_from(&step.previous);
        let mut out = Trajectory {
            heads: Vec::with_capacity(n.checked_mul(self.size()).ok_or("trajectory overflow")?),
            periods: Vec::with_capacity(n),
            order: prepared.order,
            last_recharge: vec![],
        };
        for (j, &dt) in schedule.times.iter().enumerate() {
            if j != 0 {
                let a = self.state()?;
                step.initial.clone_from(&a.head);
                step.previous.clone_from(&a.head);
                for (reach, old) in step.streams.reaches.iter_mut().zip(&a.route.reaches) {
                    if reach.dt > 0. {
                        reach.old = [old.upstream, old.out];
                    }
                }
            }
            step.dt = dt;
            for reach in &mut step.streams.reaches {
                if reach.dt > 0. {
                    reach.dt = dt;
                }
            }
            let r = if schedule.depths.is_empty() {
                &depth[..]
            } else {
                &schedule.depths[j * width..(j + 1) * width]
            };
            let (coords, q) = match &schedule.wells {
                None => (&wells, &rates),
                Some(entries) => (&entries[j].0, &entries[j].1),
            };
            let source = self.forcing(
                rhs.clone(),
                schedule.factors[j],
                r,
                &self.well_cells(coords)?,
                q,
            )?;
            step.source = source.source;
            if j + 1 == n {
                out.last_recharge = source.recharge;
            }
            let report = self.solve(step.clone(), opts)?;
            out.periods
                .push(self.diagnostics(report, start.elapsed().as_secs_f64())?);
            out.heads.extend_from_slice(&self.state()?.head);
            start = Instant::now();
        }
        Ok(out)
    }
}
