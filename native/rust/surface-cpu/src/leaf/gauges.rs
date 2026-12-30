// SPDX-License-Identifier: AGPL-3.0-only
//! Sparse local observation windows. One rollback state and signed
//! volume ledger cover the whole request, including any late rejection.
use super::*;

pub(super) const ROLLBACK: &str = "local observation rolled back";

pub(super) fn request(
    engine: &mut Engine,
    r: &mut impl std::io::BufRead,
    mut words: std::str::SplitWhitespace,
) -> Result<Vec<u8>> {
    let count = crate::arg::<usize>(&mut words)?;
    let width = crate::arg::<usize>(&mut words)?;
    let limit = crate::arg::<usize>(&mut words)?;
    let sparse = crate::arg::<usize>(&mut words)? != 0;
    if !(1..=65536).contains(&count) || width == 0 || width > 8_388_608 / count {
        return Err("invalid gauge history dimensions".into());
    }
    let times = crate::values(r, count)?;
    let mut codes = Vec::with_capacity(width);
    for _ in 0..width {
        let k = crate::integer(r)?;
        if k >= 7 * engine.state.len() + engine.volume.len() {
            return Err("invalid signed-grid gauge".into());
        }
        codes.push(k);
    }
    engine.save_interval();
    match engine.windows(&times, &codes, limit, sparse) {
        Ok(fields) => Ok(crate::encode(&fields)),
        Err(reason) => {
            engine.undo_interval()?;
            Err(format!("{ROLLBACK}: {reason}"))
        }
    }
}

fn substeps(s: &subcycle::Subcycle) -> (usize, usize) {
    (s.steps, s.rejected)
}

fn pressure_stats(p: &Projection) -> projection::Statistics {
    p.stats
}

#[derive(Default)]
pub(super) struct Backup {
    state: Vec<State>,
    volume: Vec<f64>,
    schedules: Vec<[f64; 4]>,
    counters: Option<(usize, usize)>,
    stats: Option<projection::Statistics>,
    pub(super) ready: bool,
}

impl Engine {
    // One native transaction for a single step, interval or complete
    // gauge history. run() clears the next signed face ledger, so swap
    // storage here instead of copying a second full array of integrals.
    pub(super) fn save_interval(&mut self) {
        let saved = &mut self.saved;
        saved.state.clone_from(&self.state);
        saved.volume.resize(self.volume.len(), 0.);
        std::mem::swap(&mut saved.volume, &mut self.volume);
        std::mem::swap(&mut saved.schedules, &mut self.schedules);
        saved.counters = self.two.as_ref().map(substeps);
        saved.stats = self.pressure.as_ref().map(pressure_stats);
        saved.ready = true;
    }

    pub(super) fn undo_interval(&mut self) -> Result<()> {
        let saved = &mut self.saved;
        if !std::mem::take(&mut saved.ready) {
            return Err(format!("{ROLLBACK}: no interval available to undo"));
        }
        std::mem::swap(&mut saved.state, &mut self.state);
        std::mem::swap(&mut saved.volume, &mut self.volume);
        std::mem::swap(&mut saved.schedules, &mut self.schedules);
        self.valid_ids = false;
        if let (Some(sub), Some((steps, rejected))) = (&mut self.two, saved.counters) {
            sub.steps = steps;
            sub.rejected = rejected;
        }
        if let (Some(p), Some(old)) = (&mut self.pressure, saved.stats) {
            p.stats = old;
            p.previous_dt = 0.;
        }
        Ok(())
    }

    fn windows(
        &mut self,
        times: &[f64],
        codes: &[usize],
        mut limit: usize,
        sparse: bool,
    ) -> Result<Vec<f64>> {
        let n = self.state.len();
        let mut fields = Vec::with_capacity(7 * n + times.len() * (8 + codes.len()));
        let mut schedules = Vec::new();
        let mut elapsed = 0.;
        let mut steps = 0.;
        for (index, &duration) in times.iter().enumerate() {
            if limit == 0 {
                return Err("local step limit exceeded".into());
            }
            let summary = self.run(duration, limit, sparse, false, false, index > 0)?;
            fields.extend_from_slice(&summary);
            for mut event in self.schedules.drain(..) {
                event[1] += steps;
                event[2] += elapsed;
                schedules.push(event);
            }
            limit -= summary[1] as usize;
            steps += summary[1];
            elapsed += summary[0];
            if index + 1 == times.len() {
                self.accepted(&mut fields);
            }
            for &code in codes {
                let sample = match code / n {
                    j @ 0..=2 => self.state[code % n].q[j],
                    j @ 3..=6 => self.state[code % n].totals[j - 3],
                    _ => self.volume[code - 7 * n],
                };
                fields.push(sample);
            }
        }
        if !elapsed.is_finite() || !fields.iter().all(valid_sample) {
            return Err("non-finite gauge result".into());
        }
        self.schedules = schedules;
        Ok(fields)
    }
}

fn valid_sample(v: &f64) -> bool {
    v.is_finite()
}
