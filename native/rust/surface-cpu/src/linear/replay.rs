// SPDX-License-Identifier: AGPL-3.0-only
//! Binomial checkpoint scheduling on the accepted hydraulic clock.
use super::*;

#[path = "history.rs"]
mod history;
pub(crate) use history::History;

pub(crate) const MAX_SAMPLES: usize = 1_048_576;

// The hydraulic transition reads these fields of the accepted state.
// Keep the other ledgers and diagnostics on the external checkpoint.
#[derive(Default, Clone, Copy)]
pub(super) struct Saved {
    q: [f64; 3],
    soil: f64,
    volume: [f64; 2],
}

#[derive(Clone, Copy)]
enum Origin<'a> {
    Root(&'a [Water]),
    Slot(usize),
    Tape(usize),
}

#[path = "binomial.rs"]
mod binomial;
pub(crate) use binomial::split;

struct Samples<'a> {
    rows: &'a [f64],
}

impl<'a> Samples<'a> {
    fn new(rows: &'a [f64], first: usize, count: usize, width: usize) -> Result<Self> {
        let mut previous = (first, usize::MAX);
        for triple in rows.chunks_exact(3) {
            let stop = triple[0] as usize;
            let index = triple[1] as usize;
            if stop as f64 != triple[0]
                || index as f64 != triple[1]
                || stop > count
                || index >= width
                || (stop, index) <= previous
            {
                return Err("invalid hydraulic observation endpoint or address".into());
            }
            previous = (stop, index);
        }
        Ok(Self { rows })
    }

    fn inject(&mut self, stop: usize, data: &mut [f64]) {
        while !self.rows.is_empty() {
            let last = self.rows.len() - 3;
            if self.rows[last] as usize != stop {
                break;
            }
            data[self.rows[last + 1] as usize] += self.rows[last + 2];
            self.rows = &self.rows[..last];
        }
    }
}

impl Actions {
    fn save(&mut self, used: usize, water: &[Water]) {
        if used == self.saved.len() {
            self.saved.push(vec![Saved::default(); water.len()]);
        }
        for (v, w) in self.saved[used].iter_mut().zip(water) {
            *v = Saved {
                q: w.q,
                soil: w.soil,
                volume: w.volume,
            };
        }
    }

    fn restore(&self, origin: Origin, history: &History, water: &mut [Water]) {
        match origin {
            Origin::Root(root) => water.copy_from_slice(root),
            Origin::Tape(frame) => history.restore(frame, water),
            Origin::Slot(slot) => {
                for (v, w) in self.saved[slot].iter().zip(water) {
                    w.q = v.q;
                    w.soil = v.soil;
                    w.volume = v.volume;
                }
            }
        }
    }

    // Iterate on the prefix so stack depth is at most the slot budget.
    // Only leaves consume observation weights. Prefix replays are primal.
    fn segment(
        &mut self,
        e: &mut Engine,
        origin: Origin,
        mut clock: &[f64],
        first: usize,
        budget: usize,
        used: usize,
        offset: usize,
        samples: &mut Samples,
    ) -> Result<()> {
        loop {
            let count = clock.len() / 2;
            if budget == 0 || count - first == 1 {
                for stop in (first + 1..=count).rev() {
                    self.restore(origin, &e.history, &mut e.state.water);
                    e.state.time = clock[0];
                    samples.inject(offset + stop, &mut self.data);
                    self.replay(e, &clock[..2 * stop], true)?;
                }
                return Ok(());
            }
            let cut = first + split(count - first, budget);
            self.restore(origin, &e.history, &mut e.state.water);
            e.state.time = clock[0];
            self.replay(e, &clock[..2 * cut], false)?;
            self.save(used, &e.state.water);
            self.segment(
                e,
                Origin::Slot(used),
                &clock[2 * cut..],
                0,
                budget - 1,
                used + 1,
                offset + cut,
                samples,
            )?;
            clock = &clock[..2 * cut];
        }
    }

    pub fn pullback(
        &mut self,
        e: &mut Engine,
        id: usize,
        root: &State,
        clock: &[f64],
        first: usize,
        budget: usize,
        weights: &[f64],
    ) -> Result<[f64; 3]> {
        if !self.reverse
            || clock.is_empty()
            || first >= clock.len() / 2
            || root.time != clock[0]
            || budget > 32
        {
            return Err("invalid reverse segment or seed".into());
        }
        let mut samples = Samples::new(weights, first, clock.len() / 2, self.len())?;
        self.replayed = 0;
        self.saved.truncate(budget);
        e.failed = true;
        e.restore(root);
        let block = if let Some((frame, stride)) = e.history.frames(id, clock) {
            // An exact clock prefix lets each retained input serve as an
            // independent binomial root. Keep observation indices absolute
            // within the caller's clock, including partial end blocks.
            let count = clock.len() / 2;
            let mut stop = count;
            while stop > first {
                let index = (stop - 1) / stride;
                let start = index * stride;
                if stride == 1 {
                    samples.inject(stop, &mut self.data);
                    e.history.restore(frame + index, &mut e.state.water);
                    e.state.time = clock[2 * start];
                    self.replay(e, &clock[2 * start..2 * stop], true)?;
                } else {
                    self.segment(
                        e,
                        Origin::Tape(frame + index),
                        &clock[2 * start..2 * stop],
                        first.saturating_sub(start),
                        budget,
                        0,
                        start,
                        &mut samples,
                    )?;
                }
                stop = start;
            }
            count.div_ceil(stride) - first / stride
        } else {
            self.segment(
                e,
                Origin::Root(&root.water),
                clock,
                first,
                budget,
                0,
                0,
                &mut samples,
            )?;
            1
        };
        if !samples.rows.is_empty() || !self.data[..self.len()].iter().all(is_finite) {
            return Err("unconsumed observation or nonfinite hydraulic gradient".into());
        }
        // Keep the public state coherent even when the caller uses the
        // worker directly and does not restore an enclosing live slot.
        e.restore(root);
        if let Some(p) = &mut e.gravity {
            p.ready = false;
        }
        let bytes = self.bytes() + e.allocated() + std::mem::size_of_val(weights);
        e.failed = false;
        Ok([self.replayed as f64, block as f64, bytes as f64])
    }
}

#[cfg(test)]
mod tests {
    use super::split;

    #[test]
    fn matches_minimum_replays() {
        // Independent dynamic program, including the no-slot base case.
        let mut cost = [[0_usize; 100]; 9];
        for b in 0..cost.len() {
            for n in 1..cost[b].len() {
                if b == 0 || n == 1 {
                    cost[b][n] = n * (n + 1) / 2;
                    continue;
                }
                let mut best = usize::MAX;
                for k in 1..n {
                    best = best.min(k + cost[b][k] + cost[b - 1][n - k]);
                }
                let cut = split(n, b);
                assert_eq!(cut + cost[b][cut] + cost[b - 1][n - cut], best);
                cost[b][n] = best;
            }
        }
        assert_eq!(cost[1][96], 889);
    }
}
