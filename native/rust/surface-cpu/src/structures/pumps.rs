// SPDX-License-Identifier: AGPL-3.0-only
//! FloodWarp full_swe_pumps.py and fv1_intakes.debit.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::*;

pub(super) struct Pump {
    pub inlet: usize,
    pub outlet: Option<usize>,
    area: f64,
    receiver: f64,
    tail: f64,
    start: f64,
    stop: f64,
    shutoff: f64,
    capacity: f64,
    full: f64,
    first: usize,
    last: usize,
}

fn linear(rate: f64, slope: f64, dt: f64) -> f64 {
    let x = slope * dt;
    if x < 1e-5 {
        rate * dt * (1. - x * (0.5 - x / 6.))
    } else {
        rate * ((1. - (-x).exp()) / slope)
    }
}

impl Pump {
    pub fn load(r: &mut impl BufRead, g: &Grid, knots: usize) -> Result<Self> {
        let inlet = cell(g, index(r, g.nx * g.ny)?)?;
        let id = number(r)?;
        let outlet = if id == -1. {
            None
        } else {
            if id < 0. || id.fract() != 0. {
                return Err("invalid pump outlet".into());
            }
            Some(cell(g, id as usize)?)
        };
        let p = Self {
            inlet,
            outlet,
            area: number(r)?,
            receiver: number(r)?,
            tail: number(r)?,
            start: number(r)?,
            stop: number(r)?,
            shutoff: number(r)?,
            capacity: number(r)?,
            full: number(r)?,
            first: index(r, knots)?,
            last: index(r, knots)?,
        };
        if p.stop < 0.
            || p.stop > p.start
            || p.capacity <= 0.
            || p.shutoff <= 0.
            || p.last < p.first
            || area(g, inlet) != p.area
            || p.area <= 0.
            || (p.full != 0. && p.full <= p.stop)
        {
            return Err("invalid pump limits".into());
        }
        if let Some(k) = p.outlet {
            if p.receiver <= 0. || p.receiver != area(g, k) {
                return Err("invalid pump receiver area".into());
            }
        }
        Ok(p)
    }

    pub fn validate(&self, points: &[[f64; 2]]) -> Result<()> {
        if self.first == self.last {
            return Ok(());
        }
        if points[self.first] != [0., self.capacity] || points[self.last] != [self.shutoff, 0.] {
            return Err("invalid pump curve endpoints".into());
        }
        for pair in points[self.first..=self.last].windows(2) {
            if pair[0][0] >= pair[1][0] || pair[0][1] <= 0. || pair[0][1] < pair[1][1] {
                return Err("invalid pump curve segment".into());
            }
        }
        Ok(())
    }

    fn curve(&self, points: &[[f64; 2]], lift: f64, change: f64, dt: f64) -> f64 {
        let mut head = lift.max(0.);
        let mut remaining = (dt + lift.min(0.) / (self.capacity * change)).max(0.);
        let mut volume = self.capacity * (dt - remaining);
        for pair in points[self.first..=self.last].windows(2) {
            let [x, y] = pair[0];
            let [end, last] = pair[1];
            if remaining <= 0. {
                break;
            }
            if head >= end {
                continue;
            }
            let gradient = (y - last) / (end - x);
            let rate = last + gradient * (end - head);
            let slope = gradient * change;
            let span = (end - head) / change;
            let next = linear(rate, slope, remaining);
            if next < span || last == 0. {
                volume += next.min(span);
                break;
            }
            let ratio = (rate - last) / last;
            let elapsed = if ratio > 1e-6 {
                (rate / last).ln() / slope
            } else if slope > 0. {
                span / last * (1. - ratio * 0.5 + ratio * ratio / 3.)
            } else {
                span / rate
            };
            volume += span;
            remaining -= elapsed;
            head = end;
        }
        volume
    }

    fn screw(&self, h: f64, dt: f64) -> f64 {
        let full = (h - self.full).max(0.) * self.area;
        if full >= self.capacity * dt {
            return self.capacity * dt;
        }
        let slope = self.capacity / (self.area * (self.full - self.stop));
        let rate = slope * self.area * (h.min(self.full) - self.stop);
        full + linear(rate, slope, dt - full / self.capacity)
    }

    fn debit(&self, w: &mut Water, request: f64, dry: f64) -> f64 {
        let h = w.q[0];
        if h <= self.stop || request <= 0. {
            return 0.;
        }
        let mut after = (h - request / self.area).max(self.stop);
        let mut removed = (h - after) * self.area;
        // A sub-ulp request cannot fund a deliverable transfer.
        if removed > request {
            after = after.next_up();
            removed = (h - after) * self.area;
        }
        if removed > request {
            after = (h - (request / self.area) * 0.9999999999999991).max(self.stop);
            removed = (h - after) * self.area;
        }
        if removed > 0. && removed <= request {
            let factor = if after > dry { after / h } else { 0. };
            w.q = [after, w.q[1] * factor, w.q[2] * factor];
            removed
        } else {
            0.
        }
    }

    pub fn transfer(
        &self,
        g: &Grid,
        old: &[Water],
        updated: &mut [Water],
        enabled: bool,
        row: &mut [f64; 8],
        points: &[[f64; 2]],
        dt: f64,
    ) -> Result<()> {
        let i = self.inlet;
        let donor = updated[i].q;
        let h = donor[0];
        let mut change = 1. / self.area;
        let mut tail = self.tail;
        if let Some(j) = self.outlet {
            tail = g.geo[j].bed + updated[j].q[0];
            change += 1. / self.receiver;
        }
        let bed = g.geo[i].bed;
        let lift = tail - (bed + h);
        let tolerance = 1.7763568394002505e-15 * tail.abs().max(bed.abs()).max(h.max(self.shutoff));
        row[0] = 0.;
        row[4] = lift.max(0.);
        if !enabled || h <= self.stop || self.shutoff - lift <= tolerance {
            row[7] = 0.;
            return Ok(());
        }
        if row[7] == 0. {
            if h < self.start {
                return Ok(());
            }
            row[7] = 1.;
            row[3] += 1.;
        }
        let requested = if self.last > self.first {
            self.curve(points, lift, change, dt)
        } else if self.full > self.stop {
            self.screw(h, dt)
        } else {
            self.capacity * dt
        };
        let allowed = ((h - self.stop) * self.area).min((self.shutoff - lift) / change);
        if !requested.is_finite() || !allowed.is_finite() {
            return Err("non-finite pump discharge".into());
        }
        let mut volume = self.debit(&mut updated[i], requested.min(allowed), g.dry);
        if let Some(j) = self.outlet {
            let target = &mut updated[j];
            let after = target.q[0] + volume / self.receiver;
            if after == target.q[0] {
                updated[i].q = donor;
                volume = 0.;
            } else {
                if !after.is_finite() {
                    return Err("non-finite pump receiver".into());
                }
                target.q[0] = after;
                target.peak = target.peak.max(after);
            }
        }
        updated[i].peak = old[i].peak.max(updated[i].q[0]);
        row[0] = volume / dt;
        let increment = volume - row[2];
        let sum = row[1] + increment;
        row[2] = (sum - row[1]) - increment;
        row[1] = sum;
        row[5] = row[5].max(row[0]);
        if requested >= allowed
            || updated[i].q[0] <= self.stop
            || self.shutoff - lift - volume * change <= tolerance
        {
            row[6] += 1.;
            row[7] = 0.;
        }
        Ok(())
    }
}
