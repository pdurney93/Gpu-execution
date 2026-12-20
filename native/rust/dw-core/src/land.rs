// SPDX-License-Identifier: AGPL-3.0-only
//! Integrated surface, root zone, delayed recharge and abstraction.
//! Surface depths are metres, soil depths millimetres, time seconds.
//! All inputs are read-only so rejected fixed point and CFL trials are disposable.
use crate::{Field, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;

// Land can also be run on its own. Do not start Rayon's global team when
// no enclosing solver or caller has installed a pool.
fn parallel(n: usize) -> bool {
    n >= 8192 && rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}

pub struct Terrain {
    pub nx: usize,
    pub ny: usize,
    pub factor: usize,
    pub dx: f64,
    pub maximum_dt: f64,
    pub cfl: f64,
    pub relief: Field,
    pub levels: Field,
    pub breaks: Field,
    /// For every subface: signed Manning factor, sill and donor offset.
    pub lanes: Vec<[f64; 3]>,
}
pub struct SurfaceStep {
    pub depth: Field,
    pub uptake: Field,
    pub direct: Field,
    pub faces: Field,
    pub steps: usize,
}
impl Terrain {
    pub fn validate(&self) -> Result<()> {
        let n = self.nx.checked_mul(self.ny).ok_or("invalid dimensions")?;
        let size = n
            .checked_mul(self.factor)
            .and_then(|v| v.checked_mul(self.factor))
            .ok_or("invalid subgrid")?;
        ensure!(
            size > 0
                && self.relief.len() == size
                && self.levels.len() == size
                && self.breaks.len() == size,
            "subgrid shape"
        );
        ensure!(
            self.lanes.len() == (2 * n + self.nx + self.ny) * self.factor
                && self.dx > 0.
                && self.maximum_dt > 0.
                && self.cfl > 0.
                && self.cfl <= 0.4,
            "invalid routing controls"
        );
        ensure!(
            self.lanes
                .iter()
                .flatten()
                .chain(&self.relief)
                .chain(&self.levels)
                .chain(&self.breaks)
                .all(|v| v.is_finite()),
            "non-finite terrain"
        );
        Ok(())
    }
    fn count(&self) -> usize {
        self.nx * self.ny
    }
    fn area_ratio(&self) -> usize {
        self.factor * self.factor
    }
    fn cell(&self, p: usize) -> usize {
        let w = self.nx * self.factor;
        (p / w / self.factor) * self.nx + p % w / self.factor
    }
    fn mean(&self, field: &[f64]) -> Field {
        let mut avg = vec![0.; self.count()];
        for (i, v) in field.iter().enumerate() {
            avg[self.cell(i)] += v;
        }
        for y in &mut avg {
            *y /= self.area_ratio() as f64;
        }
        avg
    }
    fn stage(&self, h: &[f64]) -> (Field, Field) {
        let n = self.area_ratio();
        let mut stage = vec![0.; h.len()];
        let mut area = vec![0.; h.len()];
        let evaluate = |(i, (s, a)): (usize, (&mut f64, &mut f64))| {
            let v = h[i];
            let start = i * n;
            let b = &self.breaks[start..start + n];
            let z = &self.levels[start..start + n];
            let k = b[1..].partition_point(|&x| x < v);
            let eta = z[k] + (v - b[k]) * (n as f64 / (k + 1) as f64);
            *s = eta;
            *a = z.partition_point(|&x| x < eta).max(1) as f64 * self.dx.powi(2) / n as f64;
        };
        if parallel(h.len()) {
            stage
                .par_iter_mut()
                .zip(&mut area)
                .enumerate()
                .for_each(evaluate);
        } else {
            stage
                .iter_mut()
                .zip(&mut area)
                .enumerate()
                .for_each(evaluate);
        }
        (stage, area)
    }
    fn endpoints(&self, e: usize) -> (Option<usize>, Option<usize>) {
        let xfaces = (self.nx + 1) * self.ny;
        if e < xfaces {
            let x = e % (self.nx + 1);
            let p = e / (self.nx + 1) * self.nx + x;
            ((x > 0).then(|| p - 1), (x < self.nx).then_some(p))
        } else {
            let p = e - xfaces;
            (
                (p >= self.nx).then(|| p - self.nx),
                (p < self.count()).then_some(p),
            )
        }
    }
    fn flux(&self, h: &[f64], limit: Option<&[f64]>) -> (Field, f64) {
        let (stage, area) = self.stage(h);
        let n = self.factor as f64;
        let mut q = vec![0.; self.lanes.len() / self.factor];
        let mut deriv = vec![0.; self.count()];
        let contribution = |a, b, [k, sill, offset]: [f64; 3]| {
            if k == 0. {
                return None;
            }
            let p: usize = if k > 0. { a } else { b }?;
            if h[p] <= 0. {
                return None;
            }
            let d = (stage[p] + offset - sill).max(0.);
            Some((
                p,
                k * d.powf(5. / 3.),
                (5. / 3.) * k.abs() * d.powf(2. / 3.),
            ))
        };
        if parallel(q.len()) {
            // One output per physical face. Sweep the derivatives in face
            // and subface order so the CFL limit and retry path are exact.
            let block = (65536 / self.factor).max(1).min(q.len());
            let mut slopes = vec![(0usize, 0.); block * self.factor];
            for (chunk, flux) in q.chunks_mut(block).enumerate() {
                flux.par_iter_mut()
                    .zip(slopes.par_chunks_mut(self.factor))
                    .enumerate()
                    .for_each(|(local, (out, parts))| {
                        let e = chunk * block + local;
                        let (a, b) = self.endpoints(e);
                        for (j, part) in parts.iter_mut().enumerate() {
                            *part = match contribution(a, b, self.lanes[e * self.factor + j]) {
                                Some((p, flow, slope)) => {
                                    *out += flow;
                                    (p, slope)
                                }
                                None => (usize::MAX, 0.),
                            };
                        }
                        *out /= n;
                    });
                for &(p, slope) in &slopes[..flux.len() * self.factor] {
                    if p != usize::MAX {
                        deriv[p] += slope;
                    }
                }
            }
        } else {
            for (e, lanes) in self.lanes.chunks_exact(self.factor).enumerate() {
                let (a, b) = self.endpoints(e);
                for &lane in lanes {
                    if let Some((p, flow, slope)) = contribution(a, b, lane) {
                        q[e] += flow;
                        deriv[p] += slope;
                    }
                }
                q[e] /= n;
            }
        }
        let speed = (0..self.count())
            .map(|i| {
                let a = limit.map_or(area[i], |v| v[i].min(area[i]));
                self.dx * (deriv[i] / n) / a
            })
            .fold(0., f64::max);
        (q, speed)
    }
    fn stable_dt(&self, h: &[f64], rain: &[f64], left: f64) -> f64 {
        let dt = left.min(self.maximum_dt);
        let (_, area) = self.stage(h);
        let mut p: Field = h.iter().zip(rain).map(|(x, r)| x + dt * r).collect();
        let (q, _) = self.flux(&p, Some(&area));
        for (e, &v) in q.iter().enumerate() {
            let (a, b) = self.endpoints(e);
            if let Some(i) = if v > 0. { b } else { a } {
                p[i] += dt * v.abs() / self.dx;
            }
        }
        let (_, speed) = self.flux(&p, Some(&area));
        if speed > 0. {
            dt.min(self.cfl / speed)
        } else {
            dt
        }
    }
    fn transfer(&self, h: &mut [f64], dt: f64, faces: &mut [f64]) -> Result<bool> {
        let (mut q, speed) = self.flux(h, None);
        if speed * dt > self.cfl * (1. + 1e-12) {
            return Ok(false);
        }
        let mut out = vec![0.; self.count()];
        for (e, v) in q.iter_mut().enumerate() {
            *v *= self.dx * dt;
            let (a, b) = self.endpoints(e);
            if let Some(i) = if *v > 0. { a } else { b } {
                out[i] += v.abs();
            }
        }
        let area = self.dx * self.dx;
        let mut div = vec![0.; self.count()];
        for (e, &v) in q.iter().enumerate() {
            let (a, b) = self.endpoints(e);
            let Some(i) = (if v > 0. { a } else { b }) else {
                continue;
            };
            let volume = v * (h[i] * area / (out[i] + 1e-12)).min(1.);
            if let Some(p) = a {
                div[p] += volume;
            }
            if let Some(p) = b {
                div[p] -= volume;
            }
            faces[e] += volume;
        }
        for i in 0..h.len() {
            h[i] -= div[i] / area;
            ensure!(
                h[i].is_finite() && h[i] >= -1e-13,
                "invalid hydraulic depth"
            );
            h[i] = h[i].max(0.);
        }
        Ok(true)
    }
    pub fn advance(
        &self,
        mut h: Field,
        rain_mm: &[f64],
        demand_mm: &[f64],
        capacity: &[f64],
        room: &[f64],
        seconds: f64,
    ) -> Result<SurfaceStep> {
        self.validate()?;
        let size = self.relief.len();
        ensure!(
            h.len() == self.count()
                && seconds > 0.
                && seconds.is_finite()
                && h.iter().all(|&x| x >= 0. && x.is_finite()),
            "invalid surface state"
        );
        for a in [rain_mm, demand_mm, capacity, room] {
            ensure!(
                a.len() == size && a.iter().all(|&x| x >= 0. && x.is_finite()),
                "invalid forcing"
            );
        }
        let rate: Field = rain_mm.iter().map(|x| x / (1000. * seconds)).collect();
        let coarse = self.mean(&rate);
        let mut demand: Field = demand_mm.iter().map(|x| x / 1000.).collect();
        let mut uptake = vec![0.; size];
        let mut direct = vec![0.; size];
        let mut faces = vec![0.; self.lanes.len() / self.factor];
        let (mut elapsed, mut correction, mut steps) = (0., 0., 0);
        let mut wet = vec![0.; size];
        let mut fresh = wet.clone();
        let mut pond = wet.clone();
        let mut net = wet.clone();
        let mut diff = wet.clone();
        while elapsed < seconds && h.iter().chain(&coarse).any(|&x| x > 0.) {
            let left = seconds - elapsed;
            let mut dt = self.stable_dt(&h, &coarse, left);
            let mut accepted = false;
            for _ in 0..24 {
                ensure!(
                    dt > 0. && elapsed + dt > elapsed,
                    "hydraulic timestep underflow"
                );
                let (eta, _) = self.stage(&h);
                for i in 0..size {
                    let gross = rate[i] * dt;
                    let j = self.cell(i);
                    if self.factor == 1 {
                        fresh[i] = gross.min(demand[i]);
                        pond[i] = (demand[i] - fresh[i]).min(h[j]);
                    } else {
                        pond[i] = (eta[j] - self.relief[i]).max(0.).min(demand[i]);
                        fresh[i] = gross.min((demand[i] - pond[i]).max(0.));
                    }
                    net[i] = gross - fresh[i];
                }
                let mut trial = self.mean(&pond);
                for j in 0..h.len() {
                    trial[j] = (h[j] - trial[j]).max(0.);
                }
                let (stage, _) = self.stage(&trial);
                for i in 0..size {
                    let j = self.cell(i);
                    let limit = capacity[i] * dt;
                    let budget = (room[i] - uptake[i]).max(0.);
                    let mut rain = net[i].min(limit).min(budget);
                    let mut water = trial[j];
                    if self.factor > 1 {
                        if fresh[i] > 0. && rate[i] > capacity[i] && net[i] > 0. {
                            rain = rain.min(capacity[i] * net[i] / rate[i]);
                        }
                        water = (stage[j] - self.relief[i]).max(0.);
                    }
                    wet[i] = rain + water.min(limit - rain).min(budget - rain);
                    diff[i] = net[i] - wet[i];
                }
                let avg = self.mean(&diff);
                for j in 0..trial.len() {
                    trial[j] += avg[j];
                    ensure!(trial[j] >= -1e-13, "infiltration exceeds supply");
                    trial[j] = trial[j].max(0.);
                }
                if self.transfer(&mut trial, dt, &mut faces)? {
                    h = trial;
                    accepted = true;
                    break;
                }
                dt *= 0.5;
            }
            ensure!(accepted, "post-source CFL retry limit");
            for i in 0..size {
                uptake[i] += wet[i];
                direct[i] += fresh[i] + pond[i];
                demand[i] = (demand[i] - fresh[i] - pond[i]).max(0.);
            }
            let inc = dt - correction;
            let next = elapsed + inc;
            correction = (next - elapsed) - inc;
            elapsed = if dt == left { seconds } else { next };
            steps += 1;
        }
        Ok(SurfaceStep {
            depth: h,
            uptake,
            direct,
            faces,
            steps,
        })
    }
}

/// Diagonal sensitivity to the delay in days at each pixel. When the
/// vadose store does not constrain percolation there is no path back to
/// mobile water, infiltration, routing or demand. Keep capped drainage on
/// its own branch. Reject switches and feedback instead of freezing them.
pub struct DelayTrace {
    store: Field,
    release: Field,
    switches: usize,
    capped: usize,
}
impl DelayTrace {
    pub fn new(n: usize) -> Self {
        Self {
            store: vec![0.; n],
            release: vec![0.; n],
            switches: 0,
            capped: 0,
        }
    }
    fn record(&mut self, i: usize, days: f64, delay: f64, water: f64, capacity: f64, limit: f64) {
        let c = days / delay;
        let fraction = -(-c).exp_m1();
        let requested = water * fraction;
        let margin = 64. * f64::EPSILON;
        if water >= capacity - margin * capacity.max(1.)
            || (water > 0. && (requested - limit).abs() <= margin * limit.max(1.))
        {
            self.switches += 1;
        }
        if requested > limit {
            self.capped += 1;
            return;
        }
        let change = fraction * self.store[i] - water * (-c).exp() * c / delay;
        self.store[i] -= change;
        self.release[i] += change;
    }
    pub fn take(&mut self) -> Result<(Field, usize)> {
        ensure!(
            self.switches == 0,
            "vadose capacity or drainage switch, use paired scenarios"
        );
        let n = self.release.len();
        Ok((
            std::mem::replace(&mut self.release, vec![0.; n]),
            std::mem::take(&mut self.capped),
        ))
    }
}

/// One soil interval. The terrain subcycles against the available capacity
/// and reports accepted infiltration before the unsaturated stores change.
pub struct SoilStep {
    pub smd: Field,
    pub mobile: Field,
    pub vadose: Field,
    pub daily_et: Field,
    pub percolation: Field,
    pub recharge: Field,
    pub root: Field,
    pub surface: SurfaceStep,
}
impl Terrain {
    pub fn soil_step(
        &self,
        depth: Field,
        fields: [Field; 16],
        seconds: f64,
        day_end: bool,
        local: bool,
        trace: Option<&mut DelayTrace>,
    ) -> Result<SoilStep> {
        self.validate()?;
        let n = self.relief.len();
        ensure!(
            trace.as_ref().is_none_or(|t| t.store.len() == n),
            "invalid trace shape"
        );
        ensure!(
            seconds > 0. && seconds <= 86400. && depth.len() == self.count(),
            "invalid soil interval"
        );
        for f in &fields {
            ensure!(
                f.len() == n && f.iter().all(|x| x.is_finite() && *x >= 0.),
                "invalid soil inputs"
            );
        }
        let [rain, active, paw, raw, mut smd, mut mobile, mut vadose, mut daily_et, pet, conductivity, enhancement, mobile_max, perc_rate, drain_rate, delay, vadose_max] =
            fields;
        let mut capacity = vec![0.; n];
        let mut demand = capacity.clone();
        let mut room = capacity.clone();
        for i in 0..n {
            if active[i] == 0. {
                ensure!(rain[i] == 0., "rain on inactive pixel");
                continue;
            }
            ensure!(
                paw[i] >= smd[i] && paw[i] >= raw[i] && delay[i] > 0.,
                "invalid soil state"
            );
            let refill = mobile[i].min(smd[i]);
            smd[i] -= refill;
            mobile[i] -= refill;
            let moisture = if paw[i] > 0. { smd[i] / paw[i] } else { 0. };
            demand[i] = (pet[i] - daily_et[i]).max(0.);
            capacity[i] = conductivity[i] * (1. + enhancement[i] * moisture) / 86400000.;
            room[i] = (smd[i] + (mobile_max[i] - mobile[i]).max(0.)) / 1000.;
        }
        let surface = if local {
            ensure!(
                depth.iter().all(|&h| h == 0.),
                "local runoff cannot start ponded"
            );
            let mut direct = vec![0.; n];
            let mut uptake = direct.clone();
            for i in 0..n {
                direct[i] = rain[i].min(demand[i]) / 1000.;
                uptake[i] = (rain[i] / 1000. - direct[i])
                    .max(0.)
                    .min(room[i])
                    .min(capacity[i] * seconds);
            }
            SurfaceStep {
                depth,
                uptake,
                direct,
                faces: vec![0.; self.lanes.len() / self.factor],
                steps: 0,
            }
        } else {
            self.advance(depth, &rain, &demand, &capacity, &room, seconds)?
        };
        let mut percolation = vec![0.; n];
        let mut recharge = percolation.clone();
        let mut root = percolation.clone();
        let fraction = seconds / 86400.;
        let tracing = trace.is_some();
        let update = |i: usize, pixel: [&mut f64; 7]| {
            let [smd, mobile, vadose, daily_et, percolation, recharge, root] = pixel;
            if active[i] == 0. {
                return;
            }
            let wet = surface.uptake[i] * 1000.;
            let fill = wet.min(*smd);
            *smd -= fill;
            *mobile += wet - fill;
            *daily_et += surface.direct[i] * 1000.;
            *percolation = (*mobile)
                .min(perc_rate[i] * fraction)
                .min((vadose_max[i] - *vadose).max(0.));
            *mobile -= *percolation;
            *vadose += *percolation;
            *recharge = (*vadose * -(-fraction / delay[i]).exp_m1()).min(drain_rate[i] * fraction);
            if !tracing {
                *vadose -= *recharge;
            }
            if day_end {
                let stress = if *smd >= paw[i] {
                    0.
                } else if *smd > raw[i] {
                    (paw[i] - *smd) / (paw[i] - raw[i])
                } else {
                    1.
                };
                *root = ((pet[i] - *daily_et).max(0.) * stress).min(paw[i] - *smd);
                *smd += *root;
                *daily_et = 0.;
            }
        };
        if parallel(n) {
            (
                &mut smd,
                &mut mobile,
                &mut vadose,
                &mut daily_et,
                &mut percolation,
                &mut recharge,
                &mut root,
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(i, (s, m, v, e, p, r, z))| update(i, [s, m, v, e, p, r, z]));
        } else {
            for i in 0..n {
                update(
                    i,
                    [
                        &mut smd[i],
                        &mut mobile[i],
                        &mut vadose[i],
                        &mut daily_et[i],
                        &mut percolation[i],
                        &mut recharge[i],
                        &mut root[i],
                    ],
                );
            }
        }
        // Record pre-release storage in pixel order, without undoing the
        // subtraction (which would change threshold and tie decisions).
        if let Some(t) = trace {
            for i in 0..n {
                if active[i] == 0. {
                    continue;
                }
                t.record(
                    i,
                    fraction,
                    delay[i],
                    vadose[i],
                    vadose_max[i],
                    drain_rate[i] * fraction,
                );
                vadose[i] -= recharge[i];
            }
        }
        Ok(SoilStep {
            smd,
            mobile,
            vadose,
            daily_et,
            percolation,
            recharge,
            root,
            surface,
        })
    }
}

/// Irrigation thresholds, return intervals, pro rata priorities, well caps and quotas.
pub fn demand(
    fields: [Field; 3],
    priority: &[usize],
    shares: Field,
    limits: Field,
    controls: [f64; 6],
    in_season: bool,
) -> Result<(Field, Field)> {
    let [smd, paw, days] = fields;
    let n = smd.len();
    let [area, trigger, target, interval, efficiency, maximum] = controls;
    ensure!(
        paw.len() == n
            && days.len() == n
            && priority.len() == n
            && n.checked_mul(limits.len()) == Some(shares.len()),
        "demand dimensions"
    );
    ensure!(
        controls.iter().all(|v| v.is_finite())
            && area > 0.
            && trigger >= target
            && (0.0..=1.).contains(&trigger)
            && target >= 0.
            && interval >= 0.
            && efficiency > 0.
            && efficiency <= 1.
            && maximum > 0.,
        "invalid demand parameters"
    );
    ensure!(
        smd.iter()
            .chain(&paw)
            .chain(&days)
            .chain(&limits)
            .chain(&shares)
            .all(|&x| x >= 0. && x.is_finite()),
        "invalid irrigation state"
    );
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut request = vec![0.; n];
    let mut allocation = shares;
    // Still validate the full schedule out of season. No well can then
    // request water, so avoid building and scanning priority groups.
    if !in_season {
        allocation.fill(0.);
        return Ok((request, allocation));
    }
    for i in 0..n {
        let net = if days[i] >= interval && smd[i] > trigger * paw[i] {
            (smd[i] - target * paw[i]).max(0.)
        } else {
            0.
        };
        let gross = (net / efficiency).min(maximum) * area / 1000.;
        ensure!(gross.is_finite(), "irrigation volume overflow");
        let mut irrigated = false;
        for j in 0..limits.len() {
            let v = &mut allocation[j * n + i];
            irrigated |= *v > 0.;
            *v *= gross;
        }
        if irrigated && net > 0. {
            request[i] = net * area / 1000.;
            ensure!(request[i].is_finite(), "irrigation request overflow");
            groups.entry(priority[i]).or_default().push(i);
        }
    }
    // Quotas for different wells are independent. The priority groups
    // and their floating-point sums retain the original allocation order.
    let allocate = |(row, mut remaining): (&mut [f64], f64)| -> Result<()> {
        for ids in groups.values() {
            let total = ids.iter().map(|&i| row[i]).sum::<f64>();
            ensure!(total.is_finite(), "irrigation allocation overflow");
            if total > remaining {
                for &i in ids {
                    row[i] *= remaining / total;
                }
            }
            remaining = (remaining - total).max(0.);
        }
        Ok(())
    };
    if n > 0 && parallel(allocation.len()) && limits.len() > 1 {
        allocation
            .par_chunks_mut(n)
            .zip(limits)
            .try_for_each(allocate)?;
    } else if n > 0 {
        allocation
            .chunks_mut(n)
            .zip(limits)
            .try_for_each(allocate)?;
    }
    Ok((request, allocation))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threaded_catchment_matches_serial() {
        use crate::{terrain::Raster, worker_pool};
        let (nx, ny, f) = (97, 93, 2);
        let n = nx * ny;
        let pixels = n * f * f;
        let raster = Raster {
            shape: [ny, nx, f],
            elevation: (0..pixels)
                .map(|i| 50. - 0.003 * (i % (nx * f)) as f64 - 0.001 * (i / (nx * f)) as f64)
                .collect(),
            active: vec![true; n],
            manning: vec![0.04; n],
            boundaries: [
                (0..n + ny)
                    .map(|i| match i % (nx + 1) {
                        0 => 1,
                        j if j == nx => 2,
                        _ => 0,
                    })
                    .collect(),
                (0..n + nx).map(|i| i64::from(i < nx || i >= n)).collect(),
            ],
        };
        let land = Terrain::from_dem(raster, 10., 30., 0.3).unwrap();
        let solve = |trace: Option<&mut DelayTrace>| {
            let fields = [
                1., 1., 100., 40., 1., 2., 4., 0., 0.2, 2., 1., 20., 7., 20., 5., 100.,
            ]
            .map(|v| vec![v; pixels]);
            land.soil_step(vec![0.005; n], fields, 60., true, false, trace)
                .unwrap()
        };
        let mut reference = DelayTrace::new(pixels);
        let a = solve(Some(&mut reference));
        assert!(a.surface.steps > 1);
        assert!(a.surface.faces.iter().any(|&v| v > 0.));
        assert!(a.recharge[0] > 0.);
        let pool = worker_pool(4).unwrap();
        let mut threaded = DelayTrace::new(pixels);
        for trace in [Some(&mut threaded), None] {
            let b = pool.install(|| {
                assert!(parallel(n));
                solve(trace)
            });
            assert_eq!(a.surface.steps, b.surface.steps);
            assert_eq!(a.surface.faces, b.surface.faces);
            assert_eq!(a.surface.depth, b.surface.depth);
            assert_eq!(a.surface.uptake, b.surface.uptake);
            assert_eq!(a.surface.direct, b.surface.direct);
            assert_eq!(a.smd, b.smd);
            assert_eq!(a.root, b.root);
            assert_eq!(a.mobile, b.mobile);
            assert_eq!(a.daily_et, b.daily_et);
            assert_eq!(a.percolation, b.percolation);
            assert_eq!(a.vadose, b.vadose);
            assert_eq!(a.recharge, b.recharge);
        }
        assert_eq!(reference.take().unwrap(), threaded.take().unwrap());

        let allocate = || {
            demand(
                [vec![36.; n], vec![100.; n], vec![3.; n]],
                &(0..n).map(|i| i % 3).collect::<Vec<_>>(),
                vec![0.5; n * 2],
                vec![30_000., 50_000.],
                [1000., 0.3, 0.2, 3., 0.8, 50.],
                true,
            )
            .unwrap()
        };
        assert_eq!(allocate(), pool.install(allocate));
    }

    #[test]
    fn demand_rejects_invalid_volumes_even_when_quota_would_cap_them() {
        let run = |area, share, season| {
            demand(
                [vec![40.; 2], vec![100.; 2], vec![3.; 2]],
                &[0, 0],
                vec![share; 2],
                vec![100.],
                [area, 0.3, 0.2, 3., 0.5, 50.],
                season,
            )
        };
        assert!(run(f64::INFINITY, 1., false).is_err());
        assert!(run(1e308, 1., true).is_err());
        assert!(run(1000., f64::MAX, true).is_err());
        assert!(run(1000., f64::NAN, false).is_err());
        assert_eq!(run(1000., 1., false).unwrap(), (vec![0.; 2], vec![0.; 2]));
    }

    #[test]
    fn delivery_ties_trigger_and_return_interval() {
        // Twenty cubic metres gross to the priority cell, then 30 m³
        // shared by two equal-priority requests in a 1:2 ratio.
        let (requested, actual) = demand(
            [
                vec![36., 36., 52., 30., 40.],
                vec![100.; 5],
                vec![3., 3., 3., 4., 2.],
            ],
            &[0, 1, 1, 0, 0],
            vec![1.; 5],
            vec![50.],
            [1000., 0.3, 0.2, 3., 0.8, 50.],
            true,
        )
        .unwrap();
        assert_eq!(requested, vec![16., 16., 32., 0., 0.]);
        assert_eq!(actual, vec![20., 10., 20., 0., 0.]);
    }

    #[test]
    fn delay_trace_respects_capped_release_and_switches() {
        let mut trace = DelayTrace::new(1);
        trace.record(0, 0.5, 2., 10., 100., 0.1);
        assert_eq!(trace.take().unwrap(), (vec![0.], 1));
        trace.record(0, 0.5, 2., 9.9, 100., 10.);
        let v = trace.take().unwrap().0[0];
        assert!((v + 9.9 * (-0.25_f64).exp() * 0.125).abs() < 1e-14);
        trace.record(0, 0.5, 2., 100., 100., 10.);
        assert!(trace.take().is_err());
        let mut other = DelayTrace::new(1);
        other.record(0, 0.5, 2., 10., 100., 10. * (-(-0.25_f64).exp_m1()));
        assert!(other.take().is_err());
    }
}
