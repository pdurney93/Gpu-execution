// SPDX-License-Identifier: AGPL-3.0-only
//! Direct execution of FloodWarp's signed coarse/fine face list. The wire
//! layout is shared with the CPU worker. No hydraulic timesteps run here.
// Both workers use the same per-simulated-second survey and hysteresis.
// This module has no dependencies on the CPU numerical implementation.
#[path = "../../surface-cpu/src/leaf/policy.rs"]
mod policy;
use crate::leaf_pressure::Projection;
use crate::{engine::Checkpoints, Engine, Params, Replay, Result, REPORT};
use policy::{Method, Survey};
use std::time::Instant;

mod actions;

struct Candidates {
    dense: Replay,
    subcycled: Option<Replay>,
    explicit_cap: Replay,
}

pub struct Leaf {
    params: Params,
    candidates: Option<Candidates>,
    engine: Engine,
    n: usize,
    m: usize,
    interior: usize,
    initial: Replay,
    continuation: Replay,
    single: Vec<Replay>,
    batch: Vec<Replay>,
    projected: bool,
    projection: Projection,
    cycle: Option<Replay>,
    minimum_dt: f64,
    choose: Option<Replay>,
    pub schedules: Vec<f64>,
    pub samples: Vec<f64>,
    pub rain_all: bool,
    /// Return separate contiguous conservative and accounting arrays.
    pub separate_fields: bool,
    state: bool,
    controls: bool,
    checkpoints: Checkpoints,
    previous: Option<usize>,
    trajectory: Option<actions::Trajectory>,
}

fn invalid_duration(d: &f64) -> bool {
    !d.is_finite() || *d <= 0.
}
fn invalid(value: &f64) -> bool {
    !value.is_finite()
}
fn planes(values: &[f64], n: usize, width: usize) -> Vec<f64> {
    let mut result = vec![0.; values.len()];
    for (i, row) in values.chunks_exact(width).enumerate() {
        for (j, value) in row.iter().enumerate() {
            result[j * n + i] = *value;
        }
    }
    result
}

unsafe fn record(
    engine: &Engine,
    p: Params,
    count: usize,
    projection: &Projection,
) -> Result<Replay> {
    let mut cmd = engine.record()?;
    for _ in 0..count {
        cmd.launch("lf_begin", p, 256);
        if p[31] == 1 {
            for name in ["lf_seed", "lf_ring", "lf_pack"] {
                cmd.launch(name, p, p[0]);
            }
            cmd.launch("lf_edges", p, p[1]);
            cmd.launch("lf_queue", p, 256);
        }
        cmd.launch("lf_source", p, p[0]);
        cmd.launch("lf_predict", p, p[0]);
        cmd.launch("lf_face", p, p[1]);
        cmd.launch("lf_decide", p, 256);
        // Pressure has its own packed row/edge graph and dispatch slots.
        // A compact hydraulic list does not change its topology.
        let mut system = p;
        system[31] = 0;
        projection.record(&mut cmd, system);
        cmd.launch("lf_donor", p, p[0]);
        cmd.launch("lf_accept", p, p[1]);
        cmd.launch("lf_update", p, p[0]);
        cmd.launch("lf_commit", p, p[0]);
    }
    cmd.launch("lf_auto_report", p, 256);
    cmd.finish(true)
}

impl Leaf {
    unsafe fn run_kernels(
        &self,
        replay: &Replay,
        out: &mut [f64; REPORT],
        phase: &str,
    ) -> Result<()> {
        let timing = self.engine.run(replay, out)?;
        if !replay.labels.is_empty() {
            let times = self.engine.c.times(timing.start, replay.labels.len())?;
            let mut kernels = std::collections::BTreeMap::new();
            for (&label, ns) in replay.labels.iter().zip(times) {
                *kernels.entry(label).or_insert(0.) += ns * 1e-6;
            }
            eprintln!("{phase} kernels_ms={kernels:?}");
        }
        Ok(())
    }

    pub fn dimensions(header: &[i32]) -> Result<(usize, usize, usize)> {
        let [n, m, inside, rule] = *header else {
            return Err("invalid leaf header".into());
        };
        if !(1..=4_000_000).contains(&n)
            || !(1..=6 * n).contains(&m)
            || !(0..=m).contains(&inside)
            || !(0..=2).contains(&rule)
        {
            return Err("invalid leaf dimensions".into());
        }
        Ok((n as usize, m as usize, inside as usize))
    }

    pub fn prepare(
        pci: &str,
        header: &[i32],
        settings: &[f64],
        sites: &[f64],
        coverage: &[i32],
        edges: &[i32],
        geometry: &[f64],
        metric: &[f64],
        maps: &[i32],
        fast: &[i32],
        actions: &[i32],
    ) -> Result<Self> {
        let (n, m, interior) = Self::dimensions(header)?;
        if settings.len() != 5
            || sites.len() != 9 * n
            || coverage.len() != n
            || edges.len() != 3 * m
            || geometry.len() != 6 * m
            || metric.len() != 2 * interior
            || settings
                .iter()
                .chain(sites)
                .chain(geometry)
                .chain(metric)
                .any(invalid)
            || settings[0] <= 0.
            || settings[1] < 0.
            || settings[2] <= 0.
            || settings[2] > 1.
            || settings[3] < 0.
            || settings[4] <= 0.
            || settings[3] > settings[4]
        {
            return Err("invalid leaf geometry or controls".into());
        }
        for (row, &mask) in sites.chunks_exact(9).zip(coverage) {
            if row[1] < 0.
                || row[2] <= 0.
                || row[3] <= 0.
                || row[4] <= 0.
                || !(0..=3).contains(&mask)
            {
                return Err("invalid leaf cell".into());
            }
        }
        let left = 2 * n + 1 + m + interior;
        let mut ids = vec![0; left + 3 * m];
        ids[..n].copy_from_slice(coverage);
        for (f, row) in edges.chunks_exact(3).enumerate() {
            if row[0] == row[1]
                || ((row[0] > 0 && row[1] > 0) != (f < interior))
                || !(0..=1).contains(&row[2])
                || geometry[6 * f] <= 0.
                || geometry[6 * f + 1] <= 0.
            {
                return Err("invalid signed leaf face".into());
            }
            for side in 0..2 {
                let node = row[side] as usize;
                if node > n {
                    return Err("invalid leaf endpoint".into());
                }
                ids[left + side * m + f] = row[side] - 1;
                if node != 0 {
                    ids[n + node] += 1;
                }
            }
            ids[left + 2 * m + f] = row[2];
        }
        for k in n..2 * n {
            ids[k + 1] += ids[k];
        }
        let mut next = ids[n..2 * n].to_vec();
        // Match FloodWarp's stable positive then negative signed incidences.
        for side in 0..2 {
            for f in 0..m {
                let k = ids[left + side * m + f];
                if k < 0 {
                    continue;
                }
                let at = &mut next[k as usize];
                ids[2 * n + 1 + *at as usize] = if side == 0 {
                    1 + f as i32
                } else {
                    -1 - f as i32
                };
                *at += 1;
            }
        }
        let mut weights = vec![0.; m + interior];
        let mut cursor = 0;
        for (value, edge) in weights.iter_mut().zip(&ids[2 * n + 1..left]) {
            if edge.unsigned_abs() as usize <= interior {
                *value = metric[cursor];
                cursor += 1;
            }
        }
        // FloodWarp local_fv2._geometry has a common four-neighbour
        // stencil. Only use it on complete aligned interiors. Even a
        // small metric deviation must keep the signed subface sum.
        let aligned = ids.len();
        ids.resize(aligned + 4 * n, -1);
        'cell: for k in 0..n {
            let row = ids[n + k] as usize..ids[n + k + 1] as usize;
            if coverage[k] != 3 || row.len() != 4 || sites[9 * k + 5..9 * k + 9] != [0.; 4] {
                continue;
            }
            let mut neighbours = [-1; 4];
            for e in row {
                let link = ids[2 * n + 1 + e];
                let f = link.unsigned_abs() as usize - 1;
                if f >= interior || weights[e] != link.signum() as f64 {
                    continue 'cell;
                }
                let positive = usize::from(link > 0);
                let side = 2 * ids[left + 2 * m + f] as usize + positive;
                if neighbours[side] >= 0 {
                    continue 'cell;
                }
                neighbours[side] = ids[left + positive * m + f];
            }
            for side in 0..4 {
                ids[aligned + side * n + k] = neighbours[side];
            }
        }
        let geom = 16 + 41 * n;
        let mut fields =
            geom + 14 * m + weights.len() + n.div_ceil(256) + m.div_ceil(256) + 3 * n + m;
        let mut p = [0; 32];
        p[..4].copy_from_slice(header);
        let projection = Projection::bind(maps, &mut ids, &mut fields, sites, &mut p)?;
        let projected = p[4] != 0;
        crate::leaf_subcycle::bind(fast, &mut ids, &mut fields, &mut p)?;
        if !actions.is_empty() {
            if !fast.is_empty() {
                return Err("local actions require single-rate steps".into());
            }
            actions::workspace(&mut ids, &mut fields, &mut p, actions)?;
        }
        unsafe {
            let engine = Engine::explicit(
                pci,
                "lf_",
                fields,
                &ids,
                n.max(m),
                None,
                Some(
                    projected as u32
                        | (2 * (!fast.is_empty()) as u32)
                        | (4 * (!actions.is_empty()) as u32),
                ),
            )?;
            if projected {
                engine.write_fields(9, &[projection.absolute])?;
                for (base, area) in &projection.areas {
                    engine.write_fields(*base, area)?;
                }
            }
            engine.write_fields(0, settings)?;
            engine.write_fields(11, &[0.])?;
            engine.write_fields(14, &[settings[4]])?;
            engine.write_fields(16 + 11 * n, &planes(sites, n, 9))?;
            engine.write_fields(geom, &planes(geometry, m, 6))?;
            engine.write_fields(geom + 11 * m, &vec![0.; 3 * m])?;
            engine.write_fields(geom + 14 * m, &weights)?;
            let mut cmd = engine.record()?;
            cmd.launch("lf_init", p, n.max(m) as i32);
            let initial = cmd.finish(false)?;
            let mut resume = p;
            resume[31] = 2;
            let mut cmd = engine.record()?;
            cmd.launch("lf_init", resume, n as i32);
            let continuation = cmd.finish(false)?;
            let mut sparse = p;
            sparse[31] = 1;
            let mut single = vec![record(&engine, p, 1, &projection)?];
            let mut batch = vec![record(
                &engine,
                p,
                if projected { 4 } else { 16 },
                &projection,
            )?];
            if fast.is_empty() && p[27] == 0 {
                single.push(record(&engine, sparse, 1, &projection)?);
            }
            let mut compact = sparse;
            compact[4] = 0;
            batch.push(record(&engine, compact, 16, &Projection::default())?);
            if projected && fast.is_empty() && p[27] == 0 {
                batch.push(record(&engine, sparse, 4, &projection)?);
            }
            let choose = if projected {
                let mut cmd = engine.record()?;
                cmd.launch("lf_auto_clear", p, 256);
                for name in ["lf_seed", "lf_ring", "lf_pack"] {
                    cmd.launch(name, p, p[0]);
                }
                cmd.launch("lf_edges", p, p[1]);
                cmd.launch("lf_auto_pick", p, 256);
                cmd.launch("lf_auto_cap", p, p[0]);
                Some(cmd.finish(true)?)
            } else {
                None
            };
            let cycle = if fast.is_empty() {
                None
            } else {
                Some(crate::leaf_subcycle::record(&engine, p, &projection)?)
            };
            Ok(Self {
                params: p,
                minimum_dt: settings[3],
                candidates: None,
                projected,
                projection,
                cycle,
                choose,
                schedules: Vec::new(),
                samples: Vec::new(),
                rain_all: false,
                engine,
                n,
                m,
                interior,
                initial,
                continuation,
                single,
                batch,
                separate_fields: false,
                state: false,
                controls: false,
                checkpoints: Checkpoints::default(),
                previous: None,
                trajectory: None,
            })
        }
    }
    pub fn device(&self) -> &str {
        &self.engine.c.name
    }
    pub fn pipeline_seconds(&self) -> f64 {
        self.engine.pipeline_s
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.engine.c.committed()
    }
    pub fn take_transfers(&self) -> crate::TransferStats {
        self.engine.transfers.take()
    }

    pub fn controls(&mut self, rates: &[f64], kinds: &[i32], values: &[f64]) -> Result<Vec<f64>> {
        if rates.len() != 2 * self.n {
            return Err("invalid leaf control dimensions".into());
        }
        self.control_planes(7, &planes(rates, self.n, 2), kinds, values)
    }

    // Bits select the complete rain, sink and exterior boundary planes.
    // A partial rebind is legal only after a full successful binding.
    pub fn control_planes(
        &mut self,
        mask: u8,
        rates: &[f64],
        kinds: &[i32],
        values: &[f64],
    ) -> Result<Vec<f64>> {
        if self.trajectory.is_some() {
            return Err("bind trial controls through fixed_action".into());
        }
        let ext = if mask & 4 != 0 {
            self.m - self.interior
        } else {
            0
        };
        if !(1..=7).contains(&mask)
            || (!self.controls && mask != 7)
            || rates.len() != (mask & 3).count_ones() as usize * self.n
            || kinds.len() != ext
            || values.len() != ext
            || values.iter().any(invalid)
        {
            return Err("invalid leaf control planes".into());
        }
        if rates.iter().any(|&rate| !rate.is_finite() || rate < 0.) {
            return Err("invalid leaf rate".into());
        }
        let mut types = Vec::with_capacity(ext);
        for (&kind, &val) in kinds.iter().zip(values) {
            if !(1..=5).contains(&kind) || (kind >= 4 && val <= 0.) {
                return Err("invalid leaf boundary".into());
            }
            types.push(kind as f64);
        }
        self.controls = false;
        unsafe {
            if !rates.is_empty() {
                let first = if mask & 1 != 0 { 20 } else { 21 };
                self.engine.write_fields(16 + first * self.n, rates)?;
            }
            if ext != 0 {
                let offset = 16 + 41 * self.n + 12 * self.m + self.interior;
                self.engine.write_fields(offset, &types)?;
                self.engine.write_fields(offset + self.m, values)?;
            }
        }
        if mask & 1 != 0 {
            self.rain_all = rates[..self.n].iter().all(|&rate| rate > 0.);
        }
        self.controls = true;
        Ok(vec![])
    }
    fn state_regions(&self) -> [(usize, usize); 2] {
        [(16, 7 * self.n), (16 + 41 * self.n + 11 * self.m, self.m)]
    }
    fn forget_previous(&mut self) -> Result<()> {
        if let Some(slot) = self.previous.take() {
            self.checkpoints.release(slot)?;
        }
        Ok(())
    }
    pub fn undo(&mut self) -> Result<Vec<f64>> {
        let slot = self.previous.ok_or("no accepted local interval to undo")?;
        self.checkpoints
            .restore(&self.engine, slot, &self.state_regions())?;
        self.forget_previous()?;
        self.schedules.clear();
        self.samples.clear();
        Ok(vec![])
    }
    pub fn state(&mut self, data: &[f64], separate: bool) -> Result<Vec<f64>> {
        if self.trajectory.is_some() {
            return Err("bind trial state through fixed_action".into());
        }
        if data.len() != 7 * self.n || data.iter().any(invalid) {
            return Err("invalid leaf state".into());
        }
        let width = if separate { 3 } else { 7 };
        let first = &data[..width * self.n];
        if first.chunks_exact(width).any(|row| row[0] < 0.) {
            return Err("negative leaf depth".into());
        }
        self.forget_previous()?;
        self.state = false;
        unsafe {
            self.engine
                .write_fields(16, &planes(first, self.n, width))?;
            if separate {
                self.engine
                    .write_fields(16 + 3 * self.n, &planes(&data[3 * self.n..], self.n, 4))?;
            }
        }
        self.state = true;
        Ok(vec![])
    }
    pub fn measure_methods(&mut self) -> Result<Vec<f64>> {
        if !self.projected {
            return Err("measured automatic execution requires pressure rows".into());
        }
        if self.candidates.is_none() {
            let mut explicit = self.params;
            explicit[4] = 0;
            let empty = Projection::default();
            unsafe {
                let mut cmd = self.engine.record()?;
                cmd.launch("lf_auto_cap", explicit, explicit[0]);
                let explicit_cap = cmd.finish(false)?;
                let dense = record(&self.engine, explicit, 16, &empty)?;
                let subcycled = if self.cycle.is_some() {
                    Some(crate::leaf_subcycle::record(
                        &self.engine,
                        explicit,
                        &empty,
                    )?)
                } else {
                    None
                };
                self.candidates = Some(Candidates {
                    dense,
                    subcycled,
                    explicit_cap,
                });
            }
        }
        Ok(vec![])
    }
    pub fn limit_substeps(&self, seconds: f64) -> Result<Vec<f64>> {
        if self.cycle.is_none() || invalid_duration(&seconds) || seconds < self.minimum_dt {
            return Err("invalid fast timestep or missing subcycle mask".into());
        }
        unsafe {
            self.engine.write_fields(14, &[seconds])?;
        }
        Ok(vec![])
    }
    pub fn predict_substeps(&self) -> Result<Vec<f64>> {
        if self.cycle.is_none() {
            return Err("face prediction requires local subcycling".into());
        }
        unsafe {
            self.engine.write_fields(11, &[1.])?;
        }
        Ok(vec![])
    }
    pub fn volumes(&self) -> Result<Vec<f64>> {
        unsafe { self.engine.read(16 + 41 * self.n + 11 * self.m, self.m) }
    }

    pub fn advance(
        &mut self,
        durations: &[f64],
        gauges: &[i32],
        limit: usize,
        sparse: bool,
        auto: bool,
        one: bool,
        fixed: bool,
    ) -> Result<Vec<f64>> {
        if self.params[27] != 0 {
            return Err("use trajectory commands on this leaf worker".into());
        }
        if auto && !self.projected {
            return Err("automatic execution requires a pressure graph".into());
        }
        if sparse && (auto || self.cycle.is_some()) {
            return Err("compact mode requires fixed single-rate steps".into());
        }
        if !self.state
            || !self.controls
            || durations.is_empty()
            || durations.iter().any(invalid_duration)
            || !durations.iter().sum::<f64>().is_finite()
            || ((one || fixed) && durations.len() != 1)
            || !(1..1usize << 53).contains(&limit)
        {
            return Err("invalid leaf interval".into());
        }
        let mut offsets = Vec::with_capacity(gauges.len());
        for &code in gauges {
            let index = code as usize;
            let offset = if index < 7 * self.n {
                16 + index
            } else if index < 7 * self.n + self.m {
                16 + 41 * self.n + 11 * self.m + (index - 7 * self.n)
            } else {
                return Err("invalid leaf gauge".into());
            };
            offsets.push(offset);
        }
        // The same slot protects this transaction and remains available
        // until the next advance if a downstream receiver rejects it.
        self.forget_previous()?;
        let regions = self.state_regions();
        let slot = self.checkpoints.save(&mut self.engine, &regions)?;
        let mut schedule = Vec::new();
        let mut samples = Vec::new();
        let result = self.windows(
            durations,
            &offsets,
            limit,
            one,
            fixed,
            sparse as usize,
            auto && !one,
            &mut schedule,
            &mut samples,
        );
        if result.is_ok() {
            self.schedules = schedule;
            self.samples = samples;
            self.previous = Some(slot);
        } else {
            self.checkpoints.restore(&self.engine, slot, &regions)?;
            self.checkpoints.release(slot)?;
        }
        result
    }
    // All observation windows share one transaction and face ledger.
    // Each still ends at its own accepted time and uses the usual
    // hydraulic review, including any local pressure or subcycle recovery.
    fn windows(
        &self,
        durations: &[f64],
        offsets: &[usize],
        mut limit: usize,
        one: bool,
        fixed: bool,
        mode: usize,
        auto: bool,
        schedule: &mut Vec<f64>,
        samples: &mut Vec<f64>,
    ) -> Result<Vec<f64>> {
        // Gauge windows share unchanged controls. Carry method timings
        // until this transaction ends, including partial two-step samples.
        let mut survey = Survey::default();
        let mut result = Vec::new();
        for (i, &duration) in durations.iter().enumerate() {
            if limit == 0 {
                return Err("local step limit exceeded".into());
            }
            let initial = if i == 0 {
                &self.initial
            } else {
                &self.continuation
            };
            let report = self.interval(
                initial,
                duration,
                limit,
                one,
                fixed,
                mode,
                auto,
                schedule,
                samples,
                &mut survey,
            )?;
            limit -= report[1] as usize;
            result.extend(report);
            if i + 1 < durations.len() && !offsets.is_empty() {
                result.extend(self.engine.gather(offsets)?);
            }
        }
        let data = unsafe {
            self.engine
                .read(16, if one { 11 * self.n } else { 7 * self.n })?
        };
        result.reserve(data.len() + offsets.len());
        if self.separate_fields {
            // Match the two host arrays. Preserve the original interleaved
            // format for existing clients and the one-step exchange suffix.
            let n = self.n;
            for i in 0..n {
                result.extend_from_slice(&[data[i], data[n + i], data[2 * n + i]]);
            }
            for i in 0..n {
                result.extend_from_slice(&[
                    data[3 * n + i],
                    data[4 * n + i],
                    data[5 * n + i],
                    data[6 * n + i],
                ]);
            }
        } else {
            for k in 0..self.n {
                for j in 0..7 {
                    result.push(data[j * self.n + k]);
                }
            }
        }
        if one {
            for k in 0..self.n {
                for j in 7..11 {
                    result.push(data[j * self.n + k]);
                }
            }
        }
        if !offsets.is_empty() {
            // The final cell planes are already on the host. Only the
            // requested cumulative face volumes still need a transfer.
            let mut faces = Vec::new();
            for &index in offsets {
                if index >= 16 + 7 * self.n {
                    faces.push(index);
                }
            }
            let volumes = self.engine.gather(&faces)?;
            let mut next = 0;
            for &i in offsets {
                if i < 16 + 7 * self.n {
                    result.push(data[i - 16]);
                } else {
                    result.push(volumes[next]);
                    next += 1;
                }
            }
        }
        Ok(result)
    }
    fn interval(
        &self,
        initial: &Replay,
        duration: f64,
        limit: usize,
        one: bool,
        fixed: bool,
        mut mode: usize,
        auto: bool,
        schedule: &mut Vec<f64>,
        samples: &mut Vec<f64>,
        survey: &mut Survey,
    ) -> Result<Vec<f64>> {
        let mut out = [0.; REPORT];
        let mut syncs = 0;
        unsafe {
            self.engine.write_fields(
                5,
                &[duration, limit as f64, one as u8 as f64, fixed as u8 as f64],
            )?;
            let measured = auto && self.candidates.is_some();
            let start_events = schedule.len();
            let switching = auto && (measured || !self.rain_all);
            let mut review = if measured { 2. } else { switching as u8 as f64 };
            self.engine.write_fields(10, &[review])?;
            if auto && !switching {
                schedule.extend([1., 0., 0., self.n as f64]);
            }
            let mut choose = switching;
            let mut method = Method::Implicit;
            let mut sample = [0.; REPORT];
            let start = Instant::now();
            let mut work = start;
            self.engine.run(initial, &mut out)?;
            loop {
                if choose {
                    work = Instant::now();
                    self.engine.run(self.choose.as_ref().unwrap(), &mut out)?;
                    syncs += 1;
                    let wide = out[10] != 0.;
                    let count = out[9];
                    let previous = method;
                    method = if measured {
                        survey.prepare(wide, self.cycle.is_some(), count < 0.5 * self.n as f64);
                        sample = out;
                        survey.method
                    } else if wide {
                        Method::Implicit
                    } else {
                        Method::Compact
                    };
                    mode = usize::from(method == Method::Compact);
                    if schedule.len() == start_events || previous != method {
                        schedule.extend([method as usize as f64, out[3], out[1], count]);
                    }
                    // Recompute CFL with the explicit operator before switching
                    // off pressure. A subcycle builds its own limits.
                    if wide && !method.pressure() && !method.two_rate() {
                        self.engine
                            .run(&self.candidates.as_ref().unwrap().explicit_cap, &mut out)?;
                        syncs += 1;
                    }
                }
                let replay = if measured {
                    let plans = self.candidates.as_ref().unwrap();
                    match method {
                        Method::Compact => &self.batch[1],
                        Method::Dense => &plans.dense,
                        Method::Subcycled => plans.subcycled.as_ref().unwrap(),
                        Method::TwoRatePacked => self.cycle.as_ref().unwrap(),
                        Method::SinglePacked => &self.batch[0],
                        Method::Implicit => unreachable!(),
                    }
                } else if mode == 1 && auto {
                    &self.batch[1]
                } else if !one && self.cycle.is_some() {
                    self.cycle.as_ref().unwrap()
                } else if one || limit == 1 {
                    &self.single[mode]
                } else if mode == 1 && self.projected {
                    &self.batch[2]
                } else {
                    &self.batch[mode]
                };
                self.run_kernels(replay, &mut out, "leaf")?;
                syncs += 1;
                choose = switching && out[9] < 0.;
                if out[6] != 0. {
                    continue;
                }
                let finished = out[1] >= duration || (one && out[3] > 0.);
                if measured && (choose || finished) {
                    let steps = out[3] - sample[3];
                    let simulated = out[1] - sample[1];
                    let wall = work.elapsed().as_secs_f64();
                    if steps > 0. {
                        samples.extend([
                            method as usize as f64,
                            steps,
                            simulated,
                            wall,
                            out[5] - sample[5],
                            out[12] - sample[12],
                            out[13] - sample[13],
                            out[18] - sample[18],
                        ]);
                        if steps == 1. {
                            survey.sample(wall, simulated);
                        } else {
                            survey.sample_batch(wall, simulated, steps as usize);
                        }
                    }
                }
                if finished {
                    break;
                }
                if out[3] >= limit as f64 {
                    return Err("local step limit exceeded".into());
                }
                if measured && choose {
                    let next = if survey.exploring() { 2. } else { 3. };
                    if next != review {
                        review = next;
                        self.engine.write_fields(10, &[review])?;
                    }
                }
            }
            let seconds = start.elapsed().as_secs_f64();
            let mut result = vec![
                out[1],
                out[3],
                out[5],
                out[14],
                out[15],
                out[16],
                0.,
                seconds,
                syncs as f64,
            ];
            if self.projected {
                result.extend(&out[17..20]);
            }
            if self.cycle.is_some() {
                result.extend(&out[12..14]);
            }
            if auto {
                let compact = mode == 1;
                let nc = if compact && out[9] >= 0. {
                    out[9]
                } else if compact {
                    schedule[schedule.len() - 1]
                } else {
                    self.n as f64
                };
                result.extend([
                    ((schedule.len() - start_events) / 4) as f64,
                    nc,
                    if compact { out[10] } else { self.m as f64 },
                ]);
            }
            Ok(result)
        }
    }
}
