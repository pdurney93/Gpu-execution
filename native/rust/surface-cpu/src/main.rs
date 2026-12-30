// SPDX-License-Identifier: AGPL-3.0-only
//! Surface's little-endian options frame. One command per interval,
//! observation group or explicit checkpoint. No Python step callbacks.
mod band;
mod execute;
mod gravity;
mod hancock;
mod leaf;
mod linear;
mod model;
mod pressure;
mod structures;

use execute::Engine;
use model::*;
use std::collections::HashMap;
use std::io::{self, BufRead, Write};

fn read<R: BufRead, const N: usize>(r: &mut R) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    if r.read_exact(&mut bytes).is_err() {
        return Err("short input frame".into());
    }
    Ok(bytes)
}

fn integer(r: &mut impl BufRead) -> Result<usize> {
    Ok(u32::from_le_bytes(read(r)?) as usize)
}

fn number(r: &mut impl BufRead) -> Result<f64> {
    let value = f64::from_le_bytes(read(r)?);
    if !value.is_finite() {
        return Err("non-finite surface input".into());
    }
    Ok(value)
}

fn values(r: &mut impl BufRead, n: usize) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(number(r)?);
    }
    Ok(out)
}

fn plane(r: &mut impl BufRead, grid: &Grid, s: &mut State, name: &str) -> Result<()> {
    let xface = name.ends_with("_x");
    let yface = name.ends_with("_y");
    let axis = usize::from(yface);
    let controls = std::sync::Arc::make_mut(&mut s.controls);
    for y in 0..grid.ny + usize::from(yface) {
        for x in 0..grid.nx + usize::from(xface) {
            let k = grid.at(x, y);
            let w = &mut s.water[k];
            let c = &mut controls[k];
            let v = number(r)?;
            match name {
                "n" => c.n = v,
                "rain" => c.rain = v,
                "sink" => c.sink = v,
                "mult" => c.mult = v,
                "f0" => c.f0 = v,
                "fd" => c.fd = v,
                "cond" => c.cond = v,
                "stage_x" | "stage_y" => c.stage[axis] = v,
                "depth" => w.q[0] = v,
                "hu" => w.q[1] = v,
                "hv" => w.q[2] = v,
                "peak" => w.peak = v,
                "soil" => w.soil = v,
                "added" => w.added = v,
                "incoming" => w.incoming = v,
                "outgoing" => w.outgoing = v,
                "flux_x" | "flux_y" => w.flux[axis] = v,
                "volume_x" | "volume_y" => w.volume[axis] = v,
                _ => return Err("unknown plane".into()),
            }
        }
    }
    Ok(())
}

fn load(r: &mut impl BufRead, mode: Mode) -> Result<Engine> {
    let nx = integer(r)?;
    let ny = integer(r)?;
    if nx == 0 || ny == 0 || nx > 8_000_000 / ny {
        return Err("invalid raster dimensions".into());
    }
    let mixed = integer(r)? != 0;
    // Same limiter and face-law word as Surface's direct worker.
    let flags = integer(r)?;
    let attached = flags & 128 != 0;
    if flags >= 256 {
        return Err("unknown Hancock face options".into());
    }
    let limiter = (flags & 3) as u32;
    let stage = match (flags >> 2) & 3 {
        0 => Stage::Velocity,
        1 => Stage::Discharge,
        2 => Stage::Characteristic,
        _ => return Err("unknown stage boundary momentum".into()),
    };
    let directional = integer(r)? != 0;
    let predictor = integer(r)? as u32;
    let history = integer(r)? != 0;
    let graded = integer(r)? != 0;
    let counts = [integer(r)?, integer(r)?, integer(r)?];
    let soil = integer(r)? != 0;
    let stride = (nx + 2).div_ceil(BLOCK) * BLOCK;
    let n = stride * (ny + 2);
    if n > 12_000_000 || limiter > 2 || predictor > 2 {
        return Err("unsupported CPU surface layout".into());
    }
    let mut s = State {
        records: Default::default(),
        water: vec![Water::default(); n],
        hazard: Vec::new(),
        controls: std::sync::Arc::new(vec![Control::default(); n]),
        bed: std::sync::Arc::default(),
        curves: Default::default(),
        initial: 0.,
        time: 0.,
        steps: 0,
        next: 0.,
    };
    for (curve, count) in s.curves.iter_mut().zip(counts) {
        if count == 1 || count > 1_000_000 {
            return Err("invalid curve length".into());
        }
        curve.time = values(r, count)?;
        curve.value = values(r, count)?;
        for pair in curve.time.windows(2) {
            if pair[0] >= pair[1] {
                return Err("invalid forcing times".into());
            }
        }
    }
    let mut g = Grid {
        nx,
        ny,
        stride,
        geo: vec![Geometry::default(); n],
        mixed,
        limiter,
        directional,
        predictor,
        graded,
        routed: flags & 64 != 0,
        stage,
        constant_free: flags & 16 != 0,
        low_froude: flags & 32 != 0,
        mode,
        gravity: 0.,
        dry: 0.,
        cfl: 0.,
        max_dt: 0.,
        min_dt: 0.,
    };
    if counts[0] > 0 {
        plane(r, &g, &mut s, "mult")?;
    }
    if soil {
        for field in ["f0", "fd", "cond"] {
            plane(r, &g, &mut s, field)?;
        }
    }
    let widths = if graded { values(r, nx + ny)? } else { vec![] };
    for y in 0..ny {
        for x in 0..nx {
            let k = g.at(x, y);
            g.geo[k].live = integer(r)? != 0;
        }
    }
    for axis in 0..2 {
        for y in 0..ny + axis {
            for x in 0..nx + 1 - axis {
                let k = g.at(x, y);
                let kind = integer(r)?;
                if kind > 3 {
                    return Err("invalid surface boundary code".into());
                }
                g.geo[k].kind[axis] = kind as u8;
            }
        }
    }
    let (dx, dy) = (number(r)?, number(r)?);
    g.gravity = number(r)?;
    g.dry = number(r)?;
    g.cfl = number(r)?;
    g.max_dt = number(r)?;
    g.min_dt = number(r)?;
    if dx <= 0.
        || dy <= 0.
        || g.gravity <= 0.
        || g.dry <= 0.
        || g.cfl <= 0.
        || g.cfl > 0.45
        || g.min_dt < 0.
        || g.max_dt <= 0.
        || g.min_dt > g.max_dt
    {
        return Err("invalid grid or CFL controls".into());
    }
    for y in 0..=ny {
        for x in 0..=nx {
            let k = g.at(x, y);
            let size = if graded {
                [widths[x.min(nx - 1)], widths[nx + y.min(ny - 1)]]
            } else {
                [dx, dy]
            };
            if size[0] <= 0. || size[1] <= 0. {
                return Err("invalid graded cell".into());
            }
            g.geo[k].size = size;
            if x == 0 {
                g.geo[k - 1].size = size;
            }
            if y == 0 {
                g.geo[k - stride].size = size;
            }
            if x < nx && y < ny {
                g.geo[k].bed = number(r)?;
            }
        }
    }
    for name in [
        "n", "rain", "sink", "depth", "hu", "hv", "stage_x", "stage_y",
    ] {
        plane(r, &g, &mut s, name)?;
    }
    if history {
        s.next = number(r)?;
        s.initial = number(r)?;
        s.time = number(r)?;
        let steps = number(r)?;
        if s.next < 0.
            || s.initial < 0.
            || s.time <= 0.
            || steps < 1.
            || steps.fract() != 0.
            || steps >= 9_007_199_254_740_992.
        {
            return Err("invalid surface history".into());
        }
        s.steps = steps as u64;
        for field in [
            "peak", "soil", "added", "incoming", "outgoing", "flux_x", "flux_y", "volume_x",
            "volume_y",
        ] {
            plane(r, &g, &mut s, field)?;
        }
    }
    for (k, w) in s.water.iter_mut().enumerate() {
        let c = &s.controls[k];
        if w.q[0] < 0.
            || c.n < 0.
            || c.rain < 0.
            || c.sink < 0.
            || c.mult < 0.
            || (soil
                && k % stride > 0
                && k % stride <= nx
                && k / stride > 0
                && k / stride <= ny
                && (c.fd <= 0. || c.cond < 0. || c.f0 < c.cond))
        {
            return Err("invalid surface input".into());
        }
        if !g.geo[k].live || w.q[0] == 0. {
            if history && w.q != [0.; 3] {
                return Err("invalid dry or inactive restart cell".into());
            }
            w.q = [0.; 3];
        }
        if !history {
            w.peak = w.q[0];
        }
        if w.peak < w.q[0]
            || w.soil < 0.
            || w.added < 0.
            || w.incoming < 0.
            || w.outgoing < 0.
            || (!g.geo[k].live && w.peak + w.soil + w.added + w.incoming + w.outgoing != 0.)
        {
            return Err("invalid peak or inactive cell history".into());
        }
    }
    if !history {
        s.initial = g.totals(&s.water)[0];
    }
    let mut engine = Engine::new(g, s);
    if attached {
        engine.network = Some(structures::Network::load(
            r,
            &engine.grid,
            &mut engine.state.records,
        )?);
        engine.refresh();
    }
    engine.check()?;
    Ok(engine)
}

fn at(e: &Engine, address: usize) -> Result<f64> {
    let g = &e.grid;
    let n = g.nx * g.ny;
    if address < 8 * n {
        let i = address % n;
        let w = e.state.water[g.at(i % g.nx, i / g.nx)];
        return Ok([
            w.q[0], w.q[1], w.q[2], w.peak, w.soil, w.added, w.incoming, w.outgoing,
        ][address / n]);
    }
    let fx = n + g.ny;
    let nf = fx + n + g.nx;
    let offset = address - 8 * n;
    if offset >= 2 * nf {
        let first_bed = 2 * (nf + e.state.records.len());
        if (first_bed..first_bed + n).contains(&offset) {
            let i = offset - first_bed;
            return Ok(g.geo[g.at(i % g.nx, i / g.nx)].bed);
        }
        return e.state.records.gauge(offset - 2 * nf);
    }
    let axis = usize::from(offset % nf >= fx);
    let index = offset % nf - axis * fx;
    let width = g.nx + 1 - axis;
    let w = &e.state.water[g.at(index % width, index / width)];
    Ok(if offset < nf {
        w.flux[axis]
    } else {
        w.volume[axis]
    })
}

fn encode(data: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn arg<T: std::str::FromStr>(parts: &mut std::str::SplitWhitespace) -> Result<T> {
    if let Some(value) = parts.next() {
        if let Ok(parsed) = value.parse() {
            return Ok(parsed);
        }
    }
    Err("invalid surface command argument".into())
}

struct Session {
    engine: Engine,
    actions: Option<linear::Actions>,
    slots: HashMap<usize, State>,
    next: usize,
}

impl State {
    fn curve_bytes(&self) -> usize {
        let mut size = 0;
        for c in &self.curves {
            size += (c.time.len() + c.value.len()) * 8;
        }
        size
    }
}

// Additional array payload held by external slots. Count a shared control
// or bed plane only once and exclude the live engine's own copy.
fn checkpoint_bytes(current: &State, slots: &HashMap<usize, State>) -> usize {
    use std::collections::HashSet;
    use std::mem::size_of_val;
    use std::sync::Arc;
    let mut geometry = HashSet::from([current.records.geometry_storage().0]);
    let mut bed = HashSet::from([Arc::as_ptr(&current.bed)]);
    let mut controls = HashSet::from([Arc::as_ptr(&current.controls)]);
    let mut total = 0;
    for state in slots.values() {
        total += size_of_val(state.water.as_slice())
            + size_of_val(state.hazard.as_slice())
            + state.curve_bytes()
            + state.records.bytes();
        let (identity, size) = state.records.geometry_storage();
        if geometry.insert(identity) {
            total += size;
        }
        if bed.insert(Arc::as_ptr(&state.bed)) {
            total += size_of_val(state.bed.as_slice());
        }
        if controls.insert(Arc::as_ptr(&state.controls)) {
            total += size_of_val(state.controls.as_slice());
        }
    }
    total
}

impl Session {
    fn request(&mut self, cmd: &str, r: &mut impl BufRead) -> Result<Vec<u8>> {
        let e = &mut self.engine;
        let mut words = cmd.split_whitespace();
        let op = words.next().unwrap_or_default();
        e.history.command(op);
        let n = e.grid.nx * e.grid.ny;
        let nf = 2 * n + e.grid.nx + e.grid.ny;
        match op {
            "run" | "run_stats" | "clock" | "step" => {
                let dt = arg(&mut words)?;
                let count = if op == "step" { 1 } else { arg(&mut words)? };
                let mut report = e.run(dt, count, op == "step", op == "clock", &[], None)?;
                if op == "run" {
                    report.truncate(20);
                }
                return Ok(encode(&report));
            }
            "structure_records" => return Ok(e.state.records.encode()),
            "opening_controls" => {
                let mut fields = vec![0.; 12 * e.state.records.len()];
                for v in &mut fields {
                    *v = f64::from_le_bytes(read(r)?);
                }
                if self.actions.is_none() {
                    return Err("opening controls require linearize=True".into());
                }
                e.network
                    .as_mut()
                    .ok_or("no passive links")?
                    .replace(&mut e.state.records, &fields)?;
            }
            "pump_enabled" => {
                let flags = values(r, e.state.records.enabled.len())?;
                for &v in &flags {
                    if v != 0. && v != 1. {
                        return Err("invalid pump switch".into());
                    }
                }
                e.state.records.enabled = flags;
            }
            "bed" => {
                if self.actions.is_none() {
                    return Err("bed controls require linearize=True".into());
                }
                e.set_bed(std::sync::Arc::new(values(r, n)?));
            }
            "direction" | "direction_ranges" | "reverse_init" | "reverse_seed" | "gradient"
            | "linear_gauges" | "reverse" | "reverse_observed" => {
                let actions = self
                    .actions
                    .as_mut()
                    .ok_or("prepare linearize=True first")?;
                match op {
                    "direction" => {
                        let data = values(r, actions.len())?;
                        actions.direction(&data);
                    }
                    "direction_ranges" => {
                        actions.clear(false);
                        let mut end = 0;
                        while words.clone().next().is_some() {
                            let first: usize = arg(&mut words)?;
                            let len: usize = arg(&mut words)?;
                            if first < end
                                || first > actions.len()
                                || len == 0
                                || len > actions.len() - first
                            {
                                return Err("invalid direction range".into());
                            }
                            end = first + len;
                            for dst in actions.range_mut(first, end) {
                                *dst = number(r)?;
                            }
                        }
                    }
                    "reverse_init" => actions.clear(true),
                    "reverse_seed" => {
                        let count: usize = arg(&mut words)?;
                        if count > actions.len() {
                            return Err("invalid reverse seed".into());
                        }
                        actions.seed(&values(r, 2 * count)?)?;
                    }
                    "gradient" => {
                        return Ok(encode(actions.field(arg(&mut words)?, arg(&mut words)?)?))
                    }
                    "linear_gauges" => {
                        let mut data = Vec::new();
                        while words.clone().next().is_some() {
                            data.push(actions.field(arg(&mut words)?, 1)?[0]);
                        }
                        return Ok(encode(&data));
                    }
                    _ => {
                        let id: usize = arg(&mut words)?;
                        let count: usize = arg(&mut words)?;
                        let first = arg(&mut words)?;
                        let budget = arg(&mut words)?;
                        if !(1..=16_777_216).contains(&count) {
                            return Err("invalid reverse length".into());
                        }
                        let samples: usize = if op == "reverse_observed" {
                            arg(&mut words)?
                        } else {
                            0
                        };
                        if samples > linear::MAX_SAMPLES {
                            return Err("too many reverse observations".into());
                        }
                        let clock = values(r, 2 * count)?;
                        let weights = values(r, 3 * samples)?;
                        let root = self.slots.get(&id).ok_or("missing reverse checkpoint")?;
                        let mut report =
                            actions.pullback(e, id, root, &clock, first, budget, &weights)?;
                        report[2] += (checkpoint_bytes(&e.state, &self.slots)
                            + std::mem::size_of_val(clock.as_slice()))
                            as f64;
                        return Ok(encode(&report));
                    }
                }
                return Ok(Vec::new());
            }
            "replay" | "linear_replay" | "record_replay" => {
                if op == "record_replay" && e.history.steps() == 0 {
                    return Err("hydraulic history unavailable".into());
                }
                let count: usize = arg(&mut words)?;
                if !(1..=4096).contains(&count) {
                    return Err("invalid replay count".into());
                }
                let fixed = values(r, 2 * count)?;
                let actions = if op == "linear_replay" {
                    Some(
                        self.actions
                            .as_mut()
                            .ok_or("prepare linearize=True first")?,
                    )
                } else {
                    None
                };
                return Ok(encode(&e.run(0., count, false, false, &fixed, actions)?));
            }
            "pressure_system" | "pressure_jvp" | "pressure_vjp" => {
                let planes = match op {
                    "pressure_system" => 0,
                    "pressure_jvp" => 3,
                    _ => 1,
                };
                let inputs = values(r, planes * n)?;
                if e.failed {
                    return Err("restore a checkpoint after a failed interval".into());
                }
                let pressure = e.gravity.as_mut().ok_or("gravity was not requested")?;
                return Ok(encode(&pressure.action(&e.grid, op, &inputs)?));
            }
            "metrics" => {
                let m = &e.metrics;
                let checkpoint_bytes = checkpoint_bytes(&e.state, &self.slots);
                let checkpoints = self.slots.len();
                let (prep, solve) = match &e.gravity {
                    Some(p) => (p.stats.prepare_s, p.stats.solve_s),
                    None => (0., 0.),
                };
                return Ok(format!(r#"{{"cells":{},"faces":{},"list_s":{},"dense_trials":{},"compact_trials":{},"unit_donor_cells":{},"fused_budgets":{},"pressure_prepare_s":{prep},"pressure_s":{solve},"checkpoints":{checkpoints},"checkpoint_bytes":{checkpoint_bytes},"sweep_s":{},"phase_s":{:?}}}"#,
                    m.cells,m.faces,m.lists,m.dense,m.compact,m.unit_donor_cells,m.fused_budgets,m.sweep_s,m.phases).into_bytes());
            }
            "fields" | "volume" | "discharge" => {
                let (start, len) = if op == "fields" {
                    let first: usize = arg(&mut words)?;
                    let count: usize = arg(&mut words)?;
                    if first > 7 || count > 8 - first {
                        return Err("invalid fields".into());
                    }
                    (first * n, count * n)
                } else {
                    (8 * n + usize::from(op == "volume") * nf, nf)
                };
                let mut bytes = Vec::with_capacity(8 * len);
                for i in start..start + len {
                    bytes.extend_from_slice(&at(e, i)?.to_le_bytes());
                }
                return Ok(bytes);
            }
            "gauges" => {
                let mut result = Vec::new();
                while words.clone().next().is_some() {
                    result.push(at(e, arg(&mut words)?)?);
                }
                return Ok(encode(&result));
            }
            "checkpoint" => {
                if e.failed {
                    return Err("restore a checkpoint before saving".into());
                }
                self.next += 1;
                self.slots.insert(self.next, e.state.clone());
                e.history.checkpoint(self.next);
                return Ok(encode(&[self.next as f64]));
            }
            "release" => {
                let id: usize = arg(&mut words)?;
                self.slots.remove(&id);
                e.history.release(id);
            }
            "restore" => {
                let id: usize = arg(&mut words)?;
                e.restore(self.slots.get(&id).ok_or("unknown checkpoint")?);
                e.failed = false;
            }
            // Earlier CPU clients sent non-default options after binding.
            "scheme" => {
                if !self.slots.is_empty() || e.metrics.cells != 0 {
                    return Err("select face options during preparation".into());
                }
                let stage = match words.next() {
                    Some("velocity_extrapolation") => Stage::Velocity,
                    Some("discharge_extrapolation") => Stage::Discharge,
                    Some("characteristic") => Stage::Characteristic,
                    _ => return Err("invalid stage momentum".into()),
                };
                let constant_free = match words.next() {
                    Some("constant") => true,
                    Some("one_sided") => false,
                    _ => return Err("invalid outflow reconstruction".into()),
                };
                let low_froude = match words.next() {
                    Some("low_froude_hll") => true,
                    Some("contact_hll") => false,
                    _ => return Err("invalid flux scheme".into()),
                };
                if e.gravity.is_some() && (constant_free || low_froude) {
                    return Err("gravity requires one-sided contact HLL".into());
                }
                e.grid.stage = stage;
                e.grid.constant_free = constant_free;
                e.grid.low_froude = low_froude;
            }
            "route_contact" => {
                if !self.slots.is_empty() || e.grid.routed {
                    return Err("configure contact demand during preparation".into());
                }
                e.grid.routed = true;
            }
            "track_hazard" => {
                let data = values(r, 2 * n)?;
                if !self.slots.is_empty() || !e.state.hazard.is_empty() {
                    return Err("enable hazard diagnostics before taking checkpoints".into());
                }
                let mut hazard = vec![[0.; 2]; e.state.water.len()];
                for i in 0..n {
                    let k = e.grid.at(i % e.grid.nx, i / e.grid.nx);
                    let entry = [data[i], data[n + i]];
                    if entry[0] < 0. || entry[1] < 0. || (!e.grid.geo[k].live && entry != [0.; 2]) {
                        return Err("invalid hazard history".into());
                    }
                    hazard[k] = entry;
                }
                e.state.hazard = hazard;
                e.initial_hazard()?;
            }
            "allocated" => {
                let total = e.allocated()
                    + checkpoint_bytes(&e.state, &self.slots)
                    + self.actions.as_ref().map_or(0, linear::Actions::bytes);
                return Ok(total.to_string().into_bytes());
            }
            "hazard" => {
                if e.state.hazard.is_empty() {
                    return Err("hazard tracking is disabled".into());
                }
                let mut data = vec![0.; 2 * n];
                for i in 0..n {
                    let k = e.grid.at(i % e.grid.nx, i / e.grid.nx);
                    [data[i], data[n + i]] = e.state.hazard[k];
                }
                return Ok(encode(&data));
            }
            "initial_state" => {
                let q = values(r, 3 * n)?;
                if e.state.steps != 0 {
                    return Err("restore an initial checkpoint first".into());
                }
                for i in 0..n {
                    let k = e.grid.at(i % e.grid.nx, i / e.grid.nx);
                    if q[i] < 0.
                        || (!e.grid.geo[k].live && q[i] != 0.)
                        || (q[i] == 0. && (q[n + i] != 0. || q[2 * n + i] != 0.))
                    {
                        return Err("invalid dry or inactive initial cell".into());
                    }
                }
                for i in 0..n {
                    let k = e.grid.at(i % e.grid.nx, i / e.grid.nx);
                    e.state.water[k] = Water {
                        q: [q[i], q[n + i], q[2 * n + i]],
                        peak: q[i],
                        ..Water::default()
                    };
                }
                e.state.initial = e.grid.totals(&e.state.water)[0];
                e.state.hazard.fill([0.; 2]);
                e.initial_hazard()?;
                e.refresh();
            }
            "manning" | "sources" | "stages" | "multiplier" | "soil" => {
                let names: &[&str] = match op {
                    "manning" => &["n"],
                    "sources" => &["rain", "sink"],
                    "stages" => &["stage_x", "stage_y"],
                    "multiplier" => &["mult"],
                    _ => &["f0", "fd", "cond"],
                };
                for field in names {
                    plane(r, &e.grid, &mut e.state, field)?;
                }
                if matches!(op, "sources" | "multiplier") {
                    e.refresh();
                }
            }
            "rain_rates" | "levels_x" | "levels_y" => {
                let index = match op {
                    "rain_rates" => 0,
                    "levels_x" => 1,
                    _ => 2,
                };
                let curve = &mut e.state.curves[index];
                curve.value = values(r, curve.time.len())?;
            }
            _ => return Err("unknown CPU surface request".into()),
        }
        if op != "release" {
            if let Some(p) = &mut e.gravity {
                p.ready = false;
            }
        }
        Ok(vec![])
    }
}

fn reply(w: &mut impl Write, result: Result<Vec<u8>>) -> io::Result<()> {
    let (status, bytes) = match result {
        Ok(b) => ("ok", b),
        Err(e) => ("error", e.into_bytes()),
    };
    writeln!(w, "{status} {}", bytes.len())?;
    w.write_all(&bytes)?;
    w.flush()
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let threads: usize = args
        .next()
        .expect("thread count")
        .parse()
        .expect("integer thread count");
    assert!((1..=256).contains(&threads));
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("CPU thread pool");
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mode = match args.next().as_deref() {
        Some("leaf") => return leaf::serve(&mut input, &mut output),
        Some("dense") => Mode::Dense,
        Some("compact") => Mode::Compact,
        Some("auto") => Mode::Auto,
        _ => panic!("invalid CPU mode"),
    };
    let mut engine = match load(&mut input, mode) {
        Ok(e) => e,
        Err(error) => return reply(&mut output, Err(error)),
    };
    let method = args.next().unwrap_or_default();
    let projected_actions =
        method == "--surface-linear-gravity" || method == "--surface-linear-local";
    let linearize = projected_actions || method == "--surface-linear";
    let local = method == "--surface-local" || method == "--surface-linear-local";
    let implicit = projected_actions || local || method == "--surface-gravity";
    if implicit {
        let g = &engine.grid;
        let [dx, dy] = g.geo[g.at(0, 0)].size;
        if dx != dy
            || g.graded
            || g.limiter != 0
            || g.directional
            || g.constant_free
            || g.low_froude
        {
            return reply(
                &mut output,
                Err("gravity requires uniform square adaptive Hancock".into()),
            );
        }
        let layout = match args.next().as_deref() {
            Some("dense") => pressure::Layout::Dense,
            Some("packed") => pressure::Layout::Packed,
            Some("auto") => pressure::Layout::Auto,
            _ => return reply(&mut output, Err("invalid pressure layout".into())),
        };
        let polynomial = match args.next().as_deref() {
            Some("chebyshev") => true,
            Some("pcg") => false,
            _ => return reply(&mut output, Err("invalid pressure solver".into())),
        };
        engine.gravity = Some(gravity::Gravity::new(
            g, layout, local, polynomial, linearize,
        ));
    } else if !linearize && method != "--surface-options" && !method.is_empty() {
        return reply(&mut output, Err("unsupported CPU surface method".into()));
    }
    if linearize && !engine.state.records.pumps.is_empty() {
        return reply(
            &mut output,
            Err("linear actions for pumps are unavailable".into()),
        );
    }
    let actions = if linearize {
        if engine.grid.mode != Mode::Dense {
            return reply(
                &mut output,
                Err("linearization needs dense execution".into()),
            );
        }
        let g = &engine.grid;
        let mut bed = Vec::with_capacity(g.nx * g.ny);
        for y in 0..g.ny {
            for x in 0..g.nx {
                bed.push(g.geo[g.at(x, y)].bed);
            }
        }
        engine.state.bed = std::sync::Arc::new(bed);
        Some(linear::Actions::new(&engine))
    } else {
        None
    };
    if projected_actions && engine.network.is_none() {
        engine.history = linear::History::pressure(engine.state.water.len());
    } else if linearize && engine.network.is_none() {
        engine.history = match linear::History::explicit(&engine.grid) {
            Ok(tape) => tape,
            Err(error) => return reply(&mut output, Err(error)),
        };
    }
    let spacing = engine.history.spacing();
    let history_bytes = engine.history.bytes();
    let retain = engine.history.steps() > 0;
    let tape = engine.history.steps().max(1);
    let samples = if linearize { linear::MAX_SAMPLES } else { 0 };
    let network = engine.network.is_some();
    let openings = linearize && network;
    let settings = format!(
        r#"{{"device":"Rust CPU","threads":{threads},"allocated_bytes":{},"pipeline_s":0,
        "surface_hydraulic_actions":{linearize},"surface_pressure_actions":{implicit},"surface_implicit_gravity":{implicit},"surface_local_switching":{local},
        "surface_reverse_seeds":{samples},"surface_tape_steps":{tape},"surface_record_replay":{retain},
        "surface_tape_stride":{spacing},"surface_tape_bytes":{history_bytes},
        "surface_direction_ranges":{linearize},"surface_bed_control":{linearize},"surface_bed_gauges":true,
        "surface_structures":{network},"surface_opening_actions":{openings},"surface_controls":true,"surface_initial_state":true,"surface_stage_controls":true,"surface_replay_steps":4096}}"#,
        engine.allocated() + actions.as_ref().map_or(0, linear::Actions::bytes)
    );
    reply(&mut output, Ok(settings.into_bytes()))?;
    let mut session = Session {
        engine,
        actions,
        slots: HashMap::new(),
        next: 0,
    };
    let mut command = String::new();
    loop {
        command.clear();
        if input.read_line(&mut command)? == 0 {
            break;
        }
        reply(&mut output, session.request(&command, &mut input))?;
    }
    Ok(())
}
