// SPDX-License-Identifier: AGPL-3.0-only
//! Fixed-clock actions for the single-rate signed mesh. The trajectory worker
//! owns one immutable initial state and rewinds it for each control trial.
//! Adapted from FloodWarp by Lincoln Agritech Ltd and Patrick Durney.
use super::*;
use crate::linear::algebra::{Jet, Local};
use crate::{arg, encode, integer, values};
use std::io::BufRead;
use std::str::SplitWhitespace;
mod cells;
mod faces;
mod predict;
mod projected;
mod replay;

type Vector<const N: usize> = [Jet<N>; 3];
type Slope<const N: usize> = [Jet<N>; 4];

// The first seven cell planes and the face volume follow leaf_gauges.
// A control vector has q, bed, Manning n, rain, sink and exterior values.
// The scratch row contains base q and loss, midpoint q and slopes, and
// the donor scale. A face has three flux components and two pressures.
#[derive(Clone, Copy)]
struct Layout {
    n: usize,
    m: usize,
    interior: usize,
    fields: usize,
    end: usize,
}
impl Layout {
    fn new(e: &Engine) -> Self {
        let n = e.state.len();
        let m = e.faces.len();
        let interior = e.mesh.interior;
        let fields = 11 * n + 2 * m - interior;
        Self {
            n,
            m,
            interior,
            fields,
            end: fields + 16 * n + 5 * m,
        }
    }
    fn cell(self, i: usize) -> usize {
        self.fields + 16 * i
    }
    fn face(self, k: usize) -> usize {
        self.fields + 16 * self.n + 5 * k
    }
    fn param(self, i: usize, plane: usize) -> usize {
        (7 + plane) * self.n + self.m + i
    }
    fn volume(self, k: usize) -> usize {
        7 * self.n + k
    }
    fn exterior(self, k: usize) -> usize {
        self.param(k - self.interior, 4)
    }
    fn q(self, i: usize) -> [usize; 3] {
        [i, self.n + i, 2 * self.n + i]
    }
    fn count(self) -> usize {
        7 * self.n + self.m - self.interior
    }
    fn address(self, id: usize) -> usize {
        if id < 3 * self.n {
            id
        } else {
            id + 4 * self.n + self.m
        }
    }
}

struct Window {
    stop: usize,
    begin: usize,
    end: usize,
}

#[derive(Default)]
struct Frame {
    values: Vec<Q>,
    ids: Vec<usize>,
}

pub(super) struct Trajectory {
    l: Layout,
    clock: Vec<f64>,
    windows: Vec<Window>,
    codes: Vec<usize>,
    initial: Vec<State>,
    controls: Vec<f64>,
    trial: Vec<f64>,
    modified: u8,
    cached_budget: usize,
    data: Vec<f64>,
    raw: Vec<Interface>,
    initial_ids: Vec<usize>,
    roots: Vec<Frame>,
    steps: usize,
    extra_bytes: usize,
}

fn finite_value(v: &f64) -> bool {
    v.is_finite()
}

fn sample(e: &Engine, l: Layout, id: usize) -> f64 {
    let i = id % l.n;
    match id / l.n {
        j @ 0..=2 => e.state[i].q[j],
        j @ 3..=6 => e.state[i].totals[j - 3],
        _ if id < l.param(0, 0) => e.volume[id - 7 * l.n],
        _ => e.mesh.sites[id - l.param(0, 0)].bed,
    }
}

pub(super) fn record(
    e: &mut Engine,
    r: &mut impl BufRead,
    mut words: SplitWhitespace,
) -> Result<Vec<u8>> {
    let rows = arg::<usize>(&mut words)?;
    let count = arg::<usize>(&mut words)?;
    let mut limit = arg::<usize>(&mut words)?;
    if e.pressure.as_ref().is_some_and(automatic_pressure)
        || e.two.is_some()
        || e.trajectory.is_some()
    {
        return Err("expected a fresh single-rate trajectory with a fixed method".into());
    }
    if !(1..=65536).contains(&rows)
        || count < rows
        || count > crate::linear::MAX_SAMPLES
        || !(1..=1 << 24).contains(&limit)
    {
        return Err("invalid trajectory dimensions".into());
    }
    let l = Layout::new(e);
    let durations = values(r, rows)?;
    let mut sizes = Vec::with_capacity(rows);
    for _ in 0..rows {
        sizes.push(integer(r)?);
    }
    if sizes.contains(&0) || sizes.iter().sum::<usize>() != count {
        return Err("invalid gauge grouping".into());
    }
    let mut codes = Vec::with_capacity(count);
    for _ in 0..count {
        let id = integer(r)?;
        if id >= l.param(0, 1) {
            return Err("invalid local sample address".into());
        }
        codes.push(id);
    }
    let mut controls = vec![0.; l.count()];
    for (i, s) in e.mesh.sites.iter().enumerate() {
        for j in 0..3 {
            controls[j * l.n + i] = e.state[i].q[j];
        }
        for (j, value) in [s.bed, s.control.n, s.control.rain, s.control.sink]
            .into_iter()
            .enumerate()
        {
            controls[(3 + j) * l.n + i] = value;
        }
    }
    for (j, edge) in e.mesh.edges[l.interior..].iter().enumerate() {
        controls[7 * l.n + j] = edge.value;
    }
    let mut rows_pressure = 0;
    let mut extra_bytes = 0;
    if let Some(p) = &mut e.pressure {
        rows_pressure = p.ids.len();
        p.loaded.resize(rows_pressure, false);
        p.candidate.resize(p.faces.len(), Face::default());
        extra_bytes = p.candidate.capacity() * std::mem::size_of::<Face>() + p.loaded.capacity();
    }
    let initial = e.state.clone();
    let mut windows = Vec::with_capacity(rows);
    let mut reply = vec![0.; 4 + rows + count];
    let mut begin = 0;
    e.recording = Some(Vec::new());
    for (row, dt) in durations.into_iter().enumerate() {
        let summary = e.run(dt, limit, true, false, false, row != 0)?;
        limit -= summary[1] as usize;
        let stop = e.recording.as_ref().unwrap().len();
        let end = begin + sizes[row];
        windows.push(Window { stop, begin, end });
        reply[0] += summary[1];
        reply[1] += summary[2];
        reply[2] += summary[7];
        reply[4 + row] = stop as f64;
        for j in begin..end {
            reply[4 + rows + j] = sample(e, l, codes[j]);
        }
        begin = end;
    }
    let clock = e.recording.take().unwrap();
    reply.extend_from_slice(&clock);
    if clock.len() != reply[0] as usize || !reply.iter().all(finite_value) {
        return Err("invalid local forward record".into());
    }
    // Two short scratch ranges hold the local incidence reductions.
    let t = Trajectory {
        l,
        clock,
        windows,
        codes,
        initial,
        trial: controls.clone(),
        modified: 0,
        cached_budget: 0,
        controls,
        data: vec![0.; l.end + 16 + rows_pressure],
        extra_bytes,
        raw: Vec::new(),
        initial_ids: Vec::new(),
        roots: Vec::new(),
        steps: 0,
    };
    reply[3] = t.bytes() as f64;
    e.trajectory = Some(t);
    Ok(encode(&reply))
}

// Replace only selected continuous planes. A failed hydraulic trial can
// be retried: bind() always reinstates both the initial and static data.
fn ranges(r: &mut impl BufRead, l: Layout, dst: &mut [f64], direction: bool) -> Result<(u8, bool)> {
    let count = integer(r)?;
    if count > 8 {
        return Err("invalid local control count".into());
    }
    let mut seen = 0u8;
    let mut same = true;
    for _ in 0..count {
        let j = integer(r)?;
        if j >= 8 || seen & (1 << j) != 0 {
            return Err("invalid local control plane".into());
        }
        seen |= 1 << j;
        let size = if j < 7 { l.n } else { l.m - l.interior };
        let start = if direction {
            l.address(j * l.n)
        } else {
            j * l.n
        };
        for v in &mut dst[start..start + size] {
            let value = crate::number(r)?;
            same &= v.to_bits() == value.to_bits();
            *v = value;
        }
    }
    Ok((seen, same))
}

pub(super) fn request(
    e: &mut Engine,
    r: &mut impl BufRead,
    command: &str,
    mut words: SplitWhitespace,
) -> Result<Vec<u8>> {
    let mut t = e
        .trajectory
        .take()
        .ok_or("record the local trajectory first")?;
    let l = t.l;
    let budget = arg::<usize>(&mut words)?;
    if budget > 32 {
        return Err("too many local checkpoints".into());
    }
    let mask = match words.next() {
        None => u8::MAX,
        Some(token) if command == "leaf-vjp" => match token.parse::<u8>() {
            Ok(value) => value,
            Err(_) => return Err("invalid gradient mask".into()),
        },
        Some(_) => return Err("gradient selection requires a reverse action".into()),
    };
    if mask == 0 || words.next().is_some() {
        return Err("invalid gradient mask".into());
    }
    // Each request supplies absolute replacements. If a previous plane
    // is omitted, restore its original values before any physical check.
    // A forward checkpoint is valid only at identical replacement bits,
    // plane set, immutable clock and checkpoint budget.
    let (modified, same) = ranges(r, l, &mut t.trial, false)?;
    let reuse = command == "leaf-vjp"
        && budget > 0
        && budget == t.cached_budget
        && same
        && modified == t.modified;
    t.cached_budget = 0;
    let removed = t.modified & !modified;
    for plane in 0..8 {
        if removed & (1 << plane) != 0 {
            let start = plane * l.n;
            let end = if plane == 7 { l.count() } else { start + l.n };
            t.trial[start..end].copy_from_slice(&t.controls[start..end]);
        }
    }
    t.modified = modified;
    if command != "leaf-replay" {
        t.data.fill(0.);
    }
    let mut weights = Vec::new();
    if command == "leaf-jvp" {
        ranges(r, l, &mut t.data, true)?;
    } else if command == "leaf-vjp" {
        weights = values(r, t.codes.len())?;
    }
    let result = t.action(e, command, budget, &weights, mask, reuse);
    if result.is_ok() && command == "leaf-replay" {
        t.cached_budget = budget;
    }
    e.trajectory = Some(t);
    match result {
        Ok(result) => Ok(encode(&result)),
        Err(msg) => Err(format!("{}: {msg}", gauges::ROLLBACK)),
    }
}

impl Trajectory {
    fn bytes(&self) -> usize {
        use std::mem::size_of_val as bytes;
        let mut size = self.extra_bytes
            + bytes(self.initial.as_slice())
            + bytes(self.controls.as_slice())
            + bytes(self.trial.as_slice())
            + bytes(self.clock.as_slice())
            + bytes(self.windows.as_slice())
            + bytes(self.codes.as_slice())
            + bytes(self.data.as_slice())
            + self.raw.capacity() * std::mem::size_of::<Interface>()
            + self.initial_ids.capacity() * std::mem::size_of::<usize>();
        for row in &self.roots {
            size += row.values.capacity() * std::mem::size_of::<Q>()
                + row.ids.capacity() * std::mem::size_of::<usize>();
        }
        size
    }

    fn bind(&mut self, e: &mut Engine, reverse: bool) -> Result<()> {
        let n = self.l.n;
        let x = &self.trial;
        self.steps = 0;
        if let Some(p) = &mut e.pressure {
            p.stats = projection::Statistics::default();
        }
        self.initial_ids.clear();
        e.valid_ids = false;
        e.volume.fill(0.);
        e.state.copy_from_slice(&self.initial);
        for (i, s) in e.mesh.sites.iter_mut().enumerate() {
            e.state[i].q = [x[i], x[n + i], x[2 * n + i]];
            if reverse && self.initial_ids.len() < n / 2 && e.state[i].q != [0.; 3] {
                self.initial_ids.push(i);
            }
            s.bed = x[3 * n + i];
            s.control.n = x[4 * n + i];
            s.control.rain = x[5 * n + i];
            s.control.sink = x[6 * n + i];
            if x[i] < 0. || s.control.n < 0. || s.control.rain < 0. || s.control.sink < 0. {
                return Err("negative local input".into());
            }
        }
        for (i, edge) in e.mesh.edges[self.l.interior..].iter_mut().enumerate() {
            edge.value = x[7 * n + i];
            if edge.kind >= 4 && edge.value <= 0. {
                return Err("invalid local boundary rate".into());
            }
        }
        Ok(())
    }
}

// Reuse one row in the tangent or transpose. The caller is responsible
// for zeroing the output tangent or consuming the reverse seed.
fn add<const R: bool>(v: &mut [f64], out: usize, input: usize, weight: f64) {
    if R {
        v[input] += weight * v[out];
    } else {
        v[out] += weight * v[input];
    }
}
