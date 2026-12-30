// SPDX-License-Identifier: AGPL-3.0-only
//! One mesh upload, resident state, and one transaction per water interval.
//! Cell geometry and interface moments are prepared in FloodWarp.
use super::*;
use crate::{arg, encode, integer, number, reply};
use std::io::{self, BufRead, Write};

fn endpoint(value: usize) -> usize {
    if value == 0 {
        NONE
    } else {
        value - 1
    }
}

fn load(r: &mut impl BufRead) -> Result<Engine> {
    let n = integer(r)?;
    let m = integer(r)?;
    let interior = integer(r)?;
    let rule = integer(r)?;
    let gravity = number(r)?;
    let dry = number(r)?;
    let cfl = number(r)?;
    let minimum = number(r)?;
    let maximum = number(r)?;
    if n == 0
        || n > 4_000_000
        || m == 0
        || m > 6 * n
        || interior > m
        || rule > 2
        || gravity <= 0.
        || dry < 0.
        || cfl <= 0.
        || cfl > 1.
        || minimum < 0.
        || maximum <= 0.
        || minimum > maximum
    {
        return Err("invalid local hydraulic dimensions or time controls".into());
    }
    let mut sites = Vec::with_capacity(n);
    for _ in 0..n {
        let bed = number(r)?;
        let rough = number(r)?;
        let area = number(r)?;
        let width = [number(r)?, number(r)?];
        let skew = [number(r)?, number(r)?, number(r)?, number(r)?];
        if area <= 0. || width[0] <= 0. || width[1] <= 0. || rough < 0. {
            return Err("invalid local cell geometry or roughness".into());
        }
        sites.push(Site {
            bed,
            width,
            area,
            skew,
            complete: 0,
            boundary: false,
            projected: false,
            aligned: [u32::MAX; 4],
            control: Rates {
                n: rough,
                ..Rates::default()
            },
        });
    }
    for s in &mut sites {
        s.complete = integer(r)?;
        if s.complete > 3 {
            return Err("invalid local coverage".into());
        }
    }
    let mut edges = Vec::with_capacity(m);
    let mut offsets = vec![0usize; n + 1];
    for k in 0..m {
        let a = integer(r)?;
        let b = integer(r)?;
        let axis = integer(r)?;
        if a > n || b > n || a == b || axis > 1 || (a > 0 && b > 0) != (k < interior) {
            return Err("invalid signed local interface".into());
        }
        if a != 0 {
            offsets[a] += 1;
        }
        if b != 0 {
            offsets[b] += 1;
        }
        edges.push(Edge {
            ends: [endpoint(a), endpoint(b)],
            axis,
            span: 0.,
            width: 0.,
            offset: [0.; 4],
            kind: 0,
            value: 0.,
        });
    }
    for e in &mut edges {
        e.span = number(r)?;
        e.width = number(r)?;
        if e.width <= 0. || e.span <= 0. {
            return Err("invalid local interface span".into());
        }
        for x in &mut e.offset {
            *x = number(r)?;
        }
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut next = offsets[..n].to_vec();
    let mut links = vec![Link::default(); m + interior];
    // Stable positive incidences then stable negative incidences per row.
    for side in 0..2 {
        for (k, edge) in edges.iter().enumerate() {
            let i = edge.ends[side];
            if i == NONE {
                continue;
            }
            links[next[i]] = Link::new(k, edge, side);
            next[i] += 1;
        }
    }
    for link in &mut links {
        if link.face() < interior {
            link.metric = number(r)?;
        }
    }
    // As in local_fv2.py, only exact unit moments can bypass the
    // general stencil. Partial, skew, graded and split sides retain it.
    for (i, site) in sites.iter_mut().enumerate() {
        let row = &links[offsets[i]..offsets[i + 1]];
        if site.complete != 3 || row.len() != 4 || site.skew != [0.; 4] {
            continue;
        }
        let mut ids = [u32::MAX; 4];
        for link in row {
            let unit = if link.side() == 0 { 1. } else { -1. };
            if link.metric == unit {
                ids[2 * link.axis() + 1 - link.side()] = link.neighbor;
            }
        }
        if !ids.contains(&u32::MAX) {
            site.aligned = ids;
        }
    }
    let physics = Physics {
        gravity,
        dry,
        mixed: false,
    };
    Ok(Engine::new(Mesh {
        physics,
        cfl,
        minimum,
        maximum,
        rule,
        interior,
        sites,
        edges,
        offsets,
        links,
    }))
}

fn controls(mesh: &mut Mesh, r: &mut impl BufRead) -> Result<()> {
    for s in &mut mesh.sites {
        s.control.rain = number(r)?;
        s.control.sink = number(r)?;
        if s.control.rain < 0. || s.control.sink < 0. {
            return Err("negative local source".into());
        }
    }
    boundaries(mesh, r)
}

fn boundaries(mesh: &mut Mesh, r: &mut impl BufRead) -> Result<()> {
    for e in &mesh.edges[mesh.interior..] {
        mesh.sites[e.ends[0].min(e.ends[1])].boundary = false;
    }
    for e in &mut mesh.edges[mesh.interior..] {
        e.kind = integer(r)?;
        if !(1..=5).contains(&e.kind) {
            return Err("invalid exterior type".into());
        }
        if e.kind == 3 || e.kind == 4 {
            mesh.sites[e.ends[0].min(e.ends[1])].boundary = true;
        }
    }
    for e in &mut mesh.edges[mesh.interior..] {
        e.value = number(r)?;
        if e.kind >= 4 && e.value <= 0. {
            return Err("invalid rating or discharge".into());
        }
    }
    Ok(())
}

fn upload(state: &mut [State], r: &mut impl BufRead, separate: bool) -> Result<()> {
    for s in &mut *state {
        s.q = [number(r)?, number(r)?, number(r)?];
        if s.q[0] < 0. {
            return Err("negative starting depth".into());
        }
        if !separate {
            for t in &mut s.totals {
                *t = number(r)?;
            }
        }
    }
    if separate {
        for s in state {
            for t in &mut s.totals {
                *t = number(r)?;
            }
        }
    }
    Ok(())
}

// Gauge histories validate one contiguous FP64 frame before encoding.
// Ordinary output writes little-endian bytes directly to the reply buffer.
pub(super) trait Reply {
    fn put(&mut self, values: &[f64]);
}
impl Reply for Vec<f64> {
    fn put(&mut self, values: &[f64]) {
        self.extend_from_slice(values);
    }
}
impl Reply for Vec<u8> {
    fn put(&mut self, values: &[f64]) {
        for v in values {
            self.extend_from_slice(&v.to_le_bytes());
        }
    }
}
impl Engine {
    pub(super) fn accepted(&self, frame: &mut impl Reply) {
        if self.separate_fields {
            for cell in &self.state {
                frame.put(&cell.q);
            }
            for cell in &self.state {
                frame.put(&cell.totals);
            }
        } else {
            for cell in &self.state {
                frame.put(&cell.q);
                frame.put(&cell.totals);
            }
        }
    }
}

fn request(engine: &mut Engine, r: &mut impl BufRead, line: &str) -> Result<Vec<u8>> {
    let mut words = line.split_whitespace();
    let operation = words.next();
    if engine.trajectory.is_some()
        && !matches!(
            operation,
            Some("leaf-replay" | "leaf-jvp" | "leaf-vjp" | "statistics")
        )
    {
        return Err("worker reserved for a fixed trajectory".into());
    }
    if matches!(
        operation,
        Some("planes" | "controls" | "state" | "state-fields")
    ) {
        engine.valid_ids = false;
    }
    if matches!(
        operation,
        Some("state" | "state-fields" | "pressure" | "subcycle" | "trajectory")
    ) {
        engine.saved.ready = false;
    }
    match operation {
        Some("trajectory") => linear::record(engine, r, words),
        Some(command @ ("leaf-replay" | "leaf-jvp" | "leaf-vjp")) => {
            linear::request(engine, r, command, words)
        }
        Some("separate-fields") => {
            engine.separate_fields = true;
            Ok(vec![])
        }
        Some("planes") => {
            let mask = arg::<usize>(&mut words)?;
            if !(1..=7).contains(&mask) {
                return Err("invalid forcing mask".into());
            }
            for field in [1, 2] {
                if mask & field == 0 {
                    continue;
                }
                for site in &mut engine.mesh.sites {
                    let rate = number(r)?;
                    if rate < 0. {
                        return Err("negative local source".into());
                    }
                    if field == 1 {
                        site.control.rain = rate;
                    } else {
                        site.control.sink = rate;
                    }
                }
            }
            if mask & 4 != 0 {
                boundaries(&mut engine.mesh, r)?;
            }
            Ok(vec![])
        }
        Some("controls") => {
            controls(&mut engine.mesh, r)?;
            Ok(vec![])
        }
        Some("undo") => {
            engine.undo_interval()?;
            Ok(vec![])
        }
        Some("state" | "state-fields") => {
            upload(&mut engine.state, r, operation == Some("state-fields"))?;
            Ok(vec![])
        }
        Some("pressure") => {
            if engine.two.is_some() {
                return Err("configure pressure before subcycling".into());
            }
            let n = arg::<usize>(&mut words)?;
            let levels = arg::<usize>(&mut words)?;
            let auto = arg::<usize>(&mut words)? != 0;
            if n == 0 || n > engine.state.len() || !(1..=3).contains(&levels) {
                return Err("invalid local pressure dimensions".into());
            }
            let mut ids = Vec::with_capacity(n);
            for _ in 0..n {
                ids.push(integer(r)?);
            }
            let mut rows = n;
            let mut parents = Vec::new();
            for _ in 1..levels {
                let mut p = Vec::with_capacity(rows);
                let mut count = 0;
                for _ in 0..rows {
                    let parent = integer(r)?;
                    if parent >= rows {
                        return Err("invalid aggregate ID".into());
                    }
                    count = count.max(parent + 1);
                    p.push(parent);
                }
                parents.push(p);
                rows = count;
            }
            let pressure = Projection::new(&engine.mesh, ids, &parents, auto)?;
            // A compact pressure interval must own every incident face
            // of every packed row, even when its initial depth is zero.
            // Leave the automatic occupancy survey entirely hydraulic.
            for site in &mut engine.mesh.sites {
                site.projected = false;
            }
            if !auto {
                for &i in &pressure.ids {
                    engine.mesh.sites[i].projected = true;
                }
            }
            engine.valid_ids = false;
            engine.pressure = Some(pressure);
            Ok(vec![])
        }
        Some("subcycle") => {
            let count = arg::<usize>(&mut words)?;
            if count == 0 || count >= engine.state.len() {
                return Err("invalid subcycle size".into());
            }
            let mut ids = Vec::with_capacity(count);
            for _ in 0..count {
                ids.push(integer(r)?);
            }
            engine.two = Some(subcycle::Subcycle::new(
                &engine.mesh,
                ids,
                engine.pressure.as_ref(),
            )?);
            Ok(vec![])
        }
        Some("fast-cap") => {
            let maximum = arg::<f64>(&mut words)?;
            if !maximum.is_finite() || maximum <= 0. || maximum < engine.mesh.minimum {
                return Err("invalid maximum fast timestep".into());
            }
            let sub = engine.two.as_mut().ok_or("fast cap requires subcycling")?;
            sub.maximum = maximum.min(engine.mesh.maximum);
            Ok(vec![])
        }
        Some("warm") => {
            let enabled = arg::<usize>(&mut words)?;
            if enabled > 1 || engine.two.is_none() {
                return Err("warm pressure requires subcycling".into());
            }
            let p = engine.pressure.as_mut().ok_or("missing pressure system")?;
            p.warm = enabled != 0;
            Ok(vec![])
        }
        Some("policy") => {
            let measured = arg::<usize>(&mut words)?;
            let feedback = arg::<usize>(&mut words)?;
            if (measured == 1 && !engine.pressure.as_ref().is_some_and(automatic_pressure))
                || measured > 1
                || feedback > 1
                || (feedback == 1 && engine.two.is_none())
            {
                return Err(
                    "invalid CPU policy or unavailable pressure or subcycle operator".into(),
                );
            }
            engine.measured = measured == 1;
            engine.feedback = feedback == 1;
            Ok(vec![])
        }
        Some("statistics") => {
            let mut stats = vec![0.; 12];
            if let Some(sub) = &engine.two {
                stats[9] = sub.fast as f64;
                stats[10] = sub.steps as f64;
                stats[11] = sub.rejected as f64;
            }
            if let Some(p) = &engine.pressure {
                let s = &p.stats;
                stats[..8].copy_from_slice(&[
                    p.ids.len() as f64,
                    p.levels as f64,
                    s.solves as f64,
                    s.iterations as f64,
                    s.ratio,
                    s.assembly,
                    s.solve,
                    s.correction,
                ]);
            }
            stats[8] = engine.schedules.len() as f64;
            Ok(encode(&stats))
        }
        Some("schedules") => Ok(encode(engine.schedules.as_flattened())),
        Some("volume") => Ok(encode(&engine.volume)),
        Some("gauges") => gauges::request(engine, r, words),
        Some("advance") => {
            let duration = arg(&mut words)?;
            let limit = arg(&mut words)?;
            let sparse = arg::<usize>(&mut words)? != 0;
            let one = arg::<usize>(&mut words)? != 0;
            let fixed = arg::<usize>(&mut words)? != 0;
            engine.save_interval();
            let header = match engine.run(duration, limit, sparse, one, fixed, false) {
                Ok(header) => header,
                Err(reason) => {
                    engine.undo_interval()?;
                    return Err(format!("local interval rolled back: {reason}"));
                }
            };
            let width = if one { 11 } else { 7 };
            let mut frame = Vec::with_capacity(8 * (header.len() + width * engine.state.len()));
            frame.put(&header);
            engine.accepted(&mut frame);
            if one {
                frame.put(engine.exchange.as_flattened());
            }
            Ok(frame)
        }
        _ => Err("unknown leaf command".into()),
    }
}

pub fn serve(input: &mut impl BufRead, output: &mut impl Write) -> io::Result<()> {
    let mut engine = match load(input) {
        Ok(e) => e,
        Err(msg) => return reply(output, Err(msg)),
    };
    reply(
        output,
        Ok(b"leaf_gauges leaf_separate_fields leaf_planes leaf_actions leaf_projected leaf_sparse_pressure leaf_selected_gradients leaf_forward_roots leaf_undo leaf_separate_state leaf_fast_cap".to_vec()),
    )?;
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let result = request(&mut engine, input, &line);
        let failed = match &result {
            Ok(_) => false,
            Err(msg) => {
                !msg.starts_with(gauges::ROLLBACK) && !msg.starts_with("local interval rolled back")
            }
        };
        reply(output, result)?;
        // A malformed input frame can desynchronise the pipe. Only
        // errors following a complete transaction permit another call.
        if failed {
            return Ok(());
        }
    }
}
