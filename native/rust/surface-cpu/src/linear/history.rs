// SPDX-License-Identifier: AGPL-3.0-only
//! Accepted inputs for fixed-clock hydraulic actions. A retained interval
//! belongs to the checkpoint immediately preceding its first step. A
//! different root or clock requires replay from the caller's checkpoint.
use super::Saved as Row;
use super::*;
use std::mem::size_of;

struct Interval {
    id: usize,
    released: bool,
    first: usize,
    frame: usize,
}

#[derive(Default)]
pub(crate) struct History {
    pending: Option<usize>,
    recording: bool,
    multiple: bool,
    interval: Vec<Interval>,
    offset: usize,
    pitch: usize,
    width: usize,
    height: usize,
    stride: usize,
    limit: usize,
    rows: Vec<Row>,
    clock: Vec<f64>,
}

fn number(name: &str, default: usize) -> Result<usize> {
    match std::env::var(name) {
        Ok(v) => match v.parse::<usize>() {
            Ok(n) => Ok(n),
            Err(_) => Err(format!("expected an unsigned integer for {name}")),
        },
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(_) => Err(format!("invalid setting for {name}")),
    }
}

impl History {
    pub fn pressure(width: usize) -> Self {
        let capacity = (4 * 1024 * 1024 / (width * size_of::<Row>())).min(16);
        if capacity < 2 {
            return Self::default();
        }
        Self {
            width,
            height: 1,
            pitch: width,
            stride: 1,
            limit: capacity,
            interval: Vec::with_capacity(1),
            rows: Vec::with_capacity(width * capacity),
            clock: Vec::with_capacity(2 * capacity),
            ..Self::default()
        }
    }

    pub fn explicit(g: &Grid) -> Result<Self> {
        let mib = number("SURFACE_CPU_TAPE_MIB", 0)?;
        let stride = number("SURFACE_CPU_TAPE_STRIDE", 1)?;
        if mib == 0 && stride == 1 {
            return Ok(Self::default());
        }
        if !(1..=16_777_216).contains(&stride) {
            return Err("invalid hydraulic tape stride".into());
        }
        let bytes = mib
            .checked_mul(1 << 20)
            .ok_or("hydraulic tape budget overflow")?;
        // Include the exterior high faces but skip the padded lanes used
        // to align each row. Allow a separate checkpoint for every frame.
        let width = g.nx + 1;
        let height = g.ny + 1;
        let cells = width * height;
        let cost = cells * size_of::<Row>() + stride * 2 * size_of::<f64>() + size_of::<Interval>();
        let limit = (bytes / cost).min(16_777_216_usize.div_ceil(stride));
        if limit == 0 {
            return Err("hydraulic tape budget cannot hold one frame".into());
        }
        let mut tape = Self {
            width,
            height,
            stride,
            limit,
            offset: g.at(0, 0),
            pitch: g.stride,
            multiple: true,
            ..Self::default()
        };
        if tape.rows.try_reserve_exact(cells * limit).is_err()
            || tape.interval.try_reserve_exact(limit).is_err()
            || tape.clock.try_reserve_exact(2 * stride * limit).is_err()
        {
            return Err("cannot reserve hydraulic tape".into());
        }
        Ok(tape)
    }

    pub fn steps(&self) -> usize {
        self.limit * self.stride
    }

    pub fn spacing(&self) -> usize {
        self.stride.max(1)
    }

    pub fn bytes(&self) -> usize {
        self.rows.capacity() * size_of::<Row>()
            + self.clock.capacity() * size_of::<f64>()
            + self.interval.capacity() * size_of::<Interval>()
    }

    pub fn checkpoint(&mut self, id: usize) {
        self.pending = Some(id);
    }

    pub fn release(&mut self, id: usize) {
        if self.pending == Some(id) {
            self.pending = None;
        }
        if let Ok(i) = self.interval.binary_search_by_key(&id, interval_id) {
            // Slot numbers grow monotonically. Preserve that ordering
            // when a caller closes several adjacent observation roots.
            if i + 1 == self.interval.len() {
                self.recording = false;
            }
            self.interval[i].released = true;
            while matches!(self.interval.last(), Some(s) if s.released) {
                let last = self.interval.pop().unwrap();
                self.clock.truncate(last.first);
                self.rows.truncate(last.frame * self.width * self.height);
            }
        }
    }

    pub fn command(&mut self, name: &str) {
        if self.limit == 0 {
            return;
        }
        match name {
            "clock" | "record_replay" => {
                if let Some(id) = self.pending.take() {
                    if !self.multiple {
                        self.interval.clear();
                        self.rows.clear();
                        self.clock.clear();
                    }
                    let frame = self.rows.len() / (self.width * self.height);
                    self.recording = frame < self.limit && self.interval.len() < self.limit;
                    if self.recording {
                        self.interval.push(Interval {
                            id,
                            released: false,
                            first: self.clock.len(),
                            frame,
                        });
                    }
                }
            }
            "fields" | "volume" | "discharge" | "gauges" | "metrics" | "allocated"
            | "pressure_system" | "hazard" | "structure_records" | "release" => {}
            _ => {
                self.recording = false;
                self.pending = None;
            }
        }
    }

    pub fn accept(&mut self, time: f64, dt: f64, previous: &[Water]) {
        if !self.recording {
            return;
        }
        let index = (self.clock.len() - self.interval.last().unwrap().first) / 2;
        if index % self.stride == 0 {
            if self.rows.len() == self.limit * self.width * self.height {
                self.recording = false;
                return;
            }
            for y in 0..self.height {
                let k = self.offset + y * self.pitch;
                for src in &previous[k..k + self.width] {
                    self.rows.push(Row {
                        q: src.q,
                        soil: src.soil,
                        volume: src.volume,
                    });
                }
            }
        }
        self.clock.extend_from_slice(&[time, dt]);
    }

    pub fn frames(&self, id: usize, clock: &[f64]) -> Option<(usize, usize)> {
        let i = self.interval.binary_search_by_key(&id, interval_id).ok()?;
        let start = &self.interval[i];
        if start.released {
            return None;
        }
        let end = match self.interval.get(i + 1) {
            Some(next) => next.first,
            None => self.clock.len(),
        };
        self.clock[start.first..end]
            .starts_with(clock)
            .then_some((start.frame, self.stride))
    }

    pub fn restore(&self, index: usize, water: &mut [Water]) {
        let first = self.width * self.height * index;
        for y in 0..self.height {
            let src = first + y * self.width;
            let dst = self.offset + y * self.pitch;
            for (w, v) in water[dst..dst + self.width]
                .iter_mut()
                .zip(&self.rows[src..src + self.width])
            {
                w.q = v.q;
                w.soil = v.soil;
                w.volume = v.volume;
            }
        }
    }
}

fn interval_id(s: &Interval) -> usize {
    s.id
}
