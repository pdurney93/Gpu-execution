// SPDX-License-Identifier: AGPL-3.0-only
//! A small accepted-state tape for pressure trajectories. Its root is
//! the exact live worker checkpoint preceding the first recorded step.
//! If a control changes, continuation stops. A different slot or clock
//! always uses the ordinary binomial replay with its own checkpoints.
use super::*;
use std::mem::size_of;

use super::Saved as Row;

#[derive(Default)]
pub(crate) struct History {
    root: Option<usize>,
    pending: Option<usize>,
    recording: bool,
    width: usize,
    limit: usize,
    rows: Vec<Row>,
    clock: Vec<f64>,
}

impl History {
    pub fn pressure(width: usize) -> Self {
        // Keep large spatial calibrations on the existing user budget.
        let capacity = (4 * 1024 * 1024 / (width * size_of::<Row>())).min(16);
        if capacity < 2 {
            return Self::default();
        }
        Self {
            width,
            limit: capacity,
            rows: vec![Row::default(); width * capacity],
            clock: Vec::with_capacity(2 * capacity),
            ..Self::default()
        }
    }

    pub fn steps(&self) -> usize {
        self.limit
    }

    pub fn bytes(&self) -> usize {
        self.rows.capacity() * size_of::<Row>() + self.clock.capacity() * size_of::<f64>()
    }

    pub fn checkpoint(&mut self, id: usize) {
        self.pending = Some(id);
    }

    pub fn command(&mut self, name: &str) {
        if self.limit == 0 {
            return;
        }
        match name {
            "clock" | "record_replay" => {
                if let Some(id) = self.pending.take() {
                    self.root = Some(id);
                    self.clock.clear();
                    self.recording = true;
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
        let index = self.clock.len() / 2;
        if index == self.limit {
            // A prefix stays valid even if later samples exceed capacity.
            self.recording = false;
            return;
        }
        let first = self.width * index;
        for (dst, src) in self.rows[first..first + self.width]
            .iter_mut()
            .zip(previous)
        {
            *dst = Row {
                q: src.q,
                soil: src.soil,
                volume: src.volume,
            };
        }
        self.clock.extend_from_slice(&[time, dt]);
    }

    pub fn matches(&self, id: usize, clock: &[f64]) -> bool {
        self.root == Some(id) && self.clock.starts_with(clock)
    }

    pub fn restore(&self, index: usize, water: &mut [Water]) {
        let first = self.width * index;
        for (dst, src) in water.iter_mut().zip(&self.rows[first..first + self.width]) {
            dst.q = src.q;
            dst.soil = src.soil;
            dst.volume = src.volume;
        }
    }
}
