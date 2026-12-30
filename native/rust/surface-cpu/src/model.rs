// SPDX-License-Identifier: AGPL-3.0-only
//! A ghost row and column on each side make the negative faces of a
//! padded site unique even at holes and the high edges of the raster.
pub const BLOCK: usize = 64;
pub type Q = [f64; 3];
pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Default)]
pub struct Geometry {
    pub live: bool,
    pub bed: f64,
    pub size: [f64; 2],
    pub kind: [u8; 2],
}

#[derive(Clone, Copy, Default)]
pub struct Control {
    pub n: f64,
    pub rain: f64,
    pub mult: f64,
    pub sink: f64,
    pub f0: f64,
    pub fd: f64,
    pub cond: f64,
    pub stage: [f64; 2],
}

#[derive(Clone, Copy, Default)]
pub struct Water {
    pub q: Q,
    pub peak: f64,
    pub soil: f64,
    pub added: f64,
    pub incoming: f64,
    pub outgoing: f64,
    pub flux: [f64; 2],
    pub volume: [f64; 2],
}

#[derive(Clone, Default)]
pub struct Curve {
    pub time: Vec<f64>,
    pub value: Vec<f64>,
}

impl Curve {
    pub fn segment(&self, t: f64, rain: bool, dt: &mut f64) -> Result<Option<usize>> {
        let end = self.time.len();
        if end == 0 || (rain && t >= self.time[end - 1]) {
            return Ok(None);
        }
        let (mut next, mut high) = (0, end);
        while next < high {
            let mid = (next + high) / 2;
            if self.time[mid] <= t {
                next = mid + 1;
            } else {
                high = mid;
            }
        }
        if next == 0 || next >= end {
            return Err("stage curve does not cover trial".into());
        }
        *dt = dt.min(self.time[next] - t);
        Ok(Some(next - 1))
    }

    pub fn sample(&self, segment: Option<usize>, t: f64, offset: f64) -> Option<f64> {
        let i = segment?;
        let fraction = ((t - self.time[i]) + offset) / (self.time[i + 1] - self.time[i]);
        Some(self.value[i] + fraction * (self.value[i + 1] - self.value[i]))
    }
}

#[derive(Clone)]
pub struct State {
    pub records: crate::structures::Records,
    pub water: Vec<Water>,
    pub hazard: Vec<[f64; 2]>,
    // Resident checkpoints share immutable planes until the first rebind.
    pub controls: std::sync::Arc<Vec<Control>>,
    // Only the derivative interface permits changing bed heights.
    pub bed: std::sync::Arc<Vec<f64>>,
    pub curves: [Curve; 3],
    pub initial: f64,
    pub time: f64,
    pub steps: u64,
    pub next: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Dense,
    Compact,
    Auto,
}

#[derive(Clone, Copy)]
pub enum Stage {
    Velocity,
    Discharge,
    Characteristic,
}

pub struct Grid {
    pub stage: Stage,
    pub constant_free: bool,
    pub low_froude: bool,
    pub nx: usize,
    pub ny: usize,
    pub stride: usize,
    pub geo: Vec<Geometry>,
    pub gravity: f64,
    pub dry: f64,
    pub cfl: f64,
    pub max_dt: f64,
    pub min_dt: f64,
    pub mixed: bool,
    pub graded: bool,
    pub routed: bool,
    pub limiter: u32,
    pub directional: bool,
    pub predictor: u32,
    pub mode: Mode,
}

impl Grid {
    pub fn at(&self, x: usize, y: usize) -> usize {
        (y + 1) * self.stride + x + 1
    }

    pub fn width(&self, axis: usize) -> usize {
        if axis == 0 {
            1
        } else {
            self.stride
        }
    }

    pub fn totals(&self, water: &[Water]) -> [f64; 5] {
        // Fixed-order compensated accounting, only at interval boundaries.
        let mut total = [0.; 5];
        let mut correction = [0.; 5];
        for (g, w) in self.geo.iter().zip(water) {
            if !g.live {
                continue;
            }
            let area = g.size[0] * g.size[1];
            let values = [
                area * w.q[0],
                area * w.soil,
                area * w.added,
                w.incoming,
                w.outgoing,
            ];
            for j in 0..5 {
                let value = values[j] - correction[j];
                let sum = total[j] + value;
                correction[j] = (sum - total[j]) - value;
                total[j] = sum;
            }
        }
        total
    }
}

#[derive(Clone, Copy, Default)]
pub struct Trial {
    pub dt: f64,
    pub rain: [f64; 2],
    pub stage: [Option<f64>; 2],
}

impl State {
    pub fn trial(&self, mut dt: f64) -> Result<Trial> {
        let [rain, x, y] = &self.curves;
        let t = self.time;
        let r = rain.segment(t, true, &mut dt)?;
        let a = x.segment(t, false, &mut dt)?;
        let b = y.segment(t, false, &mut dt)?;
        if !dt.is_finite() || t + dt <= t {
            return Err("surface clock cannot advance".into());
        }
        Ok(Trial {
            dt,
            rain: [
                rain.sample(r, t, 0.25 * dt).unwrap_or_default(),
                rain.sample(r, t, 0.75 * dt).unwrap_or_default(),
            ],
            stage: [x.sample(a, t, 0.5 * dt), y.sample(b, t, 0.5 * dt)],
        })
    }
}
