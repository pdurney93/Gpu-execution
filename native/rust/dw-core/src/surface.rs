// SPDX-License-Identifier: AGPL-3.0-only
//! One conservative local-inertia step on a closed, masked Cartesian grid.
//! Depth is the post-source depth in m. Positive normal discharge in m²/s
//! points along increasing column or row. Each cell owns the face on its
//! positive side. Only the two positive faces are stored, in separate planes.
use crate::Result;

const G: f64 = 9.80665;
const DRY: f64 = 1e-4;

#[derive(Clone, Copy)]
pub struct LocalInertia<'a> {
    /// Use the exponent value recorded for FloodWarp 0.3.0 / Warp 1.17.
    /// All computation remains in double precision.
    pub floodwarp_exponent: bool,
    pub width: usize,
    pub dx: f64,
    pub dy: f64,
    pub dt: f64,
    pub depth: &'a [f64],
    pub bed: &'a [f64],
    /// Squared Manning n. A negative value marks an inactive cell.
    pub resistance: &'a [f64],
    /// x faces followed by y faces, both of length depth.len().
    pub previous: &'a [f64],
}

pub struct SurfaceState {
    pub depth: Vec<f64>,
    pub discharge: Vec<f64>,
}

/// A backend only needs to advance momentum, limit donor outflows and
/// integrate continuity. Inputs and returned mass are verified by the host.
pub trait SurfaceBackend {
    fn advance_surface(&mut self, step: LocalInertia<'_>) -> Result<SurfaceState>;
}

impl SurfaceBackend for crate::sparse::Cpu {
    fn advance_surface(&mut self, step: LocalInertia<'_>) -> Result<SurfaceState> {
        step.validate()?;
        Ok(step.reference())
    }
}

impl LocalInertia<'_> {
    fn open(&self, i: usize, stride: usize, x: bool) -> bool {
        (!x || i % self.width + 1 < self.width)
            && i + stride < self.depth.len()
            && self.resistance[i] >= 0.
            && self.resistance[i + stride] >= 0.
    }

    pub fn validate(&self) -> Result<()> {
        let n = self.depth.len();
        ensure!(
            self.width > 0
                && n > 0
                && n.is_multiple_of(self.width)
                && n <= i32::MAX as usize / 2
                && self.bed.len() == n
                && self.resistance.len() == n
                && self.previous.len() == 2 * n,
            "invalid local-inertia grid or face planes"
        );
        ensure!(
            [self.dx, self.dy, self.dt, self.dx * self.dy]
                .iter()
                .all(|v| v.is_finite() && *v > 0.),
            "invalid local-inertia spacing or timestep"
        );
        let mut peak = 0_f64;
        for i in 0..n {
            let h = self.depth[i];
            ensure!(
                h.is_finite()
                    && h >= 0.
                    && self.bed[i].is_finite()
                    && self.resistance[i].is_finite()
                    && (self.resistance[i] >= 0. || h == 0.),
                "invalid surface depth, resistance or bed"
            );
            peak = peak.max(h);
            for (offset, stride) in [(0, 1), (n, self.width)] {
                let q = self.previous[i + offset];
                ensure!(
                    q.is_finite() && (q == 0. || self.open(i, stride, offset == 0)),
                    "invalid or nonzero closed surface flux"
                );
            }
        }
        ensure!(
            self.dt * (G * peak).sqrt() <= 0.4 * self.dx.min(self.dy) * (1. + 1e-13),
            "local-inertia gravity-wave CFL limit exceeded"
        );
        Ok(())
    }

    /// A failed device or independent conservation check yields no new state.
    pub fn advance(&self, backend: Option<&mut dyn SurfaceBackend>) -> Result<SurfaceState> {
        self.validate()?;
        let mut out = match backend {
            Some(device) => device.advance_surface(*self)?,
            None => self.reference(),
        };
        let n = self.depth.len();
        ensure!(
            out.depth.len() == n && out.discharge.len() == 2 * n,
            "invalid surface output size"
        );
        let q = &out.discharge;
        for i in 0..n {
            for (offset, stride) in [(0, 1), (n, self.width)] {
                ensure!(
                    q[i + offset].is_finite()
                        && (q[i + offset] == 0. || self.open(i, stride, offset == 0)),
                    "invalid surface momentum or closed face"
                );
            }
            let west = if i.is_multiple_of(self.width) {
                0.
            } else {
                q[i - 1]
            };
            let north = if i < self.width {
                0.
            } else {
                q[n + i - self.width]
            };
            let change = self.dt * ((west - q[i]) / self.dx + (north - q[n + i]) / self.dy);
            let h = out.depth[i];
            ensure!(
                h.is_finite()
                    && h >= -1e-12
                    && (self.resistance[i] >= 0. || h == 0.)
                    && (h - self.depth[i] - change).abs() <= 1e-12 * (1. + self.depth[i] + h),
                "surface cell failed its physical water balance"
            );
            out.depth[i] = h.max(0.);
        }
        Ok(out)
    }

    fn reference(&self) -> SurfaceState {
        let w = self.width;
        let n = self.depth.len();
        let mut q = vec![0.; 2 * n];
        let mut drain = vec![0.; n];
        for i in 0..n {
            for (offset, stride, step, span) in [(0, 1, self.dx, self.dy), (n, w, self.dy, self.dx)]
            {
                if !self.open(i, stride, offset == 0) {
                    continue;
                }
                let j = i + stride;
                let a = self.bed[i] + self.depth[i];
                let b = self.bed[j] + self.depth[j];
                let h = a.max(b) - self.bed[i].max(self.bed[j]);
                if h < DRY {
                    continue;
                }
                let old = self.previous[offset + i];
                let cross = |k: usize| {
                    if offset == 0 {
                        self.previous[n + k] + if k < w { 0. } else { self.previous[n + k - w] }
                    } else {
                        self.previous[k]
                            + if k.is_multiple_of(w) {
                                0.
                            } else {
                                self.previous[k - 1]
                            }
                    }
                };
                let velocity = old.hypot(0.25 * (cross(i) + cross(j)));
                let resistance = 0.5 * (self.resistance[i] + self.resistance[j]);
                let exponent = if self.floodwarp_exponent {
                    2.3333332538604736
                } else {
                    7. / 3.
                };
                let friction = G * resistance * self.dt * velocity / h.powf(exponent);
                let flux = (old - G * h * self.dt * ((b - a) / step)) / (1. + friction);
                q[offset + i] = flux;
                drain[if flux >= 0. { i } else { j }] += flux.abs() * span;
            }
        }
        for (i, factor) in drain.iter_mut().enumerate() {
            *factor = if *factor > 0. {
                (self.depth[i] * self.dx * self.dy / (self.dt * *factor + 1e-12)).min(1.)
            } else {
                1.
            };
        }
        let mut depth = self.depth.to_vec();
        for i in 0..n {
            for (offset, stride, step) in [(0, 1, self.dx), (n, w, self.dy)] {
                if q[offset + i] == 0. {
                    continue;
                }
                let j = i + stride;
                q[offset + i] *= drain[if q[offset + i] > 0. { i } else { j }];
                let volume_per_area = q[offset + i] * self.dt / step;
                depth[i] -= volume_per_area;
                depth[j] += volume_per_area;
            }
        }
        SurfaceState {
            depth,
            discharge: q,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lake_at_rest_limited_drain_and_closed_faces() {
        let q = [0.; 6];
        let step = LocalInertia {
            width: 3,
            floodwarp_exponent: false,
            dx: 1.,
            dy: 2.,
            dt: 0.05,
            depth: &[0.25, 0.5, 0.],
            bed: &[1.25, 1., 2.],
            resistance: &[0.001; 3],
            previous: &q,
        };
        let lake = step.advance(None).unwrap();
        assert_eq!(lake.depth, step.depth);
        assert_eq!(lake.discharge, q);
        let mut flux = [0.; 6];
        flux[0] = 20.;
        let moving = LocalInertia {
            previous: &flux,
            ..step
        };
        let out = moving.advance(None).unwrap();
        assert!(out.depth[0] < 1e-10 && out.depth[0] >= 0.);
        assert!((out.depth.iter().sum::<f64>() - 0.75).abs() < 1e-14);
        assert!(LocalInertia { dt: 5., ..step }.advance(None).is_err());
        let mut q = q;
        q[2] = 1.;
        assert!(LocalInertia {
            previous: &q,
            ..moving
        }
        .advance(None)
        .is_err());
    }
}
