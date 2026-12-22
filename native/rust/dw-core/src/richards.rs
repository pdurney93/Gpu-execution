// SPDX-License-Identifier: AGPL-3.0-only
//! Mixed-form Richards equation on an orthogonal grid, in SI units.
//! Modified Picard linearizes retention but checks the actual water content
//! and face volumes. All fields use (layer from top, row, column) ordering.
//! There is no compressible storage or lateral exterior flow.
use crate::{sparse, Result};

#[derive(Clone, Copy)]
pub enum Bottom<'a> {
    FreeDrainage,
    /// Prescribed downward flux in m/s, one value per column.
    Flux(&'a [f64]),
    /// Pressure head in m at the physical bottom face.
    Pressure(&'a [f64]),
}

pub struct Soil<'a> {
    /// Cell widths along x, y and (positive downward) depth.
    pub widths: [&'a [f64]; 3],
    /// Optional cell-centre elevations in m. Omission preserves a flat grid.
    pub elevation: Option<&'a [f64]>,
    pub theta_r: &'a [f64],
    pub theta_s: &'a [f64],
    /// van Genuchten alpha in 1/m.
    pub alpha: &'a [f64],
    pub n: &'a [f64],
    /// Isotropic saturated conductivity in m/s.
    pub ks: &'a [f64],
    /// Prescribed downward flux in m/s, one value per top face.
    pub top_flux: &'a [f64],
    pub bottom: Bottom<'a>,
}

pub struct SoilStep {
    pub pressure: Vec<f64>,
    pub theta_start: Vec<f64>,
    pub theta_end: Vec<f64>,
    /// Integrated positive-axis volumes (m³) on complete staggered face grids.
    pub volumes: [Vec<f64>; 3],
    pub iterations: usize,
    pub krylov_iterations: usize,
    pub max_defect: f64,
}

struct Material {
    theta: f64,
    capacity: f64,
    k: f64,
}

struct Equation {
    rhs: Vec<f64>,
    diagonal: Vec<f64>,
    links: Vec<[f64; 3]>,
    faces: [Vec<f64>; 3],
    theta: Vec<f64>,
    defect: f64,
    norm: f64,
}

impl Soil<'_> {
    fn validate(&self, old: &[f64], dt: f64, max_iterations: usize, tolerance: f64) -> Result<()> {
        let [x, y, z] = self.widths;
        let count = old.len();
        ensure!(
            count > 0
                && count <= i32::MAX as usize / 7
                && x.len()
                    .checked_mul(y.len())
                    .and_then(|n| n.checked_mul(z.len()))
                    == Some(count)
                && self
                    .widths
                    .iter()
                    .all(|d| d.iter().all(|v| v.is_finite() && *v > 0.)),
            "invalid Richards grid"
        );
        ensure!(
            self.elevation
                .is_none_or(|z| z.len() == count && z.iter().all(|v| v.is_finite())),
            "invalid Richards cell-centre elevations"
        );
        ensure!(
            max_iterations > 0
                && dt.is_finite()
                && dt > 0.
                && tolerance.is_finite()
                && tolerance > 0.,
            "invalid Richards timestep or controls"
        );
        let valid_face =
            |v: &[f64]| v.len() == x.len() * y.len() && v.iter().all(|q| q.is_finite());
        ensure!(
            valid_face(self.top_flux)
                && match self.bottom {
                    Bottom::FreeDrainage => true,
                    Bottom::Flux(v) | Bottom::Pressure(v) => valid_face(v),
                },
            "invalid Richards boundary field"
        );
        ensure!(
            [old, self.theta_r, self.theta_s, self.alpha, self.n, self.ks]
                .iter()
                .all(|a| a.len() == count && a.iter().all(|v| v.is_finite())),
            "invalid Richards cell field"
        );
        for i in 0..count {
            ensure!(
                self.theta_r[i] >= 0.
                    && self.theta_s[i] <= 1.
                    && self.theta_r[i] < self.theta_s[i]
                    && self.alpha[i] > 0.
                    && self.n[i] > 1.
                    && self.ks[i] > 0.,
                "invalid van Genuchten parameters or saturated conductivity"
            );
        }
        Ok(())
    }

    fn material(&self, i: usize, psi: f64) -> Material {
        if psi >= 0. {
            return Material {
                theta: self.theta_s[i],
                capacity: 0.,
                k: self.ks[i],
            };
        }
        let n = self.n[i];
        let m = 1. - 1. / n;
        let x = (-self.alpha[i] * psi).powf(n);
        let se = (-m * x.ln_1p()).exp();
        let wet = (self.theta_s[i] - self.theta_r[i]) * se;
        // Mualem pore-connectivity parameter l = 1/2.
        let rel = -(m * (-1. / (1. + x)).ln_1p()).exp_m1();
        Material {
            theta: self.theta_r[i] + wet,
            capacity: wet * (n - 1.) * (x / (1. + x)) / (-psi),
            k: self.ks[i] * se.sqrt() * rel * rel,
        }
    }

    fn assemble(&self, pressure: &[f64], initial: &[f64], dt: f64) -> Result<Equation> {
        let [x, y, z] = self.widths;
        let (nx, ny, nz) = (x.len(), y.len(), z.len());
        let plane = nx * ny;
        let n = pressure.len();
        let properties: Vec<_> = pressure
            .iter()
            .enumerate()
            .map(|(i, &psi)| self.material(i, psi))
            .collect();
        let mut rhs = vec![0.; n];
        let mut diagonal = vec![0.; n];
        let mut links = vec![[0.; 3]; n];
        let mut fx = vec![0.; n + ny * nz];
        let mut fy = vec![0.; n + nx * nz];
        let mut fz = vec![0.; n + plane];
        for i in 0..n {
            let (a, b, k) = (i % nx, i / nx % ny, i / plane);
            let area = x[a] * y[b];
            let volume = area * z[k];
            let m = &properties[i];
            ensure!(
                m.k.is_finite()
                    && m.k > 0.
                    && m.capacity.is_finite()
                    && volume.is_finite()
                    && volume > 0.,
                "degenerate Richards cell, reduce the step or check material data"
            );
            rhs[i] -= volume * (m.theta - initial[i]);
            diagonal[i] += volume * m.capacity;
            if k == 0 {
                fz[i] = self.top_flux[i] * area * dt;
                rhs[i] += fz[i];
            }
            if k + 1 == nz {
                let c = i % plane;
                fz[i + plane] = match self.bottom {
                    Bottom::FreeDrainage => m.k * area * dt,
                    Bottom::Flux(flux) => flux[c] * area * dt,
                    Bottom::Pressure(head) => {
                        let weight = 2. * area * dt * m.k / z[k];
                        diagonal[i] += weight;
                        weight * (pressure[i] - head[c] + 0.5 * z[k])
                    }
                };
                rhs[i] -= fz[i + plane];
            }
            // Each interior transfer is evaluated once. Adjacent cells see
            // opposite signs, including for upward flow and unequal layers.
            for (d, idx, stride, face) in [
                (0, a, 1, &mut fx[i + i / nx + 1]),
                (1, b, nx, &mut fy[i + (k + 1) * nx]),
                (2, k, plane, &mut fz[i + plane]),
            ] {
                let widths = self.widths[d];
                if idx + 1 == widths.len() {
                    continue;
                }
                let j = i + stride;
                let (di, dj) = (widths[idx], widths[idx + 1]);
                let weight = 2. * (volume / di) * dt / (di / m.k + dj / properties[j].k);
                let geometric_drop = 0.5 * (di + dj);
                let actual = self.elevation.map(|elevation| elevation[i] - elevation[j]);
                if d == 2 {
                    if let Some(elevation) = self.elevation {
                        // Subtracting nearby cell centres loses precision as
                        // their common datum grows. Validate against the input
                        // magnitudes, then use the exact grid spacing rather
                        // than the datum-dependent difference in the flux.
                        let tolerance = 8.
                            * f64::EPSILON
                            * (elevation[i].abs() + elevation[j].abs() + geometric_drop).max(1.);
                        ensure!(
                            (actual.unwrap() - geometric_drop).abs() <= tolerance,
                            "inconsistent Richards vertical elevations and layer thickness"
                        );
                    }
                }
                let drop = if d == 2 {
                    geometric_drop
                } else {
                    actual.unwrap_or(0.)
                };
                *face = weight * (pressure[i] - pressure[j] + drop);
                diagonal[i] += weight;
                diagonal[j] += weight;
                links[i][d] = weight;
                rhs[i] -= *face;
                rhs[j] += *face;
            }
        }
        let norm = rhs.iter().map(|r| r * r).sum::<f64>().sqrt();
        let defect = rhs.iter().map(|r| r.abs()).fold(0., f64::max);
        ensure!(
            norm.is_finite() && diagonal.iter().all(|d| d.is_finite()),
            "invalid Richards residual"
        );
        Ok(Equation {
            rhs,
            diagonal,
            links,
            faces: [fx, fy, fz],
            theta: properties.iter().map(|m| m.theta).collect(),
            defect,
            norm,
        })
    }

    /// Solve a single backward Euler interval. A failure returns no partial
    /// pressure or flux state. Tolerance is an absolute volume per cell (m³).
    pub fn advance(
        &self,
        old: &[f64],
        dt: f64,
        tolerance: f64,
        max_iterations: usize,
        backend: &mut dyn sparse::SparseBackend,
    ) -> Result<SoilStep> {
        self.validate(old, dt, max_iterations, tolerance)?;
        let initial: Vec<_> = old
            .iter()
            .enumerate()
            .map(|(i, &v)| self.material(i, v).theta)
            .collect();
        let mut pressure = old.to_vec();
        let mut a = self.assemble(&pressure, &initial, dt)?;
        let mut krylov_iterations = 0;
        for iteration in 0..=max_iterations {
            if a.defect <= tolerance {
                return Ok(SoilStep {
                    pressure,
                    theta_start: initial,
                    theta_end: a.theta,
                    volumes: a.faces,
                    iterations: iteration,
                    krylov_iterations,
                    max_defect: a.defect,
                });
            }
            ensure!(iteration < max_iterations, "Richards iteration limit");
            let nx = self.widths[0].len();
            let linear = a.correction(nx, self.widths[1].len(), tolerance, backend)?;
            krylov_iterations += linear.iterations;
            let mut accepted = None;
            let mut scale = 1.;
            for _ in 0..16 {
                let trial: Vec<_> = pressure
                    .iter()
                    .zip(&linear.x)
                    .map(|(p, d)| p + scale * d)
                    .collect();
                if trial.iter().all(|p| p.is_finite()) {
                    if let Ok(candidate) = self.assemble(&trial, &initial, dt) {
                        if candidate.norm < a.norm || candidate.defect <= tolerance {
                            accepted = Some((trial, candidate));
                            break;
                        }
                    }
                }
                scale *= 0.5;
            }
            (pressure, a) =
                accepted.ok_or("Richards line search failed, retry a shorter interval")?;
        }
        unreachable!()
    }
}

impl Equation {
    fn correction(
        &self,
        nx: usize,
        ny: usize,
        tol: f64,
        backend: &mut dyn sparse::SparseBackend,
    ) -> Result<sparse::Report> {
        let count = self.rhs.len();
        let mut offsets = Vec::with_capacity(count + 1);
        let mut columns = Vec::with_capacity(count * 7);
        let mut values = Vec::with_capacity(count * 7);
        offsets.push(0);
        for i in 0..count {
            columns.push(i as i32);
            values.push(self.diagonal[i]);
            for (d, stride) in [1, nx, nx * ny].into_iter().enumerate() {
                if i >= stride && self.links[i - stride][d] > 0. {
                    columns.push((i - stride) as i32);
                    values.push(-self.links[i - stride][d]);
                }
                if self.links[i][d] > 0. {
                    columns.push((i + stride) as i32);
                    values.push(-self.links[i][d]);
                }
            }
            offsets.push(values.len() as i32);
        }
        backend.solve_sparse(
            sparse::System {
                offsets: &offsets,
                columns: &columns,
                values: &values,
                rhs: &self.rhs,
                initial: &vec![0.; count],
            },
            sparse::Controls {
                absolute_tolerance: tol * 0.01,
                relative_tolerance: 1e-9,
                ..Default::default()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform<'a>(
        widths: [&'a [f64]; 3],
        top_flux: &'a [f64],
        bottom: Bottom<'a>,
        parameters: &'a [Vec<f64>; 5],
    ) -> Soil<'a> {
        Soil {
            widths,
            elevation: None,
            theta_r: &parameters[0],
            theta_s: &parameters[1],
            alpha: &parameters[2],
            n: &parameters[3],
            ks: &parameters[4],
            top_flux,
            bottom,
        }
    }

    #[test]
    fn single_cell_matches_inverse_retention_curve() {
        let params = [0.05, 0.45, 1., 2., 1e-5].map(|v| vec![v]);
        let s = uniform(
            [&[2.], &[3.], &[0.5]],
            &[1e-5],
            Bottom::Flux(&[0.]),
            &params,
        );
        let r = s
            .advance(&[-1.], 600., 1e-13, 50, &mut sparse::Cpu)
            .unwrap();
        let se = 1. / 2_f64.sqrt() + 1e-5 * 600. / (0.5 * 0.4);
        assert!((r.pressure[0] + (se.powi(-2) - 1.).sqrt()).abs() < 1e-12);
        assert!((r.volumes[2][0] - 0.036).abs() < 1e-14);
        assert_eq!(r.volumes[2][1], 0.);
        assert!(s.advance(&[-1.], 600., 1e-13, 1, &mut sparse::Cpu).is_err());
        assert!(s.advance(&[-1.], 0., 1e-13, 50, &mut sparse::Cpu).is_err());
    }

    #[test]
    fn hydrostatic_and_unit_gradient_on_unequal_layers() {
        let params = [0.05, 0.45, 1., 2., 1e-5].map(|v| vec![v; 6]);
        let widths: [&[f64]; 3] = [&[1., 2.], &[0.5], &[0.2, 0.4, 0.1]];
        let s = uniform(widths, &[0.; 2], Bottom::Pressure(&[-0.3; 2]), &params);
        let old = [-0.9, -0.9, -0.6, -0.6, -0.35, -0.35];
        let r = s.advance(&old, 60., 1e-14, 50, &mut sparse::Cpu).unwrap();
        assert_eq!(r.pressure, old);
        assert_eq!(r.iterations, 0);
        assert!(r.volumes.iter().flatten().all(|q| q.abs() < 1e-14));
        let k = 1e-5 * 0.5_f64.powf(0.25) * (1. - 0.5_f64.sqrt()).powi(2);
        let rain = [k; 2];
        let s = uniform(widths, &rain, Bottom::FreeDrainage, &params);
        let r = s
            .advance(&[-1.; 6], 60., 1e-14, 50, &mut sparse::Cpu)
            .unwrap();
        assert_eq!(r.iterations, 0);
        for pair in r.volumes[2].as_chunks::<2>().0 {
            assert!((pair[0] - 30. * k).abs() < 1e-14);
            assert!((pair[1] - 60. * k).abs() < 1e-14);
        }
    }

    #[test]
    fn inconsistent_vertical_elevations_are_rejected() {
        let params = [0.05, 0.45, 1., 2., 1e-5].map(|v| vec![v; 2]);
        let mut s = uniform(
            [&[1.], &[1.], &[0.5, 0.25]],
            &[0.],
            Bottom::Flux(&[0.]),
            &params,
        );
        let invalid = [1., 0.];
        s.elevation = Some(&invalid);
        let error = match s.advance(&[-1., -1.], 60., 1e-14, 50, &mut sparse::Cpu) {
            Ok(_) => panic!("inconsistent vertical elevations were accepted"),
            Err(error) => error,
        };
        assert!(error.contains("vertical elevations"));
        let valid = [1., 0.625];
        s.elevation = Some(&valid);
        assert!(s
            .advance(&[-1., -1.], 60., 1e-14, 50, &mut sparse::Cpu)
            .is_ok());
    }

    #[test]
    fn vertical_solution_is_invariant_under_rigid_datum_translation() {
        let params = [0.05, 0.45, 1., 2., 1e-5].map(|v| vec![v; 2]);
        let mut s = uniform(
            [&[1.], &[1.], &[0.5, 0.25]],
            &[0.],
            Bottom::Flux(&[0.]),
            &params,
        );
        let baseline = s
            .advance(&[-1., -1.], 60., 1e-14, 50, &mut sparse::Cpu)
            .unwrap();
        for datum in [100., 1000.] {
            let valid = [datum + 1., datum + 0.625];
            let mut shifted_s = uniform(
                [&[1.], &[1.], &[0.5, 0.25]],
                &[0.],
                Bottom::Flux(&[0.]),
                &params,
            );
            shifted_s.elevation = Some(&valid);
            let shifted = shifted_s
                .advance(&[-1., -1.], 60., 1e-14, 50, &mut sparse::Cpu)
                .unwrap();
            assert_eq!(shifted.pressure, baseline.pressure);
            assert_eq!(shifted.volumes, baseline.volumes);
        }
        let inconsistent = [1000. + 1., 1000. + 0.5];
        s.elevation = Some(&inconsistent);
        assert!(s
            .advance(&[-1., -1.], 60., 1e-14, 50, &mut sparse::Cpu)
            .is_err());
    }
}
