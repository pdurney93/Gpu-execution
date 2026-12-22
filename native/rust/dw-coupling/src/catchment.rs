// SPDX-License-Identifier: AGPL-3.0-only
//! An independent example model using only the generic Rust execution paths.
use crate::{
    aquifer::Aquifer,
    exchange::{Faces, Packet, SoilPacket, State, SurfacePacket},
    field,
    transport::Budget,
    Backend, Grid,
};
use dw_core::{
    richards::{Bottom, Soil},
    surface::LocalInertia,
    Result,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub dz_m: Vec<f64>,
    pub theta_r: f64,
    pub theta_s: f64,
    pub alpha_per_m: f64,
    pub n: f64,
    pub ks_m_s: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catchment {
    pub grid: Grid,
    pub dt_s: f64,
    pub bed_m: Vec<f64>,
    pub manning_n: Vec<f64>,
    pub rain_m_s: Vec<f64>,
    pub rain_concentration: f64,
    pub infiltration_m_s: Vec<f64>,
    pub contact: Vec<bool>,
    pub soil: Material,
    pub aquifer: Aquifer,
    pub state: State,
    /// East and south faces, each a contiguous row-major plane.
    pub surface_discharge_m2_s: Vec<f64>,
    pub soil_pressure_head_m: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct StepReport {
    pub budget: Budget,
    pub soil_iterations: usize,
    pub newton_iterations: usize,
    pub active_set_iterations: usize,
}

impl Catchment {
    pub fn demo() -> Self {
        let grid = Grid {
            cols: 9,
            rows: 7,
            dx_m: 1.,
        };
        let n = grid.cols * grid.rows;
        Self {
            grid,
            dt_s: 0.05,
            bed_m: vec![2.5; n],
            manning_n: vec![0.035; n],
            rain_m_s: vec![0.; n],
            rain_concentration: 0.,
            infiltration_m_s: vec![3e-7; n],
            contact: vec![false; n],
            soil: Material {
                dz_m: vec![2.5 - 2.3, 2.3 - 2.1, 2.1 - 2.],
                theta_r: 0.05,
                theta_s: 0.45,
                alpha_per_m: 1.25,
                n: 1.8,
                ks_m_s: 1e-5,
            },
            aquifer: Aquifer {
                bottom_m: vec![0.; n],
                top_m: vec![2.; n],
                conductivity_m_day: vec![1.; n],
                specific_yield: 0.25,
                boundaries: vec![],
            },
            state: State {
                time_s: 0.,
                surface_depth_m: (0..n)
                    .map(|i| if i % 9 == 4 { 0.055 } else { 0.05 })
                    .collect(),
                groundwater_head_m: vec![1.6; n],
                flood_concentration: vec![2.; n],
                richards_concentration: vec![1.; 3 * n],
                groundwater_concentration: vec![0.; n],
            },
            surface_discharge_m2_s: vec![0.; 2 * n],
            soil_pressure_head_m: (0..3 * n)
                .map(|i| {
                    -0.65 + 0.1 * (i / n) as f64 + 0.015 * ((i % 9) as f64 - 4.)
                        - 0.005 * ((i % n / 9) as f64 - 3.)
                })
                .collect(),
        }
    }

    /// Validate all state first. The accepted fields and clock are updated
    /// together only after the transport ledger and all physical checks pass.
    pub fn step(&mut self, device: &mut dyn Backend) -> Result<StepReport> {
        let n = self.grid.cells()?;
        let nx = self.grid.cols;
        let ny = self.grid.rows;
        let dx = self.grid.dx_m;
        let end_s = self.state.time_s + self.dt_s;
        let dt = end_s - self.state.time_s;
        if dt <= 0. || !dt.is_finite() {
            return Err("non-advancing catchment step".into());
        }
        let soil = &self.soil;
        let total = n
            .checked_mul(soil.dz_m.len())
            .filter(|&v| {
                v > 0 && v <= i32::MAX as usize / 7 && v == self.soil_pressure_head_m.len()
            })
            .ok_or("invalid soil layers")?;
        self.aquifer.validate(n, &self.state.groundwater_head_m)?;
        field(&self.bed_m, n, "bed", f64::MIN)?;
        field(&self.state.surface_depth_m, n, "water depth", 0.)?;
        field(&self.manning_n, n, "Manning n", 0.)?;
        field(&self.infiltration_m_s, n, "infiltration", 0.)?;
        field(&self.rain_m_s, n, "rain", 0.)?;
        let mut depth = vec![0.; n];
        let mut rain = vec![0.; n];
        let mut flux = vec![0.; n];
        let mut bottom = vec![0.; n];
        let thickness = soil.dz_m.iter().sum::<f64>();
        let mut elevation = Vec::with_capacity(total);
        let mut cumulative = 0.;
        for &layer in &soil.dz_m {
            for &bed in &self.bed_m {
                elevation.push(bed - cumulative - 0.5 * layer);
            }
            cumulative += layer;
        }
        for i in 0..n {
            let added = self.rain_m_s[i] * dt;
            rain[i] = added * self.grid.area();
            let available = self.state.surface_depth_m[i] + added;
            let taken = available.min(self.infiltration_m_s[i] * dt);
            depth[i] = available - taken;
            flux[i] = taken / dt;
            bottom[i] = self.state.groundwater_head_m[i] - (self.bed_m[i] - thickness);
        }
        let surface = LocalInertia {
            width: nx,
            dx,
            dy: dx,
            dt,
            depth: &depth,
            bed: &self.bed_m,
            resistance: &self.manning_n.iter().map(|v| v * v).collect::<Vec<_>>(),
            previous: &self.surface_discharge_m2_s,
            floodwarp_exponent: false,
        }
        .advance(Some(device))?;
        let trial = Soil {
            widths: [&vec![dx; nx], &vec![dx; ny], &soil.dz_m],
            elevation: Some(&elevation),
            theta_r: &vec![soil.theta_r; total],
            theta_s: &vec![soil.theta_s; total],
            alpha: &vec![soil.alpha_per_m; total],
            n: &vec![soil.n; total],
            ks: &vec![soil.ks_m_s; total],
            top_flux: &flux,
            bottom: Bottom::Pressure(&bottom),
        }
        .advance(
            &self.soil_pressure_head_m,
            dt,
            1e-13 * dt.min(1.),
            50,
            device,
        )?;
        let [x, y, z] = trial.volumes;
        let [mut qx, mut qy] = full_discharge(self.grid, &surface.discharge);
        for v in qx.iter_mut().chain(&mut qy) {
            *v *= dt * dx;
        }
        let packet = Packet {
            start_s: self.state.time_s,
            end_s,
            surface: SurfacePacket {
                bed_m: self.bed_m.clone(),
                contact: self.contact.clone(),
                predictor_depth_m: surface.depth,
                rain_m3: rain,
                rain_concentration: self.rain_concentration,
                x: Faces::single(qx),
                y: Faces::single(qy),
            },
            soil: SoilPacket {
                refinement: 1,
                dz_m: soil.dz_m.clone(),
                theta_start: trial.theta_start,
                theta_end: trial.theta_end,
                x: Faces::single(x),
                y: Faces::single(y),
                z: Faces::single(z),
            },
        };
        let accepted = packet.solve(self.grid, &self.aquifer, &self.state, device)?;
        self.surface_discharge_m2_s = surface.discharge;
        self.soil_pressure_head_m = trial.pressure;
        self.state = accepted.state;
        Ok(StepReport {
            budget: accepted.budget,
            soil_iterations: trial.iterations,
            newton_iterations: accepted.newton_iterations,
            active_set_iterations: accepted.active_set_iterations,
        })
    }

    /// Full staggered east and south face grids, including the closed perimeter.
    pub fn discharge(&self) -> Result<[Vec<f64>; 2]> {
        let n = self.grid.cells()?;
        field(&self.surface_discharge_m2_s, 2 * n, "discharge", f64::MIN)?;
        Ok(full_discharge(self.grid, &self.surface_discharge_m2_s))
    }
}

fn full_discharge(grid: Grid, q: &[f64]) -> [Vec<f64>; 2] {
    let n = grid.rows * grid.cols;
    let mut x = vec![0.; n + grid.rows];
    let mut y = vec![0.; n + grid.cols];
    for i in 0..n {
        x[i + 1 + i / grid.cols] = q[i];
        y[i + grid.cols] = q[i + n];
    }
    [x, y]
}
