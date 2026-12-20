// SPDX-License-Identifier: AGPL-3.0-only
//! Interchange for co-located surface predictors and potentially refined
//! top-down soil columns. All face amounts are integrated m³, positive in
//! increasing column, row and layer (downward) order respectively.
use crate::{
    aquifer::{Aquifer, Contact},
    field,
    transport::{Budget, Inflow, Interval, Outflow},
    Grid,
};
use dw_core::{kcycle::unconfined::Controls, sparse::SparseBackend, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub time_s: f64,
    pub surface_depth_m: Vec<f64>,
    pub groundwater_head_m: Vec<f64>,
    pub flood_concentration: Vec<f64>,
    pub richards_concentration: Vec<f64>,
    pub groundwater_concentration: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Faces {
    pub net_m3: Vec<f64>,
    #[serde(default)]
    pub absolute_m3: Option<Vec<f64>>,
}

impl Faces {
    pub fn single(net_m3: Vec<f64>) -> Self {
        Self {
            net_m3,
            absolute_m3: None,
        }
    }
    fn validate(&self, n: usize) -> Result<()> {
        field(&self.net_m3, n, "net face volumes", f64::MIN)?;
        if let Some(gross) = &self.absolute_m3 {
            field(gross, n, "absolute face volumes", 0.)?;
            if gross.iter().zip(&self.net_m3).any(|(&g, &q)| g < q.abs()) {
                return Err("gross flow below absolute net flow".into());
            }
        }
        Ok(())
    }
    fn link(&self, f: usize, a: usize, b: usize, water: &mut Interval) -> Result<()> {
        water.face(
            a,
            b,
            self.net_m3[f],
            self.absolute_m3.as_ref().map(|g| g[f]),
        )
    }
    fn closed(&self, i: usize) -> Result<()> {
        if self.net_m3[i] != 0. || self.absolute_m3.as_ref().is_some_and(|g| g[i] != 0.) {
            return Err("nonzero flow through a closed lateral boundary".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfacePacket {
    pub bed_m: Vec<f64>,
    pub contact: Vec<bool>,
    /// Includes rain and the soil top transfer, excludes direct contact.
    pub predictor_depth_m: Vec<f64>,
    pub rain_m3: Vec<f64>,
    pub rain_concentration: f64,
    pub x: Faces,
    pub y: Faces,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoilPacket {
    /// Uniform square subdivisions along both horizontal axes.
    pub refinement: usize,
    pub dz_m: Vec<f64>,
    pub theta_start: Vec<f64>,
    pub theta_end: Vec<f64>,
    pub x: Faces,
    pub y: Faces,
    pub z: Faces,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Packet {
    pub start_s: f64,
    pub end_s: f64,
    pub surface: SurfacePacket,
    pub soil: SoilPacket,
}

#[derive(Debug, Serialize)]
pub struct Accepted {
    pub state: State,
    pub budget: Budget,
    pub leakage_m3: Vec<f64>,
    pub to_surface_m3: Vec<f64>,
    pub boundary_m3: Vec<f64>,
    pub active_set_iterations: usize,
    pub newton_iterations: usize,
}

fn lateral(
    [nx, ny, nz]: [usize; 3],
    base: usize,
    x: &Faces,
    y: &Faces,
    water: &mut Interval,
) -> Result<()> {
    x.validate(nz * ny * (nx + 1))?;
    y.validate(nz * (ny + 1) * nx)?;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let a = base + (k * ny + j) * nx + i;
                let fx = (k * ny + j) * (nx + 1) + i;
                let fy = (k * (ny + 1) + j) * nx + i;
                if i == 0 {
                    x.closed(fx)?;
                }
                if j == 0 {
                    y.closed(fy)?;
                }
                if i + 1 < nx {
                    x.link(fx + 1, a, a + 1, water)?;
                } else {
                    x.closed(fx + 1)?;
                }
                if j + 1 < ny {
                    y.link(fy + nx, a, a + nx, water)?;
                } else {
                    y.closed(fy + nx)?;
                }
            }
        }
    }
    Ok(())
}

impl Packet {
    /// Return an owned candidate. Nothing in the accepted input mutates,
    /// including on a rejected water balance, tracer solve or device failure.
    pub fn solve(
        &self,
        grid: Grid,
        aquifer: &Aquifer,
        state: &State,
        device: &mut dyn SparseBackend,
    ) -> Result<Accepted> {
        let n = grid.cells()?;
        let area = grid.area();
        let dt = self.end_s - self.start_s;
        if self.start_s != state.time_s || !dt.is_finite() || dt <= 0. {
            return Err("packet clock mismatch".into());
        }
        aquifer.validate(n, &state.groundwater_head_m)?;
        let s = &self.surface;
        let r = &self.soil;
        let m = r.refinement;
        let nz = r.dz_m.len();
        let total = n
            .checked_mul(m)
            .and_then(|n| n.checked_mul(m))
            .and_then(|n| n.checked_mul(nz))
            .filter(|&v| v > 0 && v <= i32::MAX as usize / 7)
            .ok_or("invalid soil packet size")?;
        let plane = total / nz;
        let nx = m * grid.cols;
        let ny = m * grid.rows;
        let fine_area = area / (m * m) as f64;
        field(&r.dz_m, nz, "soil thickness", f64::MIN_POSITIVE)?;
        for theta in [&r.theta_start, &r.theta_end] {
            field(theta, total, "soil moisture", 0.)?;
            if theta.iter().any(|&v| v > 1.) {
                return Err("soil water content exceeds one".into());
            }
        }
        for v in [&s.predictor_depth_m, &state.surface_depth_m, &s.rain_m3] {
            field(v, n, "surface water", 0.)?;
        }
        if !s.rain_concentration.is_finite() || s.rain_concentration < 0. {
            return Err("invalid rain concentration".into());
        }
        field(&state.flood_concentration, n, "surface tracer", 0.)?;
        field(&state.richards_concentration, total, "soil tracer", 0.)?;
        field(
            &state.groundwater_concentration,
            n,
            "groundwater tracer",
            0.,
        )?;
        let mut water = Interval::default();
        let surface = 0;
        let soil = n;
        let gw = soil + total;
        let predicted: Vec<_> = s.predictor_depth_m.iter().map(|h| h * area).collect();
        lateral([grid.cols, grid.rows, 1], surface, &s.x, &s.y, &mut water)?;
        lateral([nx, ny, nz], soil, &r.x, &r.y, &mut water)?;
        r.z.validate(total + plane)?;
        let mut leakage = vec![0.; n];
        for i in 0..plane {
            let parent = (i / nx / m) * grid.cols + (i % nx) / m;
            r.z.link(i, surface + parent, soil + i, &mut water)?;
            for k in 1..nz {
                let f = k * plane + i;
                r.z.link(f, soil + f - plane, soil + f, &mut water)?;
            }
            let f = total + i;
            leakage[parent] += r.z.net_m3[f];
            r.z.link(f, soil + f - plane, gw + parent, &mut water)?;
        }
        let contact = Contact {
            mask: &s.contact,
            bed_m: &s.bed_m,
            predictor_m3: &predicted,
        };
        let solution = aquifer.solve(
            grid,
            dt,
            &state.groundwater_head_m,
            &leakage,
            Some(contact),
            device,
        )?;
        let head = solution.head_m;
        let mut depths = vec![0.; n];
        let floor = Controls::default().min_saturated_thickness;
        let transmissivity = |i: usize| {
            aquifer.conductivity_m_day[i]
                * (head[i] - aquifer.bottom_m[i])
                    .clamp(floor, aquifer.top_m[i] - aquifer.bottom_m[i])
        };
        for i in 0..n {
            if s.rain_m3[i] > 0. {
                water.inflows.push(Inflow {
                    cell: i,
                    volume_m3: s.rain_m3[i],
                    concentration: s.rain_concentration,
                });
            }
            let q = solution.to_surface_m3[i];
            water.face(gw + i, surface + i, q, None)?;
            water.start_m3.push(area * state.surface_depth_m[i]);
            water.end_m3.push(predicted[i] + q);
            depths[i] = water.end_m3[i] / area;
            for j in [i + 1, i + grid.cols]
                .into_iter()
                .enumerate()
                .filter_map(|(axis, j)| {
                    (j < n && (axis == 1 || i % grid.cols + 1 < grid.cols)).then_some(j)
                })
            {
                let weight = 2. / (1. / transmissivity(i) + 1. / transmissivity(j));
                water.face(
                    gw + i,
                    gw + j,
                    weight * (head[i] - head[j]) * (dt / 86400.),
                    None,
                )?;
            }
        }
        for i in 0..total {
            let volume = r.dz_m[i / plane] * fine_area;
            water.start_m3.push(r.theta_start[i] * volume);
            water.end_m3.push(r.theta_end[i] * volume);
        }
        for (i, &h) in head.iter().enumerate() {
            water
                .start_m3
                .push(aquifer.inventory(i, state.groundwater_head_m[i], area));
            water.end_m3.push(aquifer.inventory(i, h, area));
        }
        for b in &aquifer.boundaries {
            let (i, q, concentration) = b.receipt(&head, dt / 86400.);
            if q > 0. {
                water.inflows.push(Inflow {
                    cell: gw + i,
                    volume_m3: q,
                    concentration,
                });
            } else if q < 0. {
                water.outflows.push(Outflow {
                    cell: gw + i,
                    volume_m3: -q,
                });
            }
        }
        water
            .concentration
            .extend_from_slice(&state.flood_concentration);
        water
            .concentration
            .extend_from_slice(&state.richards_concentration);
        water
            .concentration
            .extend_from_slice(&state.groundwater_concentration);
        let accepted = water.solve(device)?;
        let mut flood = accepted.concentration;
        let groundwater = flood.split_off(gw);
        let richards = flood.split_off(soil);
        Ok(Accepted {
            state: State {
                time_s: self.end_s,
                surface_depth_m: depths,
                groundwater_head_m: head,
                flood_concentration: flood,
                richards_concentration: richards,
                groundwater_concentration: groundwater,
            },
            budget: accepted.budget,
            leakage_m3: leakage,
            to_surface_m3: solution.to_surface_m3,
            boundary_m3: solution.boundary_m3,
            active_set_iterations: solution.active_set_iterations,
            newton_iterations: solution.newton_iterations,
        })
    }
}
