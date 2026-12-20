// SPDX-License-Identifier: AGPL-3.0-only
//! Implicit, conservative upwind transport on an arbitrary graph.
//! All flows are integrated volumes for a single accepted interval.
use super::field;
use dw_core::{
    sparse::{Controls, SparseBackend, System},
    Result,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transfer {
    pub from: usize,
    pub to: usize,
    pub volume_m3: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inflow {
    pub cell: usize,
    pub volume_m3: f64,
    pub concentration: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outflow {
    pub cell: usize,
    pub volume_m3: f64,
}

/// Concatenate the model inventories in any fixed order. A link is booked
/// once, with one donor and one receiver. Opposite links do not cancel.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Interval {
    pub start_m3: Vec<f64>,
    pub end_m3: Vec<f64>,
    pub concentration: Vec<f64>,
    #[serde(default)]
    pub transfers: Vec<Transfer>,
    #[serde(default)]
    pub inflows: Vec<Inflow>,
    #[serde(default)]
    pub outflows: Vec<Outflow>,
}

#[derive(Debug, Serialize)]
pub struct Budget {
    pub start_water_m3: f64,
    pub end_water_m3: f64,
    pub input_water_m3: f64,
    pub output_water_m3: f64,
    pub max_cell_water_error_m3: f64,
    pub start_mass: f64,
    pub end_mass: f64,
    pub input_mass: f64,
    pub output_mass: f64,
    pub relative_mass_error: f64,
    pub iterations: usize,
}

#[derive(Debug, Serialize)]
pub struct Accepted {
    pub concentration: Vec<f64>,
    pub budget: Budget,
}

fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.;
    let mut carry = 0.;
    for value in values {
        let y = value - carry;
        let next = total + y;
        carry = (next - total) - y;
        total = next;
    }
    total
}

fn valid(q: f64) -> bool {
    q.is_finite() && q >= 0.
}

impl Interval {
    /// Record one signed volume. For subcycled flows supply the integrated
    /// absolute volume as well to retain both donors when flow reverses.
    pub fn face(&mut self, a: usize, b: usize, net: f64, gross: Option<f64>) -> Result<()> {
        let total = gross.unwrap_or(net.abs());
        if !net.is_finite() || !total.is_finite() || total < net.abs() {
            return Err("absolute face volume is smaller than the net volume or non-finite".into());
        }
        for (from, to, q) in [(a, b, net), (b, a, -net)] {
            let volume_m3 = 0.5 * total + 0.5 * q;
            if volume_m3 > 0. {
                self.transfers.push(Transfer {
                    from,
                    to,
                    volume_m3,
                });
            }
        }
        Ok(())
    }

    /// Validate the water ledger before computing the tracer concentrations.
    /// The independent post-solve check uses the actual integrated equations.
    pub fn solve(&self, device: &mut dyn SparseBackend) -> Result<Accepted> {
        let n = self.start_m3.len();
        if n == 0 || n > i32::MAX as usize || self.transfers.len() > i32::MAX as usize - n {
            return Err("invalid inventory size or too many transfers".into());
        }
        field(&self.start_m3, n, "initial volumes", 0.)?;
        field(&self.end_m3, n, "final volumes", 0.)?;
        field(&self.concentration, n, "initial concentrations", 0.)?;
        let mut rhs: Vec<_> = self
            .start_m3
            .iter()
            .zip(&self.concentration)
            .map(|(v, c)| v * c)
            .collect();
        let start_mass = sum(rhs.iter().copied());
        let mut incoming = vec![0.; n];
        let mut outgoing = vec![0.; n];
        // Count incoming entries for each row, then pack a single CSR array.
        let mut offsets = vec![0_i32; n + 1];
        for t in &self.transfers {
            if t.from >= n || t.to >= n || t.from == t.to || !valid(t.volume_m3) {
                return Err("invalid internal transfer".into());
            }
            incoming[t.to] += t.volume_m3;
            outgoing[t.from] += t.volume_m3;
            offsets[t.to + 1] += 1;
        }
        for t in &self.inflows {
            if t.cell >= n || !valid(t.volume_m3) || !valid(t.concentration) {
                return Err("invalid external input".into());
            }
            incoming[t.cell] += t.volume_m3;
            rhs[t.cell] += t.volume_m3 * t.concentration;
        }
        for t in &self.outflows {
            if t.cell >= n || !valid(t.volume_m3) {
                return Err("invalid external output".into());
            }
            outgoing[t.cell] += t.volume_m3;
        }
        let mut max_cell_water_error_m3 = 0_f64;
        let mut columns = vec![0_i32; n + self.transfers.len()];
        let mut values = vec![0.; columns.len()];
        for i in 0..n {
            let a = self.start_m3[i] + incoming[i];
            let b = self.end_m3[i] + outgoing[i];
            let defect = (a - b).abs();
            if !defect.is_finite() || defect > 1e-12 + 1e-10 * a.max(b) {
                return Err(format!("cell {i} water imbalance of {defect:e} m³"));
            }
            max_cell_water_error_m3 = max_cell_water_error_m3.max(defect);
            let d = offsets[i] as usize;
            columns[d] = i as i32;
            values[d] = if b > 0. {
                b
            } else if a == 0. {
                1.
            } else {
                return Err(format!("cell {i} has no capacity for incoming water"));
            };
            offsets[i + 1] += offsets[i] + 1;
        }
        let mut cursor = offsets.clone();
        for t in &self.transfers {
            cursor[t.to] += 1;
            let j = cursor[t.to] as usize;
            columns[j] = t.from as i32;
            values[j] = -t.volume_m3;
        }
        let system = System {
            offsets: &offsets,
            columns: &columns,
            values: &values,
            rhs: &rhs,
            initial: &self.concentration,
        };
        let report = device.solve_sparse(
            system,
            Controls {
                relative_tolerance: 1e-12,
                absolute_tolerance: 1e-14,
                ..Default::default()
            },
        )?;
        let mut concentration = report.x;
        field(&concentration, n, "solved concentrations", -1e-12)?;
        for x in &mut concentration {
            *x = x.max(0.);
        }
        for i in 0..n {
            let row = offsets[i] as usize..offsets[i + 1] as usize;
            let residual =
                sum(row.map(|j| values[j] * concentration[columns[j] as usize])) - rhs[i];
            if !residual.is_finite() || residual.abs() > 1e-12 + 1e-9 * rhs[i] {
                return Err(format!("cell {i} tracer imbalance of {residual:e}"));
            }
        }
        let input_mass = sum(self.inflows.iter().map(|t| t.volume_m3 * t.concentration));
        let output_mass = sum(self
            .outflows
            .iter()
            .map(|t| t.volume_m3 * concentration[t.cell]));
        let end_mass = sum(self.end_m3.iter().zip(&concentration).map(|(v, c)| v * c));
        let initial = start_mass + input_mass;
        let final_mass = end_mass + output_mass;
        let scale = initial.max(final_mass);
        let relative_mass_error = if scale == 0. {
            0.
        } else {
            (final_mass - initial) / scale
        };
        if !relative_mass_error.is_finite() || (final_mass - initial).abs() > 1e-12 + 1e-9 * scale {
            return Err(format!(
                "tracer inventory failed, relative error {relative_mass_error:e}"
            ));
        }
        let start_water_m3 = sum(self.start_m3.iter().copied());
        let end_water_m3 = sum(self.end_m3.iter().copied());
        let input_water_m3 = sum(self.inflows.iter().map(|t| t.volume_m3));
        let output_water_m3 = sum(self.outflows.iter().map(|t| t.volume_m3));
        if !(start_water_m3 + input_water_m3 + end_water_m3 + output_water_m3).is_finite() {
            return Err("water inventory overflow".into());
        }
        Ok(Accepted {
            concentration,
            budget: Budget {
                start_water_m3,
                end_water_m3,
                input_water_m3,
                output_water_m3,
                max_cell_water_error_m3,
                start_mass,
                end_mass,
                input_mass,
                output_mass,
                relative_mass_error,
                iterations: report.iterations,
            },
        })
    }
}
