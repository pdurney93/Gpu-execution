// SPDX-License-Identifier: AGPL-3.0-only
//! Optional constitutive laws and numerical outputs. A chain is a contiguous
//! sequence of reaches starting with a root. The upstream boundary and the
//! channel itself may change each period, but a reach stays on one free site.
use crate::{Plan, Result};

#[derive(Clone, Copy)]
pub struct Reach {
    pub row: usize,
    pub root: bool,
    pub top: f64,
    pub thickness: f64,
    pub bed_conductance: f64,
    /// Discharge divided by depth to the power 5/3 for the wet channel.
    pub manning_factor: f64,
    pub inflow: f64,
    pub lateral: f64,
    pub tolerance: f64,
    pub max_iterations: u32,
}

/// Rectangular kinematic storage. Only the first period consumes the
/// checkpoint flows. A zero timestep selects steady channel routing.
#[derive(Clone, Copy)]
pub struct ChannelStorage {
    pub length: f64,
    pub width: f64,
    pub timestep: f64,
    pub weight: f64,
    pub previous_inlet: f64,
    pub previous_outlet: f64,
}

impl Reach {
    /// Prescribed stages require no Manning solve. The two unused hydraulic
    /// fields store nonnegative depth and potential volumetric evaporation.
    pub fn fixed_stage(mut self, stage: f64, potential: f64) -> Result<Self> {
        if !stage.is_finite() || !potential.is_finite() || potential < 0. {
            return Err("invalid fixed stage or evaporation".into());
        }
        self.max_iterations = 0;
        self.manning_factor = (stage - self.top).max(0.);
        self.tolerance = potential;
        Ok(self)
    }

    pub(crate) fn record(&self, rows: usize) -> Result<[f64; 10]> {
        if self.row >= rows {
            return Err("invalid reach row".into());
        }
        Ok([
            self.row as f64,
            u8::from(self.root) as f64,
            self.top,
            self.thickness,
            self.bed_conductance,
            self.manning_factor,
            self.inflow,
            self.lateral,
            self.tolerance,
            self.max_iterations as f64,
        ])
    }
}

/// Positive correction scales for an initially wet, steady, single layer
/// drain problem. These enter the correction only. All physical decisions
/// use the unshifted residual and a separate component restraint check.
#[derive(Clone, Copy)]
pub struct DrainControls {
    pub initial_shift: f64,
    pub median_principal: f64,
    pub max_displacement: f64,
}

impl Plan {
    /// Return upstream flow, depth, exchange into the stream, outflow
    /// and the local derivative for each reach in input order.
    pub fn channel_state(&mut self, step: usize) -> Result<Vec<[f64; 5]>> {
        let Some(s) = &self.model.schedule else {
            return Err("missing channel schedule".into());
        };
        if !self.ready || s.reaches == 0 || step >= self.steps() {
            return Err("no completed channel state for this endpoint".into());
        }
        let width = s.reaches * crate::streams::OUTPUTS;
        // SAFETY: schedule validation reserves this width at every step.
        let data = unsafe {
            self.engine.read(
                s.exchanges + step * s.reaches * crate::streams::output_width(s.wave),
                width,
            )?
        };
        Ok(data.as_chunks::<5>().0.to_vec())
    }

    /// Checkpoint inlet, signed release and Courant number in routed order.
    pub fn channel_storage(&mut self, step: usize) -> Result<Vec<[f64; 3]>> {
        let s = self.model.schedule.as_ref().ok_or("missing schedule")?;
        if !self.ready || !s.wave || step >= self.steps() {
            return Err("no completed channel storage".into());
        }
        let start = s.exchanges
            + (step * crate::streams::output_width(true) + crate::streams::OUTPUTS) * s.reaches;
        let data = unsafe { self.engine.read(start, 3 * s.reaches)? };
        Ok(data.as_chunks::<3>().0.to_vec())
    }

    /// Set the low storage datum for the first transient step of a batch.
    pub fn initial_low(&mut self, low: &[f64]) -> Result<()> {
        if !self.engine.head_pair
            || self.model.directed()
            || low.len() != self.model.rows
            || !low.iter().copied().all(f64::is_finite)
        {
            return Err("invalid routed low head".into());
        }
        // Keep the seed in free DIS order. The stage shader already
        // applies the fine-grid permutation when reading LOW_SEED.
        unsafe {
            self.engine
                .write_fields(self.model.low_offset() - 2 * low.len(), low)
        }
    }

    /// Return the low part of a compensated plane, in free-row order.
    /// Preserve this field separately when testing a boundary switch.
    pub fn low_field(&mut self) -> Result<Vec<f64>> {
        if !self.ready || !self.engine.head_pair {
            return Err("no completed compensated field".into());
        }
        self.read_ordered(self.model.low_offset())
    }
}
