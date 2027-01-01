// SPDX-License-Identifier: AGPL-3.0-only
//! The recorded graph contains absolute offsets, counts and specialization
//! decisions. Equal buffer sizes alone are insufficient for reuse.
use crate::{model::Model, Plan, Result};

use crate::schedule::Schedule;

fn same_series(first: Option<&Schedule>, second: Option<&Schedule>) -> bool {
    match (first, second) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.steps == b.steps
                && a.upload == b.upload
                && a.compact_seed == b.compact_seed
                && (a.compact_seed.is_some() || a.forcing.len() == b.forcing.len())
                && a.history == b.history
                && a.fixed == b.fixed
                && a.convertible == b.convertible
                && a.directed == b.directed
                && a.reaches == b.reaches
                && a.providers == b.providers
                && a.lakes == b.lakes
                && a.soils == b.soils
                && a.soil_start == b.soil_start
                && a.soil_scratch == b.soil_scratch
                && a.soil_stride == b.soil_stride
                && a.lake_levels == b.lake_levels
                && a.lake_channels == b.lake_channels
                && a.mixed_storage == b.mixed_storage
                && a.shared_restraint == b.shared_restraint
                && a.require_open_faces == b.require_open_faces
                && a.network == b.network
                && a.surface == b.surface
                && a.wave == b.wave
                && a.sections == b.sections
                && a.exchanges == b.exchanges
                && a.shared_bytes == b.shared_bytes
        }
        _ => false,
    }
}

impl Model {
    fn compatible(&self, other: &Self) -> bool {
        let series = same_series(self.schedule.as_ref(), other.schedule.as_ref());
        let derivatives = match (&self.sensitivity, &other.sensitivity) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.linearized == b.linearized
                    && a.base == b.base
                    && a.input.len() == b.input.len()
                    && a.history == b.history
                    && a.pairs == b.pairs
                    && a.shared_k == b.shared_k
                    && a.gradient_only == b.gradient_only
                    && a.output_len == b.output_len
            }
            _ => false,
        };
        series
            && derivatives
            && self.planes == other.planes
            && self.rows == other.rows
            && self.cells == other.cells
            && self.restart == other.restart
            && self.z_size == other.z_size
            && self.doubles == other.doubles
            && self.input.len() == other.input.len()
            && self.levels == other.levels
            && self.indices == other.indices
    }
}

impl Plan {
    /// Lattice extent for a conductivity-only update on a physical plan.
    pub fn face_rebind_cells(&self) -> usize {
        if self.model.face_owners.is_empty() {
            0
        } else {
            self.model.cells
        }
    }

    /// Update three positive DIS face planes. Take the full decoder path if
    /// a link opens or closes, since that can change component grounding.
    /// The caller supplies the original initial state and forcing by reuse.
    pub fn try_rebind_faces(&mut self, faces: &[f64]) -> Result<bool> {
        if self.transfer_failed {
            return Err("rebuild plan after failed transfer".into());
        }
        let cells = self.face_rebind_cells();
        if cells == 0 || faces.len() != 3 * cells {
            return Err("invalid conductivity frame".into());
        }
        let model = &mut self.model;
        let n = model.rows;
        let p = model.levels[0];
        let base = p[3] as usize;
        let scale = p[21] as usize;
        let mut values = vec![0.; 7 * n];
        for axis in 0..3 {
            let plane = &faces[axis * cells..(axis + 1) * cells];
            for (i, owners) in model.face_owners.iter().enumerate() {
                let slot = axis * n + i;
                let a = plane[owners[0] as usize];
                let b = plane.get(owners[axis + 1] as usize).copied().unwrap_or(0.);
                if !a.is_finite() || !b.is_finite() || a < 0. || b < 0. {
                    return Err("invalid or masked face conductance".into());
                }
                // Exact equality of the positive-edge graph also proves
                // that masked links stay at zero, including CHD-owned faces.
                if (a > 0.) != (model.input[base + slot] > 0.)
                    || (b > 0.) != (model.input[base + 3 * n + slot] > 0.)
                {
                    return Ok(false);
                }
                values[n + slot] = a;
                values[4 * n + slot] = b;
                values[i] += a;
                values[i] += b;
            }
        }
        if !values[..n].iter().all(|v| v.is_finite()) {
            return Err("nonfinite principal diagonal".into());
        }
        let schedule = model.schedule.as_mut().ok_or("missing physical schedule")?;
        model.input[scale..base + 6 * n].copy_from_slice(&values);
        if p[27] != 0 && schedule.convertible {
            model.input[base + 6 * n..base + 8 * n].copy_from_slice(&values[n..3 * n]);
            model.input[base + 8 * n..base + 10 * n].copy_from_slice(&values[4 * n..6 * n]);
        }
        schedule.forcing[..n].copy_from_slice(&values[..n]);
        self.ready = false;
        self.transfer_failed = true;
        // SAFETY: original scheduled ranges, prior submissions fenced.
        // Restore both the live and immutable principal diagonal.
        unsafe {
            self.engine.write_fields(scale, &model.input[scale..])?;
            self.engine.write_fields(schedule.upload, &values[..n])?;
        }
        self.completed = 0;
        self.transfer_failed = false;
        Ok(true)
    }

    /// Replace numerical inputs while keeping all Vulkan allocations, bindings,
    /// pipelines and recordings. This includes new face coefficients, initial
    /// state, forcing and derivative seeds. Revalidates the entire host model.
    ///
    /// A layout or decoding error leaves the old solution available. A device
    /// transfer failure disables execution to prevent mixing two input sets.
    pub fn rebind(&mut self, bytes: &[u8]) -> Result<()> {
        self.replace(std::io::Cursor::new(bytes))
    }
    /// Stream a replacement from a file with the same checks as rebind.
    pub fn rebind_file(&mut self, path: &str) -> Result<()> {
        self.replace(std::fs::File::open(path)?)
    }
    /// Consume the whole frame even on an incompatible layout. Further
    /// requests still address the previous plan after a decoding error.
    pub fn rebind_reader(&mut self, input: impl std::io::Read, length: u64) -> Result<()> {
        let mut frame = crate::Frame::new(input, length);
        let result = self.replace(&mut frame);
        frame.finish()?;
        result
    }
    fn replace(&mut self, input: impl crate::Source) -> Result<()> {
        if self.transfer_failed {
            return Err("rebuild plan after failed transfer".into());
        }
        let lines = self.model.levels[0][27] != 0;
        let next = Model::decode_for(input, self.model.restart, lines, Some(&self.model))?;
        if !self.model.compatible(&next) {
            return Err("input layout changed, build a new plan".into());
        }
        self.ready = false;
        self.transfer_failed = true;
        // SAFETY: all prior submissions are fenced. The decoder verified
        // every slice, and compatibility proves the same device ranges.
        unsafe {
            self.engine.install(&next)?;
        }
        self.model = next;
        // The first run must rebuild Galerkin factors even when the steady
        // reuse option is enabled and the previous plan was converged.
        self.completed = 0;
        self.transfer_failed = false;
        Ok(())
    }
}

impl Plan {
    /// Reuse a validated lattice, fine faces, connectivity, permutation
    /// and hierarchy. The new frame carries initial heads in DIS free then
    /// fixed order followed by the ordinary complete period payload.
    pub fn rebind_periods(&mut self, input: impl std::io::Read, length: u64) -> Result<()> {
        let mut frame = crate::Frame::new(input, length);
        let result = self.replace_periods(&mut frame, None);
        frame.finish()?;
        result
    }

    /// Bind the last validated compact seed by device copy. All other
    /// payload fields are identical to rebind_periods. Rejected bindings
    /// retain the accepted endpoint and consume the full input frame.
    pub fn rebind_exported(&mut self, input: impl std::io::Read, length: u64) -> Result<()> {
        let mut frame = crate::Frame::new(input, length);
        let result = match (self.ready, self.exported_seed) {
            (true, Some(seed)) => self.replace_periods(&mut frame, Some(seed)),
            _ => Err("no accepted device export".into()),
        };
        frame.finish()?;
        result
    }

    fn replace_periods(
        &mut self,
        mut frame: impl crate::Source,
        export: Option<(usize, usize)>,
    ) -> Result<()> {
        if self.transfer_failed {
            return Err("rebuild plan after failed transfer".into());
        }
        let m = &self.model;
        let grid = m
            .period_grid
            .as_ref()
            .ok_or("new plan required for this grid")?;
        let old = m.schedule.as_ref().ok_or("missing schedule")?;
        let n = m.rows;
        let mut initial = vec![0.; n + old.fixed];
        crate::model::read_field(&mut frame, &mut initial)?;
        if initial.iter().any(|x| !x.is_finite() || x.abs() >= 1e20) {
            return Err("invalid initial or source data".into());
        }
        let mut fine = m.levels[0];
        let scale = 2 * n + old.fixed + 1;
        let mut doubles = grid.doubles;
        // Supported period frames have no standalone SFR network. The
        // lake, mixed-channel and UZF lists are already installed.
        let lakes = matches!(grid.version, b'J' | b'K' | b'L' | b'M');
        let mut indices = Vec::new();
        let mut schedule = Schedule::read(
            &mut frame,
            (&mut fine, &mut indices),
            &mut doubles,
            &m.input[scale..scale + n],
            old.fixed,
            grid.version,
            (
                Some(old),
                export.unzip().1,
                std::mem::take(&mut self.period_scratch),
            ),
        )?;
        schedule.check_grounding(n, &grid.unrestrained)?;
        if lakes {
            crate::lakes::rebind(&mut schedule, old, &mut doubles)?;
        }
        if frame.remaining()? != 0
            || fine != m.levels[0]
            || doubles != m.doubles
            || !indices.is_empty()
            || !same_series(Some(old), Some(&schedule))
        {
            return Err("period layout changed, build a new plan".into());
        }
        self.ready = false;
        self.transfer_failed = true;
        let fixed = old.fixed;
        // Compact forward schedules keep the grid immutable. Stage
        // overwrites source and scale before the first residual, and
        // current-coefficient lines refresh their four horizontal
        // weights from the original conductances before factoring.
        // Keep the principal and any byte-identical bottom/thickness
        // planes resident. A changed datum is a real geometry update.
        let compact = schedule.compact_seed.is_some() && !self.engine.head_pair;
        let mut retained = 0;
        if compact {
            retained = n;
            if schedule.convertible {
                let end = n + 2 * (n + fixed);
                if crate::engine::field_bytes(&schedule.forcing[n..end])
                    == crate::engine::field_bytes(&old.forcing[n..end])
                {
                    retained = end;
                }
            }
        }
        let m = &mut self.model;
        for (i, &value) in initial[..n].iter().enumerate() {
            m.input[m.indices[i] as usize] = value;
        }
        m.input[n + 1..n + 1 + fixed].copy_from_slice(&initial[n..]);
        let destination = schedule.upload + schedule.forcing.len();
        let previous = m.schedule.replace(schedule).unwrap();
        if compact {
            // Never retain initial live wave data in the spare table.
            // Subsequent device rebinds only replace the forcing.
            self.period_scratch = previous.forcing;
            self.period_scratch.truncate(previous.compact_seed.unwrap());
        }
        // SAFETY: all prior submissions have completed. The checked layout
        // uses exactly the same offsets and capacities as the recorded plan.
        unsafe {
            if compact {
                let bound = m.schedule.as_ref().unwrap();
                self.engine.write_fields(0, &m.input[..n + 1 + fixed])?;
                self.engine
                    .write_fields(bound.upload + retained, &bound.forcing[retained..])?;
            } else {
                self.engine.install(m)?;
            }
            if let Some((source, len)) = export {
                // The seed slot precedes the head history. The packed
                // export is in a distinct, otherwise unused trial plane.
                self.engine.copy_seed(source, destination, len)?;
            }
        }
        self.completed = 0;
        self.transfer_failed = false;
        Ok(())
    }
}
