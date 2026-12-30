// SPDX-License-Identifier: AGPL-3.0-only
//! Application-neutral Cartesian diffusion with time-varying local exchanges.
//! The byte codec is shared with the streaming loader. All routes go through
//! the same connectivity, dimension, tangent and bounds checks before upload.
use crate::{Plan, Result};

/// Typed extensions are mutually exclusive. A routed experiment supplies
/// a slice of ordered reaches per period. The drain plane has one steady step.
#[derive(Clone, Copy)]
pub enum Analysis<'a> {
    Forward,
    Calibration(&'a crate::Calibration<'a>),
    #[cfg(feature = "hydrology")]
    Routed(&'a [&'a [crate::Reach]]),
    /// Ordered reaches per period and fixed (upstream, downstream, fraction)
    /// edges. Set root only at the first reach of each independent group.
    #[cfg(feature = "hydrology")]
    Network {
        series: &'a [&'a [crate::Reach]],
        connections: &'a [(u32, u32, f64)],
    },
    #[cfg(feature = "hydrology")]
    Surface {
        series: &'a [&'a [crate::Reach]],
        connections: &'a [(u32, u32, f64)],
        /// Maximum volumetric evaporation and Picard limit per reach per step.
        evaporation: &'a [&'a [(f64, u32)]],
    },
    #[cfg(feature = "hydrology")]
    Kinematic {
        series: &'a [&'a [crate::Reach]],
        connections: &'a [(u32, u32, f64)],
        evaporation: &'a [&'a [(f64, u32)]],
        storage: &'a [&'a [crate::ChannelStorage]],
    },
    #[cfg(feature = "hydrology")]
    Allocation {
        series: &'a [&'a [crate::Reach]],
        /// Source, destination and rule (ordinary 0, excess 1, fraction 2,
        /// threshold 3, up to 4) in diversion priority order.
        connections: &'a [(u32, u32, f64)],
        values: &'a [&'a [f64]],
        evaporation: &'a [&'a [(f64, u32)]],
        storage: Option<&'a [&'a [crate::ChannelStorage]]>,
    },
    #[cfg(feature = "hydrology")]
    Drain(crate::DrainControls),
}

/// Arrays cover the complete x-fastest lattice, including inactive sites.
pub struct Grid<'a> {
    pub shape: [usize; 3],
    /// 0 absent, 1 unknown, 2 prescribed, 3 vertical pass-through.
    pub state: &'a [u8],
    pub initial: &'a [f64],
    /// One nonnegative weight per positive face, zero at absent faces.
    pub faces: [&'a [f64]; 3],
    pub mobility: Option<Mobility<'a>>,
}

/// Optional upstream saturation law. Each array lists unknowns followed
/// by prescribed sites, in increasing lattice order within each set.
pub struct Mobility<'a> {
    pub bottom: &'a [f64],
    /// Positive enables saturation. Negative selects constant conductivity.
    pub signed_thickness: &'a [f64],
}

/// Outward fluxes summed per free row. Multiple entries may share a row.
pub enum Exchange {
    /// Cubic ramp between lower and upper head for a pumping well.
    SmoothWithdrawal {
        row: usize,
        rate: f64,
        upper: f64,
        lower: f64,
    },
    /// MF6 EVT knots are (fractional depth, fractional rate).
    Evaporation {
        row: usize,
        maximum: f64,
        surface: f64,
        depth: f64,
        surface_fraction: f64,
        knots: Vec<[f64; 2]>,
    },
    /// c * max(u - level, 0)
    Threshold { row: usize, c: f64, level: f64 },
    /// c * (max(u, floor) - ambient)
    Limited {
        row: usize,
        c: f64,
        ambient: f64,
        floor: f64,
    },
}

/// Free-row arrays use increasing lattice order. Empty optional planes
/// mean zero, except gross which defaults to abs(source). Positive sources
/// inject into the domain. Rates already include any time-step factors.
#[derive(Default)]
pub struct Period<'a> {
    pub transient: bool,
    pub source: &'a [f64],
    pub gross: &'a [f64],
    /// Capacity / dt. Must vanish for steady solves.
    pub storage: &'a [f64],
    /// Coefficient of the outward flux transfer * (u - ambient).
    pub transfer: &'a [f64],
    pub ambient: &'a [f64],
    /// Nondecreasing free-row indices, starting at zero.
    pub exchanges: &'a [Exchange],
    pub yield_rates: &'a [f64],
    /// Required. One value per prescribed site, in increasing lattice order.
    pub prescribed: &'a [f64],
}

fn plane(bytes: &mut Vec<u8>, values: &[f64], n: usize) -> Result<()> {
    if values.is_empty() {
        bytes.resize(bytes.len() + 8 * n, 0);
    } else {
        if values.len() != n {
            return Err("wrong field length".into());
        }
        for &value in values {
            bytes.extend(value.to_le_bytes());
        }
    }
    Ok(())
}

impl Grid<'_> {
    /// Build a device plan directly from slices without files or subprocesses.
    /// Pass "" for automatic device selection or a PCI address.
    pub fn plan(
        &self,
        periods: &[Period<'_>],
        restart: usize,
        lines: bool,
        pci: &str,
    ) -> Result<Plan> {
        Plan::from_bytes(&self.encode(periods)?, restart, lines, "auto", pci)
    }

    /// Encode the transport format. Full physical validation happens at
    /// plan creation, so serialized inputs are checked identically on reload.
    pub fn encode(&self, periods: &[Period<'_>]) -> Result<Vec<u8>> {
        self.encode_with(periods, Analysis::Forward)
    }
    pub fn plan_with(
        &self,
        periods: &[Period<'_>],
        analysis: Analysis<'_>,
        restart: usize,
        lines: bool,
        pci: &str,
    ) -> Result<Plan> {
        Plan::from_bytes(
            &self.encode_with(periods, analysis)?,
            restart,
            lines,
            "auto",
            pci,
        )
    }

    pub fn encode_with(&self, periods: &[Period<'_>], analysis: Analysis<'_>) -> Result<Vec<u8>> {
        self.encode_with_previous(periods, analysis, None)
    }

    /// Optionally bind the first storage datum in free DIS row order.
    /// The grid's initial field is still the numerical starting guess.
    pub fn encode_with_previous(
        &self,
        periods: &[Period<'_>],
        analysis: Analysis<'_>,
        previous: Option<&[f64]>,
    ) -> Result<Vec<u8>> {
        self.encode_sections(periods, analysis, previous, &[])
    }

    /// Bind optional station, height and roughness triples per period
    /// and ordered reach. Empty rows select the rectangular rating.
    pub fn encode_sections(
        &self,
        periods: &[Period<'_>],
        analysis: Analysis<'_>,
        previous: Option<&[f64]>,
        sections: &[&[&[[f64; 3]]]],
    ) -> Result<Vec<u8>> {
        #[cfg(not(feature = "hydrology"))]
        if !sections.is_empty() {
            return Err("channel sections require hydrology".into());
        }
        #[cfg(feature = "hydrology")]
        let mut capacity = 0;
        #[cfg(feature = "hydrology")]
        if !sections.is_empty() {
            let Analysis::Allocation { series, .. } = analysis else {
                return Err("use Analysis::Allocation for channel sections".into());
            };
            if sections.len() != periods.len() || series.len() != sections.len() {
                return Err("expected one section set per period".into());
            }
            for (tables, channels) in sections.iter().zip(series) {
                if tables.len() != channels.len() {
                    return Err("expected one section per reach".into());
                }
                let mut count = 0;
                for table in *tables {
                    count += table.len();
                }
                capacity = capacity.max(count);
            }
        }
        let [nx, ny, nz] = self.shape;
        let n = nx.saturating_mul(ny).saturating_mul(nz);
        if !(1..=16_000_000).contains(&n)
            || self.initial.len() != n
            || self.state.len() != n
            || periods.is_empty()
        {
            return Err("invalid grid or empty schedule".into());
        }
        let mut free = 0;
        let mut fixed = 0;
        for kind in self.state {
            match kind {
                0 | 3 => (),
                1 => free += 1,
                2 => fixed += 1,
                _ => return Err("invalid cell state".into()),
            }
        }
        match analysis {
            Analysis::Forward | Analysis::Calibration(_) => {}
            #[cfg(feature = "hydrology")]
            Analysis::Routed(series)
            | Analysis::Network { series, .. }
            | Analysis::Surface { series, .. }
            | Analysis::Allocation { series, .. }
            | Analysis::Kinematic { series, .. } => {
                if self.mobility.is_none() || series.len() != periods.len() || series[0].is_empty()
                {
                    return Err("expected mobility and one nonempty reach series per period".into());
                }
            }
            #[cfg(feature = "hydrology")]
            Analysis::Drain(_) => {
                if self.mobility.is_none() || nz != 1 || periods.len() != 1 || periods[0].transient
                {
                    return Err("expected a steady drain plane with mobility".into());
                }
            }
        };
        if free == 0 {
            return Err("expected unknown sites".into());
        }
        let mut bytes = if self.mobility.is_some() {
            if !cfg!(feature = "hydrology") {
                return Err("mobility requires hydrology".into());
            }
            b"DWVK0005".to_vec()
        } else {
            b"DWVK0003".to_vec()
        };
        for d in self.shape {
            bytes.extend((d as u32).to_le_bytes());
        }
        bytes.extend_from_slice(self.state);
        plane(&mut bytes, self.initial, n)?;
        plane(&mut bytes, &[], n)?;
        let mut diag = vec![0.; n];
        for (axis, stride) in [1, nx, nx * ny].into_iter().enumerate() {
            let face = self.faces[axis];
            if face.len() != n {
                return Err("wrong face length".into());
            }
            for (i, &c) in face.iter().enumerate() {
                let coord = i / stride % self.shape[axis];
                if c == 0. {
                    continue;
                }
                if !c.is_finite()
                    || c < 0.
                    || coord + 1 == self.shape[axis]
                    || !matches!(self.state[i], 1 | 2)
                {
                    return Err("invalid or masked face".into());
                }
                let other = if axis == 2 {
                    crate::model::vertical_owner(self.state, i, stride, true)
                        .ok_or("missing lower cell")?
                } else {
                    i + stride
                };
                if !matches!(self.state[other], 1 | 2) {
                    return Err("invalid or masked face".into());
                }
                diag[i] += c;
                diag[other] += c;
            }
        }
        plane(&mut bytes, &diag, n)?;
        drop(diag);
        for f in self.faces {
            plane(&mut bytes, f, n)?;
        }
        if let Analysis::Calibration(request) = analysis {
            if request.observations.len() != periods.len() {
                return Err("expected one observation per period".into());
            }
            bytes[7] = if self.mobility.is_some() { b'B' } else { b'9' };
            bytes.extend(u32::try_from(periods.len())?.to_le_bytes());
            for r in request.half_resistance {
                if r.len() != free {
                    return Err("wrong resistance length".into());
                }
                plane(&mut bytes, r, free)?;
            }
            plane(&mut bytes, request.log_direction, free)?;
            for obs in request.observations {
                if obs.target.len() != free || obs.inverse_sigma.len() != free {
                    return Err("wrong observation length".into());
                }
                for a in [obs.source_direction, obs.target, obs.inverse_sigma] {
                    plane(&mut bytes, a, free)?;
                }
            }
        }
        bytes.extend(u32::try_from(periods.len())?.to_le_bytes());
        #[cfg(feature = "hydrology")]
        if let Analysis::Routed(series)
        | Analysis::Network { series, .. }
        | Analysis::Surface { series, .. }
        | Analysis::Allocation { series, .. }
        | Analysis::Kinematic { series, .. } = analysis
        {
            bytes[7] = b'7';
            bytes.extend(u32::try_from(series[0].len())?.to_le_bytes());
            if let Analysis::Network { connections, .. }
            | Analysis::Surface { connections, .. }
            | Analysis::Allocation { connections, .. }
            | Analysis::Kinematic { connections, .. } = analysis
            {
                bytes[7] = if let Analysis::Allocation { storage, .. } = analysis {
                    if storage.is_some() {
                        b'G'
                    } else {
                        b'F'
                    }
                } else if matches!(analysis, Analysis::Kinematic { .. }) {
                    b'E'
                } else if matches!(analysis, Analysis::Surface { .. }) {
                    b'D'
                } else {
                    b'C'
                };
                bytes.extend(u32::try_from(connections.len())?.to_le_bytes());
                for &(from, to, fraction) in connections {
                    bytes.extend(from.to_le_bytes());
                    bytes.extend(to.to_le_bytes());
                    bytes.extend(fraction.to_le_bytes());
                }
                if capacity > 0 {
                    bytes[7] = if bytes[7] == b'G' { b'I' } else { b'H' };
                    bytes.extend(u32::try_from(capacity)?.to_le_bytes());
                }
            }
        }
        if let Some(m) = &self.mobility {
            if m.bottom.len() != free + fixed || m.signed_thickness.len() != free + fixed {
                return Err("wrong mobility length".into());
            }
            plane(&mut bytes, m.bottom, free + fixed)?;
            plane(&mut bytes, m.signed_thickness, free + fixed)?;
        }
        #[cfg(feature = "hydrology")]
        if let Analysis::Drain(controls) = analysis {
            bytes[7] = b'6';
            plane(
                &mut bytes,
                &[
                    controls.initial_shift,
                    controls.median_principal,
                    controls.max_displacement,
                ],
                3,
            )?;
        }
        for (_step, p) in periods.iter().enumerate() {
            if p.prescribed.len() != fixed {
                return Err("wrong prescribed length".into());
            }
            let datum = if _step == 0 { previous } else { None };
            if datum.is_some() && !p.transient {
                return Err("storage head requires a transient first step".into());
            }
            let kind = if datum.is_some() {
                2
            } else {
                u32::from(p.transient)
            };
            bytes.extend(kind.to_le_bytes());
            let mut count = p.exchanges.len();
            for exchange in p.exchanges {
                if let Exchange::Evaporation { knots, .. } = exchange {
                    count += 1 + knots.len();
                }
            }
            bytes.extend(u32::try_from(count)?.to_le_bytes());
            if let Some(old) = datum {
                if old.len() != free {
                    return Err("wrong storage head length".into());
                }
                plane(&mut bytes, old, free)?;
            }
            plane(&mut bytes, p.source, free)?;
            if p.gross.is_empty() && !p.source.is_empty() {
                for value in p.source {
                    bytes.extend(value.abs().to_le_bytes());
                }
            } else {
                plane(&mut bytes, p.gross, free)?;
            }
            for a in [p.storage, p.transfer, p.ambient] {
                plane(&mut bytes, a, free)?;
            }
            let mut offset = 0;
            let mut i = 0;
            for exchange in p.exchanges {
                let row = match *exchange {
                    Exchange::Threshold { row, .. }
                    | Exchange::Limited { row, .. }
                    | Exchange::SmoothWithdrawal { row, .. }
                    | Exchange::Evaporation { row, .. } => row,
                };
                if row >= free || row + 1 < offset {
                    return Err("unordered or out-of-range exchange".into());
                }
                while offset <= row {
                    bytes.extend((i as f64).to_le_bytes());
                    offset += 1;
                }
                i += 1;
                if let Exchange::Evaporation { knots, .. } = exchange {
                    i += 1 + knots.len();
                }
            }
            while offset <= free {
                bytes.extend((count as f64).to_le_bytes());
                offset += 1;
            }
            for exchange in p.exchanges {
                let entry = match *exchange {
                    Exchange::SmoothWithdrawal {
                        rate, upper, lower, ..
                    } => [rate, upper, lower, 2.],
                    Exchange::Evaporation {
                        maximum,
                        surface,
                        depth,
                        surface_fraction,
                        ref knots,
                        ..
                    } => {
                        plane(&mut bytes, &[maximum, surface, depth, 3.], 4)?;
                        plane(
                            &mut bytes,
                            &[surface_fraction, knots.len() as f64, 0., 4.],
                            4,
                        )?;
                        for &[d, r] in knots {
                            plane(&mut bytes, &[d, r, 0., 5.], 4)?;
                        }
                        continue;
                    }
                    Exchange::Threshold { c, level, .. } => [c, level, 0., 0.],
                    Exchange::Limited {
                        c, ambient, floor, ..
                    } => [c, ambient, floor, 1.],
                };
                plane(&mut bytes, &entry, 4)?;
            }
            if self.mobility.is_some() {
                plane(&mut bytes, p.yield_rates, free)?;
            } else if !p.yield_rates.is_empty() {
                return Err("yield requires mobility".into());
            }
            plane(&mut bytes, p.prescribed, fixed)?;
            #[cfg(feature = "hydrology")]
            if let Analysis::Routed(series)
            | Analysis::Network { series, .. }
            | Analysis::Surface { series, .. }
            | Analysis::Allocation { series, .. }
            | Analysis::Kinematic { series, .. } = analysis
            {
                if series[_step].len() != series[0].len() {
                    return Err("reach count changed".into());
                }
                for reach in series[_step] {
                    plane(&mut bytes, &reach.record(free)?, crate::streams::WIDTH)?;
                }
                if let Analysis::Surface { evaporation, .. }
                | Analysis::Allocation { evaporation, .. }
                | Analysis::Kinematic { evaporation, .. } = analysis
                {
                    if evaporation.len() != series.len()
                        || evaporation[_step].len() != series[0].len()
                    {
                        return Err("expected evaporation for every reach and step".into());
                    }
                    for &(potential, limit) in evaporation[_step] {
                        plane(&mut bytes, &[potential, limit as f64], 2)?;
                    }
                }
                if let Analysis::Kinematic { storage, .. }
                | Analysis::Allocation {
                    storage: Some(storage),
                    ..
                } = analysis
                {
                    if storage.len() != series.len() || storage[_step].len() != series[0].len() {
                        return Err("expected storage for every reach and step".into());
                    }
                    for c in storage[_step] {
                        plane(
                            &mut bytes,
                            &[
                                c.length,
                                c.width,
                                c.timestep,
                                c.weight,
                                c.previous_inlet,
                                c.previous_outlet,
                            ],
                            6,
                        )?;
                    }
                }
                if let Analysis::Allocation {
                    connections,
                    values,
                    ..
                } = analysis
                {
                    if values.len() != series.len() || values[_step].len() != connections.len() {
                        return Err(
                            "expected an allocation setting per connection and period".into()
                        );
                    }
                    plane(&mut bytes, values[_step], connections.len())?;
                    if capacity > 0 {
                        let mut end = 0;
                        bytes.extend(0f64.to_le_bytes());
                        for section in sections[_step] {
                            end += section.len();
                            bytes.extend((end as f64).to_le_bytes());
                        }
                        for section in sections[_step] {
                            plane(&mut bytes, section.as_flattened(), 3 * section.len())?;
                        }
                        plane(&mut bytes, &[], 3 * (capacity - end))?;
                    }
                }
            }
        }
        Ok(bytes)
    }
}
