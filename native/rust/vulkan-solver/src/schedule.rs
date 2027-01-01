// SPDX-License-Identifier: AGPL-3.0-only
//! DWVK0002 extends the static fixture with prescribed heads and forcing.
//! DWVK0003 also distinguishes transient steps with zero elastic storage.
//! DWVK0005 includes layer geometry, convertible cells and specific yield.
//! DWVK0008 follows a confined derivative payload with a DWVK0003 schedule.
//! DWVK0009 combines time contributions to one static log-K field.
//! DWVK000A and DWVK000B add convertible geometry and specific yield to 8 and 9.
//! DWVK000C adds fixed routing edges to DWVK0007 reach records.
//! DWVK000D adds active-stage evaporation and per-reach Picard limits.
//! DWVK000E adds kinematic storage and carries accepted endpoint flows.
//! DWVK000F and G add scheduled split and diversion controls to D and E.
//! Keep every step in DIS free-row order. The GPU performs the permutation
//! when it installs a new period, without downloading the previous state.
use crate::{engine::field_bytes, model::Params, streams, Result};
use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hasher},
    ops::Range,
};

pub struct Schedule {
    pub steps: Vec<Step>,
    pub upload: usize,
    pub forcing: Vec<f64>,
    pub shared_bytes: usize,
    pub history: usize,
    pub fixed: usize,
    pub convertible: bool,
    pub directed: bool,
    pub reaches: usize,
    pub lakes: usize,
    pub providers: usize,
    pub soils: usize,
    pub soil_start: usize,
    pub soil_scratch: i32,
    // DWVK000L stores one seed plus two alternating trial planes.
    pub soil_stride: usize,
    // DWVK000M appends only the live seed to the packed forcing. Its
    // device reservation stays fixed when the number of waves changes.
    pub compact_seed: Option<usize>,
    pub lake_levels: usize,
    pub lake_channels: usize,
    pub mixed_storage: bool,
    pub shared_restraint: bool,
    // Permanent anchors require horizontal convertible faces to stay open.
    pub require_open_faces: bool,
    pub network: i32,
    pub sections: i32,
    pub surface: bool,
    pub wave: bool,
    pub exchanges: usize,
}

#[derive(PartialEq, Eq)]
pub struct Step {
    pub source: i32,
    gross: i32,
    pub storage: i32,
    pub ghb: i32,
    ghb_head: i32,
    pub offsets: i32,
    pub prescribed: i32,
    pub transient: bool,
    previous: i32,
    pub shared_ghb_bits: u64,
}

impl Step {
    fn addresses(&self, yields: usize) -> [i32; 7] {
        [
            self.source,
            self.gross,
            self.storage,
            self.ghb,
            self.ghb_head,
            self.offsets,
            self.prescribed - yields as i32,
        ]
    }

    // Stage borrows otherwise unused parent/child slots for field addresses.
    // Other commands retain the original level parameters.
    pub fn bind(&self, p: &mut Params, endpoint: i32) {
        p[8] = self.shared_ghb_bits as i32;
        p[15] = (self.shared_ghb_bits >> 32) as i32;
        p[9] = self.gross;
        p[10] = self.storage;
        p[11] = self.ghb;
        p[12] = endpoint;
        p[13] = self.ghb_head;
        p[14] = self.offsets;
        p[26] = i32::from(self.transient);
        p[28] = if endpoint == 0 { self.previous } else { 0 };
        p[30] = self.prescribed;
        p[31] = self.source;
    }
}

// Only immutable inputs may share an address. A matching fingerprint
// shortlists candidates. Confirm every bit, including the sign of zero.
// Compact the validated tail in place before reading the next step.
#[derive(Default)]
struct Fields(HashMap<(usize, u64), Vec<usize>>);
impl Fields {
    fn retain(&mut self, buffer: &mut [f64], region: Range<usize>, cursor: &mut usize) -> usize {
        let mut fingerprint = DefaultHasher::new();
        let data = field_bytes(&buffer[region.clone()]);
        fingerprint.write(data);
        let candidates = self
            .0
            .entry((region.len(), fingerprint.finish()))
            .or_default();
        for &position in candidates.iter() {
            if field_bytes(&buffer[position..position + region.len()]) == data {
                return position;
            }
        }
        let position = *cursor;
        debug_assert!(position <= region.start);
        *cursor += region.len();
        if position != region.start {
            buffer.copy_within(region, position);
        }
        candidates.push(position);
        position
    }
}

// Replay the original packing decisions while decoding new inputs. Two
// independent slots may acquire equal values. A previously shared slot
// cannot split because its address is baked into multiple recordings.
fn retain_bound(
    buffer: &mut [f64],
    region: Range<usize>,
    cursor: &mut usize,
    position: usize,
) -> Result<usize> {
    if position == *cursor {
        if position != region.start {
            buffer.copy_within(region.clone(), position);
        }
        *cursor += region.len();
    } else {
        if position + region.len() > *cursor {
            return Err("invalid prior schedule offset".into());
        }
        if field_bytes(&buffer[position..position + region.len()]) != field_bytes(&buffer[region]) {
            return Err("input layout changed, shared fields diverged".into());
        }
    }
    Ok(position)
}

fn count(file: &mut impl crate::Source) -> Result<usize> {
    let mut bytes = [0; 4];
    file.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

// Extra records following an evaporation curve belong to the same row.
// Validate every child before any dynamic indexing in a shader.
fn validate_exchanges(
    values: &[f64],
    offsets: &[f64],
    convertible: bool,
    directed: bool,
) -> Result<()> {
    let records = values.as_chunks::<4>().0;
    for pair in offsets.windows(2) {
        let mut i = pair[0] as usize;
        let end = pair[1] as usize;
        while i < end {
            let [c, stage, bed, kind] = records[i];
            i += 1;
            if c < 0. {
                return Err("negative exchange rate or coefficient".into());
            }
            if kind == 0. || (kind == 1. && stage >= bed) {
                continue;
            }
            if !convertible || directed {
                return Err("nonlinear withdrawal requires ordinary mobility".into());
            }
            if kind == 2. && stage > bed {
                continue;
            }
            if kind != 3. || bed < 0. || i >= end {
                return Err("invalid exchange or incomplete evaporation header".into());
            }
            let [_, count, _, tag] = records[i];
            i += 1;
            if tag != 4. || count < 0. || count.fract() != 0. || count > (end - i) as f64 {
                return Err("invalid evaporation knot count".into());
            }
            let mut previous = 0.;
            for &[depth, _, _, marker] in &records[i..i + count as usize] {
                if marker != 5. || depth <= previous || depth >= 1. {
                    return Err("invalid evaporation depth fraction".into());
                }
                previous = depth;
            }
            i += count as usize;
        }
    }
    Ok(())
}

fn exchange_capacity(entries: usize, reserve: bool) -> usize {
    if reserve {
        entries.max(1).next_multiple_of(32)
    } else {
        entries
    }
}

impl Schedule {
    /// Surface packages also need signed storage and GHB totals for
    /// singleton batches. The current head stays in its normal slot.
    pub fn needs_budget(&self) -> bool {
        self.steps.len() > 1 || self.soils > 0 || self.lakes > 0
    }

    /// A small compact plane fits one batch of transfer regions. For
    /// larger grids pack the accepted prefixes directly on the device.
    pub fn pack_terminal(&self) -> bool {
        self.compact_seed.is_some() && self.soils > crate::engine::COPY_REGIONS
    }

    /// In a steady component with only fixed fluxes and rivers, internal
    /// face fluxes cancel. If every head were at or below its river bed,
    /// the net inflow would be sum(Q + C * (stage - bed)). A strictly
    /// positive lower bound proves that some positive conductance must
    /// be on the head-dependent branch at any balanced solution.
    pub fn river_restraint(&self, step: &Step, rows: &[usize], n: usize) -> bool {
        if step.transient || self.reaches != 0 || self.lakes != 0 || self.soils != 0 {
            return false;
        }
        let source = step.source as usize - self.upload;
        let offsets = step.offsets as usize - self.upload;
        let mut lower = 0.0;
        let mut river = false;
        for &row in rows {
            lower = (lower + self.forcing[source + row]).next_down();
            let begin = self.forcing[offsets + row] as usize;
            let end = self.forcing[offsets + row + 1] as usize;
            for i in begin..end {
                let start = offsets + n + 1 + 4 * i;
                let entry = &self.forcing[start..start + 4];
                if entry[3] != 1.0 {
                    return false;
                }
                let c = entry[0];
                if c > 0.0 {
                    river = true;
                    let depth = (entry[1] - entry[2]).next_down().max(0.0);
                    lower = (lower + (c * depth).next_down()).next_down();
                }
            }
        }
        river && lower.is_finite() && lower > 0.0
    }

    pub fn read(
        file: &mut impl crate::Source,
        grid: (&mut Params, &mut Vec<i32>),
        doubles: &mut usize,
        principal: &[f64],
        fixed: usize,
        version: u8,
        binding: (Option<&Self>, Option<usize>, Vec<f64>),
    ) -> Result<Self> {
        let (layout, device_seed, scratch) = binding;
        let (p, indices) = grid;
        let directed = version == b'6';
        let tabular = matches!(version, b'H' | b'I');
        let rules = matches!(version, b'F' | b'G') || tabular;
        let wave = matches!(version, b'E' | b'G' | b'I');
        let surface = rules || wave || version == b'D';
        let mut providers = 0;
        let mut lake_levels = 1;
        let mut lake_channels = 0;
        let mut mixed_storage = false;
        let lake_plan = matches!(version, b'J' | b'K' | b'L' | b'M');
        let routed = lake_plan || surface || matches!(version, b'7' | b'C');
        let convertible = routed || directed || matches!(version, b'5' | b'A' | b'B');
        let periods = convertible || matches!(version, b'3' | b'8' | b'9');
        let n = principal.len();
        let steps = count(file)?;
        let reaches = if routed { count(file)? } else { 0 };
        if routed && !(1..=i32::MAX as usize / 10).contains(&reaches) {
            return Err("invalid reach count".into());
        }
        let lakes = if lake_plan { count(file)? } else { 0 };
        let (soils, soil_start) = if matches!(version, b'K' | b'L' | b'M') {
            let n = count(file)?;
            let pos = count(file)?;
            if n == 0 || pos == 0 || pos + 1 + 4 * n > reaches {
                return Err("invalid UZF schedule".into());
            }
            (n, pos)
        } else {
            (0, reaches)
        };
        let compact = version == b'M';
        let soil_stride = if version == b'L' || compact {
            let stride = count(file)?;
            if !(5..=1_000_003).contains(&stride) {
                return Err("invalid resident wave stride".into());
            }
            stride
        } else {
            0
        };
        let live = if compact {
            let waves = count(file)?;
            if waves < 3 * soils || waves > soils * soil_stride || 4 * waves > i32::MAX as usize {
                return Err("invalid live wave count".into());
            }
            4 * waves
        } else {
            0
        };
        let links = if version == b'C' || surface {
            count(file)?
        } else {
            0
        };
        let routing = (streams::WIDTH
            + if wave {
                8
            } else if surface {
                2
            } else {
                0
            })
            * reaches;
        let network = if (rules && !tabular) || links != 0 || version == b'C' {
            streams::network(
                file,
                links,
                reaches,
                indices,
                if rules { routing } else { 0 },
            )?
        } else {
            0
        };
        let routing = routing + if rules { links } else { 0 };
        let sections = if tabular { i32::try_from(routing)? } else { 0 };
        let routing = if tabular {
            routing + reaches + 1 + 3 * count(file)?
        } else {
            routing
        };
        // A rolling request can consume the last compact device export.
        // The header and the per-soil prefix checks still cover every wave.
        let seed_bytes = match device_seed {
            None => 8 * live,
            Some(len) if compact && len == live => 0,
            Some(_) => return Err("wrong resident wave length".into()),
        };
        let remaining = usize::try_from(file.remaining()?)?
            .checked_sub(seed_bytes)
            .ok_or("truncated wave seed")?;
        // The total descriptor, all push constants and all shader addresses
        // must fit before allocating any untrusted schedule payload.
        let header = if periods { 8 } else { 4 };
        let geometry = if convertible { 2 * (n + fixed) } else { 0 };
        let yield_count = if convertible { n } else { 0 };
        let minimum = header + (6 * n + 1 + fixed + yield_count + routing) * 8;
        if steps == 0 || steps > remaining / minimum || remaining / 8 > i32::MAX as usize {
            return Err("invalid schedule size".into());
        }
        // Two face slopes in each horizontal direction precede h0.
        // Vertical conductances stay saturated in these NPF equations.
        // Directed planes recover the opposite slope from the adjacent
        // free row and include a CHD neighbour in the local tangent.
        let base = *doubles + if convertible && !directed { 8 * n } else { 0 };
        let upload = base + 2 * n; // previous head and live operator tangent
        let history = upload + n + (remaining - steps * header) / 8;
        // A single-step run can read the actual head buffer at exit.
        let reserve_seed = if compact { 4 * soils * soil_stride } else { 0 };
        let exchanges = if steps == 1 {
            history
        } else {
            history + n * steps
        };
        let exchanges = exchanges + reserve_seed;
        let end = exchanges + streams::output_width(wave) * reaches * steps;
        if end > i32::MAX as usize {
            return Err("schedule offset overflow".into());
        }
        if let Some(old) = layout {
            if old.steps.len() != steps
                || old.fixed != fixed
                || old.upload != upload
                || old.reaches != reaches
                || old.lakes != lakes
                || old.soils != soils
                || old.soil_stride != soil_stride
                || old.soil_start != soil_start
                || old.directed != directed
                || old.convertible != convertible
            {
                return Err("input layout changed, build a new plan".into());
            }
        }
        p[19] = base as i32;
        let capacity = match layout {
            Some(old) if steps > 1 => old.forcing.len() + minimum / 8,
            Some(old) => old.forcing.len(),
            None => principal.len(),
        };
        let mut forcing = scratch;
        if forcing.capacity() < capacity {
            forcing.reserve_exact(capacity - forcing.len());
        }
        // A compact rebind can reuse the initialized backing store from
        // two periods ago. Every live byte is written before validation.
        // Keep the active plan independent until the replacement passes.
        let prefix = n + if convertible { geometry } else { 0 };
        if forcing.len() < prefix {
            forcing.resize(prefix, 0.);
        }
        forcing[..n].copy_from_slice(principal);
        if convertible {
            if remaining < steps * minimum + geometry * 8 {
                return Err("truncated convertible geometry".into());
            }
            crate::model::read_field(file, &mut forcing[n..prefix])?;
            let fields = &forcing[n..prefix];
            if fields.iter().any(|v| !v.is_finite() || v.abs() >= 1e20)
                || fields[n + fixed..].contains(&0.)
            {
                return Err("invalid bottom or signed thickness".into());
            }
        }
        if soil_stride > 0 && !compact {
            let size = 4 * soils * soil_stride;
            if size > i32::MAX as usize || remaining < steps * minimum + (geometry + size) * 8 {
                return Err("truncated resident waves".into());
            }
            let start = forcing.len();
            crate::model::append_f64(file, &mut forcing, size)?;
            if forcing[start..].iter().any(|x| !x.is_finite()) {
                return Err("invalid resident waves".into());
            }
        }
        if directed {
            if steps != 1 || remaining < minimum + geometry * 8 + 24 {
                return Err("expected one steady drain step".into());
            }
            for _ in 0..3 {
                let mut bytes = [0; 8];
                file.read_exact(&mut bytes)?;
                let value = f64::from_le_bytes(bytes);
                if !value.is_finite() || value <= 0. {
                    return Err("invalid drain continuation scale".into());
                }
                forcing.push(value);
            }
        }
        // Keep the decoded CSR extent independent of its active record
        // count for sparse routed schedules. Offsets still end at the exact
        // validated count. Padding is never traversed by a shader.
        let reserve = routed && steps > 1 && n >= 1024;
        let mut padding = 0;
        let mut records: Vec<Step> = Vec::new();
        let mut fields = Fields::default();
        let mut unshared = if compact { prefix } else { forcing.len() };
        // The initialized tail is scratch. Retain it between periods
        // so reading repeated planes never has to clear it first.
        let mut packed = unshared;
        for _ in 0..steps {
            let kind = if periods { count(file)? } else { 0 };
            if kind > 2 || (kind == 2 && !records.is_empty()) {
                return Err("invalid stress period kind".into());
            }
            let transient = kind != 0;
            if directed && transient {
                return Err("drain continuation requires steady flow".into());
            }
            let entries = count(file)?;
            let len = 6 * n + 1 + 4 * entries + fixed + yield_count;
            // An optional first-period storage datum permits an independent
            // Newton start. Later periods always inherit the accepted state.
            let previous = if kind == 2 {
                if upload + unshared + n > history {
                    return Err("truncated storage head".into());
                }
                // Only the first period may carry a separate datum.
                let offset = packed;
                if forcing.len() < offset + n {
                    forcing.resize(offset + n, 0.);
                }
                crate::model::read_field(file, &mut forcing[offset..offset + n])?;
                if forcing[offset..offset + n]
                    .iter()
                    .any(|v| !v.is_finite() || v.abs() >= 1e20)
                {
                    return Err("invalid previous head".into());
                }
                packed += n;
                unshared += n;
                (upload + offset) as i32
            } else {
                0
            };
            let begin = packed;
            if upload + unshared + len + routing > history + padding {
                return Err("truncated schedule".into());
            }
            let limit = begin + len + routing;
            if limit > forcing.len() {
                forcing.resize(limit, 0.);
            }
            crate::model::read_field(file, &mut forcing[begin..limit])?;
            let step = &forcing[begin..limit];
            let offsets = &step[5 * n..=6 * n];
            let exchange_end = len - fixed - yield_count;
            // On rebind, an address shared with the preceding step
            // in this frame must still be bit-identical. retain_bound
            // enforces that before packing succeeds. Reuse *only* the
            // validation of that step's source, GHB and exchange planes.
            // Storage, yield, prescribed heads and routing remain live.
            let repeated_stress = if let (Some(old), Some(last)) = (layout, records.last()) {
                let bound = &old.steps[records.len()];
                bound.source == last.source
                    && bound.gross == last.gross
                    && bound.ghb == last.ghb
                    && bound.ghb_head == last.ghb_head
                    && bound.offsets == last.offsets
            } else {
                false
            };
            if convertible {
                let bottom = &forcing[n..2 * n + fixed];
                let height = &forcing[2 * n + fixed..3 * n + 2 * fixed];
                if (!repeated_stress
                    && (0..n).any(|i| {
                        height[i] > 0. && step[3 * n + i] > 0. && step[4 * n + i] < bottom[i]
                    }))
                    || (0..fixed)
                        .any(|i| height[n + i] > 0. && step[len - fixed + i] < bottom[n + i])
                {
                    return Err("convertible boundary head below cell bottom".into());
                }
            }
            let yield_rates = &step[exchange_end..len - fixed];
            // lakes::validate checks the whole lake/soil table for
            // finiteness. Avoid sweeping those same records twice.
            let finite_end = if lake_plan { len } else { step.len() };
            if yield_rates.iter().enumerate().any(|(i, &rate)| {
                rate < 0. || (rate != 0. && (!transient || forcing[2 * n + fixed + i] < 0.))
            }) || step[exchange_end..finite_end]
                .iter()
                .any(|v| !v.is_finite())
                || step[2 * n..3 * n]
                    .iter()
                    .any(|&v| !v.is_finite() || v < 0. || (periods && !transient && v != 0.))
                || offsets[n] != entries as f64
                || step[len - fixed..len].iter().any(|v| v.abs() >= 1e20)
            {
                return Err("invalid scheduled row or CSR offset".into());
            }
            if !repeated_stress {
                if step[..2 * n]
                    .iter()
                    .chain(&step[3 * n..exchange_end])
                    .any(|v| !v.is_finite())
                    || (0..n).any(|i| step[n + i] < step[i].abs() || step[3 * n + i] < 0.)
                    || offsets[0] != 0.
                    || offsets
                        .windows(2)
                        .any(|pair| pair[0] > pair[1] || pair[0].fract() != 0.)
                {
                    return Err("invalid scheduled row or CSR offset".into());
                }
                if entries > 0 {
                    validate_exchanges(
                        &step[6 * n + 1..exchange_end],
                        offsets,
                        convertible,
                        directed,
                    )?;
                }
            }
            if lake_plan {
                let (levels, channels, sources, storing) = crate::lakes::validate(
                    &step[len..],
                    n,
                    lakes,
                    transient,
                    soils,
                    soil_start,
                    soil_stride,
                )?;
                if compact && records.is_empty() {
                    crate::uzf::bind_seed(
                        &mut forcing[begin + len..limit],
                        soil_start,
                        soils,
                        live,
                    )?;
                }
                if !records.is_empty()
                    && (mixed_storage != storing || (storing && lake_channels != channels))
                {
                    return Err("mixed channel storage layout changed".into());
                }
                mixed_storage = storing;
                providers = providers.max(sources);
                lake_levels = lake_levels.max(levels);
                lake_channels = lake_channels.max(channels);
            } else if routed {
                let split = len + streams::WIDTH * reaches;
                streams::validate(&step[len..split], n)?;
                if surface
                    && step[split..split + 2 * reaches]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .any(|&[potential, limit]| {
                            potential < 0.
                                || !(1.0..=i32::MAX as f64).contains(&limit)
                                || limit.fract() != 0.
                        })
                {
                    return Err("invalid channel evaporation controls".into());
                }
                if tabular {
                    streams::check_sections(reaches, &step[len + sections as usize..])?;
                }
                if rules && links != 0 {
                    streams::check_allocations(indices, network as usize, reaches, &step[len..])?;
                }
                if wave
                    && step[split + 2 * reaches..split + 8 * reaches]
                        .as_chunks::<6>()
                        .0
                        .iter()
                        .any(|&[length, width, dt, weight, up, down]| {
                            length <= 0.
                                || width <= 0.
                                || dt < 0.
                                || (dt > 0. && !transient)
                                || !(0.0..=1.).contains(&weight)
                                || up < 0.
                                || down < 0.
                        })
                {
                    return Err("invalid channel storage controls".into());
                }
            }
            let extra = 4 * (exchange_capacity(entries, reserve) - entries);
            if extra != 0 {
                padding += extra;
                if end + padding > i32::MAX as usize {
                    return Err("schedule offset overflow".into());
                }
                let tail = begin + exchange_end;
                if limit + extra > forcing.len() {
                    forcing.resize(limit + extra, 0.);
                }
                forcing.copy_within(tail..limit, tail + extra);
                forcing[tail..tail + extra].fill(0.);
            }
            let exchange_end = exchange_end + extra;
            let len = len + extra;
            unshared += len + routing;
            let mut cursor = begin;
            let bounds = [
                0,
                n,
                2 * n,
                3 * n,
                4 * n,
                5 * n,
                exchange_end,
                len + routing,
            ];
            let bound = if let Some(old) = layout {
                let previous = &old.steps[records.len()];
                let last = previous.offsets as usize - old.upload + n;
                if previous.transient != transient
                    || (previous.previous != 0) != (kind == 2)
                    || exchange_capacity(old.forcing[last] as usize, reserve)
                        != exchange_capacity(entries, reserve)
                {
                    return Err("period kind or exchange count changed".into());
                }
                Some(previous.addresses(yield_count))
            } else {
                None
            };
            let mut addresses = [0; 7];
            for (slot, pair) in bounds.windows(2).enumerate() {
                let range = begin + pair[0]..begin + pair[1];
                // A single plane needs no lookup. In particular its
                // source immediately follows the three shift parameters.
                // In a rolling UZF batch the next forcing can split any
                // pair of identical periods. Keep stable offsets rather
                // than rebuilding every pipeline on a wet/dry transition.
                let pos = if steps == 1 || compact {
                    cursor = range.end;
                    range.start
                } else if let Some(prior) = bound {
                    retain_bound(
                        &mut forcing,
                        range,
                        &mut cursor,
                        prior[slot] as usize - upload,
                    )?
                } else {
                    fields.retain(&mut forcing, range, &mut cursor)
                };
                addresses[slot] = (upload + pos) as i32;
            }
            packed = cursor;
            let [source, gross, storage, ghb, ghb_head, offsets, tail] = addresses;
            records.push(Step {
                previous,
                shared_ghb_bits: 0,
                source,
                gross,
                storage,
                ghb,
                ghb_head,
                offsets,
                prescribed: tail + yield_count as i32,
                transient,
            });
        }
        forcing.truncate(packed);
        if compact && device_seed.is_none() {
            crate::model::append_f64(file, &mut forcing, live)?;
            if forcing[packed..].iter().any(|x| !x.is_finite()) {
                return Err("invalid live wave seed".into());
            }
        }
        if file.remaining()? != 0 {
            return Err("unexpected schedule data".into());
        }
        let saved = unshared - packed;
        let history = history + reserve_seed + padding - saved;
        let exchanges = exchanges + padding - saved;
        *doubles = end + padding - saved;
        Ok(Self {
            steps: records,
            upload,
            forcing,
            shared_bytes: saved * 8,
            history: if steps == 1 { p[18] as usize } else { history },
            fixed,
            convertible,
            directed,
            reaches,
            lakes,
            providers,
            soils,
            soil_start,
            soil_scratch: 0,
            soil_stride,
            compact_seed: compact.then_some(packed),
            lake_levels,
            lake_channels,
            mixed_storage,
            shared_restraint: false,
            require_open_faces: false,
            network,
            sections,
            surface,
            wave,
            exchanges,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaporation_records_must_fit_one_row() {
        let mut entries = [1., 8., 3., 3., 0.8, 1., 0., 4., 0.6, 0.45, 0., 5.];
        assert!(super::validate_exchanges(&entries, &[0., 3.], true, false).is_ok());
        assert!(super::validate_exchanges(&entries, &[0., 2., 3.], true, false).is_err());
        assert!(super::validate_exchanges(&entries, &[0., 3.], true, true).is_err());
        entries[8] = 1.;
        assert!(super::validate_exchanges(&entries, &[0., 3.], true, false).is_err());
    }

    #[test]
    fn stable_slots_compare_all_bits() {
        let mut buffer = [0., 4., 0., 4., -0., 4., 0., 4.];
        let mut cursor = 2;
        assert_eq!(retain_bound(&mut buffer, 2..4, &mut cursor, 0).unwrap(), 0);
        assert!(retain_bound(&mut buffer, 4..6, &mut cursor, 0).is_err());
        assert_eq!(cursor, 2);
        assert_eq!(retain_bound(&mut buffer, 6..8, &mut cursor, 2).unwrap(), 2);
        assert_eq!(cursor, 4);
    }

    #[test]
    fn compact_only_identical_fields_including_signed_zero() {
        let mut fields = Fields::default();
        let mut cursor = 0;
        // A different last bit or negative zero must not alias. Compact
        // forward in place, then reuse the moved field from a later step.
        let next = 1.0f64.next_up();
        let mut data = [1., 0., 1., 0., 1., -0., next, 0., 1., -0.];
        let mut positions = Vec::new();
        for i in (0..data.len()).step_by(2) {
            positions.push(fields.retain(&mut data, i..i + 2, &mut cursor));
        }
        assert_eq!(positions, [0, 0, 2, 4, 2]);
        assert_eq!(cursor, 6);
        assert!(data[3].is_sign_negative());
        assert_eq!(data[4], next);
    }
}
