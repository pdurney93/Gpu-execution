// SPDX-License-Identifier: AGPL-3.0-only
//! Persistent finite-volume shallow water. All tentative work uses scratch
//! planes. Only accepted trials change the state and cumulative volumes.
use crate::{engine::Checkpoints, Engine, Params, Replay, Result, REPORT};
use std::time::Instant;

#[derive(Default, Clone, Copy)]
pub enum SurfaceLimiter {
    #[default]
    Adaptive,
    Mc,
    Minmod,
}

/// Knot counts in rain, X stage and Y stage order. Each series stores
/// all knot times followed by all values. Nonempty rain appends a spatial
/// multiplier plane. Exponential losses append f0, fd and conductivity.
#[derive(Default)]
pub struct SurfaceForcing {
    pub links: Option<crate::SurfaceLinks>,
    pub counts: [usize; 3],
    pub exponential: bool,
    pub data: Vec<f64>,
    /// Optional graded mesh. Column widths followed by row heights.
    pub widths: Vec<f64>,
    pub limiter: SurfaceLimiter,
    /// 0 extrapolates velocity, 1 discharge, 2 uses the outgoing invariant.
    pub stage_law: u32,
    pub constant_free: bool,
    pub low_froude: bool,
    pub routed_contact: bool,
    pub directional_cfl: bool,
    pub geometric_predictor: bool,
    pub damped_predictor: bool,
    pub tiles: bool,
    pub linearize: bool,
    pub implicit_gravity: bool,
    pub local_switching: bool,
}

fn has_passive(links: &crate::SurfaceLinks) -> bool {
    links.count > 0
}
fn has_pumps(links: &crate::SurfaceLinks) -> bool {
    links.pumps > 0
}

impl SurfaceForcing {
    pub fn len_for(&self, n: usize) -> Result<usize> {
        let mut size = if self.exponential { 3 * n } else { 0 };
        if self.counts[0] > 0 {
            size += n;
        }
        for count in self.counts {
            if count == 1 || count > 1_000_000 {
                return Err("invalid surface series size".into());
            }
            size += 2 * count;
        }
        Ok(size)
    }

    fn validate(&self, n: usize) -> Result<()> {
        if self.data.len() != self.len_for(n)? || self.data.iter().any(nonfinite) {
            return Err("invalid surface forcing values".into());
        }
        let mut data = self.data.as_slice();
        for (axis, count) in self.counts.into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            if data[0] > 0. || (axis == 0 && data[count..2 * count].iter().any(negative)) {
                return Err("invalid start time or rainfall".into());
            }
            for i in 1..count {
                if data[i] <= data[i - 1] {
                    return Err("unordered surface series".into());
                }
            }
            data = &data[2 * count..];
        }
        if data.iter().any(negative) {
            return Err("negative surface coefficient".into());
        }
        if self.exponential {
            validate_soil(&data[data.len() - 3 * n..], n)?;
        }
        Ok(())
    }
}

fn add_count(total: usize, range: &(usize, usize)) -> usize {
    total + range.1
}
fn validate_soil(soil: &[f64], n: usize) -> Result<()> {
    for k in 0..n {
        if soil[n + k] <= 0. || soil[k] < soil[2 * n + k] {
            return Err("invalid infiltration parameters".into());
        }
    }
    Ok(())
}

// A clock fits two FP64 values per accepted step. The device never
// retains simulation-length arrays. Flush before a batch can wrap.
const CLOCK_STEPS: usize = 4096;
// Match the upper bound on a reverse request in the worker protocol.
// Neither allocation nor command recording scales with this constant.
const MAX_HISTORY: usize = 1 << 24;

/// Both Hancock meshes store an independently bounded ring of states.
/// Reserve one slot even when a single state exceeds the budget.
pub(super) fn retained_steps(bytes: usize, requested: usize) -> Result<usize> {
    let mib = match std::env::var("DW_VK_SURFACE_TAPE_MIB") {
        Ok(text) => text.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => 64,
        Err(error) => return Err(error.into()),
    };
    if !(1..=4096).contains(&mib) {
        return Err("DW_VK_SURFACE_TAPE_MIB must be between 1 and 4096".into());
    }
    // The device clock is a staging window, independent of tape length.
    // Keep the small-grid default allocation unchanged.
    let limit = match std::env::var("DW_VK_SURFACE_TAPE_STEPS") {
        Ok(text) => text.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => CLOCK_STEPS,
        Err(error) => return Err(error.into()),
    };
    if !(1..=MAX_HISTORY).contains(&limit) {
        return Err("DW_VK_SURFACE_TAPE_STEPS must be between 1 and 16777216".into());
    }
    Ok((mib * 1024 * 1024 / bytes).clamp(1, limit).min(requested))
}
const TRIALS: usize = 16;

#[path = "../../surface-cpu/src/linear/binomial.rs"]
mod binomial;

// Contiguous accepted controls. Saving an intermediate checkpoint
// marks a segment boundary without discarding earlier input states.
struct AcceptedTape {
    rotation: usize,            // device position of the first clock pair
    roots: Vec<(usize, usize)>, // live slot and first step on this clock
    clock: Vec<f64>,
    at_end: bool,
}

impl AcceptedTape {
    // Keep exact clock pairs back to the oldest still useful checkpoint.
    // Never match just the suffix. A different prefix changes its inputs.
    fn append(&mut self, clock: &[f64], capacity: usize) -> bool {
        let total = (self.clock.len() + clock.len()) / 2;
        let oldest = total.saturating_sub(capacity);
        let mut keep = 0;
        if total > 2 * capacity {
            while keep + 1 < self.roots.len() && self.roots[keep + 1].1 <= oldest {
                keep += 1;
            }
        }
        if total - self.roots[keep].1 > MAX_HISTORY {
            return false;
        }
        // Amortise prefix removal when an observation saves a cut every step.
        if keep > 0 {
            let shift = self.roots[keep].1;
            self.rotation = (self.rotation + shift) % capacity;
            self.roots.drain(..keep);
            for (_, index) in &mut self.roots {
                *index -= shift;
            }
            self.clock.drain(..2 * shift);
        }
        self.clock.extend_from_slice(clock);
        true
    }

    fn contains_root(&self, slot: usize) -> bool {
        for &(root, _) in &self.roots {
            if root == slot {
                return true;
            }
        }
        false
    }

    fn matching_tail(&self, slot: usize, clock: &[f64], capacity: usize) -> Option<(usize, usize)> {
        let total = self.clock.len() / 2;
        let mut end = total;
        for &(root, start) in self.roots.iter().rev() {
            if slot == root && self.clock[2 * start..2 * end] == *clock {
                let oldest = total.saturating_sub(capacity);
                if oldest < end {
                    return Some((self.rotation + start, oldest.saturating_sub(start)));
                }
                break;
            }
            end = start;
        }
        None
    }
}

pub struct Surface {
    origin: Option<usize>,
    retained: Option<AcceptedTape>,
    engine: Engine,
    params: Params,
    pressure_ready: bool,
    link_records: (usize, usize),
    opening_inputs: Vec<f64>,
    pump_records: (usize, usize),
    linear_batch: Option<Replay>,
    linear_active: bool,
    linear_ready: bool,
    snapshot_batch: Option<Replay>,
    reverse_batch: Option<Replay>,
    observed_batch: Option<Replay>,
    recording: bool,
    reverse_ready: bool,
    tangent: Option<Replay>,
    transpose: Option<Replay>,
    start: Replay,
    trace_start: Replay,
    fixed_start: Replay,
    clock: usize,
    single: Replay,
    batch: Replay,
    report: Replay,
    n: usize,
    faces: usize,
    nx: usize,
    widths: Vec<f64>,
    cell_size: [f64; 2],
    dry_depth: f64,
    inactive: Vec<bool>,
    max_dt: f64,
    implicit_gravity: bool,
    local_switching: bool,
    statistics: usize,
    statistics_len: usize,
    ordinates: [(usize, usize); 3],
    multiplier: (usize, usize),
    soil: (usize, usize),
    checkpoints: Checkpoints,
    valid: bool,
}

fn opening_count(links: &crate::SurfaceLinks) -> usize {
    links.count
}

fn is_inactive(code: &i32) -> bool {
    *code == 0
}

// Initial storage is the reference for every subsequent physical balance check.
fn inventory(depth: &[f64], nx: usize, cell_size: [f64; 2], widths: &[f64]) -> Result<f64> {
    let mut total = 0.;
    let mut error = 0.;
    for (k, h) in depth.iter().enumerate() {
        let volume = if widths.is_empty() {
            *h
        } else {
            h * (widths[k % nx] * widths[nx + k / nx])
        };
        let increment = volume - error;
        let next = total + increment;
        error = (next - total) - increment;
        total = next;
    }
    if widths.is_empty() {
        total = total * cell_size[0] * cell_size[1];
    }
    if !total.is_finite() {
        return Err("invalid surface inventory".into());
    }
    Ok(total)
}

unsafe fn pressure_solve(cmd: &mut crate::engine::Commands<'_>, p: Params) {
    cmd.launch("sw_gr_matrix", p, p[0]);
    cmd.launch("sw_gr_select", p, 256);
    // Degree and dispatch sizes are selected from the live diagonal.
    // The first Jacobi iterate is fused into matrix assembly.
    for sweep in 1..40 {
        let mut step = p;
        step[28] = sweep;
        cmd.launch("sw_gr_sweep", step, p[0]);
    }
    cmd.launch("sw_gr_pcg", p, 256);
    cmd.launch("sw_gr_mid", p, p[0]);
}

unsafe fn record_action(engine: &Engine, mut p: Params, transpose: bool) -> Result<Replay> {
    p[31] = if transpose { 2 } else { 1 };
    let mut cmd = engine.record()?;
    cmd.launch("sw_gr_save", p, p[0]);
    pressure_solve(&mut cmd, p);
    cmd.launch("sw_gr_restore", p, p[0]);
    cmd.finish(true)
}

unsafe fn hydraulic_trial(cmd: &mut crate::Commands, p: Params) {
    cmd.launch("sw_begin", p, 1);
    if p[15] != 0 {
        cmd.launch("sw_source", p, 256 * p[15]);
        cmd.launch("sw_queue", p, p[15]);
    } else {
        cmd.launch("sw_source", p, p[0]);
    }
    if p[17] != 0 {
        cmd.launch("sw_gr_screen", p, p[0]);
        cmd.launch("sw_gr_choose", p, 256);
    }
    if p[19] != 0 {
        cmd.launch("sw_gr_mark", p, p[0]);
        cmd.launch("sw_gr_pack", p, p[0]);
        cmd.launch("sw_gr_enable", p, 1);
    }
    cmd.launch("sw_predict", p, p[0]);
    if p[19] != 0 {
        for substep in 0..10 {
            let mut local = p;
            local[28] = substep;
            cmd.launch("sw_gr_local_predict", local, p[0]);
            cmd.launch("sw_gr_local_flux", local, p[0]);
            cmd.launch("sw_gr_local_advance", local, p[0]);
            cmd.launch("sw_gr_next", local, 256);
        }
        cmd.launch("sw_gr_local_average", p, p[0]);
    }
    cmd.launch("sw_flux", p, p[4]);
    if p[17] != 0 {
        cmd.launch("sw_gr_limit", p, 256);
        pressure_solve(cmd, p);
        cmd.launch("sw_gr_check", p, 256);
        cmd.launch("sw_gr_correct", p, p[4]);
    }
    cmd.launch("sw_decide", p, 256);
    cmd.launch("sw_donor", p, p[0]);
}

// Solve for the pressure increment direction or its cotangent using
// the very same preconditioner, matrix and physical residual check.
unsafe fn project_action(cmd: &mut crate::Commands, mut p: Params, reverse: bool) {
    p[31] = if reverse { 4 } else { 3 };
    if reverse {
        cmd.launch("sw_ad_gr_seed", p, p[0]);
    }
    cmd.launch("sw_ad_gr_rhs", p, p[0]);
    pressure_solve(cmd, p);
    cmd.launch("sw_ad_gr_check", p, 256);
    if !reverse {
        cmd.launch("sw_ad_gr_velocity", p, p[0]);
        cmd.launch("sw_ad_gr_correct", p, p[4]);
    }
}

unsafe fn band_action(cmd: &mut crate::Commands, mut p: Params, reverse: bool) {
    if p[19] == 0 {
        return;
    }
    for i in 0..10 {
        p[28] = if reverse { 9 - i } else { i };
        cmd.launch("sw_ad_lo_rewind", p, p[0]);
        cmd.launch("sw_ad_lo_mid", p, p[0]);
        if reverse {
            cmd.launch("sw_ad_lo_contact", p, p[0]);
            cmd.launch("sw_ad_lo_predict", p, p[0]);
            cmd.launch("sw_ad_lo_slope", p, p[0]);
            cmd.launch("sw_ad_lo_gather", p, p[0]);
        } else {
            cmd.launch("sw_ad_lo_flux", p, p[0]);
            cmd.launch("sw_ad_lo_update", p, p[0]);
        }
    }
    if !reverse {
        cmd.launch("sw_ad_lo_average", p, p[0]);
    }
}

unsafe fn record_reverse(
    engine: &Engine,
    mut p: Params,
    trials: usize,
    observed: bool,
) -> Result<Replay> {
    let mut cmd = engine.record()?;
    p[23] = 1;
    for i in (0..trials).rev() {
        p[28] = i as i32;
        if observed {
            let mut seed = p;
            // The seed table follows the current command window, not
            // the larger device history used by sw_ad_rewind.
            seed[24] = trials as i32;
            seed[30] = -1;
            cmd.launch("sw_ad_seed", seed, 256);
        }
        cmd.launch("sw_ad_rewind", p, p[0]);
        hydraulic_trial(&mut cmd, p);
        if p[17] != 0 {
            cmd.launch("sw_ad_gr_stage", p, p[0]);
        }
        if p[29] != 0 {
            // Reconstruct post-source states without altering the hydraulic
            // tape, accepted fields, forcing history or transfer ledgers.
            cmd.launch("sw_ad_link_state", p, p[27]);
            link_requests(&mut cmd, p);
            cmd.launch("sw_ad_link_update", p, p[27]);
            cmd.launch("sw_ad_link_accept", p, p[30]);
            cmd.launch("sw_ad_link_budget", p, p[27]);
            cmd.launch("sw_ad_link_request", p, p[30]);
            cmd.launch("sw_ad_link_gather", p, p[27]);
        }
        cmd.launch("sw_ad_post", p, p[0]);
        cmd.launch("sw_ad_budget", p, p[0]);
        if p[17] != 0 {
            project_action(&mut cmd, p, true);
        }
        cmd.launch("sw_ad_contact", p, p[4]);
        band_action(&mut cmd, p, true);
        cmd.launch("sw_ad_mid", p, p[0]);
        cmd.launch("sw_ad_slope", p, p[0]);
        cmd.launch("sw_ad_pre", p, p[0]);
        if p[6] + p[7] + p[8] > 0 {
            cmd.launch("sw_ad_forcing", p, 256);
        }
    }
    cmd.launch("sw_status", p, 1);
    cmd.finish(true)
}

unsafe fn link_requests(cmd: &mut crate::engine::Commands, p: Params) {
    cmd.launch("sw_link_request", p, p[30]);
    cmd.launch("sw_link_budget", p, p[27]);
    cmd.launch("sw_link_accept", p, p[30]);
}

unsafe fn record(engine: &Engine, p: Params, trials: usize) -> Result<Replay> {
    let mut cmd = engine.record()?;
    // Linearized plans use these slots for derivative workspaces.
    let pumps = p[20] == 0 && p[26] != 0;
    for _ in 0..trials {
        hydraulic_trial(&mut cmd, p);
        if p[22] == 1 {
            if p[17] != 0 {
                cmd.launch("sw_ad_gr_stage", p, p[0]);
            }
            cmd.launch("sw_ad_source", p, p[0]);
            cmd.launch("sw_ad_predict", p, p[0]);
            band_action(&mut cmd, p, false);
            cmd.launch("sw_ad_face", p, p[4]);
            if p[17] != 0 {
                project_action(&mut cmd, p, false);
            }
            cmd.launch("sw_ad_limit", p, p[0]);
            cmd.launch("sw_ad_update", p, p[0]);
        }
        if p[29] != 0 {
            cmd.launch("sw_link_save", p, p[27]);
        }
        if pumps {
            cmd.launch("sw_pump_save", p, p[26]);
        }
        cmd.launch("sw_commit", p, p[0]);
        if p[29] != 0 {
            link_requests(&mut cmd, p);
            if p[22] == 1 {
                cmd.launch("sw_ad_link_request", p, p[30]);
                cmd.launch("sw_ad_link_budget", p, p[27]);
                cmd.launch("sw_ad_link_accept", p, p[30]);
                cmd.launch("sw_ad_link_update", p, p[27]);
            }
            cmd.launch("sw_link_apply", p, p[27]);
        }
        if pumps {
            cmd.launch("sw_pump_apply", p, p[26]);
        }
    }
    cmd.launch("sw_status", p, 1);
    cmd.finish(true)
}

impl Surface {
    pub const REPLAY_CAPACITY: usize = CLOCK_STEPS;
    pub const HISTORY_CAPACITY: usize = MAX_HISTORY;

    pub fn dimensions(nx: usize, ny: usize) -> Result<(usize, usize)> {
        if nx == 0 || ny == 0 || nx > 8_000_000 / ny {
            return Err("invalid surface dimensions".into());
        }
        let n = nx * ny;
        Ok((n, 2 * n + ny + nx))
    }

    /// Accepted CFL prediction, initial volume, time, step count, peak,
    /// soil, rain, gross inflow/outflow, unit discharges and face volumes.
    pub fn history_len(n: usize, faces: usize) -> usize {
        4 + 5 * n + 2 * faces
    }

    /// Inputs are mask, X/Y boundary codes, seven scalar controls, then
    /// row-major bed, Manning n, rain, infiltration, h, hu, hv and X/Y stages.
    /// A restart appends exactly history_len(n, f) additional values.
    pub fn prepare(
        nx: usize,
        ny: usize,
        mixed_drag: bool,
        ids: &[i32],
        values: &[f64],
        forcing: SurfaceForcing,
        pci: &str,
    ) -> Result<Self> {
        let (n, f) = Self::dimensions(nx, ny)?;
        let count = 7 + 7 * n + f;
        let resumed = values.len() == count + Self::history_len(n, f);
        if ids.len() != n + f
            || (!resumed && values.len() != count)
            || ids[..n].iter().any(invalid_mask)
            || ids[n..].iter().any(invalid_boundary)
            || values.iter().any(nonfinite)
            || values[..6].iter().any(nonpositive)
            || values[4] > 0.45
            || values[6] < 0.
            || values[6] > values[5]
            || values[7 + n..7 + 5 * n].iter().any(negative)
        {
            return Err("invalid surface fields or controls".into());
        }
        forcing.validate(n)?;
        if forcing.stage_law > 2 {
            return Err("invalid surface stage law".into());
        }
        if forcing.local_switching && !forcing.implicit_gravity {
            return Err("local switching requires gravity projection".into());
        }
        if forcing.geometric_predictor && forcing.damped_predictor {
            return Err("conflicting surface timestep predictors".into());
        }
        if forcing.implicit_gravity
            && (!forcing.widths.is_empty()
                || values[0] != values[1]
                || forcing.low_froude
                || forcing.constant_free
                || forcing.directional_cfl
                || !matches!(forcing.limiter, SurfaceLimiter::Adaptive))
        {
            return Err(
                "gravity projection requires uniform square cells and adaptive legacy CFL".into(),
            );
        }
        let widths = &forcing.widths;
        let graded = !widths.is_empty();
        if graded
            && (widths.len() != nx + ny
                || widths.iter().any(nonfinite)
                || widths.iter().any(nonpositive))
        {
            return Err("invalid surface cell widths".into());
        }
        let mut data = vec![0.; 16 + 12 * n + 3 * f];
        data[..7].copy_from_slice(&values[..7]);
        data[13] = widespread_rain(&values[7 + 2 * n..7 + 3 * n]);
        data[16..16 + 7 * n].copy_from_slice(&values[7..7 + 7 * n]);
        data[16 + 12 * n..16 + 12 * n + f].copy_from_slice(&values[7 + 7 * n..count]);
        for k in 0..n {
            let dry = ids[k] == 0 || data[16 + 4 * n + k] == 0.;
            if resumed
                && dry
                && (data[16 + 4 * n + k] != 0.
                    || data[16 + 5 * n + k] != 0.
                    || data[16 + 6 * n + k] != 0.)
            {
                return Err("invalid dry or inactive restart cell".into());
            }
            if ids[k] == 0 {
                for j in 4..7 {
                    data[16 + j * n + k] = 0.;
                }
            }
            let h = data[16 + 4 * n + k];
            if h == 0. {
                data[16 + 5 * n + k] = 0.;
                data[16 + 6 * n + k] = 0.;
            }
            data[16 + 7 * n + k] = h;
        }
        data[10] = inventory(
            &data[16 + 4 * n..16 + 5 * n],
            nx,
            [data[0], data[1]],
            widths,
        )?;
        if resumed {
            let history = &values[count..];
            if history[..4 + 5 * n].iter().any(negative)
                || history[2] <= 0.
                || history[3] < 1.
                || history[3].fract() != 0.
                || history[3] >= (1u64 << 53) as f64
            {
                return Err("invalid surface history".into());
            }
            for k in 0..n {
                if history[4 + k] < data[16 + 4 * n + k] {
                    return Err("peak smaller than accepted depth".into());
                }
                if ids[k] == 0 {
                    for j in 0..5 {
                        if history[4 + j * n + k] != 0. {
                            return Err("inactive cell with nonzero surface history".into());
                        }
                    }
                }
            }
            data[7] = 1.; // initialize report clock without launching a trial
            data[9..13].copy_from_slice(&history[..4]);
            data[16 + 7 * n..16 + 12 * n].copy_from_slice(&history[4..4 + 5 * n]);
            data[16 + 12 * n + f..].copy_from_slice(&history[4 + 5 * n..]);
        }
        let columns = nx.div_ceil(8);
        let tiles = if forcing.tiles {
            columns * ny.div_ceil(32)
        } else {
            0
        };
        if tiles > 65535 {
            return Err("surface tile count exceeds portable dispatch limit".into());
        }
        let signals = if forcing.tiles {
            3 * tiles
        } else {
            n.div_ceil(256) + f.div_ceil(256)
        };
        let fields = 16 + 30 * n + 8 * f + signals * if forcing.directional_cfl { 2 } else { 1 };
        let mut p = [0i32; 32];
        p[..6].copy_from_slice(&[
            n as i32,
            nx as i32,
            ny as i32,
            ((nx + 1) * ny) as i32,
            f as i32,
            i32::from(mixed_drag),
        ]);
        for (i, count) in forcing.counts.into_iter().enumerate() {
            p[6 + i] = count as i32;
        }
        p[9] = i32::from(forcing.exponential);
        // Stage faces can inundate an otherwise empty row. A Y face
        // touches the rows on both sides, including at a mask edge.
        let fx = (nx + 1) * ny;
        let mut stages = vec![0.; tiles];
        p[10] = ny as i32;
        for (i, &kind) in ids[n..].iter().enumerate() {
            if kind != 3 {
                continue;
            }
            let row = if i < fx { i / (nx + 1) } else { (i - fx) / nx };
            let first = row.saturating_sub(usize::from(i >= fx));
            if forcing.tiles {
                // Mark both adjacent cells, including a stage on a mask edge.
                let col = if i < fx { i % (nx + 1) } else { (i - fx) % nx };
                let left = col.saturating_sub(usize::from(i < fx));
                for y in first..=row.min(ny - 1) {
                    for x in left..=col.min(nx - 1) {
                        stages[(y / 32) * columns + x / 8] = 1.;
                    }
                }
            }
            p[10] = p[10].min(first as i32);
            p[11] = p[11].max((row + 1).min(ny) as i32);
        }
        unsafe {
            let offset = fields + forcing.data.len();
            let rain = forcing.counts[0];
            let mut multiplier = fields;
            let mut ordinates = [(0, 0); 3];
            for (range, count) in ordinates.iter_mut().zip(forcing.counts) {
                *range = (multiplier + count, count);
                multiplier += 2 * count;
            }
            let soil = multiplier + if rain > 0 { n } else { 0 };
            // Keep the default pipeline stable. Only the mesh type and
            // numerical choices are fixed, never the storm or dimensions.
            let options = u32::from(graded)
                | ((forcing.limiter as u32) << 1)
                | (u32::from(forcing.directional_cfl) << 3)
                | (u32::from(forcing.geometric_predictor) << 4)
                | (u32::from(forcing.tiles) << 5)
                | (u32::from(forcing.damped_predictor) << 7)
                | (u32::from(forcing.implicit_gravity) << 8)
                | (u32::from(forcing.local_switching) << 9)
                | (u32::from(forcing.linearize) << 10)
                | (forcing.stage_law << 11)
                | (u32::from(forcing.constant_free) << 13)
                | (u32::from(forcing.low_froude) << 14)
                | (u32::from(forcing.routed_contact) << 15)
                | (u32::from(forcing.links.as_ref().is_some_and(has_passive)) << 16)
                | (u32::from(forcing.links.as_ref().is_some_and(has_pumps)) << 17);
            p[12] = i32::try_from(offset)?;
            let statistics = offset + widths.len();
            p[13] = i32::try_from(statistics)?;
            let statistics_len = if forcing.implicit_gravity { 76 } else { 66 };
            p[14] = i32::try_from(statistics + statistics_len)?;
            p[15] = tiles as i32;
            let clock = statistics + statistics_len + 5 * tiles;
            let mut end = clock + 2 * CLOCK_STEPS;
            if forcing.implicit_gravity {
                p[17] = i32::try_from(end)?;
                p[18] = ids[..n].iter().sum::<i32>() / 4;
                p[19] = i32::from(forcing.local_switching);
                end += 9 * n + 4 * n.div_ceil(256).max(tiles);
            }
            if forcing.linearize {
                if forcing.tiles {
                    return Err("hydraulic derivatives require dense execution".into());
                }
                if forcing.implicit_gravity {
                    p[25] = i32::try_from(end)?;
                    end += 4 * n;
                }
                if forcing.local_switching {
                    // Per-cell slot and bounded per-band tape. One index,
                    // ten (q, limiter) records, three running state planes
                    // and 32 slope contributions shared with JVP sums.
                    p[26] = i32::try_from(end)?;
                    end += n;
                    end += 76 * p[18] as usize;
                }
                p[20] = i32::try_from(end)?;
                let openings = forcing.links.as_ref().map_or(0, opening_count);
                end += 28 * n + 8 * f + forcing.counts.iter().sum::<usize>() + 14 * openings;
                p[21] = i32::try_from(end)?;
                // h, hu, hv and infiltration history.
                let steps = retained_steps(32 * n, MAX_HISTORY)?;
                p[24] = steps as i32;
                end += 3 * n + 16 * f + 4 * n * steps;
                i32::try_from(end)?;
            }
            let mut link_records = (0, 0);
            let mut pump_records = (0, 0);
            let mut network = Vec::new();
            let network_start = end;
            if let Some(links) = &forcing.links {
                if forcing.linearize && links.pumps > 0 {
                    return Err("hydraulic derivatives with pumps are unavailable".into());
                }
                network = links.bind(&ids[..n], widths, &values[..2], &mut p, &mut end)?;
                if links.count > 0 {
                    if forcing.linearize {
                        // Post-hydraulic endpoint state and incoming/outgoing seeds.
                        // Each incidence writes its own request, room and sill pullback.
                        end += 5 * p[27] as usize + 8 * links.count;
                        i32::try_from(end)?;
                    }
                    link_records = (
                        network_start + 18 * links.count + 2 * p[27] as usize + 1,
                        7 * links.count,
                    );
                }
                if links.pumps > 0 {
                    pump_records = (p[25] as usize + 12 * links.pumps, 9 * links.pumps);
                }
            }
            let engine = Engine::explicit(
                pci,
                "sw_",
                end,
                ids,
                f.max(256 * tiles),
                None,
                (options != 0).then_some(options),
            )?;
            if forcing.tiles {
                engine.write_fields(statistics + statistics_len, &stages)?;
            }
            if graded {
                engine.write_fields(offset, widths)?;
            }
            if !forcing.data.is_empty() {
                engine.write_fields(fields, &forcing.data)?;
            }
            if !network.is_empty() {
                engine.write_fields(network_start, &network)?;
            }
            engine.write_fields(0, &data)?;
            let mut cmd = engine.record()?;
            cmd.launch("sw_init", p, 1);
            let start = cmd.finish(false)?;
            let mut cmd = engine.record()?;
            let mut trace = p;
            trace[16] = CLOCK_STEPS as i32;
            cmd.launch("sw_init", trace, 1);
            let trace_start = cmd.finish(false)?;
            // A negative clock mode reads accepted steps from the existing
            // ring instead of writing into it. Normal trials are unchanged.
            let mut cmd = engine.record()?;
            trace[16] = -1;
            cmd.launch("sw_init", trace, 1);
            let fixed_start = cmd.finish(false)?;
            let single = record(&engine, p, 1)?;
            let batch = record(&engine, p, TRIALS)?;
            let mut cmd = engine.record()?;
            cmd.launch("sw_report", p, 256);
            let report = cmd.finish(true)?;
            if resumed {
                // Apply the same mass gate used at every accepted endpoint.
                let mut out = [0.; REPORT];
                engine.run(&start, &mut out)?;
                engine.run(&report, &mut out)?;
            }
            Ok(Self {
                engine,
                params: p,
                pressure_ready: false,
                link_records,
                opening_inputs: if forcing.linearize && link_records.1 > 0 {
                    network.truncate(link_records.0 - network_start);
                    network
                } else {
                    Vec::new()
                },
                pump_records,
                linear_batch: None,
                linear_active: false,
                linear_ready: false,
                origin: None,
                retained: None,
                snapshot_batch: None,
                reverse_batch: None,
                observed_batch: None,
                recording: false,
                reverse_ready: false,
                tangent: None,
                transpose: None,
                start,
                trace_start,
                fixed_start,
                clock,
                single,
                batch,
                report,
                n,
                faces: f,
                nx,
                widths: forcing.widths,
                cell_size: [data[0], data[1]],
                dry_depth: data[3],
                inactive: if ids[..n].contains(&0) {
                    ids[..n].iter().map(is_inactive).collect()
                } else {
                    Vec::new()
                },
                max_dt: data[5],
                implicit_gravity: forcing.implicit_gravity,
                local_switching: forcing.local_switching,
                statistics,
                statistics_len,
                ordinates,
                multiplier: (multiplier, soil - multiplier),
                soil: (soil, offset - soil),
                checkpoints: Checkpoints::default(),
                valid: true,
            })
        }
    }

    pub fn linearize(&self) -> bool {
        self.params[20] != 0
    }
    pub fn direction_len(&self) -> usize {
        12 * self.n
            + 3 * self.faces
            + self.ordinates.iter().fold(0, add_count)
            + 14 * self.structure_count()
    }
    fn clear_actions(&self) -> Result<()> {
        unsafe {
            let mut cmd = self.engine.record()?;
            cmd.launch("sw_ad_clear", self.params, self.params[0]);
            self.engine.run(&cmd.finish(true)?, &mut [0.; REPORT])?;
        }
        Ok(())
    }
    pub fn direction(&mut self, values: &[f64]) -> Result<()> {
        self.direction_ranges(&[(0, self.direction_len())], values)
    }
    /// Direction offsets refer only to the public tangent planes. Validate
    /// the entire update before clearing the old tangent or issuing copies.
    pub fn direction_ranges(&mut self, ranges: &[(usize, usize)], values: &[f64]) -> Result<()> {
        self.require_state()?;
        let size = self.direction_len();
        let mut end = 0;
        let mut count = 0;
        for &(first, len) in ranges {
            if first < end || len == 0 || first >= size || len > size - first {
                return Err("invalid hydraulic tangent range".into());
            }
            end = first + len;
            count += len;
        }
        if !self.linearize() || values.len() != count || values.iter().any(nonfinite) {
            return Err("invalid surface direction".into());
        }
        self.linear_ready = false;
        self.reverse_ready = false;
        if count != size {
            self.clear_actions()?;
        }
        unsafe {
            let mut start = 0;
            for &(first, len) in ranges {
                self.engine.write_fields(
                    self.params[20] as usize + first,
                    &values[start..start + len],
                )?;
                start += len;
            }
            if self.linear_batch.is_none() {
                let mut linear = self.params;
                linear[22] = 1;
                self.linear_batch = Some(record(&self.engine, linear, TRIALS)?);
            }
        }
        self.linear_ready = true;
        Ok(())
    }
    pub fn linear_steps(&mut self, clock: &[f64]) -> Result<Vec<f64>> {
        if !self.linear_ready {
            return Err("initialize surface direction first".into());
        }
        self.linear_active = true;
        let result = self.replay_steps(clock);
        self.linear_active = false;
        self.linear_ready = result.is_ok();
        result
    }
    pub fn linear_gauges(&self, indices: &[usize]) -> Result<Vec<f64>> {
        self.require_state()?;
        if !self.linear_ready {
            return Err("initialize surface direction first".into());
        }
        let mut offsets = Vec::with_capacity(indices.len());
        for &i in indices {
            if i >= self.direction_len() {
                return Err("invalid derivative offset".into());
            }
            offsets.push(self.params[20] as usize + i);
        }
        let values = self.engine.gather(&offsets)?;
        if values.iter().any(nonfinite) {
            return Err("nonfinite surface derivative".into());
        }
        Ok(values)
    }
    /// One tape block stores only the conserved state and infiltration history.
    /// Face fluxes and slopes are recomputed from these, never checkpointed.
    pub fn tape_steps(&self) -> usize {
        self.params[24] as usize
    }
    fn reverse_width(&self) -> usize {
        self.tape_steps().min(TRIALS)
    }
    fn prepare_snapshots(&mut self) -> Result<()> {
        if self.snapshot_batch.is_none() {
            let mut save = self.params;
            save[22] = 2;
            self.snapshot_batch =
                Some(unsafe { record(&self.engine, save, self.reverse_width())? });
        }
        Ok(())
    }
    pub fn begin_reverse(&mut self) -> Result<()> {
        self.require_state()?;
        self.linear_ready = false;
        self.reverse_ready = false;
        if !self.linearize() {
            return Err("hydraulic adjoint unavailable".into());
        }
        unsafe {
            if self.reverse_batch.is_none() {
                self.prepare_snapshots()?;
                self.reverse_batch = Some(record_reverse(
                    &self.engine,
                    self.params,
                    self.reverse_width(),
                    false,
                )?);
            }
        }
        self.clear_actions()?;
        self.reverse_ready = true;
        Ok(())
    }
    pub fn seed(&self, values: &[f64]) -> Result<()> {
        if !self.reverse_ready
            || values.len() % 2 != 0
            || values.is_empty()
            || values.len() > 16 * self.faces
        {
            return Err("invalid hydraulic seed length".into());
        }
        let mut last = -1.;
        for pair in values.chunks_exact(2) {
            if !pair[1].is_finite()
                || pair[0].fract() != 0.
                || pair[0] <= last
                || pair[0] >= self.direction_len() as f64
            {
                return Err("expected unique sorted hydraulic seeds".into());
            }
            last = pair[0];
        }
        unsafe {
            self.engine
                .write_fields(self.params[21] as usize + self.n, values)?;
            let mut p = self.params;
            p[30] = i32::try_from(values.len() / 2)?;
            let mut cmd = self.engine.record()?;
            cmd.launch("sw_ad_seed", p, p[30]);
            self.engine.run(&cmd.finish(true)?, &mut [0.; REPORT])?;
        }
        Ok(())
    }
    pub fn gradient(&self, start: usize, count: usize) -> Result<Vec<f64>> {
        if !self.reverse_ready
            || count == 0
            || start >= self.direction_len()
            || count > self.direction_len() - start
        {
            return Err("invalid hydraulic gradient range".into());
        }
        let values = unsafe { self.engine.read(self.params[20] as usize + start, count)? };
        if values.iter().any(nonfinite) {
            return Err("nonfinite hydraulic adjoint".into());
        }
        Ok(values)
    }
    fn prefix(&mut self, slot: usize, clock: &[f64], steps: &mut usize) -> Result<()> {
        self.restore(slot)?;
        for chunk in clock.chunks(2 * CLOCK_STEPS) {
            self.replay_clock(chunk)?;
            *steps += chunk.len() / 2;
        }
        Ok(())
    }
    // The snapshot replay consumed only the prefix of the clock buffer.
    // No persistent observation volume or extra device allocation is needed.
    pub const MAX_OBSERVED_SEEDS: usize = CLOCK_STEPS - 2 * TRIALS - 1;
    fn stage_seeds(&self, observations: &[f64], first: usize, count: usize) -> Result<()> {
        let mut offsets = vec![0.; self.reverse_width() + 1];
        for row in observations.chunks_exact(3) {
            let step = row[0] as usize;
            if step > first && step <= first + count {
                offsets[step - first] += 1.;
                offsets.extend([row[1], row[2]]);
            }
        }
        for i in 1..=self.reverse_width() {
            offsets[i] += offsets[i - 1];
        }
        unsafe {
            self.engine
                .write_fields(self.clock + 2 * self.reverse_width(), &offsets)?;
        }
        Ok(())
    }
    fn pull_block(&mut self, observations: &[f64], offset: usize, count: usize) -> Result<()> {
        self.valid = false;
        let selected = if observations.is_empty() {
            &self.reverse_batch
        } else {
            self.stage_seeds(observations, offset, count)?;
            &self.observed_batch
        };
        let replay = selected
            .as_ref()
            .ok_or("missing hydraulic reverse commands")?;
        unsafe {
            let timing = self.engine.run(replay, &mut [0.; REPORT])?;
            if !replay.labels.is_empty() {
                let times = self.engine.c.times(timing.start, replay.labels.len())?;
                let mut kernels = std::collections::BTreeMap::new();
                for (&label, ns) in replay.labels.iter().zip(times) {
                    *kernels.entry(label).or_insert(0.) += ns * 1e-6;
                }
                eprintln!("surface reverse kernels_ms={kernels:?}");
            }
        }
        Ok(())
    }

    // Reverse a contiguous piece of the circular tape in bounded command
    // windows. Each window gets its own local clock and seed offsets. Its
    // first tape address includes the rotation from accepted forward steps.
    fn pull_tape(
        &mut self,
        clock: &[f64],
        observations: &[f64],
        offset: usize,
        origin: usize,
    ) -> Result<()> {
        let mut end = clock.len() / 2;
        self.valid = false;
        while end > 0 {
            let start = end.saturating_sub(self.reverse_width());
            let window = &clock[2 * start..2 * end];
            let finish = window[window.len() - 2] + window[window.len() - 1];
            unsafe {
                self.engine.write_fields(self.clock, window)?;
                self.engine
                    .write_fields(7, &[finish - window[0], (end - start) as f64])?;
                // Snapshot replay leaves the forward clock at the end.
                // The reverse caller always restores the actual endpoint.
                self.engine.write_fields(11, &[window[0]])?;
                self.engine
                    .write_fields(14, &[((origin + start) % self.tape_steps()) as f64])?;
                self.engine.run(&self.fixed_start, &mut [0.; REPORT])?;
            }
            self.pull_block(observations, offset + start, end - start)?;
            end = start;
        }
        Ok(())
    }

    fn reverse_range(
        &mut self,
        slot: usize,
        mut clock: &[f64],
        budget: usize,
        steps: &mut usize,
        observations: &[f64],
        offset: usize,
    ) -> Result<()> {
        let capacity = 2 * self.tape_steps();
        // Split in tape blocks. Keep a short first block on the left.
        // Only the suffix recurses, bounding stack depth by the slot budget.
        while clock.len() > capacity && budget > 0 {
            let count = clock.len().div_ceil(capacity);
            let cut = clock.len() - (count - binomial::split(count, budget)) * capacity;
            self.prefix(slot, &clock[..cut], steps)?;
            let middle = self.checkpoint()?;
            let right = self.reverse_range(
                middle,
                &clock[cut..],
                budget - 1,
                steps,
                observations,
                offset + cut / 2,
            );
            self.release(middle)?;
            right?;
            clock = &clock[..cut];
        }
        let mut end = clock.len();
        while end > 0 {
            let start = end.saturating_sub(capacity);
            self.prefix(slot, &clock[..start], steps)?;
            // Replay long tape blocks through the bounded device clock.
            // The accepted counter restarts in each window, the tape does not.
            for (index, window) in clock[start..end].chunks(2 * CLOCK_STEPS).enumerate() {
                unsafe {
                    self.engine
                        .write_fields(14, &[(index * CLOCK_STEPS) as f64])?;
                }
                self.recording = true;
                let result = self.replay_clock(window);
                self.recording = false;
                result?;
            }
            *steps += (end - start) / 2;
            if end - start <= 2 * self.reverse_width() {
                self.pull_block(observations, offset + start / 2, (end - start) / 2)?;
            } else {
                self.pull_tape(&clock[start..end], observations, offset + start / 2, 0)?;
            }
            end = start;
        }
        Ok(())
    }

    fn reverse_history(
        &mut self,
        slot: usize,
        mut clock: &[f64],
        first: usize,
        budget: usize,
        steps: &mut usize,
        observations: &[f64],
    ) -> Result<()> {
        let tail = match &self.retained {
            Some(tape) => tape.matching_tail(slot, clock, self.tape_steps()),
            None => None,
        };
        if let Some((base, oldest)) = tail {
            let start = first.max(oldest);
            let tail = &clock[2 * start..];
            // Rewind reads h, hu, hv and soil from the accepted forward pass.
            // Recompute the full hydraulic trial and all stability checks.
            self.restore(slot)?;
            self.pull_tape(tail, observations, start, base + start)?;
            clock = &clock[..2 * start];
            if start == first {
                return Ok(());
            }
        }
        if first == 0 {
            return self.reverse_range(slot, clock, budget, steps, observations, 0);
        }
        self.prefix(slot, &clock[..2 * first], steps)?;
        let begin = self.checkpoint()?;
        let result = self.reverse_range(
            begin,
            &clock[2 * first..],
            budget,
            steps,
            observations,
            first,
        );
        self.release(begin)?;
        result
    }
    /// Reverse only the suffix. Earlier steps reconstruct the starting state
    /// when output intervals share a checkpoint. Every replay enforces CFL.
    pub fn reverse_steps(
        &mut self,
        slot: usize,
        clock: &[f64],
        first: usize,
        budget: usize,
    ) -> Result<Vec<f64>> {
        self.reverse_observed(slot, clock, first, budget, &[])
    }
    pub fn reverse_observed(
        &mut self,
        slot: usize,
        clock: &[f64],
        first: usize,
        budget: usize,
        observations: &[f64],
    ) -> Result<Vec<f64>> {
        if !self.reverse_ready || first >= clock.len() / 2 || clock.len() % 2 != 0 || budget > 32 {
            return Err("invalid hydraulic reverse request".into());
        }
        if observations.len() % 3 != 0 || observations.len() > 3 * Self::MAX_OBSERVED_SEEDS {
            return Err("invalid hydraulic seed table".into());
        }
        let mut last = (0., -1.);
        for row in observations.chunks_exact(3) {
            let (step, index) = (row[0], row[1]);
            if step.fract() != 0.
                || step <= first as f64
                || step > (clock.len() / 2) as f64
                || index.fract() != 0.
                || index < 0.
                || index >= self.direction_len() as f64
                || !row[2].is_finite()
                || (step, index) <= last
            {
                return Err("invalid or repeated hydraulic step and seed".into());
            }
            last = (step, index);
        }
        if !observations.is_empty() && self.observed_batch.is_none() {
            self.observed_batch = Some(unsafe {
                record_reverse(&self.engine, self.params, self.reverse_width(), true)?
            });
        }
        self.reverse_ready = false;
        let mut steps = 0;
        let result = self.reverse_history(slot, clock, first, budget, &mut steps, observations);
        self.restore(slot)?;
        result?;
        self.reverse_ready = true;
        Ok(vec![
            steps as f64,
            self.tape_steps() as f64,
            self.allocated_bytes() as f64,
        ])
    }
    pub fn implicit_gravity(&self) -> bool {
        self.implicit_gravity
    }
    pub fn local_switching(&self) -> bool {
        self.local_switching
    }
    pub fn device(&self) -> &str {
        &self.engine.c.name
    }
    pub fn pipeline_seconds(&self) -> f64 {
        self.engine.pipeline_s
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.engine.c.committed()
    }

    /// Staged copies only. Inline progress and on-device checkpoints are excluded.
    pub fn take_transfers(&self) -> crate::TransferStats {
        self.engine.transfers.take()
    }

    fn require_state(&self) -> Result<()> {
        if !self.valid {
            return Err("restore a surface checkpoint after a failed interval".into());
        }
        Ok(())
    }

    pub fn structure_count(&self) -> usize {
        self.link_records.1 / 7
    }
    pub fn pump_count(&self) -> usize {
        self.pump_records.1 / 9
    }
    pub fn bind_structures(&mut self, controls: &[f64]) -> Result<()> {
        self.require_state()?;
        if self.opening_inputs.is_empty() {
            return Err("prepare a linearized opening plan first".into());
        }
        let data = crate::surface_links::replacement(
            &self.opening_inputs,
            self.params[27] as usize,
            self.structure_count(),
            controls,
        )?;
        self.origin = None;
        self.retained = None;
        self.pressure_ready = false;
        self.linear_ready = false;
        self.reverse_ready = false;
        self.valid = false;
        // SAFETY: replacement has exactly the prepared size, directly before the ledger.
        unsafe {
            self.engine.write_fields(self.params[29] as usize, &data)?;
        }
        self.valid = true;
        Ok(())
    }

    pub fn pump_enabled(&mut self, values: &[f64]) -> Result<()> {
        self.require_state()?;
        if values.is_empty() || values.len() != self.pump_count() || values.iter().any(invalid_flag)
        {
            return Err("expected one binary flag per pump".into());
        }
        self.valid = false;
        unsafe {
            self.engine
                .write_fields(self.pump_records.0 + 8 * values.len(), values)?;
        }
        self.valid = true;
        Ok(())
    }
    pub fn structure_records(&self) -> Result<Vec<f64>> {
        self.require_state()?;
        let mut result = Vec::new();
        for (start, count) in [self.link_records, self.pump_records] {
            if count > 0 {
                result.extend(unsafe { self.engine.read(start, count)? });
            }
        }
        Ok(result)
    }
    fn regions(&self) -> [(usize, usize); 8] {
        // Only derivative plans can rebind the bed. Avoid the extra plane
        // on ordinary forward trajectories.
        let start = if self.linearize() { 16 } else { 16 + self.n };
        // Include mutable coefficients, excluding knot times
        // and widths. Zero-length optional planes do not allocate space.
        [
            (9, 5),
            (start, 16 + 12 * self.n + 3 * self.faces - start),
            self.ordinates[0],
            self.ordinates[1],
            self.ordinates[2],
            // Signed last-step volumes follow the seven ledger fields.
            (
                self.link_records.0 - self.opening_inputs.len(),
                self.opening_inputs.len() + self.link_records.1 + self.structure_count(),
            ),
            self.pump_records,
            (self.multiplier.0, self.multiplier.1 + self.soil.1),
        ]
    }
    pub fn checkpoint(&mut self) -> Result<usize> {
        self.require_state()?;
        let regions = self.regions();
        let slot = self.checkpoints.save(&mut self.engine, &regions)?;
        self.origin = Some(slot);
        Ok(slot)
    }
    pub fn release(&mut self, slot: usize) -> Result<()> {
        self.checkpoints.release(slot)?;
        if self.origin == Some(slot) {
            self.origin = None;
        }
        if matches!(&self.retained, Some(record) if record.contains_root(slot)) {
            self.retained = None;
        }
        Ok(())
    }
    pub fn restore(&mut self, slot: usize) -> Result<()> {
        self.pressure_ready = false;
        self.checkpoints
            .restore(&self.engine, slot, &self.regions())?;
        self.origin = Some(slot);
        // Existing inputs still serve the original VJP. Restoring a
        // different endpoint breaks continuity for future recording,
        // even if that checkpoint is immediately released.
        if let Some(record) = self.retained.as_mut() {
            record.at_end = false;
        }
        self.valid = true;
        Ok(())
    }
    pub fn fields(&self, first: usize, count: usize) -> Result<Vec<f64>> {
        self.require_state()?;
        if first >= 8 || count == 0 || count > 8 - first {
            return Err("unknown surface field".into());
        }
        unsafe { self.engine.read(16 + (4 + first) * self.n, count * self.n) }
    }
    /// Sample eight cell fields followed by discharge and volume (X then Y).
    /// Never expose forcing, proposals or scratch through the gauge interface.
    pub fn gauges(&self, indices: &[usize]) -> Result<Vec<f64>> {
        self.require_state()?;
        let mut offsets = Vec::with_capacity(indices.len());
        for &index in indices {
            let fields = 8 * self.n + 2 * self.faces;
            if index >= fields {
                let link = index - fields;
                let count = self.structure_count();
                let (base, len) = self.link_records;
                offsets.push(if link < count {
                    base + len + link
                } else if link < 2 * count {
                    base + 7 * (link - count)
                } else if link < 2 * count + self.n {
                    // Stage observations must see the bed of the live
                    // checkpoint, including a trial elevation rebind.
                    16 + link - 2 * count
                } else {
                    return Err("unknown surface gauge".into());
                });
                continue;
            }
            let skip_stage = if index < 8 * self.n { 0 } else { self.faces };
            offsets.push(16 + 4 * self.n + skip_stage + index);
        }
        self.engine.gather(&offsets)
    }
    pub fn face_fields(&self, volume: bool) -> Result<Vec<f64>> {
        self.require_state()?;
        let start = 16 + 12 * self.n + (1 + usize::from(volume)) * self.faces;
        unsafe { self.engine.read(start, self.faces) }
    }
    /// Update an existing control without changing knots, topology or the
    /// accepted hydraulic history. Checkpoints restore the matching controls.
    pub fn bind_control(&mut self, name: &str, values: &[f64]) -> Result<()> {
        self.origin = None;
        self.retained = None;
        self.require_state()?;
        let (offset, count) = match name {
            "bed" if self.linearize() => (16, self.n),
            "manning" => (16 + self.n, self.n),
            "rain_rates" => self.ordinates[0],
            "levels_x" => self.ordinates[1],
            "levels_y" => self.ordinates[2],
            "multiplier" => self.multiplier,
            "soil" => self.soil,
            _ => return Err("unknown surface control".into()),
        };
        if count == 0
            || values.len() != count
            || values.iter().any(nonfinite)
            || (!matches!(name, "bed" | "levels_x" | "levels_y") && values.iter().any(negative))
        {
            return Err("invalid or unallocated surface control".into());
        }
        if name == "soil" {
            validate_soil(values, self.n)?;
        }
        self.pressure_ready = false;
        self.valid = false;
        // SAFETY: range and length come from the validated prepared layout.
        unsafe {
            self.engine.write_fields(offset, values)?;
        }
        self.valid = true;
        Ok(())
    }

    /// Replace all three conservative planes before the first accepted step.
    /// Device restore owns the clock, so check it even after checkpoint replay.
    pub fn set_initial_state(&mut self, values: &[f64]) -> Result<()> {
        self.origin = None;
        self.retained = None;
        self.require_state()?;
        let n = self.n;
        if values.len() != 3 * n || values.iter().any(nonfinite) || values[..n].iter().any(negative)
        {
            return Err("invalid initial depth or momentum".into());
        }
        let depth = &values[..n];
        for (k, h) in depth.iter().enumerate() {
            if (!self.inactive.is_empty() && self.inactive[k] && *h != 0.)
                || (*h <= self.dry_depth && (values[n + k] != 0. || values[2 * n + k] != 0.))
            {
                return Err("invalid dry or inactive initial cell".into());
            }
        }
        let volume = inventory(depth, self.nx, self.cell_size, &self.widths)?;
        // SAFETY: time and step count are always initialized. The state
        // and peak occupy four consecutive prepared planes.
        unsafe {
            if self.engine.read(11, 2)? != [0., 0.] {
                return Err("restore an initial checkpoint before changing initial state".into());
            }
            self.pressure_ready = false;
            self.valid = false;
            self.engine.write_fields(16 + 4 * n, values)?;
            self.engine.write_fields(16 + 7 * n, depth)?;
            self.engine.write_fields(10, &[volume])?;
        }
        self.valid = true;
        Ok(())
    }

    pub fn forcing(&mut self, stages: bool, values: &[f64]) -> Result<()> {
        self.origin = None;
        self.retained = None;
        self.require_state()?;
        let (offset, count) = if stages {
            (12, self.faces)
        } else {
            (2, 2 * self.n)
        };
        if values.len() != count
            || values.iter().any(nonfinite)
            || (!stages && values.iter().any(negative))
        {
            return Err("invalid surface forcing".into());
        }
        self.pressure_ready = false;
        self.valid = false;
        unsafe {
            if !stages {
                self.engine
                    .write_fields(13, &[widespread_rain(&values[..self.n])])?;
            }
            self.engine.write_fields(16 + offset * self.n, values)?;
        }
        self.valid = true;
        Ok(())
    }

    /// Retrieve the next CFL proposal, sum of squared accepted durations
    /// and 64 duration bins once per public interval.
    pub fn advance_with_statistics(&mut self, duration: f64, max_steps: u32) -> Result<Vec<f64>> {
        self.interval_statistics(duration, max_steps, false)
    }

    /// Return interval statistics followed by accepted (start, duration)
    /// pairs. Rejected attempts do not consume a record or a checkpoint.
    pub fn advance_with_clock(&mut self, duration: f64, max_steps: u32) -> Result<Vec<f64>> {
        let mut result = vec![0.; REPORT + self.statistics_len];
        let tape = self.start_tape()?;
        let report = self.interval(duration, max_steps, false, Some(&mut result), false)?;
        self.finish_tape(tape, &result[REPORT + self.statistics_len..]);
        result[..REPORT].copy_from_slice(&report);
        result[REPORT..REPORT + self.statistics_len]
            .copy_from_slice(&unsafe { self.engine.read(self.statistics, self.statistics_len)? });
        Ok(result)
    }

    fn start_tape(&mut self) -> Result<Option<AcceptedTape>> {
        let mut tape = match self.retained.take() {
            Some(saved) if saved.at_end => Some(saved),
            _ => None,
        };
        if let Some(root) = self.origin {
            let record = tape.get_or_insert(AcceptedTape {
                rotation: 0,
                roots: Vec::new(),
                clock: Vec::new(),
                at_end: true,
            });
            record.roots.push((root, record.clock.len() / 2));
        }
        if self.linearize() {
            let cursor = match &tape {
                Some(saved) => {
                    ((saved.rotation + saved.clock.len() / 2) % self.tape_steps()) as f64
                }
                None => -1.,
            };
            unsafe {
                self.engine.write_fields(14, &[cursor])?;
            }
        }
        Ok(tape)
    }

    fn finish_tape(&mut self, mut tape: Option<AcceptedTape>, clock: &[f64]) {
        if let Some(record) = tape.as_mut() {
            if self.linearize() && record.append(clock, self.tape_steps()) {
                self.retained = tape;
            }
        }
    }

    /// Re-evaluate the same accepted clock with changed controls and
    /// retain the new states for the matching adjoint. Only the explicit
    /// recording command can replace the tape during prescribed replay.
    pub fn record_replay(&mut self, clock: &[f64]) -> Result<Vec<f64>> {
        self.require_state()?;
        if !self.linearize() {
            return Err("recorded replay requires a linearized plan".into());
        }
        self.prepare_snapshots()?;
        let tape = self.start_tape()?;
        self.recording = tape.is_some();
        let reply = self.replay_steps(clock);
        self.recording = false;
        let report = reply?;
        self.finish_tape(tape, clock);
        Ok(report)
    }

    /// Replay a bounded block of absolute start times and accepted durations.
    /// The shader checks the live clock, knot clipping and midpoint CFL.
    pub fn replay_steps(&mut self, clock: &[f64]) -> Result<Vec<f64>> {
        let mut out = self.replay_clock(clock)?.to_vec();
        out.extend(unsafe { self.engine.read(self.statistics, self.statistics_len)? });
        Ok(out)
    }

    // Internal adjoint recomputation still verifies the clock and CFL.
    // Only public replay needs a copy of the timestep histogram.
    fn replay_clock(&mut self, clock: &[f64]) -> Result<[f64; REPORT]> {
        self.require_state()?;
        if clock.is_empty() || clock.len() % 2 != 0 || clock.len() > 2 * CLOCK_STEPS {
            return Err("invalid surface replay block size".into());
        }
        let mut time = clock[0];
        for pair in clock.chunks_exact(2) {
            let end = pair[0] + pair[1];
            if pair[0] != time || !end.is_finite() || end <= time || pair[1] > self.max_dt {
                return Err("invalid surface replay schedule".into());
            }
            time = end;
        }
        unsafe { self.engine.write_fields(self.clock, clock)? };
        let count = (clock.len() / 2) as u32;
        let out = self.interval(time - clock[0], count, false, None, true)?;
        if out[2] != time || out[3] != count as f64 || out[6] != 0. {
            self.pressure_ready = false;
            self.valid = false;
            return Err("incomplete surface replay".into());
        }
        Ok(out)
    }

    pub fn step(&mut self, cap: f64) -> Result<Vec<f64>> {
        self.interval_statistics(cap, 1, true)
    }

    fn interval_statistics(
        &mut self,
        duration: f64,
        max_steps: u32,
        single_step: bool,
    ) -> Result<Vec<f64>> {
        let mut result = self
            .interval(duration, max_steps, single_step, None, false)?
            .to_vec();
        result.extend(unsafe { self.engine.read(self.statistics, self.statistics_len)? });
        Ok(result)
    }

    /// Download just the scalar progress record between trial batches.
    pub fn advance(&mut self, duration: f64, max_steps: u32) -> Result<[f64; REPORT]> {
        self.interval(duration, max_steps, false, None, false)
    }

    fn interval(
        &mut self,
        duration: f64,
        max_steps: u32,
        single_step: bool,
        mut trace: Option<&mut Vec<f64>>,
        fixed: bool,
    ) -> Result<[f64; REPORT]> {
        self.require_state()?;
        if !duration.is_finite() || duration <= 0. || max_steps == 0 {
            return Err("invalid surface interval".into());
        }
        self.origin = None;
        self.retained = None;
        let mut out = [0.; REPORT];
        self.pressure_ready = false;
        self.valid = false;
        let mut gpu = Some(0.);
        let mut batches = 0;
        let mut kernels = std::collections::BTreeMap::new();
        // Diagnostic only. Separate trial timestamps require a fence after
        // each proposal. Never use this mode for production loop timings.
        let profile_trials =
            self.engine.c.profile && std::env::var("DW_VK_PROFILE_TRIALS").as_deref() == Ok("1");
        let start = Instant::now();
        unsafe {
            self.engine.write_fields(7, &[duration, max_steps as f64])?;
            let init = if fixed {
                &self.fixed_start
            } else if trace.is_some() {
                &self.trace_start
            } else {
                &self.start
            };
            self.engine.run(init, &mut out)?;
            let mut saved = 0;
            loop {
                let complete = if fixed {
                    out[3] == max_steps as f64
                } else {
                    out[1] >= duration || (single_step && out[3] > 0.)
                };
                if complete {
                    break;
                }
                if out[3] >= max_steps as f64 || out[6] > 100. + 4. * out[3] {
                    return Err(format!(
                        "surface step limit at {} s after {} accepted and {} rejected trials",
                        out[1], out[3], out[6]
                    )
                    .into());
                }
                let next = if out[7] > 0. {
                    self.max_dt.min(out[7])
                } else {
                    self.max_dt
                };
                let near_wrap = trace.is_some() && out[3] as usize - saved + TRIALS > CLOCK_STEPS;
                let replay = if self.recording {
                    self.snapshot_batch
                        .as_ref()
                        .ok_or("missing surface snapshot commands")?
                } else if self.linear_active {
                    self.linear_batch
                        .as_ref()
                        .ok_or("missing derivative commands")?
                } else if profile_trials
                    || single_step
                    || near_wrap
                    || (!fixed && duration - out[1] <= 2. * next)
                {
                    &self.single
                } else {
                    &self.batch
                };
                let accepted_before = out[3];
                let t = match self.engine.run(replay, &mut out) {
                    Ok(timing) => timing,
                    Err(error) => {
                        if fixed {
                            match out[0] {
                                4. => {
                                    return Err(
                                        "surface replay start differs from device clock".into()
                                    )
                                }
                                5. => return Err("surface replay crosses a forcing knot".into()),
                                6. => {
                                    return Err("surface replay exceeds midpoint CFL limit".into())
                                }
                                _ => {}
                            }
                        }
                        return Err(error);
                    }
                };
                if !replay.labels.is_empty() {
                    let times = self.engine.c.times(t.start, replay.labels.len())?;
                    if profile_trials {
                        eprintln!("surface trial accepted={} dt={} bound={} next={} submit_ns={} wall_ns={} gpu_ns={} kernels_ns={times:?}",
                            out[3]>accepted_before,out[2],out[8],out[7],t.submit,t.wall,t.gpu.unwrap_or(-1.));
                    }
                    for (&label, ns) in replay.labels.iter().zip(times) {
                        *kernels.entry(label).or_insert(0.) += ns * 1e-6;
                    }
                }
                if let (Some(total), Some(ns)) = (gpu, t.gpu) {
                    gpu = Some(total + ns);
                } else {
                    gpu = None;
                }
                batches += 1;
                if let Some(records) = trace.as_mut() {
                    let pending = out[3] as usize - saved;
                    if pending == CLOCK_STEPS || (pending > 0 && out[1] >= duration) {
                        records.extend(self.engine.read(self.clock, 2 * pending)?);
                        saved += pending;
                    }
                }
            }
            let solve = start.elapsed().as_secs_f64();
            let check = Instant::now();
            self.engine.run(&self.report, &mut out)?;
            out[16] = solve;
            out[17] = check.elapsed().as_secs_f64();
        }
        if !kernels.is_empty() {
            eprintln!("surface dispatch ms {kernels:?}");
        }
        out[18] = batches as f64;
        out[19] = gpu.unwrap_or(-1.) * 1e-9;
        self.pressure_ready = self.implicit_gravity && out[10] == 1.;
        self.valid = true;
        Ok(out)
    }

    fn pressure_offset(&self) -> Result<usize> {
        self.require_state()?;
        if !self.pressure_ready {
            return Err("requires a projected final step on the current hydraulic state".into());
        }
        Ok(self.params[17] as usize)
    }

    /// Return east, north, inverse diagonal, RHS and the accepted increment.
    /// This is a diagnostic readback, never needed to apply a derivative.
    pub fn pressure_system(&self) -> Result<Vec<f64>> {
        let base = self.pressure_offset()?;
        unsafe { self.engine.read(base, 5 * self.n) }
    }

    /// Matrix-free JVP on (b, east, north) or VJP on the depth increment.
    /// The hydraulic branches, accepted clock and pressure graph are fixed.
    pub fn pressure_action(&mut self, transpose: bool, values: &[f64]) -> Result<Vec<f64>> {
        let work = self.pressure_offset()? + 5 * self.n;
        let (inputs, outputs) = if transpose { (1, 3) } else { (3, 1) };
        if values.len() != inputs * self.n || values.iter().any(nonfinite) {
            return Err("invalid pressure derivative input".into());
        }
        let slot = if transpose {
            &mut self.transpose
        } else {
            &mut self.tangent
        };
        unsafe {
            if slot.is_none() {
                *slot = Some(record_action(&self.engine, self.params, transpose)?);
            }
            self.engine.write_fields(work, values)?;
            let mut out = [0.; REPORT];
            self.engine.run(slot.as_ref().unwrap(), &mut out)?;
            let mut fields = self.engine.read(work, outputs * self.n)?;
            if fields.iter().any(nonfinite) {
                return Err("nonfinite pressure derivative".into());
            }
            fields.push(out[1]);
            Ok(fields)
        }
    }
}

// If steady rain already spans the outer eighths of the lattice, the
// bounds scan saves little work. Recompute only on a host forcing update.
fn widespread_rain(rain: &[f64]) -> f64 {
    let count = rain.len().div_ceil(8);
    if rain[..count].iter().any(positive) && rain[rain.len() - count..].iter().any(positive) {
        1.
    } else {
        0.
    }
}
fn positive(v: &f64) -> bool {
    *v > 0.
}
fn invalid_flag(v: &f64) -> bool {
    *v != 0. && *v != 1.
}
fn nonfinite(v: &f64) -> bool {
    !v.is_finite()
}
fn negative(v: &f64) -> bool {
    *v < 0.
}
fn nonpositive(v: &f64) -> bool {
    *v <= 0.
}
fn invalid_mask(code: &i32) -> bool {
    !(0..=1).contains(code)
}
fn invalid_boundary(code: &i32) -> bool {
    !(0..=3).contains(code)
}

#[cfg(test)]
mod history_tests {
    use super::{AcceptedTape, CLOCK_STEPS};

    #[test]
    fn long_clocks_require_the_original_root_and_prefix() {
        let mut record = AcceptedTape {
            rotation: 0,
            roots: vec![(4, 0)],
            clock: Vec::new(),
            at_end: true,
        };
        let mut clock = Vec::new();
        for index in 0..CLOCK_STEPS + 8 {
            clock.extend_from_slice(&[index as f64, 1.]);
        }
        // Supply the same input in two bounded worker requests.
        let cut = 2 * CLOCK_STEPS;
        assert!(record.append(&clock[..cut], 11));
        assert!(record.append(&clock[cut..], 11));
        assert_eq!(
            record.matching_tail(4, &clock, 11),
            Some((0, CLOCK_STEPS - 3))
        );
        clock[1] = 0.5;
        assert_eq!(record.matching_tail(4, &clock, 11), None);
        // Discard only fully overwritten segments. The retained root
        // begins at a nonzero device address even after host compaction.
        let count = clock.len() / 2;
        record.roots.push((5, count));
        let next = &clock[2..26];
        assert!(record.append(next, 11));
        assert_eq!(record.clock, next);
        assert_eq!(record.matching_tail(5, next, 11), Some((count % 11, 1)));
        assert_eq!(record.matching_tail(4, next, 11), None);
    }
}
