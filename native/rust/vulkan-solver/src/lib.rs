// SPDX-License-Identifier: AGPL-3.0-only
//! Persistent FP64 finite-volume problems, flexible GMRES and recorded V-cycles.
//! Derived from the AGPL-3.0-only direct Vulkan reference. See ORIGIN.md.
//! No Warp importer or application kernel recognition is involved.
mod calibration;
pub use calibration::{Calibration, Observation};
mod context;
mod diffusion;
pub use diffusion::{Analysis, Exchange, Grid, Mobility, Period};
mod engine;
pub use engine::TransferStats;
#[cfg(feature = "hydrology")]
mod hydrology;
#[cfg(feature = "hydrology")]
pub use hydrology::{ChannelStorage, DrainControls, Reach};
mod lakes;
mod leaf;
mod leaf_pressure;
mod leaf_subcycle;
mod model;
mod rebind;
mod schedule;
mod sensitivity;
mod streams;
mod uzf;
pub use leaf::Leaf;
mod surface;
mod surface_links;
pub use surface::{Surface, SurfaceForcing, SurfaceLimiter};
pub use surface_links::SurfaceLinks;
mod transport;
use engine::{Commands, Engine, Replay, REPORT};
use model::{Model, Params};
use std::{env, io::Write, time::Instant};
pub use transport::{HeatLimiter, Transport};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

unsafe fn relax(cmd: &mut Commands<'_>, mut p: Params, red: bool, start: bool) {
    if p[27] != 0 {
        // Rebind row/pass/offset from line metadata to this dispatch.
        let red_lines = p[28];
        let total = p[30];
        p[28] = i32::from(start);
        p[30] = if red { 0 } else { red_lines };
        p[31] = if red { red_lines } else { total - red_lines };
        cmd.launch(cmd.line_shader(), p, p[31]);
        return;
    }
    p[28] = i32::from(start);
    p[30] = if red { 0 } else { p[1] };
    p[31] = if red { p[1] } else { p[0] - p[1] };
    cmd.launch("relax", p, p[31]);
}
fn local_plane(cmd: &Commands<'_>, p: Params) -> bool {
    cmd.directed() && cmd.coarse() && p[1] <= 256 && p[0] - p[1] <= 256
}
unsafe fn cycle(cmd: &mut Commands<'_>, levels: &[Params], col: i32, depth: usize) {
    let mut p = levels[0];
    let extra = if cmd.directed() {
        (2 << depth.min(2)) - 1
    } else {
        0
    };
    if !cmd.directed()
        && p[27] == 0
        && levels.len() == 1
        && p[0] <= 256
        && p[8] != 0
        && cmd.coarse()
    {
        cmd.launch("coarse", p, 256);
        return;
    }
    // The fine initializer also writes the next V column. Keep that
    // dispatch even for small problems.
    let local = depth > 0 && local_plane(cmd, p);
    let lines = p[27] != 0;
    if local {
        p[28] = 1 + extra;
        p[31] = if levels.len() == 1 { 2 } else { 0 };
        cmd.launch("local_sweeps", p, 256);
        if levels.len() == 1 {
            return;
        }
    } else if cmd.short_lines(&p) {
        if p[8] == 0 {
            p[26] = col;
            p[8] = p[0] * col;
            cmd.launch("initialize", p, p[0]);
        }
        p[31] = if levels.len() == 1 { 2 } else { 0 };
        cmd.launch("short_triplets", p, 256);
        if levels.len() == 1 {
            return;
        }
    } else {
        if p[8] == 0 {
            p[26] = col;
            p[8] = p[0] * col;
            cmd.launch("initialize", p, p[0]);
            if lines {
                relax(cmd, p, true, true);
            }
        } else {
            relax(cmd, p, true, true);
        }
        relax(cmd, p, false, false);
        for _ in 0..extra {
            relax(cmd, p, true, false);
            relax(cmd, p, false, false);
        }
    }
    if levels.len() > 1 {
        // During a V-cycle no Arnoldi product is live. Reuse its storage
        // for coalesced residuals, then gather four red children per parent.
        if lines {
            cmd.launch("restrict_lines", p, p[11]);
        } else if cmd.split(p[0]) {
            cmd.launch("residual", p, p[1]);
            cmd.launch("gather", p, p[11]);
        } else {
            cmd.launch("restrict_grid", p, p[11]);
        }
        cycle(cmd, &levels[1..], col, depth + 1);
        cmd.launch("prolong", p, p[1]);
        if cmd.short_lines(&p) {
            p[31] = 1;
            cmd.launch("short_triplets", p, 256);
            return;
        }
        if local {
            p[31] = 1;
            cmd.launch("local_sweeps", p, 256);
            return;
        }
        relax(cmd, p, false, false);
    } else {
        for _ in 0..if cmd.directed() { 3 } else { 6 } {
            relax(cmd, p, true, false);
            relax(cmd, p, false, false);
        }
    }
    relax(cmd, p, true, false);
    for _ in 0..extra {
        relax(cmd, p, false, false);
        relax(cmd, p, true, false);
    }
}
fn stage_forcing(raw: Option<&str>) -> Result<f64> {
    let tolerance: f64 = raw.unwrap_or("1e-5").parse()?;
    if !(tolerance > 0. && tolerance < 1.) {
        return Err("prescribed-stage linear tolerance must be between zero and one".into());
    }
    Ok(tolerance)
}

fn physical_limits(raw: &str) -> Result<[f64; 5]> {
    let mut values = [0.; 5];
    let mut fields = raw.split(',');
    for x in &mut values {
        *x = fields
            .next()
            .ok_or("missing flow tolerance")?
            .parse::<f64>()?;
        if !x.is_finite() || *x <= 0. {
            return Err("nonpositive or nonfinite flow tolerance".into());
        }
    }
    if fields.next().is_some() || values[1] >= 1. || values[4] >= 1. {
        return Err("invalid flow closure".into());
    }
    Ok(values)
}

/// Physical and linear limits for a groundwater forward solve. No channel
/// statuses or hydraulic inputs are inferred from numerical controls.
#[derive(Clone, Copy, Debug)]
struct FlowControls {
    closure: [f64; 5],
    transient: f64,
    outer: usize,
    inner: i32,
}

impl FlowControls {
    fn parse(raw: &str) -> Result<Self> {
        let (raw, inner) = raw.rsplit_once(',').ok_or("missing inner limit")?;
        let (raw, outer) = raw.rsplit_once(',').ok_or("missing outer limit")?;
        let inner = inner.parse::<i32>()?;
        let outer = outer.parse::<usize>()?;
        if inner <= 0 || outer == 0 {
            return Err("invalid flow iteration budget".into());
        }
        let (limits, transient) = raw.rsplit_once(',').ok_or("missing flow forcing")?;
        let transient: f64 = transient.parse()?;
        if !(transient > 0. && transient < 1.) {
            return Err("invalid transient flow forcing".into());
        }
        Ok(Self {
            closure: physical_limits(limits)?,
            outer,
            inner,
            transient,
        })
    }
}

struct Graph {
    parallel_wave: bool,
    routed: Option<FlowControls>,
    restore: Replay,
    assembly: Vec<Replay>,
    save: Vec<Replay>,
    wave_export: Option<(Replay, Replay, usize)>,
    physical: Vec<Replay>,
    soil_guesses: Vec<Replay>,
    directed: Option<Replay>,
    linear: KrylovGraph,
    pairs: Vec<sensitivity::Pair>,
}

#[derive(Clone, Copy)]
enum Equation<'a> {
    Groundwater(&'a Model, Option<i32>),
    Scalar(Params),
}

impl Equation<'_> {
    fn params(self) -> Params {
        match self {
            Self::Groundwater(model, _) => model.levels[0],
            Self::Scalar(p) => p,
        }
    }
}

// The operator and preconditioner are equation-specific. The Arnoldi
// projection, Givens rotations, backsolve and true-residual loop are shared.
struct KrylovGraph {
    columns: Vec<Replay>,
    correct: Option<Replay>,
    restart: usize,
    flow_limit: Option<i32>,
}
impl KrylovGraph {
    unsafe fn record(e: &Engine, equation: Equation, restart: usize) -> Result<Self> {
        let mut columns = Vec::new();
        for first in (0..restart).step_by(e.batch) {
            columns.push(Self::arnoldi(e.record()?, equation, first, e.batch)?);
        }
        let correct = if columns.len() > 1 {
            let mut cmd = e.record()?;
            Self::correction(&mut cmd, equation);
            Some(cmd.finish(true)?)
        } else {
            None
        };
        Ok(Self {
            columns,
            correct,
            restart,
            flow_limit: match equation {
                Equation::Groundwater(_, limit) => limit,
                Equation::Scalar(_) => None,
            },
        })
    }

    // The forward solve retains its ordinary local stream approximation.
    // During sensitivities route the nonlocal part before both A*z and
    // the true residual. Neither path changes the groundwater V-cycle.
    unsafe fn route_action(
        cmd: &mut Commands<'_>,
        m: &Model,
        mut p: Params,
        verify: bool,
    ) -> Params {
        if let Some(s) = m.schedule.as_ref().filter(|s| s.lakes > 0 || s.soils > 0) {
            p[27] = (m.indices.len() - m.rows) as i32;
            p[28] = s.reaches as i32;
            p[9] = -(s.lakes as i32) - 1;
            p[11] = s.soil_start as i32;
            p[12] = s.soils as i32;
            p[31] = i32::from(verify);
            if s.soils > 0 {
                cmd.launch("uzf_action", p, p[12]);
            }
            for level in 0..s.lake_levels as i32 {
                if s.lakes == 0 {
                    break;
                }
                let mut action = p;
                action[14] = level;
                cmd.launch("lake_action", action, s.lakes as i32);
            }
        } else if m.sensitivity.is_some() {
            if let Some(s) = &m.schedule {
                if s.reaches != 0 {
                    p[27] = (m.indices.len() - m.rows) as i32;
                    p[28] = s.reaches as i32;
                    p[9] = s.network;
                    p[31] = i32::from(verify);
                    cmd.launch("channel_action", p, p[28]);
                }
            }
        }
        p
    }

    unsafe fn arnoldi(
        mut cmd: Commands<'_>,
        equation: Equation,
        first: usize,
        batch: usize,
    ) -> Result<Replay> {
        let f = equation.params();
        let restart = f[29] as usize;
        let ims = if matches!(equation, Equation::Groundwater(..)) {
            Ims::read()?
        } else {
            None
        };
        if batch > 1 {
            cmd.begin_batch();
        }
        for j in first as i32..(first + batch).min(restart) as i32 {
            cmd.indirect = j as usize != first;
            let mut p = f;
            p[26] = j;
            p[8] = j * p[0];
            match equation {
                Equation::Groundwater(m, _) => {
                    cycle(&mut cmd, &m.levels, j, 0);
                    let action = Self::route_action(&mut cmd, m, p, false);
                    cmd.launch("jacobian", action, p[0]);
                }
                Equation::Scalar(_) => {
                    cmd.launch("fv_precondition", p, p[0]);
                    if p[28] != 0 {
                        cmd.launch("tvd_sweep", p, p[0]);
                        cmd.launch("tvd_action", p, p[0]);
                    } else {
                        cmd.launch("fv_action", p, p[0]);
                    }
                }
            }
            if cmd.column() {
                cmd.launch("column", p, 1024);
            } else {
                cmd.launch("combine", p, 256);
                for pass in 0..2 {
                    p[28] = pass;
                    for row in 0..=j {
                        p[27] = row;
                        p[30] = if row < j { row + 1 } else { 0 };
                        p[31] = i32::from(pass == 1 && row == j);
                        cmd.launch("project", p, p[0]);
                        cmd.launch("combine", p, 256);
                    }
                }
            }
            p[31] = 0;
            p[30] = i32::from(matches!(equation, Equation::Scalar(_)));
            if let Equation::Groundwater(_, Some(limit)) = equation {
                p[30] = 2;
                p[27] = limit;
            }
            if let Some(rule) = ims {
                p[30] = -1;
                p[27] = rule.inner_limit.try_into()?;
                cmd.launch("rotate", p, 1);
                cmd.launch("correction", p, p[0]);
                p[30] = -2;
                p[9] = rule.change.to_bits() as i32;
                p[10] = (rule.change.to_bits() >> 32) as i32;
            }
            cmd.launch("rotate", p, 1);
        }
        // On the last batch the host always requests a correction. Restore
        // direct dispatch even when an earlier rotation disabled the tail.
        if first + batch >= restart {
            cmd.indirect = false;
            Self::correction(&mut cmd, equation);
        }
        cmd.finish(true)
    }
    unsafe fn correction(cmd: &mut Commands<'_>, equation: Equation) {
        let mut f = equation.params();
        if matches!(equation, Equation::Groundwater(..)) {
            if let Ok(Some(ims)) = Ims::read() {
                f[26] = if ims.norm >= 2 { -2 } else { -1 };
            }
        }
        cmd.launch("backsolve", f, 1);
        cmd.launch("correction", f, f[0]);
        match equation {
            Equation::Groundwater(m, _) => {
                let verify = Self::route_action(cmd, m, f, true);
                cmd.launch("verify", verify, f[0]);
                cmd.launch("combine", f, 256);
                cmd.launch("trial", f, 256);
            }
            Equation::Scalar(_) => {
                cmd.launch(
                    if f[28] != 0 {
                        "tvd_residual"
                    } else {
                        "fv_residual"
                    },
                    f,
                    f[0],
                );
                cmd.launch("fv_norm", f, 256);
            }
        }
    }
}
impl Graph {
    unsafe fn factors(cmd: &mut Commands<'_>, m: &Model) {
        for (depth, &level) in m.levels.iter().enumerate() {
            let mut p = level;
            p[30] = depth as i32;
            p[26] = i32::from(p[27] != 0 && m.schedule.as_ref().is_some_and(|s| s.convertible));
            cmd.launch("diagonal", p, p[0]);
            if level[27] != 0 {
                cmd.launch("factor_lines", level, level[30]);
            }
            cmd.launch("aggregate", p, p[11]);
        }
    }
    // The correction uses the directed operator on the accepted state only.
    // Interpolation solves A w = anchor with 40 ordered red/black pairs.
    unsafe fn plane_hierarchy(cmd: &mut Commands<'_>, m: &Model) {
        let f = m.levels[0];
        cmd.launch("install_plane", f, f[0]);
        for (depth, &level) in m.levels.iter().enumerate() {
            let mut p = level;
            p[30] = depth as i32;
            cmd.launch("diagonal_plane", p, p[0]);
            if p[11] == 0 {
                break;
            }
            if local_plane(cmd, p) {
                cmd.launch("local_interpolate", p, 256);
            } else {
                for _ in 0..40 {
                    for (offset, count) in [(0, p[1]), (p[1], p[0] - p[1])] {
                        p[30] = offset;
                        p[31] = count;
                        cmd.launch("interpolate", p, count);
                    }
                }
            }
            cmd.launch("assemble_plane", p, p[11]);
        }
    }
    unsafe fn directed_factors(e: &Engine, m: &Model, forcing: f64) -> Result<Replay> {
        let mut cmd = e.record()?;
        let f = m.levels[0];
        Self::plane_hierarchy(&mut cmd, m);
        cmd.launch("scaled_rhs", f, f[0]);
        // Scale after installing the directed diagonal. This reduction
        // only reads the partial sums and the requested steady forcing.
        let mut norm = f;
        norm[13] = forcing.to_bits() as i32;
        norm[14] = (forcing.to_bits() >> 32) as i32;
        cmd.launch("scaled_norm", norm, 256);
        cmd.finish(true)
    }
    unsafe fn lake_balance(cmd: &mut Commands<'_>, schedule: &schedule::Schedule, mut p: Params) {
        p[9] = schedule.lakes as i32;
        p[13] = schedule.exchanges as i32;
        p[11] = schedule.soil_start as i32;
        p[12] = schedule.soils as i32;
        if schedule.providers > 0 {
            cmd.launch("uzf_sources", p, schedule.providers as i32);
        }
        if p[12] > 0 {
            let mut soil = p;
            soil[15] = schedule.soil_scratch;
            if let Some(offset) = schedule.compact_seed {
                soil[23] = -((schedule.upload + offset) as i32);
            } else if schedule.soil_stride > 0 {
                soil[23] = (schedule.upload + 3 * p[0] as usize + 2 * schedule.fixed) as i32;
            }
            cmd.launch("uzf_balance", soil, p[12]);
        }
        for level in 0..schedule.lake_levels as i32 {
            p[14] = level;
            if p[9] > 0 {
                cmd.launch("lake_balance", p, p[9]);
            }
            if schedule.lake_channels > 0 {
                let mut channels = p;
                let route = if schedule.mixed_storage {
                    channels[28] = schedule.reaches as i32;
                    "mixed_wave_route"
                } else {
                    "mixed_route"
                };
                cmd.launch(route, channels, schedule.lake_channels as i32);
            }
        }
    }

    unsafe fn record(
        e: &Engine,
        m: &Model,
        stage: Option<f64>,
        closure: Option<[f64; 5]>,
        routed: Option<FlowControls>,
    ) -> Result<Self> {
        let (closure, forcing) = match routed {
            Some(flow) => (Some(flow.closure), Some(flow.transient)),
            None => (closure, stage),
        };
        let f = m.levels[0];
        let cmd = e.record()?;
        cmd.restore(f);
        let restore = cmd.finish(false)?;
        let mut assembly = Vec::new();
        let reaches = m.schedule.as_ref().map_or(0, |s| s.reaches) as i32;
        let wave = m.schedule.as_ref().is_some_and(|s| s.wave);
        let tables = matches!(&m.schedule,Some(s) if s.sections!=0);
        let lakes = m.schedule.as_ref().map_or(0, |s| s.lakes + s.soils) as i32;
        let (route, slope) = if tables && wave {
            ("section_wave_route", "section_wave_slope")
        } else if tables {
            ("section_route", "section_slope")
        } else if wave {
            ("wave_route", "wave_slope")
        } else {
            ("route", "slope")
        };
        let parallel_wave = route == "wave_route"
            && lakes == 0
            && reaches >= 32
            && std::env::var_os("DW_VK_SERIAL_WAVE").is_none();
        let mut physical_params = f;
        if reaches > 0 {
            // Staging, stream routing and physical rows use the two
            // line smoother slots. Never pass them to the V-cycle.
            physical_params[27] = (m.indices.len() - m.rows) as i32;
            physical_params[28] = reaches;
            let schedule = m.schedule.as_ref().unwrap();
            physical_params[9] = schedule.network;
            if tables {
                physical_params[11] = schedule.sections;
            }
            if wave {
                physical_params[13] = schedule.exchanges as i32;
            }
            physical_params[10] = if schedule.surface {
                streams::WIDTH as i32 * reaches
            } else {
                0
            };
        }
        // Rectangular kinematic waves leave the section slot unused.
        // Dispatch one group per possible root, striding past the portable
        // Vulkan X limit. Only validated group starts execute a sweep.
        let (route_slot, route_threads) = if parallel_wave {
            (-1, 256 * reaches.min(65535))
        } else {
            (physical_params[11], reaches)
        };
        let refresh = m.schedule.is_some() && f[27] != 0;
        // The point V-cycle keeps saturated faces, but active soil,
        // stream and drain anchors must follow the current Newton state.
        let refresh_diagonal = refresh || (routed.is_some() && !m.directed() && reaches > 0);
        let mut save = Vec::new();
        let count = m
            .schedule
            .as_ref()
            .map_or(1, |schedule| schedule.steps.len());
        for step in 0..count {
            let mut cmd = e.record()?;
            if let Some(schedule) = &m.schedule {
                let record = &schedule.steps[step];
                let mut p = physical_params;
                if reaches > 0 {
                    p[30] = record.prescribed + schedule.fixed as i32;
                    p[26] = (schedule.exchanges
                        + step * streams::output_width(wave) * schedule.reaches)
                        as i32;
                    if lakes > 0 {
                        Self::lake_balance(&mut cmd, m.schedule.as_ref().unwrap(), p);
                    } else {
                        let mut routing = p;
                        routing[11] = route_slot;
                        cmd.launch(route, routing, route_threads);
                        cmd.launch(slope, p, p[28]);
                    }
                }
                record.bind(&mut p, 0);
                if e.head_pair && !m.directed() {
                    p[22] = step as i32;
                }
                cmd.launch("stage", p, p[0] + schedule.fixed as i32);

                if count > 1 || (!m.directed() && schedule.needs_budget()) {
                    let mut archive = e.record()?;
                    if count > 1 {
                        archive.save_heads(f, schedule.history + step * m.rows);
                        if e.head_pair && !m.directed() {
                            let mut low = f;
                            low[18] = m.low_offset() as i32;
                            archive.save_heads(low, m.doubles - (count - step) * m.rows);
                        }
                    }
                    if !m.directed() {
                        archive.launch("budget", f, f[0]);
                        archive.launch("budget_sum", f, 256);
                    }
                    save.push(archive.finish(!m.directed())?);
                }
            }
            if !refresh_diagonal && !m.directed() {
                Self::factors(&mut cmd, m);
            }
            assembly.push(cmd.finish(false)?);
        }
        let mut physical = Vec::new();
        let soils = m.schedule.as_ref().is_some_and(|s| s.soils > 0);
        for step in 0..if soils { 5 } else { 3 } {
            let mut cmd = e.record()?;
            let mut p = physical_params;
            p[31] = step;
            if step != 0 {
                if soils && step != 2 {
                    let mut proposal = p;
                    proposal[11] = m.schedule.as_ref().unwrap().soil_start as i32;
                    cmd.launch("uzf_trial", proposal, p[0]);
                }
                if step <= 2 {
                    cmd.launch("trial", p, p[0]);
                }
                if e.head_pair && m.directed() {
                    // Classify against one immutable trial before committing
                    // any dry endpoints. The next pass evaluates every face.
                    for phase in [3, 4] {
                        let mut endpoint = p;
                        endpoint[31] = phase;
                        cmd.launch("trial", endpoint, p[0]);
                    }
                }
                if reaches > 0 {
                    if lakes > 0 {
                        Self::lake_balance(&mut cmd, m.schedule.as_ref().unwrap(), p);
                    } else {
                        let mut routing = p;
                        routing[11] = route_slot;
                        cmd.launch(route, routing, route_threads);
                        cmd.launch(slope, p, p[28]);
                    }
                }
            }
            p[26] = i32::from(refresh);
            // Physical and metric reductions share the profile. Neither
            // dispatch reads the hierarchy parent offset.
            p[9] = i32::from(stage.is_some());
            // Borrow unused words only for these two dispatches. The local
            // absolute allowance and inner target occupy the same pair.
            let mut physical_args = p;
            if let Some(values) = closure {
                physical_args[9] = 2;
                for (value, (lo, hi)) in
                    values
                        .into_iter()
                        .zip([(13, 14), (15, 30), (5, 29), (10, 11)])
                {
                    physical_args[lo] = value.to_bits() as i32;
                    physical_args[hi] = (value.to_bits() >> 32) as i32;
                }
            }
            // The delta offset is unused by the two reductions. Surface
            // schedules can use partial channel 7 and report word 15,
            // normally reserved for the directed plane's dry row count.
            if lakes > 0 {
                physical_args[23] = -1;
            } else if m.schedule.as_ref().is_some_and(|s| s.shared_restraint) {
                physical_args[23] = -2;
            } else if matches!(&m.schedule, Some(s) if s.require_open_faces) {
                physical_args[23] = -3;
            }
            cmd.launch("physical", physical_args, p[0]);
            if refresh_diagonal {
                // Current-coefficient lines depend on the actual DRN/RIV
                // active set. A rejected trial never leaves stale factors.
                Self::factors(&mut cmd, m);
            }
            // Only the metrics dispatch borrows kids and nc for the FP64 target.
            let mut metrics = physical_args;
            // Bisection does not shorten the pending Newton proposal.
            if step > 2 {
                metrics[31] = 0;
            }
            if let Some(values) = closure {
                // The metrics kernel uses neither the RHS nor the permutation.
                metrics[7] = values[4].to_bits() as i32;
                metrics[16] = (values[4].to_bits() >> 32) as i32;
            }
            if let Some(tolerance) = forcing {
                metrics[10] = tolerance.to_bits() as i32;
                metrics[11] = (tolerance.to_bits() >> 32) as i32;
            }
            cmd.launch("metrics", metrics, 256);
            if m.directed() {
                for name in ["roots", "join", "labels", "grounded"] {
                    cmd.launch(name, p, p[0]);
                }
                cmd.launch("local_plane", physical_args, p[0]);
                cmd.launch("confirm_plane", p, 1);
            }
            physical.push(cmd.finish(true)?);
        }
        // A transient retry changes only the current head guess and
        // surface trial ledger. Reuse the previous head, lake storage
        // and committed wave plane without re-running earlier endpoints.
        let mut soil_guesses = Vec::new();
        if let Some(schedule) = &m.schedule {
            if routed.is_some() && schedule.compact_seed.is_some() {
                for option in [5, 6] {
                    let mut cmd = e.record()?;
                    let mut p = physical_params;
                    p[11] = schedule.soil_start as i32;
                    p[31] = option;
                    cmd.launch("uzf_trial", p, p[0]);
                    p[31] = 1;
                    Self::lake_balance(&mut cmd, schedule, p);
                    soil_guesses.push(cmd.finish(false)?);
                }
            }
        }
        let directed = if m.directed() {
            let steady = match closure {
                Some(values) => values[4],
                None => 1e-6,
            };
            Some(Self::directed_factors(e, m, steady)?)
        } else {
            None
        };
        let wave_export = if let Some(s) = m.schedule.as_ref().filter(|s| s.pack_terminal()) {
            // One rolling plane can hold all live prefixes, both sentinels
            // and at least four spare doubles per soil. Reserve two for
            // scan offsets. Never overwrite the seed or the last accepted
            // plane, even when clients repeat the same trajectory request.
            let last = s.steps.len() - 1;
            let width = 4 * s.soils * s.soil_stride;
            let src = (-s.soil_scratch) as usize + (last % 2) * width;
            let dst = (-s.soil_scratch) as usize + ((last + 1) % 2) * width;
            let count = s.exchanges
                + last * s.reaches * streams::output_width(s.wave)
                + 5 * (s.soil_start + 1)
                + 17;
            let mut p = [0; 32];
            p[0] = s.soils.try_into()?;
            p[1] = (4 * s.soil_stride).try_into()?;
            p[20] = src.try_into()?;
            p[25] = (dst + width - 2 * s.soils).try_into()?;
            p[26] = count.try_into()?;
            p[30] = dst.try_into()?;
            let mut cmd = e.record()?;
            cmd.launch("uzf_export", p, p[0]);
            p[31] = 1;
            cmd.launch("uzf_export", p, 256);
            p[31] = 2;
            cmd.launch("uzf_export", p, p[0]);
            let general = cmd.finish(false)?;
            let mut equal = e.record()?;
            p[31] = 3;
            equal.launch("uzf_export", p, p[0]);
            p[31] = 4;
            equal.launch("uzf_export", p, 256);
            p[31] = 5;
            equal.launch("uzf_export", p, p[0]);
            Some((general, equal.finish_export(p[25] as usize)?, dst))
        } else {
            None
        };
        Ok(Self {
            routed,
            restore,
            assembly,
            parallel_wave,
            save,
            wave_export,
            physical,
            soil_guesses,
            directed,
            linear: KrylovGraph::record(
                e,
                Equation::Groundwater(m, routed.map(|flow| flow.inner)),
                m.restart,
            )?,
            pairs: sensitivity::Pair::record(e, m)?,
        })
    }
}
#[derive(Default)]
struct Stats {
    encode_ns: u128,
    kernels: std::collections::BTreeMap<&'static str, (usize, f64)>,
    gpu_ns: f64,
    submit_ns: u128,
    wait_ns: u128,
    dispatches: u32,
    submits: u32,
    downloads: u32,
    report: [f64; REPORT],
}
impl Stats {
    // Reuse identical Arnoldi, correction and fresh residual commands.
    // For confined faces A is symmetric before row scaling, so the
    // adjoint also solves D^-1 A u = D^-1 g.
    unsafe fn linear(
        &mut self,
        e: &Engine,
        g: &Graph,
        model: &Model,
        budget: usize,
    ) -> Result<Vec<f64>> {
        self.solve_recorded(e, &g.linear, Some(model), budget)
    }

    unsafe fn solve_recorded(
        &mut self,
        e: &Engine,
        g: &KrylovGraph,
        model: Option<&Model>,
        budget: usize,
    ) -> Result<Vec<f64>> {
        let ims = if model.is_some() { Ims::read()? } else { None };
        let mut residuals = vec![self.report[1]];
        loop {
            for (k, cmd) in g.columns.iter().enumerate() {
                // A stopped batch can still execute every enabled column.
                // Commit before replay, never inside the recorded graph.
                if model.is_some() {
                    e.c.ensure_columns(((k + 1) * e.batch).min(g.restart))?;
                }
                if e.reencode {
                    let model = model.ok_or("re-encoding requires a flow model")?;
                    let record = Instant::now();
                    let fresh = KrylovGraph::arnoldi(
                        e.rerecord(cmd)?,
                        Equation::Groundwater(model, g.flow_limit),
                        k * e.batch,
                        e.batch,
                    )?;
                    self.encode_ns += record.elapsed().as_nanos();
                    self.run(e, &fresh)?;
                } else {
                    self.run(e, cmd)?;
                }
                if self.report[7] > budget as f64 {
                    return Err(format!(
                        "Krylov budget {budget} exhausted, last true norm {:e}, target {:e}",
                        self.report[1], self.report[2]
                    )
                    .into());
                }
                if self.report[6] != 0. {
                    if k + 1 < g.columns.len() {
                        self.run(e, g.correct.as_ref().ok_or("missing early correction")?)?;
                    }
                    break;
                }
            }
            let r = self.report;
            residuals.push(r[1]);
            if let Some(rule) = ims {
                if rule.inner(r[8], r[5], r[7] as usize)
                    || (rule.norm == 1 && r[8] <= rule.change && r[5] <= rule.residual)
                    || r[7] >= budget as f64
                {
                    break;
                }
            }
            if r[1] <= r[2] || (model.is_none() && r[7] >= budget as f64) {
                break;
            }
            if g.flow_limit.is_some() && r[7] >= budget as f64 {
                return Err(format!(
                    "Krylov budget {budget} exhausted, last true norm {:e}, target {:e}",
                    r[1], r[2]
                )
                .into());
            }
            if residuals.len() >= 5 && r[1] >= 0.999 * residuals[residuals.len() - 5] {
                if model.is_none() {
                    break;
                }
                return Err("true residual stagnation".into());
            }
        }
        Ok(residuals)
    }

    unsafe fn run(&mut self, e: &Engine, r: &Replay) -> Result<()> {
        let t = e.run(r, &mut self.report)?;
        if !r.labels.is_empty() {
            for (&label, ns) in r.labels.iter().zip(e.c.times(t.start, r.labels.len())?) {
                let entry = self.kernels.entry(label).or_default();
                entry.0 += 1;
                entry.1 += ns;
            }
        }
        self.gpu_ns += t.gpu.unwrap_or_default();
        self.submit_ns += t.submit;
        self.wait_ns += t.wall - t.submit;
        self.dispatches += r.count;
        self.submits += 1;
        self.downloads += u32::from(r.download);
        Ok(())
    }
}
#[derive(Clone, Copy)]
struct Ims {
    outer: f64,
    change: f64,
    residual: f64,
    norm: usize,
    outer_limit: usize,
    inner_limit: usize,
}

impl Ims {
    fn read() -> Result<Option<Self>> {
        let Some(raw) = env::var_os("DW_VK_IMS") else {
            return Ok(None);
        };
        let text = raw.to_str().ok_or("non-UTF8 IMS controls")?;
        let values: Vec<&str> = text.split(',').collect();
        if values.len() != 6 {
            return Err("expected six IMS controls".into());
        }
        let result = Self {
            outer: values[0].parse()?,
            change: values[1].parse()?,
            residual: values[2].parse()?,
            norm: values[3].parse()?,
            outer_limit: values[4].parse()?,
            inner_limit: values[5].parse()?,
        };
        for x in [result.outer, result.change, result.residual] {
            if !(x.is_finite() && x > 0.) {
                return Err("invalid IMS tolerance".into());
            }
        }
        if result.norm > 4 || result.inner_limit == 0 || result.outer_limit == 0 {
            return Err("invalid IMS option or iteration limits".into());
        }
        Ok(Some(result))
    }

    fn inner(self, increment: f64, residual: f64, it: usize) -> bool {
        if !increment.is_finite() || !residual.is_finite() {
            return false;
        }
        let dv = increment <= self.change;
        let rc = residual <= self.residual;
        residual == 0.
            || match self.norm {
                0 | 4 => dv && rc,
                1 => dv && rc && it == 1,
                2 => dv || rc,
                3 => dv,
                _ => false,
            }
    }
}

#[derive(Default)]
struct SoilRetry {
    attempt: usize,
    outer: usize,
    krylov: u32,
    seconds: f64,
}

impl SoilRetry {
    // Called only after the same two failures as the external trial
    // wrapper. Device guards and invalid wave buffers remain fatal.
    unsafe fn advance(
        &mut self,
        e: &Engine,
        g: &Graph,
        stats: &mut Stats,
        history: &mut Vec<String>,
        krylov: u32,
        start: Instant,
    ) -> Result<bool> {
        let Some(guess) = g.soil_guesses.get(self.attempt) else {
            return Ok(false);
        };
        self.outer += history.len() + 1;
        self.krylov = krylov;
        self.seconds = start.elapsed().as_secs_f64();
        self.attempt += 1;
        history.clear();
        stats.run(e, guess)?;
        stats.run(e, &g.physical[0])?;
        Ok(true)
    }

    fn receipt(&self) -> String {
        let guess = match self.attempt {
            1 => "saturated",
            2 => "unsaturated",
            _ => return String::new(),
        };
        format!(
            r#""uzf_retry":"{guess}","device_retries":{},"rejected_outer":{},"rejected_krylov":{},"retry_s":{},"#,
            self.attempt, self.outer, self.krylov, self.seconds
        )
    }
}

/// Detect loss of head progress only when the caller can restart with
/// compensated heads. This is a rejected trial, never a closure criterion.
/// A shifted or hydraulically open iterate resets the observation window.
#[derive(Default)]
struct HeadProgress {
    previous: Option<f64>,
    flat: bool,
}

impl HeadProgress {
    fn stalled(&mut self, r: &[f64; REPORT], limits: [f64; 5]) -> bool {
        let h = r[10];
        if r[18] != 0.
            || r[13] != 0.
            || r[14] != 0.
            || !(r[9] <= limits[2] && r[11] <= limits[1] && h > limits[0] && h.is_finite())
        {
            *self = Self::default();
            return false;
        }
        // Require two consecutive unshifted corrections with less than
        // half-precision relative progress in the head norm.
        let flat = match self.previous {
            Some(last) => (h - last).abs() <= f64::EPSILON.sqrt() * last,
            None => false,
        };
        let stalled = flat && self.flat;
        self.flat = flat;
        self.previous = Some(h);
        stalled
    }
}

unsafe fn solve(
    e: &Engine,
    g: &Graph,
    model: &Model,
    index: usize,
    step: usize,
    log: &mut impl Write,
) -> Result<StepReport> {
    let mut stats = Stats::default();
    let start = Instant::now();
    let restore = if step == 0 {
        e.run(&g.restore, &mut stats.report)?;
        start.elapsed().as_secs_f64()
    } else {
        0.
    };
    let start = Instant::now();
    // An immutable steady fixture has no time-dependent anchors. Assembly
    // overwrites temporary RHS space, which is dead between cycles.
    let rebuilt = index == 0 || !e.reuse;
    if rebuilt {
        stats.run(e, &g.assembly[step])?;
    }

    stats.run(e, &g.physical[0])?;
    let mut history = Vec::new();
    let mut krylov = 0;
    let mut restarts = 0;
    let mut linear = 0.;
    let mut factor_s = 0.;
    let trace = env::var("DW_VK_TRACE").as_deref() == Ok("1");
    let (outer, inner, trials) = if let Some(flow) = g.routed {
        (
            flow.outer,
            flow.inner as usize,
            if model.directed() { 28 } else { 20 },
        )
    } else if model.directed() {
        // Only extend work on explicit request. Keep the same forcing,
        // true checks, restart length, line search and stagnation guard.
        let limit = match env::var("DW_VK_PLANE_MAX_LINEAR") {
            Ok(s) => s.parse::<usize>()?,
            Err(env::VarError::NotPresent) => 400,
            Err(error) => return Err(error.into()),
        };
        if !(400..=4000).contains(&limit) {
            return Err("plane linear limit must be within 400..4000".into());
        }
        (80, limit, 28)
    } else {
        (2000, 2000, 20)
    };
    let ims = Ims::read()?;
    let (outer, inner) = if let Some(rule) = ims {
        (rule.outer_limit, rule.inner_limit)
    } else {
        (outer, inner)
    };
    let mut stop = String::new();
    if ims.is_some() && stats.report[9] == 0. {
        stop = String::from(
            r#""ims_closed":true,"ims_inner_change":0,"ims_inner_residual":0,"ims_outer_change":0,"#,
        );
    }
    let mut retry = SoilRetry::default();
    let mut heads = HeadProgress::default();
    let recover_heads = model.directed()
        && !e.head_pair
        && ims.is_none()
        && env::var("DW_VK_RETRY_HEADS").as_deref() == Ok("1");
    let retryable = !g.soil_guesses.is_empty()
        && ims.is_none()
        && matches!(&model.schedule, Some(s) if s.steps[step].transient);
    'newton: while if ims.is_some() {
        stop.is_empty()
    } else {
        stats.report[14] == 0.
    } {
        if history.len() >= outer {
            return Err("Newton budget exhausted".into());
        }
        let previous = stats.report;
        if recover_heads {
            if let Some(flow) = g.routed {
                if heads.stalled(&previous, flow.closure) {
                    return Err(format!(
                        "head RMS stalled at {:e} after {} Newton and {} Krylov",
                        previous[10],
                        history.len(),
                        krylov
                    )
                    .into());
                }
            }
        }
        if trace {
            eprintln!(
                "Newton {} physical {:e} relative {:e} head {:e} failed {} shift {:e}",
                history.len(),
                previous[9],
                previous[11],
                previous[10],
                previous[13],
                previous[18]
            );
        }
        if let Some(cmd) = &g.directed {
            let start = Instant::now();
            stats.run(e, cmd)?;
            factor_s += start.elapsed().as_secs_f64();
        }
        let now = Instant::now();
        let residuals = match stats.linear(e, g, model, inner) {
            Ok(residuals) => residuals,
            Err(err) if retryable && err.to_string().starts_with("Krylov budget ") => {
                linear += now.elapsed().as_secs_f64();
                krylov += stats.report[7] as u32;
                if retry.advance(e, g, &mut stats, &mut history, krylov, start)? {
                    continue;
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        };
        restarts += residuals.len() - 2;
        linear += now.elapsed().as_secs_f64();
        let r = stats.report;
        if trace {
            eprintln!(
                "FGMRES {} iterations initial {:e} final {:e} target {:e}",
                r[7], residuals[0], r[1], r[2]
            );
        }
        krylov += r[7] as u32;
        fn merit(trial: &[f64; REPORT], previous: &[f64; REPORT], routed: bool) -> f64 {
            let flow = trial[9] / previous[9].max(1e-12);
            let head = trial[10] / previous[10].max(1e-6);
            if routed {
                // A routed stage update can temporarily increase one
                // component while substantially reducing the other.
                flow * flow + head * head
            } else {
                flow.max(head).powi(2)
            }
        }
        let routed = matches!(&model.schedule, Some(s)
            if s.require_open_faces && s.steps[step].transient);
        let old = merit(&previous, &previous, routed);
        let mut backtracks = 0;
        let mut wetting = 0;
        let accepted_wetting;
        loop {
            let trial = if backtracks == 4
                && g.physical.len() > 3
                && wetting < 10
                && model.schedule.as_ref().unwrap().steps[step].transient
            {
                wetting += 1;
                if wetting == 1 {
                    3
                } else {
                    4
                }
            } else if backtracks == 0 {
                1
            } else {
                2
            };
            stats.run(e, &g.physical[trial])?;
            if trace {
                eprintln!(
                    "step {} backtrack {} physical {:e} head {:e} relative {:e}",
                    step + 1,
                    backtracks,
                    stats.report[9],
                    stats.report[10],
                    stats.report[11]
                );
            }
            let improve_flow = matches!(&model.schedule, Some(s)
                if s.soils > 0 && s.steps[step].transient);
            let improved = if improve_flow {
                // During wetting the local head scale can collapse even as
                // the physical residual decreases. Use the same merit as
                // dw-core, retaining every endpoint acceptance requirement.
                stats.report[14] != 0. || stats.report[9] < previous[9]
            } else if model.directed() {
                stats.report[9] < previous[9] && (previous[3] == 0. || stats.report[3] != 0.)
            } else {
                stats.report[14] != 0. || merit(&stats.report, &previous, routed) < old
            };
            if improved {
                accepted_wetting = trial > 2;
                break;
            }
            if trial > 2 {
                // No eligible rows leaves the physical residual unchanged.
                if trial == 3 && stats.report[9] == previous[9] {
                    wetting = 10;
                }
                continue;
            }
            backtracks += 1;
            if backtracks >= trials {
                if retryable && retry.advance(e, g, &mut stats, &mut history, krylov, start)? {
                    continue 'newton;
                }
                return Err("line search failed".into());
            }
        }
        if let Some(rule) = ims {
            if !r[8].is_finite() || !r[5].is_finite() {
                return Err("nonfinite IMS reduction".into());
            }
            if backtracks == 0
                && r[16] == 1.
                && (!model.directed() || r[18] == 0.)
                && r[17] <= rule.outer
                && rule.inner(r[8], r[5], r[7] as usize)
            {
                stop = format!(
                    r#""ims_closed":true,"ims_inner_change":{},"ims_inner_residual":{},"ims_outer_change":{},"#,
                    r[8], r[5], r[17]
                );
            }
        }
        let inner_evidence = if ims.is_some() {
            format!(
                r#""ims_inner_change":{},"ims_inner_residual":{},"#,
                r[8], r[5]
            )
        } else {
            String::new()
        };
        let mut alpha = r[16] * 0.5_f64.powi(backtracks);
        let wetting_evidence = if accepted_wetting {
            alpha = 0.;
            format!(r#""wetting_trials":{wetting},"#)
        } else {
            String::new()
        };
        history.push(format!(
            r#"{{{inner_evidence}{wetting_evidence}"iterations":{},"target":{},"residuals":{:?},"max_change":{},"alpha":{},"shift":{},"backtracks":{backtracks}}}"#,
            r[7], r[2], residuals, r[17], alpha,r[18]
        ));
    }
    let encode_ns = stats.encode_ns;
    let elapsed = start.elapsed().as_secs_f64();
    let r = stats.report;
    let mut budget = retry.receipt();
    let surface = model
        .schedule
        .as_ref()
        .is_some_and(|s| s.lakes + s.soils > 0);
    let peak = if surface {
        format!(r#""max_cell_residual":{},"#, r[15])
    } else {
        String::new()
    };
    let archive = if let Some(cmd) = g.save.get(step) {
        let now = Instant::now();
        stats.run(e, cmd)?;
        if cmd.download {
            let totals = &stats.report[1..5];
            if !stats.report[5].is_finite() || !totals.iter().all(|v| v.is_finite() && *v >= 0.) {
                return Err("invalid archived flow budget".into());
            }
            budget = format!(
                r#"{budget}"storage_inflow":{},"storage_outflow":{},"ghb_inflow":{},"ghb_outflow":{},"storage_accumulation":{},"#,
                totals[0], totals[1], totals[2], totals[3], stats.report[5]
            );
        }
        now.elapsed().as_secs_f64()
    } else {
        0.
    };
    let kernels = stats
        .kernels
        .iter()
        .map(|(name, (count, ns))| format!(r#""{name}":[{count},{ns}]"#))
        .collect::<Vec<_>>()
        .join(",");
    writeln!(
        log,
        r#"{{"run":{index},"assembly":{rebuilt},"encode_ns":{encode_ns},"step":{step},"archive_s":{archive},{budget}{stop}{peak}"kernels_ns":{{{kernels}}},"restore_s":{restore},"solve_s":{elapsed},"linear_s":{linear},"directed_factors_s":{factor_s},"gpu_ns":{},"submit_ns":{},"wait_ns":{},"dispatches":{},"submissions":{},"downloads":{},"download_bytes":{},"newton":{},"krylov":{krylov},"restarts":{restarts},"dry_zero_rows":{},"physical_rms":{},"head_rms":{},"relative":{},"signed":{},"failed_local_rows":{},"physical_accepted":{},"linear":[{}],{}}}"#,
        stats.gpu_ns,
        stats.submit_ns,
        stats.wait_ns,
        stats.dispatches,
        stats.submits,
        stats.downloads,
        stats.downloads * REPORT as u32 * 8,
        history.len() + retry.outer,
        if surface { 0. } else { r[15] },
        r[9],
        r[10],
        r[11],
        r[12],
        r[13],
        r[14] == 1.,
        history.join(","),
        e.c.basis_stats()
    )?;
    Ok(StepReport {
        step,
        loss: None,
        outer: history.len() + retry.outer,
        krylov,
        restarts,
        physical_rms: r[9],
        relative: r[11],
        signed: r[12],
        seconds: elapsed,
        linear_seconds: linear,
        dispatches: stats.dispatches,
        submissions: stats.submits,
    })
}

/// Shared streaming decoder for mapped files and caller-owned input.
trait Source: std::io::Read {
    fn remaining(&mut self) -> std::io::Result<u64>;
    fn size(&self) -> std::io::Result<u64>;
}
impl Source for std::fs::File {
    fn remaining(&mut self) -> std::io::Result<u64> {
        Ok(self
            .size()?
            .saturating_sub(std::io::Seek::stream_position(self)?))
    }
    fn size(&self) -> std::io::Result<u64> {
        Ok(self.metadata()?.len())
    }
}
impl Source for std::io::Cursor<&[u8]> {
    fn remaining(&mut self) -> std::io::Result<u64> {
        Ok(self.size()?.saturating_sub(self.position()))
    }
    fn size(&self) -> std::io::Result<u64> {
        Ok(self.get_ref().len() as u64)
    }
}

/// A finite frame from a persistent stream. The decoder needs a byte
/// count for shape validation but never seeks backwards.
struct Frame<R> {
    reader: std::io::Take<R>,
    length: u64,
}

impl<R: std::io::Read> Frame<R> {
    fn finish(&mut self) -> Result<()> {
        std::io::copy(&mut self.reader, &mut std::io::sink())?;
        if self.reader.limit() != 0 {
            return Err("truncated input frame".into());
        }
        Ok(())
    }
    fn new(reader: R, length: u64) -> Self {
        Self {
            reader: reader.take(length),
            length,
        }
    }
}

impl<R: std::io::Read> std::io::Read for Frame<R> {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        self.reader.read(dst)
    }
}

impl<R: std::io::Read> Source for &mut Frame<R> {
    fn remaining(&mut self) -> std::io::Result<u64> {
        Ok(self.reader.limit())
    }
    fn size(&self) -> std::io::Result<u64> {
        Ok(self.length)
    }
}

#[derive(Clone, Debug)]
pub struct StepReport {
    pub step: usize,
    /// Half squared weighted error for a shared calibration series.
    pub loss: Option<f64>,
    pub outer: usize,
    pub krylov: u32,
    pub restarts: usize,
    pub physical_rms: f64,
    pub relative: f64,
    pub signed: f64,
    pub seconds: f64,
    pub linear_seconds: f64,
    pub dispatches: u32,
    pub submissions: u32,
}

/// Validated trajectory planes in public DIS order. Keep large, already
/// contiguous device downloads in their original allocations until written.
pub struct Trajectory {
    fields: Vec<Vec<f64>>,
    derivatives: Vec<u8>,
}

impl Trajectory {
    pub fn byte_len(&self) -> usize {
        let mut length = self.derivatives.len();
        for field in &self.fields {
            length += field.len() * 8;
        }
        length
    }

    pub fn write_to(&self, output: &mut impl Write) -> Result<()> {
        for field in &self.fields {
            output.write_all(engine::field_bytes(field))?;
        }
        output.write_all(&self.derivatives)?;
        output.flush()?;
        Ok(())
    }
}

/// Owns the immutable maps, all device storage and the command recordings.
/// Each run restores the initial field. A failed run must never export a
/// previous or partially accepted result.
pub struct Plan {
    graph: Graph,
    engine: Engine,
    model: Model,
    completed: usize,
    ready: bool,
    // Set only after exporting and validating a complete compact trajectory.
    // A new run reuses the scratch plane, invalidating the old address.
    exported_seed: Option<(usize, usize)>,
    channels_bound: bool,
    checkpoints: engine::Checkpoints,
    transfer_failed: bool,
    period_scratch: Vec<f64>,
    settings: Vec<u8>,
}

impl Plan {
    pub fn load(path: &str, restart: usize, lines: bool, mode: &str, pci: &str) -> Result<Self> {
        let start = Instant::now();
        Self::prepare(Model::load(path, restart, lines)?, mode, pci, start)
    }
    /// Read a single bounded input from the controller without a host copy of the archive.
    pub fn from_reader(
        input: impl std::io::Read,
        length: u64,
        restart: usize,
        lines: bool,
        mode: &str,
        pci: &str,
    ) -> Result<Self> {
        let start = Instant::now();
        let mut frame = Frame::new(input, length);
        let model = Model::decode(&mut frame, restart, lines);
        frame.finish()?;
        Self::prepare(model?, mode, pci, start)
    }
    pub fn from_bytes(
        data: &[u8],
        restart: usize,
        lines: bool,
        mode: &str,
        pci: &str,
    ) -> Result<Self> {
        let start = Instant::now();
        Self::prepare(
            Model::decode(std::io::Cursor::new(data), restart, lines)?,
            mode,
            pci,
            start,
        )
    }
    fn prepare(model: Model, mode: &str, pci: &str, start: Instant) -> Result<Self> {
        let topology = start.elapsed().as_secs_f64();
        let lines = model.levels[0][27] != 0;
        let restart = model.restart;
        let mut log = Vec::new();
        // SAFETY: all offsets are derived by the checked model constructor.
        // The owning plan never replaces a bound allocation while it is live.
        unsafe {
            let e = Engine::new(&model, mode, pci)?;
            let now = Instant::now();
            let stage = if model.schedule.as_ref().is_some_and(|s| s.reaches > 0)
                && env::var("DW_VK_PRESCRIBED_STAGE").as_deref() == Ok("1")
            {
                let raw = env::var_os("DW_VK_STAGE_LINEAR_TOLERANCE");
                let value = match &raw {
                    Some(v) => Some(v.to_str().ok_or("invalid stage tolerance")?),
                    None => None,
                };
                if value.is_some() && Ims::read()?.is_some() {
                    return Err("stage linear override conflicts with IMS".into());
                }
                Some(stage_forcing(value)?)
            } else {
                None
            };
            let closure = match env::var("DW_VK_STAGE_CLOSURE") {
                Ok(text)
                    if stage.is_some() && Ims::read()?.is_none() && model.sensitivity.is_none() =>
                {
                    Some(physical_limits(&text)?)
                }
                Err(env::VarError::NotPresent) => None,
                _ => {
                    return Err(
                        "experimental closure requires prescribed-stage forward solve".into(),
                    )
                }
            };
            let routed = match env::var("DW_VK_ROUTED_FLOW") {
                Ok(text) if stage.is_none() && Ims::read()?.is_none()
                    && model.sensitivity.is_none() =>
                {
                    Some(FlowControls::parse(&text)?)
                }
                Err(env::VarError::NotPresent) => None,
                _ => return Err("forward controls require a groundwater solve without IMS or prescribed-stage controls".into()),
            };
            let graph = Graph::record(&e, &model, stage, closure, routed)?;
            let shared_ghb = match &model.schedule {
                Some(schedule) => schedule.steps[0].shared_ghb_bits != 0,
                None => false,
            };
            let record = now.elapsed().as_secs_f64();
            let levels: Vec<_> = model.levels.iter().map(|p| p[0]).collect();
            writeln!(
                log,
                r#"{{"pipeline_cache_read_bytes":{},"pipeline_cache_write_bytes":{},"parallel_wave":{},"period_rebind":{},"shared_frame":true,"period_columns":true,"wave_columns":true,"mapped_columns":true,"device_wave_export":{},"device_wave_rebind":true,"require_open_faces":{},"shared_restraint":{},"shared_ghb_restraint":{shared_ghb},"routed_flow":{},"stage_linear_tolerance":{},"experimental_stage_closure":{},"face_rebind":{},"linearized":{},"derivative_rtol":{},"gradient_only":{},"shared_k":{},"schedule_saved_bytes":{},"lakes":{},"soils":{},"soil_stride":{},"compact_waves":{},"soil_start":{},"reaches":{},"channel_storage":{},"mixed_storage":{},"pairs":{},"directed":{},"head_pair":{},"convertible":{},"lines":{lines},"planes":{},"z_bits":{},"reencode":{},"reuse":{},"steps":{},"split":{},"column":{},"coarse":{},"batch":{},"projection_block":{},"device":{:?},"driver":{},"reduction":{:?},"cells":{},"levels":{:?},"restart":{},"lazy_basis":{},"allocated_bytes":{},"buffer_bytes":{:?},"max_storage_range":{},"budget_ext":{},"initial_local_bytes":{},"topology_s":{topology},"pipelines_s":{},"record_s":{record},"setup_s":{}}}"#,
                e.c.cache_read,
                e.c.cache_written,
                graph.parallel_wave,
                model.period_grid.is_some(),
                model.schedule.as_ref().is_some_and(|s| s.pack_terminal()),
                matches!(&model.schedule, Some(s) if s.require_open_faces),
                model.schedule.as_ref().is_some_and(|s| s.shared_restraint),
                match routed {
                    Some(flow) => {
                        let [head, relative, absolute, local, steady] = flow.closure;
                        format!(
                            "[{head},{relative},{absolute},{local},{steady},{},{},{}]",
                            flow.transient, flow.outer, flow.inner
                        )
                    }
                    None => "null".into(),
                },
                match stage {
                    Some(x) => x.to_string(),
                    None => "null".to_string(),
                },
                match closure {
                    Some(values) => format!("{values:?}"),
                    None => "null".into(),
                },
                !model.face_owners.is_empty(),
                model.sensitivity.as_ref().is_some_and(|s| s.linearized),
                if e.tight_derivatives { 1e-12 } else { 1e-11 },
                model.sensitivity.as_ref().is_some_and(|s| s.gradient_only),
                model.sensitivity.as_ref().is_some_and(|s| s.shared_k),
                model.schedule.as_ref().map_or(0, |s| s.shared_bytes),
                model.schedule.as_ref().map_or(0, |s| s.lakes),
                model.schedule.as_ref().map_or(0, |s| s.soils),
                model.schedule.as_ref().map_or(0, |s| s.soil_stride),
                model
                    .schedule
                    .as_ref()
                    .is_some_and(|s| s.compact_seed.is_some()),
                model.schedule.as_ref().map_or(0, |s| s.soil_start),
                model.schedule.as_ref().map_or(0, |s| s.reaches),
                model.schedule.as_ref().is_some_and(|s| s.wave),
                model.schedule.as_ref().is_some_and(|s| s.mixed_storage),
                if model.sensitivity.as_ref().is_some_and(|s| s.linearized) {
                    0
                } else {
                    graph.pairs.len() / graph.assembly.len()
                },
                model.directed(),
                e.head_pair,
                model.schedule.as_ref().is_some_and(|s| s.convertible),
                e.planes,
                e.z_width,
                e.reencode,
                e.reuse,
                graph.assembly.len(),
                e.split,
                e.column,
                e.coarse,
                e.batch,
                e.block,
                e.c.name,
                e.c.driver,
                e.mode,
                model.cells,
                levels,
                restart,
                e.c.lazy,
                e.c.committed(),
                e.buffer_bytes,
                e.c.range,
                e.c.budget_ext,
                e.c.initial_local_bytes,
                e.pipeline_s,
                start.elapsed().as_secs_f64()
            )?;

            Ok(Self {
                graph,
                engine: e,
                model,
                completed: 0,
                ready: false,
                exported_seed: None,
                channels_bound: false,
                checkpoints: engine::Checkpoints::default(),
                transfer_failed: false,
                period_scratch: Vec::new(),
                settings: log,
            })
        }
    }
    pub fn reaches(&self) -> usize {
        self.model.schedule.as_ref().map_or(0, |s| s.reaches)
    }
    pub fn rows(&self) -> usize {
        self.model.rows
    }
    pub fn steps(&self) -> usize {
        self.graph.assembly.len()
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.engine.c.committed()
    }
    /// Return completed bulk transfer accounting since the previous call.
    /// This only reads host counters and never submits work.
    pub fn take_transfers(&self) -> TransferStats {
        self.engine.transfers.take()
    }
    pub fn settings(&self) -> &[u8] {
        &self.settings
    }
    pub fn run(&mut self) -> Result<Vec<StepReport>> {
        self.run_logged(&mut std::io::sink())
    }
    pub fn run_logged(&mut self, log: &mut impl Write) -> Result<Vec<StepReport>> {
        if self.transfer_failed {
            return Err("rebuild plan after failed transfer".into());
        }
        self.ready = false;
        self.exported_seed = None;
        self.channels_bound = false;
        let mut results = Vec::with_capacity(self.steps());
        // SAFETY: this exclusive handle serializes all access to the fenced queue.
        unsafe {
            for step in 0..self.steps() {
                results.push(solve(
                    &self.engine,
                    &self.graph,
                    &self.model,
                    self.completed,
                    step,
                    log,
                )?);
            }
            let losses = sensitivity::run(
                &self.engine,
                &self.graph,
                &self.model,
                self.completed,
                None,
                log,
            )?;
            for (result, loss) in results.iter_mut().zip(losses) {
                result.loss = Some(loss);
            }
        }
        self.completed += 1;
        self.ready = true;
        Ok(results)
    }
    /// Free rows in original order. History stays resident until requested.
    pub fn field(&mut self, step: usize) -> Result<Vec<f64>> {
        if !self.ready || step >= self.steps() {
            return Err("no completed field for this step".into());
        }
        let m = &self.model;
        let start = match &m.schedule {
            Some(data) => data.history,
            None => m.levels[0][18] as usize,
        };
        self.read_ordered(start + step * m.rows)
    }
    fn read_ordered(&self, start: usize) -> Result<Vec<f64>> {
        self.read_ordered_steps(start, 1)
    }
    /// Write all free fields, then any low term, routed exchanges and derivatives.
    pub fn write_results(&mut self, output: &mut impl Write) -> Result<()> {
        self.trajectory()?.write_to(output)
    }

    /// Finish every device read and validate the terminal UZF counts
    /// before publishing a length or any bytes of an accepted schedule.
    pub fn trajectory(&mut self) -> Result<Trajectory> {
        self.trajectory_reply(false)
    }

    /// Internal worker transport. Compact replies require a client that
    /// verifies and reconstructs the full immutable seed.
    pub fn trajectory_reply(&mut self, columns: bool) -> Result<Trajectory> {
        if !self.ready {
            return Err("no complete solve available".into());
        }
        let model = &self.model;
        let e = &self.engine;
        let graph = &self.graph;
        let count = graph.assembly.len();
        let mut fields = Vec::with_capacity(4);
        unsafe {
            let first = match &model.schedule {
                Some(s) => s.history,
                None => model.levels[0][18] as usize,
            };
            fields.push(self.read_ordered_steps(first, count)?);
            if e.head_pair {
                let start = if count > 1 {
                    model.doubles - model.rows * count
                } else {
                    model.low_offset()
                };
                fields.push(self.read_ordered_steps(start, count)?);
            }
            if let Some(data) = model.schedule.as_ref().filter(|s| s.reaches > 0) {
                let exchanges = e.read(
                    data.exchanges,
                    data.steps.len() * data.reaches * streams::output_width(data.wave),
                )?;
                if data.soil_stride > 0 {
                    let width = 4 * data.soils * data.soil_stride;
                    let start =
                        (-data.soil_scratch) as usize + ((data.steps.len() - 1) % 2) * width;
                    let waves = if data.compact_seed.is_some() {
                        let last = (data.steps.len() - 1)
                            * data.reaches
                            * streams::output_width(data.wave);
                        let mut total = 0;
                        let mut uniform = true;
                        let mut first = 0;
                        let mut lengths = Vec::new();
                        if graph.wave_export.is_none() {
                            lengths.reserve_exact(data.soils);
                        }
                        for i in 0..data.soils {
                            let n = exchanges[last + 5 * (data.soil_start + 1 + 4 * i) + 17];
                            if n.fract() != 0.
                                || !(1. ..=(data.soil_stride - 3) as f64).contains(&n)
                            {
                                return Err("invalid terminal UZF wave count".into());
                            }
                            let count = 4 * (n as usize + 2);
                            if i == 0 {
                                first = count;
                            }
                            uniform &= first == count;
                            total += count;
                            if graph.wave_export.is_none() {
                                lengths.push(count);
                            }
                        }
                        if let Some((replay, equal, dst)) = &graph.wave_export {
                            let mut start = *dst;
                            let mut size = total;
                            if columns && uniform && first <= 32 {
                                let mut report = [0.; REPORT];
                                e.run(equal, &mut report)?;
                                let mask = report[1] as u32;
                                if report[1] != f64::from(mask) || u64::from(mask) >> first != 0 {
                                    return Err("invalid device wave export mask".into());
                                }
                                let packed = 1 + first + data.soils * mask.count_ones() as usize;
                                if packed < total && packed + total <= width - 2 * data.soils {
                                    start += total;
                                    size = packed;
                                }
                            } else {
                                e.run(replay, &mut [0.; REPORT])?;
                            }
                            let seed = e.read(start, size)?;
                            for value in &seed {
                                if !value.is_finite() {
                                    return Err("invalid terminal wave seed".into());
                                }
                            }
                            self.exported_seed = Some((*dst, total));
                            seed
                        } else {
                            e.read_prefixes(start, 4 * data.soil_stride, &lengths)?
                        }
                    } else {
                        e.read(start, width)?
                    };
                    fields.push(exchanges);
                    fields.push(waves);
                } else {
                    fields.push(exchanges);
                }
            }
        }
        let mut derivatives = Vec::new();
        if matches!(model.sensitivity.as_ref(), Some(s) if !s.linearized) {
            self.write_derivatives(&mut derivatives)?;
        }
        Ok(Trajectory {
            fields,
            derivatives,
        })
    }

    fn read_ordered_steps(&self, start: usize, count: usize) -> Result<Vec<f64>> {
        let model = &self.model;
        let packed = unsafe { self.engine.read(start, model.rows * count)? };
        let mut ordered = Vec::with_capacity(packed.len());
        for step in packed.chunks_exact(model.rows) {
            for &slot in &model.indices[..model.rows] {
                ordered.push(step[slot as usize]);
            }
        }
        Ok(ordered)
    }

    /// Export all derivative planes in one download without reading the primal history again.
    pub fn write_derivatives(&self, output: &mut impl Write) -> Result<()> {
        if !self.ready {
            return Err("no complete solve available".into());
        }
        let data = self
            .model
            .sensitivity
            .as_ref()
            .filter(|s| !s.linearized)
            .ok_or("no derivatives")?;
        // SAFETY: all submissions have completed and the validated output range is resident.
        let derivatives = unsafe { self.engine.read(data.history, data.output_len)? };
        for v in derivatives {
            output.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod ims_tests {
    use super::{stage_forcing, Ims};

    #[test]
    fn head_stagnation_needs_two_closed_unshifted_corrections() {
        let mut watch = super::HeadProgress::default();
        let mut row = [0.; super::REPORT];
        let limits = [6e-5, 2e-5, 4e-3, 4e-3, 3e-4];
        for h in [0.1, 0.0033382604643723353, 0.0033382604467253915] {
            row[10] = h;
            assert!(!watch.stalled(&row, limits));
        }
        row[10] = 0.0033382604379014924;
        assert!(watch.stalled(&row, limits));
        for field in [9, 10, 11, 13, 14, 18] {
            let mut invalid = row;
            invalid[field] = if field == 10 { limits[0] } else { 1. };
            assert!(!watch.stalled(&invalid, limits));
            assert!(!watch.stalled(&row, limits));
            assert!(!watch.stalled(&row, limits));
            assert!(watch.stalled(&row, limits));
        }
    }

    #[test]
    fn experimental_limits_require_five_positive_numbers() {
        assert_eq!(
            super::physical_limits("1e-4,0.002,1e-6,0.01,3e-4").unwrap(),
            [1e-4, 0.002, 1e-6, 0.01, 3e-4]
        );
        for value in [
            "1,1,1,1,0.2",
            "1,0.1,1",
            "nan,0.1,1,1,0.1",
            "1,0.1,0,1",
            "1,0.1,1,1,1",
        ] {
            assert!(super::physical_limits(value).is_err());
        }
    }
    #[test]
    fn routed_flow_controls_require_both_budgets() {
        use super::FlowControls;
        let valid = FlowControls::parse("1e-8,1e-10,1e-12,1e-12,1e-6,1e-6,80,400").unwrap();
        assert_eq!((valid.outer, valid.inner), (80, 400));
        for suffix in [
            "NaN,80,400",
            "1,80,400",
            "1e-6,0,400",
            "1e-6,80,-1",
            "1e-6,80",
        ] {
            assert!(FlowControls::parse(&format!("1e-8,1e-10,1e-12,1e-12,1e-6,{suffix}")).is_err());
        }
    }

    #[test]
    fn prescribed_stage_linear_target() {
        assert_eq!(stage_forcing(None).unwrap(), 1e-5);
        assert_eq!(stage_forcing(Some("3e-4")).unwrap(), 0.0003);
        for bad in ["", "nan", "inf", "-1", "0", "1", "1.1"] {
            assert!(stage_forcing(Some(bad)).is_err());
        }
    }

    #[test]
    fn unscaled_inner_residual_and_last_increment() {
        let mut ims = Ims {
            outer: 0.001,
            change: 0.0001,
            residual: 0.5,
            norm: 0,
            outer_limit: 40,
            inner_limit: 200,
        };
        assert!(ims.inner(0.0001, 0.5, 2));
        assert!(!ims.inner(0.0002, 0.4, 1));
        assert!(!ims.inner(0.00005, 0.51, 1));
        assert!(!ims.inner(f64::NAN, 0., 1));
        ims.norm = 1;
        assert!(ims.inner(0.0001, 0.5, 1));
        assert!(!ims.inner(0.0001, 0.5, 2));
        ims.norm = 2;
        assert!(ims.inner(0.0002, 0.4, 2));
        ims.norm = 3;
        assert!(!ims.inner(0.0002, 0.4, 2));
    }
}
