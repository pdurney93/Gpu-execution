// SPDX-License-Identifier: AGPL-3.0-only
//! Explicit offline calibration. Ordinary sessions read validated data
//! only. Never replay an application dispatch to measure alternatives.
use super::{
    timing::{Timing, Window},
    workloads::Case,
    Choice, Family, Hardware, Precision, Size, Strategy, Workload,
};
use crate::{Device, DeviceStats, Result};
use serde::Serialize;
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Use fresh deterministic scratch inputs for a single generated kernel.
/// clear must restore every modified binding between trials. Return all
/// relevant output bits and reject nonfinite states in bits. The harness
/// supplies separate CPU and Vulkan sessions and compares exactly.
pub trait Trial {
    fn clear(&mut self) -> Result<()>;
    fn run(&mut self, device: &Device) -> Result<()>;
    fn bits(&self) -> Result<Vec<u64>>;
}

#[derive(Debug, Clone)]
pub struct Options {
    pub budget: Duration,
    pub exhaustive: bool,
    pub family: Option<Family>,
    pub precision: Option<Precision>,
    pub size: Option<Size>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            budget: Duration::from_secs(60),
            exhaustive: false,
            family: None,
            precision: None,
            size: None,
        }
    }
}
impl Options {
    fn cases(&self, hardware: &Hardware, benchmark: bool) -> Vec<Case> {
        use Family::*;
        let mut cases = vec![];
        // Cover multiple sizes before spending time on the largest cases.
        for scale in [1, 4, 2, 0, 3] {
            for family in [
                Elementwise,
                Reduction,
                SumTail,
                PairTail,
                Graph,
                Readback,
                Checked,
                StructuredGather,
                OrderedFold,
                CompiledQueue,
                WorkQueue,
                Iterative,
                Stencil2d,
                Matvec,
                Stencil3d,
                GatherScatter,
                Nonlinear,
                Sparse,
                Irregular,
                Atomic,
            ] {
                // Checked dispatches are bounded worker windows, even
                // for a larger logical launch.
                if matches!(
                    family,
                    Checked | StructuredGather | CompiledQueue | WorkQueue
                ) && scale == 3
                {
                    continue;
                }
                // Large interpreted baselines can exceed the ordinary
                // budget even before confirmation. Keep explicit requests.
                if scale == 2
                    && matches!(family, StructuredGather | CompiledQueue | WorkQueue)
                    && self.family.is_none()
                    && !self.exhaustive
                {
                    continue;
                }
                if family == Readback && scale != 4 {
                    continue;
                }
                if scale == 4
                    && !matches!(
                        family,
                        Elementwise | Iterative | Reduction | Graph | Readback | Checked
                    )
                {
                    continue;
                }
                if matches!(family, SumTail | PairTail) && scale != 1 {
                    continue;
                }
                if self.family.is_some_and(|f| f != family) {
                    continue;
                }
                if benchmark
                    && self.family.is_none()
                    && !self.exhaustive
                    && !matches!(
                        family,
                        Elementwise
                            | Reduction
                            | SumTail
                            | PairTail
                            | Matvec
                            | Stencil2d
                            | Graph
                            | Readback
                            | Checked
                            | StructuredGather
                            | OrderedFold
                            | CompiledQueue
                            | WorkQueue
                    )
                {
                    continue;
                }
                for precision in [
                    Precision::F32,
                    Precision::F64,
                    Precision::Mixed,
                    Precision::Integer,
                ] {
                    if self.precision.is_some_and(|p| p != precision) {
                        continue;
                    }
                    if !hardware.fp64 && matches!(precision, Precision::F64 | Precision::Mixed) {
                        continue;
                    }
                    if matches!(
                        family,
                        Checked | StructuredGather | OrderedFold | CompiledQueue | WorkQueue
                    ) && precision != Precision::F64
                    {
                        continue;
                    }
                    if family == Graph && precision != Precision::Integer {
                        continue;
                    }
                    if !matches!(family, Elementwise | Graph)
                        && matches!(precision, Precision::Integer | Precision::Mixed)
                    {
                        continue;
                    }
                    let case = Case::new(family, precision, scale);
                    if self.size.is_none_or(|s| s == Size::of(case.count)) {
                        cases.push(case);
                    }
                }
            }
        }
        cases
    }
}
#[derive(Debug, Serialize)]
pub struct Calibration {
    pub elapsed_s: f64,
    pub budget_exhausted: bool,
    pub reused: usize,
    pub skipped_memory: usize,
    pub rejected: usize,
    pub extended_confirmations: usize,
    pub reverted: usize,
    pub trials: Vec<Choice>,
}
#[derive(Debug, Serialize)]
pub struct Measurement {
    pub setup_and_upload_s: f64,
    pub first_dispatch_and_sync_s: f64,
    pub timing: Timing,
    pub read_and_check_s: f64,
    pub repeats: usize,
    pub end_to_end_s: f64,
    pub effective_gb_s: f64,
    pub useful_gflop_s: Option<f64>,
    pub adjusted_launches: usize,
    pub initial: DeviceStats,
    pub finished: DeviceStats,
    pub after_read: DeviceStats,
}
#[derive(Debug, Serialize)]
pub struct Comparison {
    pub workload: Workload,
    pub elements: usize,
    pub workers: usize,
    pub max_abs_error: f64,
    pub cpu: Measurement,
    pub generic: Measurement,
    pub selected: Measurement,
}
#[derive(Debug, Serialize)]
pub struct Benchmark {
    pub elapsed_s: f64,
    pub budget_exhausted: bool,
    pub skipped_memory: usize,
    pub comparisons: Vec<Comparison>,
}
fn candidates(key: Workload, hardware: &Hardware, exhaustive: bool) -> Vec<Strategy> {
    if matches!(key.family, Family::CompiledQueue | Family::WorkQueue) {
        let mut shapes = vec![(64, 4), (128, 16), (256, 16)];
        if exhaustive {
            shapes.extend([(32, 2), (64, 16), (128, 2), (256, 4)]);
        }
        let mut choices = Vec::new();
        for (lanes, groups) in shapes {
            let s = Strategy::queue(lanes, groups);
            if s.validate(&hardware.limits).is_ok()
                && groups <= hardware.limits.max_groups_per_axis
                && s.queue_geometry().is_some()
            {
                choices.push(s);
            }
        }
        return choices;
    }
    if key.family == Family::Readback {
        return vec![Strategy::paired_reads()];
    }
    if key.family == Family::OrderedFold {
        return vec![Strategy::linear(32, 1), Strategy::linear(64, 1)];
    }
    if key.family == Family::Graph {
        let mut variants = vec![Strategy::batched(4), Strategy::batched(16)];
        if exhaustive {
            variants.extend([
                Strategy::batched(1),
                Strategy::batched(2),
                Strategy::batched(32),
            ]);
        }
        return variants;
    }
    if matches!(key.family, Family::SumTail | Family::PairTail) {
        return vec![Strategy::linear(1, 1)];
    }
    let mut set = if key.size == Size::Tiny {
        vec![
            Strategy::linear(1, 1),
            Strategy::linear(32, 1),
            Strategy::linear(64, 1),
        ]
    } else {
        vec![Strategy::linear(64, 1), Strategy::linear(256, 1)]
    };
    let [min, max] = hardware.limits.subgroup_sizes;
    if min == max && min != 0 && min < 64 {
        set.push(Strategy::linear(min, 1));
    }
    if !matches!(
        key.family,
        Family::Atomic | Family::Checked | Family::StructuredGather
    ) && key.size != Size::Tiny
    {
        set.push(Strategy::linear(128, 2));
        if exhaustive {
            set.extend([Strategy::linear(64, 4), Strategy::linear(256, 2)]);
        }
    }
    if key.rank == 2 {
        set.extend([Strategy::tile(16, 8, 1), Strategy::tile(8, 8, 1)]);
        if exhaustive {
            set.extend([Strategy::tile(32, 8, 1), Strategy::tile(8, 16, 1)]);
        }
    } else if key.rank == 3 {
        set.extend([Strategy::tile(8, 4, 4), Strategy::tile(8, 8, 2)]);
        if exhaustive {
            set.extend([Strategy::tile(16, 4, 2), Strategy::tile(4, 4, 4)]);
        }
    }
    if exhaustive {
        set.extend([Strategy::linear(32, 1), Strategy::linear(512, 1)]);
    }
    let mut valid = vec![];
    for s in set {
        if !valid.contains(&s) && s.validate(&hardware.limits).is_ok() {
            valid.push(s);
        }
    }
    valid
}
fn repeats(case: Case) -> usize {
    if case.key.family == Family::Readback {
        return 64;
    }
    if matches!(
        case.key.family,
        Family::Atomic
            | Family::Graph
            | Family::StructuredGather
            | Family::CompiledQueue
            | Family::WorkQueue
    ) {
        return 1;
    }
    match Size::of(case.count) {
        Size::Tiny | Size::Small => 16,
        Size::Medium => 8,
        Size::Large => 3,
        Size::Huge => 1,
    }
}
fn execute(d: &Device, s: &mut dyn Trial, n: usize) -> Result<()> {
    for _ in 0..n {
        s.run(d)?;
    }
    d.synchronize()
}
fn prepare(d: &Device, s: &mut dyn Trial) -> Result<()> {
    s.clear()?;
    d.synchronize()
}
fn measure(d: &Device, s: &mut dyn Trial, reps: usize, host: bool) -> Result<Timing> {
    prepare(d, s)?;
    let timer = Window::start();
    execute(d, s, reps)?;
    Ok(timer.finish(host))
}
fn matches(s: &dyn Trial, expected: &[u64]) -> bool {
    s.bits().is_ok_and(|bits| bits == expected)
}
fn score(t: &Timing, reps: usize) -> f64 {
    t.estimated_uncontended_s.unwrap_or(t.wall_s) / reps as f64
}

/// Only the built-in idempotent workloads run more than once per trial.
/// Keep the original count for custom kernels, atomic writes, graph state
/// and batches long enough to resolve a scheduling interruption.
fn confirmation_repeats(reps: usize, seconds: f64) -> Option<usize> {
    let mut count = reps;
    if reps <= 1 {
        return None;
    }
    while count < reps.saturating_mul(4) && (count as f64) * seconds < 0.012 {
        count = count.checked_mul(2)?;
    }
    (count > reps).then_some(count)
}

struct Search<'a> {
    device: &'a Device,
    hardware: &'a Hardware,
    options: &'a Options,
    start: Instant,
    rejected: usize,
    extended_confirmations: usize,
    reverted: usize,
}
impl Search<'_> {
    fn expired(&self) -> bool {
        self.start.elapsed() >= self.options.budget
    }
    fn timed(
        &mut self,
        trial: &mut dyn Trial,
        expected: &[u64],
        reps: usize,
    ) -> Result<Option<f64>> {
        let t = measure(self.device, trial, reps, self.hardware.software)?;
        let elapsed = score(&t, reps);
        if !matches(trial, expected) || !elapsed.is_finite() || elapsed <= 0. {
            self.rejected += 1;
            return Ok(None);
        }
        Ok(Some(elapsed))
    }
    fn built_in(&mut self, case: Case, confirm: Option<Strategy>) -> Result<Option<Choice>> {
        type Factory = fn(Case, &Device) -> Result<Box<dyn Trial>>;
        let (make, alternatives): (Factory, Vec<Strategy>) = match confirm {
            Some(strategy) => (Case::checked_loop, vec![strategy]),
            None => (
                Case::create,
                candidates(case.key, self.hardware, self.options.exhaustive),
            ),
        };
        let cpu = Device::cpu();
        let mut reference = make(case, &cpu)?;
        reference.clear()?;
        reference.run(&cpu)?;
        let expected = reference.bits()?;
        drop(reference);
        if self.expired() {
            return Ok(None);
        }
        self.device.set_strategy(Some(Strategy::default()))?;
        let mut sample = make(case, self.device)?;
        let result = self.search(
            sample.as_mut(),
            &expected,
            case.key,
            case.workers,
            repeats(case),
            alternatives,
        )?;
        if let Some(choice) = &result {
            if choice.strategy != Strategy::default() {
                // The search forces a strategy, bypassing the ordinary
                // lookup. Replay through the actual key before saving it.
                let d = self.device;
                install_trial_choice(d, choice)?;
                prepare(d, sample.as_mut())?;
                let before = d.adjusted_launches();
                execute(d, sample.as_mut(), 1)?;
                if d.adjusted_launches() == before || !matches(sample.as_ref(), &expected) {
                    return Err(format!("profile replay failed for {:?}", choice.workload));
                }
            }
        }
        Ok(result)
    }

    fn search(
        &mut self,
        trial: &mut dyn Trial,
        expected: &[u64],
        key: Workload,
        workers: usize,
        reps: usize,
        alternatives: Vec<Strategy>,
    ) -> Result<Option<Choice>> {
        let d = self.device;
        d.set_strategy(Some(Strategy::default()))?;
        prepare(d, trial)?;
        execute(d, trial, 1)?;
        if expected.is_empty() || !matches(trial, expected) {
            return Err(format!("generic launch disagrees with CPU for {key:?}"));
        }
        let Some(baseline) = self.timed(trial, expected, reps)? else {
            return Err("unstable generic launch".into());
        };
        let mut best = Choice {
            workload: key,
            elements: workers,
            baseline_s: baseline,
            selected_s: baseline,
            tested: 1,
            exhaustive: self.options.exhaustive,
            strategy: Strategy::default(),
            max_abs_error: 0.,
        };
        for strategy in alternatives {
            if self.expired() {
                return Ok(None);
            }
            d.set_strategy(Some(strategy))?;
            prepare(d, trial)?;
            let before = d.adjusted_launches();
            execute(d, trial, 1)?;
            if d.adjusted_launches() == before {
                continue;
            }
            if !matches(trial, expected) {
                self.rejected += 1;
                continue;
            }
            let Some(elapsed) = self.timed(trial, expected, reps)? else {
                continue;
            };
            best.tested += 1;
            if elapsed < best.selected_s * 0.90 {
                best.selected_s = elapsed;
                best.strategy = strategy;
            }
        }
        if best.strategy != Strategy::default() {
            if self.expired() {
                return Ok(None);
            }
            // Confirm only material winners in reverse order to reduce
            // first-use and transient load bias. Keep the generic near ties.
            d.set_strategy(Some(best.strategy))?;
            let follow = self.timed(trial, expected, reps)?;
            d.set_strategy(Some(Strategy::default()))?;
            let confirm = self
                .timed(trial, expected, reps)?
                .ok_or("generic confirmation failed")?;
            best.baseline_s = baseline.min(confirm);
            best.selected_s = best.selected_s.max(follow.unwrap_or(f64::INFINITY));
            if best.selected_s < best.baseline_s * 0.95 {
                if let Some(more) = confirmation_repeats(reps, best.selected_s) {
                    // The two short windows agreed. Check that the gain
                    // survives amortizing synchronization over a longer
                    // batch with the generic strategy submitted first.
                    if self.expired() {
                        return Ok(None);
                    }
                    best.baseline_s = self
                        .timed(trial, expected, more)?
                        .ok_or("extended generic confirmation failed")?;
                    if self.expired() {
                        return Ok(None);
                    }
                    d.set_strategy(Some(best.strategy))?;
                    best.selected_s = self.timed(trial, expected, more)?.unwrap_or(f64::INFINITY);
                    d.set_strategy(Some(Strategy::default()))?;
                    self.extended_confirmations += 1;
                    if best.selected_s >= best.baseline_s * 0.95 {
                        self.reverted += 1;
                    }
                }
            }
            if best.selected_s >= best.baseline_s * 0.95 {
                best.strategy = Strategy::default();
                best.selected_s = best.baseline_s;
            }
        }
        Ok(Some(best))
    }
}

// Only the disposable calibration session sees this isolated profile.
// Subsequent search trials set their own override before executing.
fn install_trial_choice(d: &Device, choice: &Choice) -> Result<()> {
    let Ok(mut state) = d.policy()?.state.write() else {
        return Err("unavailable launch policy".into());
    };
    let mut profile = super::Profile::empty(state.profile.hardware.clone());
    profile.choices.push(choice.clone());
    state.apply(profile, "trial")?;
    state.fixed = None;
    Ok(())
}

fn reusable(choices: &[Choice], key: Workload, exhaustive: bool) -> bool {
    choices
        .iter()
        .any(|c| c.workload == key && (c.exhaustive || !exhaustive))
}

fn comparison(
    case: Case,
    d: &Device,
    host: bool,
    expected: &mut Option<Vec<u64>>,
) -> Result<Measurement> {
    let start = Instant::now();
    let mut sample = case.create(d)?;
    prepare(d, sample.as_mut())?;
    let setup_and_upload_s = start.elapsed().as_secs_f64();
    let first = Instant::now();
    execute(d, sample.as_mut(), 1)?;
    let first_dispatch_and_sync_s = first.elapsed().as_secs_f64();
    let repeats = repeats(case);
    prepare(d, sample.as_mut())?;
    let initial = d.stats();
    let adjusted = d.adjusted_launches();
    let timer = Window::start();
    execute(d, sample.as_mut(), repeats)?;
    let timing = timer.finish(host);
    let adjusted_launches = d.adjusted_launches() - adjusted;
    let finished = d.stats();
    let read = Instant::now();
    let result = sample.bits()?;
    match expected {
        Some(want) if result != *want => {
            return Err(format!("benchmark disagrees with CPU for {:?}", case.key))
        }
        None => *expected = Some(result),
        _ => (),
    }
    let read_and_check_s = read.elapsed().as_secs_f64();
    let after_read = d.stats();
    let rate = 1e-9 * repeats as f64 / timing.wall_s;
    Ok(Measurement {
        setup_and_upload_s,
        first_dispatch_and_sync_s,
        timing,
        read_and_check_s,
        repeats,
        end_to_end_s: start.elapsed().as_secs_f64(),
        effective_gb_s: case.bytes as f64 * rate,
        useful_gflop_s: (case.flops > 0).then_some(case.flops as f64 * rate),
        adjusted_launches,
        initial,
        finished,
        after_read,
    })
}

impl Device {
    fn calibration_device(&self, options: &Options) -> Result<(Device, super::Status)> {
        let state = self.tuning_profile()?;
        if !state.enabled || state.fixed.is_some() {
            return Err(
                "enable automatic tuning and clear workgroup overrides before calibrating".into(),
            );
        }
        if options.budget.is_zero() {
            return Err("a positive calibration budget is required".into());
        }
        let d = Device::open(self.target())?;
        if d.tuning_profile()?.profile.hardware != state.profile.hardware {
            return Err("Vulkan device changed before calibration".into());
        }
        Ok((d, state))
    }

    /// Calibrate missing workload classes. Work is bounded between trials,
    /// never by interrupting a submitted shader or saving a partial search.
    pub fn tune(&self, options: &Options) -> Result<Calibration> {
        let start = Instant::now();
        let (d, state) = self.calibration_device(options)?;
        let hardware = &state.profile.hardware;
        let mut search = Search {
            device: &d,
            hardware,
            options,
            start,
            rejected: 0,
            extended_confirmations: 0,
            reverted: 0,
        };
        let mut trials = vec![];
        let mut reused = std::collections::BTreeSet::new();
        let mut skipped_memory = 0;
        let mut budget_exhausted = false;
        let cases = options.cases(hardware, false);
        if cases.is_empty() {
            return Err("no supported calibration workload for the selected options".into());
        }
        for case in cases {
            if reusable(&trials, case.key, options.exhaustive) {
                continue;
            }
            if reusable(&state.profile.choices, case.key, options.exhaustive) {
                reused.insert(case.key);
                continue;
            }
            if !case.fits(hardware) {
                skipped_memory += 1;
                continue;
            }
            if search.expired() {
                budget_exhausted = true;
                break;
            }
            let Some(mut choice) = search.built_in(case, None)? else {
                budget_exhausted = true;
                break;
            };
            // A family profile also controls long, branch-heavy checked
            // kernels. Do not promote a gather-only speedup to every program.
            if case.key.family == Family::Checked && choice.strategy != Strategy::default() {
                if search.expired() {
                    budget_exhausted = true;
                    break;
                }
                let Some(confirm) = search.built_in(case, Some(choice.strategy))? else {
                    budget_exhausted = true;
                    break;
                };
                search.extended_confirmations += 1;
                if confirm.strategy != choice.strategy {
                    search.reverted += 1;
                    choice.strategy = Strategy::default();
                    choice.selected_s = choice.baseline_s;
                }
            }
            trials.push(choice);
        }
        if !trials.is_empty() {
            self.policy()?.save(trials.clone(), false)?;
        }
        Ok(Calibration {
            elapsed_s: start.elapsed().as_secs_f64(),
            budget_exhausted,
            reused: reused.len(),
            skipped_memory,
            rejected: search.rejected,
            extended_confirmations: search.extended_confirmations,
            reverted: search.reverted,
            trials,
        })
    }

    /// Calibrate one generated kernel, recording its actual typed identity
    /// and dispatch size. The factory must use only the supplied device.
    pub fn tune_kernel<T: Trial>(
        &self,
        make: fn(&Device) -> Result<T>,
        options: &Options,
    ) -> Result<Option<Choice>> {
        let start = Instant::now();
        let (mut d, state) = self.calibration_device(options)?;
        let session = Arc::get_mut(&mut d.0).ok_or("expected a fresh calibration session")?;
        let policy = session.policy.as_mut().ok_or("missing Vulkan policy")?;
        policy.record = Some(Mutex::new(vec![]));
        d.set_strategy(Some(Strategy::default()))?;
        let mut sample = make(&d)?;
        prepare(&d, &mut sample)?;
        let record = d
            .policy()?
            .record
            .as_ref()
            .ok_or("missing calibration recorder")?;
        record
            .lock()
            .map_err(|_| "invalid calibration trace")?
            .clear();
        let before = d.stats().dispatches;
        execute(&d, &mut sample, 1)?;
        let (key, workers) = {
            let trace = record.lock().map_err(|_| "invalid calibration trace")?;
            if trace.len() != 1 || d.stats().dispatches - before != 1 {
                return Err("expected one tunable direct dispatch on disposable data".into());
            }
            trace[0]
        };
        if reusable(&state.profile.choices, key, options.exhaustive) {
            return Ok(None);
        }
        let cpu = Device::cpu();
        let mut reference = make(&cpu)?;
        reference.clear()?;
        reference.run(&cpu)?;
        let expected = reference.bits()?;
        let mut search = Search {
            device: &d,
            hardware: &state.profile.hardware,
            options,
            start,
            rejected: 0,
            extended_confirmations: 0,
            reverted: 0,
        };
        if let Some(choice) = search.search(
            &mut sample,
            &expected,
            key,
            workers,
            1,
            candidates(key, &state.profile.hardware, options.exhaustive),
        )? {
            let trace = record.lock().map_err(|_| "invalid calibration trace")?;
            for entry in trace.iter() {
                if *entry != (key, workers) {
                    return Err("kernel or shape changed during calibration".into());
                }
            }
            self.policy()?.save(vec![choice.clone()], false)?;
            Ok(Some(choice))
        } else {
            Err("time budget exhausted before kernel calibration completed".into())
        }
    }

    /// Compare resident CPU, forced generic and active Vulkan strategies.
    /// Includes uploads, first pipeline use and readback as separate phases.
    pub fn benchmark(&self, options: &Options) -> Result<Benchmark> {
        let start = Instant::now();
        let state = self.tuning_profile()?;
        let hardware = &state.profile.hardware;
        let cases = options.cases(hardware, true);
        if cases.is_empty() {
            return Err("no supported benchmark workload for the selected options".into());
        }
        let mut comparisons = vec![];
        let mut skipped_memory = 0;
        let mut budget_exhausted = false;
        for case in cases {
            if !case.fits(hardware) {
                skipped_memory += 1;
                continue;
            }
            if start.elapsed() >= options.budget {
                budget_exhausted = true;
                break;
            }
            let mut expected = None;
            let cpu = comparison(case, &Device::cpu(), true, &mut expected)?;
            let d = Device::open(self.target())?;
            if d.tuning_profile()?.profile.hardware != *hardware {
                return Err("benchmark device changed".into());
            }
            d.set_strategy(Some(Strategy::default()))?;
            let generic = comparison(case, &d, hardware.software, &mut expected)?;
            d.set_strategy(state.fixed)?;
            d.policy()?
                .state
                .write()
                .map_err(|_| "unavailable launch policy")?
                .apply(state.profile.clone(), "benchmark")?;
            let selected = comparison(case, &d, hardware.software, &mut expected)?;
            comparisons.push(Comparison {
                workload: case.key,
                elements: case.count,
                workers: case.workers,
                max_abs_error: 0.,
                cpu,
                generic,
                selected,
            });
        }
        Ok(Benchmark {
            elapsed_s: start.elapsed().as_secs_f64(),
            budget_exhausted,
            skipped_memory,
            comparisons,
        })
    }
}

#[derive(Debug, Serialize)]
pub struct Adapter {
    pub selector: String,
    pub name: String,
    pub software: bool,
    pub fp64_verified: bool,
    pub hardware: Option<Hardware>,
    pub error: Option<String>,
}
/// Report unusable adapters without silently substituting another device.
pub fn devices() -> Vec<Adapter> {
    let mut devices = Vec::new();
    for adapter in crate::vulkan_adapters() {
        let mut entry = Adapter {
            selector: adapter.selector.clone(),
            name: adapter.name.clone(),
            software: adapter.software(),
            fp64_verified: false,
            hardware: None,
            error: None,
        };
        match adapter.selector.parse().and_then(Device::open) {
            Ok(d) => {
                entry.fp64_verified = d.require(true, 1).is_ok();
                match d.tuning_profile() {
                    Ok(status) => entry.hardware = Some(status.profile.hardware),
                    Err(e) => entry.error = Some(e),
                }
            }
            Err(e) => entry.error = Some(e),
        }
        devices.push(entry);
    }
    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires explicit Vulkan calibration hardware"]
    fn family_profiles_reach_real_workloads() -> Result<()> {
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        let device = Device::open(target)?;
        let profile = device.tuning_profile()?.profile;
        let options = Options {
            exhaustive: true,
            ..Default::default()
        };
        device.policy()?.state.write().unwrap().enabled = true;
        let mut families = std::collections::BTreeSet::new();
        let mut tested = std::collections::BTreeSet::new();
        let mut missed = Vec::new();
        for case in options.cases(&profile.hardware, false) {
            let key = case.key;
            families.insert((key.family, key.precision));
            let size = match key.family {
                Family::Readback | Family::PairTail | Family::SumTail => Size::Tiny,
                _ => Size::Small,
            };
            if Size::of(case.count) != size {
                continue;
            }
            // Force a non-default winner independent of timing noise. Never
            // write the synthetic choice to the user's profile. Apply only
            // this one key so an unrelated adjustment cannot hide a miss.
            let strategy = candidates(key, &profile.hardware, false)[0];
            assert_ne!(strategy, Strategy::default());
            let choice = Choice {
                workload: key,
                strategy,
                elements: case.workers,
                baseline_s: 2.0,
                selected_s: 1.0,
                tested: 2,
                exhaustive: false,
                max_abs_error: 0.0,
            };
            install_trial_choice(&device, &choice)?;
            let mut expected = None;
            comparison(case, &Device::cpu(), true, &mut expected)?;
            let run = comparison(case, &device, profile.hardware.software, &mut expected)?;
            tested.insert((key.family, key.precision));
            println!("{key:?} adjusted {}/{}", run.adjusted_launches, run.repeats);
            if run.adjusted_launches != run.repeats {
                missed.push(key);
            }
        }
        assert_eq!(tested, families);
        assert!(missed.is_empty(), "profile replay failures: {missed:?}");
        Ok(())
    }

    #[test]
    #[ignore = "requires explicit Vulkan calibration hardware"]
    fn confirm_checked_width_on_device() -> Result<()> {
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        let device = Device::open(target)?;
        let profile = device.tuning_profile()?.profile;
        let options = Options::default();
        let case = Case::new(Family::Checked, Precision::F64, 1);
        let mut search = Search {
            device: &device,
            hardware: &profile.hardware,
            options: &options,
            start: Instant::now(),
            rejected: 0,
            extended_confirmations: 0,
            reverted: 0,
        };
        let width = Strategy::linear(256, 1);
        if width.validate(&profile.hardware.limits).is_err() || !case.fits(&profile.hardware) {
            return Ok(());
        }
        let result = search
            .built_in(case, Some(width))?
            .ok_or("incomplete checked confirmation")?;
        assert_eq!(search.rejected, 0);
        assert_eq!(result.tested, 2);
        assert!(result.strategy == width || result.strategy == Strategy::default());
        assert_eq!(result.max_abs_error, 0.);
        println!("confirmed checked comparison {result:?}");
        Ok(())
    }
    #[test]
    fn extend_only_short_repeatable_windows() {
        assert_eq!(confirmation_repeats(1, 0.0001), None);
        assert_eq!(confirmation_repeats(3, 0.005), None);
        assert_eq!(confirmation_repeats(3, 0.0025), Some(6));
        assert_eq!(confirmation_repeats(16, 0.0001), Some(64));
    }
}
