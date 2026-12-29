// SPDX-License-Identifier: AGPL-3.0-only
//! Validated physical launch plans for generated numerical kernels.
//! The Rust ABI and all logical bounds checks are independent of the plan.
#[cfg(feature = "vulkan")]
mod calibrate;
#[cfg(feature = "vulkan")]
mod gather;
#[cfg(feature = "vulkan")]
mod ordered;
#[cfg(feature = "vulkan")]
mod queue;
#[cfg(feature = "vulkan")]
pub mod timing;
#[cfg(feature = "vulkan")]
mod workloads;
use crate::{Device, Result, LANES};
#[cfg(feature = "vulkan")]
pub use calibrate::{
    devices, Adapter, Benchmark, Calibration, Comparison, Measurement, Options, Trial,
};
use cubecl::prelude::{CubeCount, CubeDim};
#[cfg(feature = "vulkan")]
use serde::{Deserialize, Serialize};
#[cfg(feature = "vulkan")]
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    RwLock,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(
    feature = "vulkan",
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum Family {
    Elementwise,
    Stencil2d,
    Stencil3d,
    Irregular,
    Sparse,
    GatherScatter,
    Checked,
    StructuredGather,
    OrderedFold,
    CompiledQueue,
    WorkQueue,
    Atomic,
    Reduction,
    SumTail,
    PairTail,
    Graph,
    Readback,
    Matvec,
    Nonlinear,
    Iterative,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(
    feature = "vulkan",
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum Precision {
    F32,
    F64,
    Mixed,
    Integer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "vulkan",
    derive(Serialize, Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Strategy {
    /// Physical workgroup, with the fastest changing axis first.
    pub group: [u32; 3],
    pub items: u32,
    /// Number of predicated loop bodies per host condition check.
    /// For compiled queues this counts workgroups sharing one queue.
    pub batch: u32,
}
impl Default for Strategy {
    fn default() -> Self {
        Self::linear(LANES, 1)
    }
}
impl Strategy {
    pub const DEFAULT_BATCH: u32 = 8;
    /// One host request for an integer flag and a floating-point value.
    pub const fn paired_reads() -> Self {
        Self::linear(1, 2)
    }
    /// A bounded grid of independent workers. The default strategy
    /// always preserves the original one-worker schedule.
    pub const fn queue(lanes: u32, groups: u32) -> Self {
        Self {
            group: [lanes, 1, 1],
            items: 1,
            batch: groups,
        }
    }
    #[cfg(feature = "vulkan")]
    pub(super) fn queue_geometry(self) -> Option<(usize, u32)> {
        let lanes = self.group[0];
        if self == Self::default() || self != Self::queue(lanes, self.batch) {
            return None;
        }
        let width = lanes.checked_mul(self.batch)?;
        (2..=4096)
            .contains(&width)
            .then_some((width as usize, lanes))
    }
    pub const fn batched(iterations: u32) -> Self {
        Self {
            batch: iterations,
            ..Self::linear(LANES, 1)
        }
    }
    pub const fn linear(lanes: u32, items: u32) -> Self {
        Self {
            group: [lanes, 1, 1],
            items,
            batch: Self::DEFAULT_BATCH,
        }
    }
    pub const fn tile(x: u32, y: u32, z: u32) -> Self {
        Self {
            group: [x, y, z],
            items: 1,
            batch: Self::DEFAULT_BATCH,
        }
    }
    #[cfg(feature = "vulkan")]
    fn validate(self, limits: &crate::vulkan::Limits) -> Result<()> {
        let [x, y, z] = self.group;
        let mut lanes = 1u32;
        for (size, max) in self.group.into_iter().zip(limits.workgroup_size) {
            if !size.is_power_of_two() || size > max {
                return Err("invalid workgroup axis".into());
            }
            lanes = lanes.checked_mul(size).ok_or("workgroup overflow")?;
        }
        if lanes > limits.max_invocations
            || lanes > 1024
            || !matches!(self.items, 1 | 2 | 4)
            || !self.batch.is_power_of_two()
            || self.batch > 32
            || (z > 1 && y == 1)
            || (y > 1 && self.items != 1)
            || x == 0
        {
            return Err("unsupported workgroup or item count".into());
        }
        Ok(())
    }
}

/// Metadata embedded by the kernel macro. The identity covers the typed
/// function, including the index expressions and scalar constants.
#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    pub id: u64,
    pub family: Family,
    pub precision: Precision,
    pub multiple: bool,
    pub tiled: bool,
}
#[doc(hidden)]
pub struct Launch {
    pub count: CubeCount,
    pub dim: CubeDim,
    pub items: u32,
    pub tiled: bool,
}

#[cfg(feature = "vulkan")]
mod profile;
#[cfg(feature = "vulkan")]
pub use profile::{Choice, Hardware, Profile, Size, Workload};
#[cfg(feature = "vulkan")]
use std::{collections::BTreeMap, path::PathBuf};

#[cfg(feature = "vulkan")]
#[derive(Serialize, Clone, Debug)]
pub struct Status {
    pub enabled: bool,
    pub fixed: Option<Strategy>,
    pub cache: String,
    pub adjusted_launches: usize,
    pub profile: Profile,
}

#[cfg(feature = "vulkan")]
struct State {
    enabled: bool,
    fixed: Option<Strategy>,
    choices: BTreeMap<Workload, Strategy>,
    cache: String,
    profile: Profile,
}
#[cfg(feature = "vulkan")]
impl State {
    fn select(&self, kernel: Kernel, n: usize, rank: usize) -> Strategy {
        if let Some(strategy) = self.fixed {
            return Strategy {
                batch: Strategy::DEFAULT_BATCH,
                ..strategy
            };
        }
        // CompiledQueue keys are capacities. Explicit launch widths have
        // no capacity information and only honor a fixed workgroup.
        if kernel.family == Family::CompiledQueue || !self.enabled || self.choices.is_empty() {
            return Strategy::default();
        }
        let mut key = Workload {
            family: kernel.family,
            precision: kernel.precision,
            rank: rank as u8,
            size: Size::of(n),
            kernel: Some(kernel.id),
        };
        if let Some(s) = self.choices.get(&key) {
            return *s;
        }
        key.kernel = None;
        self.choices.get(&key).copied().unwrap_or_default()
    }
    fn apply(&mut self, profile: Profile, status: &str) -> Result<()> {
        self.choices = profile.index(&self.profile.hardware)?;
        self.cache = status.to_string();
        self.profile = profile;
        Ok(())
    }
}
#[cfg(feature = "vulkan")]
pub(super) struct Policy {
    limits: crate::vulkan::Limits,
    state: RwLock<State>,
    directory: Option<PathBuf>,
    selected: AtomicUsize,
    record: Option<std::sync::Mutex<Vec<(Workload, usize)>>>,
}
#[cfg(feature = "vulkan")]
impl Policy {
    pub(super) fn new(gpu: &crate::accelerator::Accelerator) -> Result<Option<Self>> {
        let Some(hardware) = Hardware::identify(gpu) else {
            return Ok(None);
        };
        let limits = hardware.limits.clone();
        let enabled = match std::env::var("GPU_EXECUTION_TUNING").as_deref() {
            Ok("off") => false,
            Ok("auto") | Err(std::env::VarError::NotPresent) => true,
            _ => return Err("GPU_EXECUTION_TUNING must be auto or off".into()),
        };
        let fixed = match std::env::var("GPU_EXECUTION_WORKGROUP") {
            Ok(raw) if enabled => {
                let strategy = Strategy::linear(
                    raw.parse()
                        .map_err(|_| "expected an integer GPU_EXECUTION_WORKGROUP")?,
                    1,
                );
                strategy.validate(&limits)?;
                Some(strategy)
            }
            Ok(_) | Err(std::env::VarError::NotPresent) => None,
            Err(_) => return Err("invalid GPU_EXECUTION_WORKGROUP".into()),
        };
        let mut state = State {
            enabled,
            fixed,
            choices: BTreeMap::new(),
            cache: "disabled".into(),
            profile: Profile::empty(hardware),
        };
        let directory = profile::directory();
        if enabled {
            if let Some(dir) = &directory {
                match profile::read(dir, &state.profile.hardware) {
                    Ok(Some(profile)) => state.apply(profile, "loaded")?,
                    Ok(None) => state.cache = "missing".into(),
                    Err(reason) => state.cache = format!("ignored: {reason}"),
                }
            } else {
                state.cache = "no absolute cache directory".into();
            }
        }
        Ok(Some(Self {
            limits,
            state: RwLock::new(state),
            directory,
            selected: AtomicUsize::new(0),
            record: None,
        }))
    }
    fn choose(&self, kernel: Kernel, n: usize, rank: usize) -> Strategy {
        if let Some(record) = &self.record {
            if let Ok(mut trace) = record.lock() {
                trace.push((
                    Workload {
                        family: kernel.family,
                        precision: kernel.precision,
                        rank: rank as u8,
                        size: Size::of(n),
                        kernel: Some(kernel.id),
                    },
                    n,
                ));
            }
        }
        match self.state.read() {
            Ok(state) => state.select(kernel, n, rank),
            Err(_) => Strategy::default(),
        }
    }
    fn save(&self, added: Vec<Choice>, reset: bool) -> Result<()> {
        let dir = self
            .directory
            .as_ref()
            .ok_or("set an absolute GPU_EXECUTION_TUNING_DIR")?;
        let mut state = self
            .state
            .write()
            .map_err(|_| "unavailable launch policy")?;
        let profile = profile::store(dir, &state.profile.hardware, added, reset)?;
        state.apply(profile, if reset { "reset" } else { "saved" })
    }
}
impl Device {
    /// Each group covers one certified range. Only the term generator
    /// changes width. Its serial fold always consumes positions in order.
    pub(crate) fn ordered_lanes(&self, chunks: usize) -> u32 {
        #[cfg(feature = "vulkan")]
        if let Some(policy) = &self.0.policy {
            let kernel = Kernel {
                id: 0,
                family: Family::OrderedFold,
                precision: Precision::F64,
                multiple: false,
                tiled: false,
            };
            let strategy = policy.choose(kernel, chunks * 256, 1);
            if let [width @ (32 | 64), 1, 1] = strategy.group {
                if strategy.items == 1 {
                    policy.selected.fetch_add(1, Ordering::Relaxed);
                    return width;
                }
            }
        }
        let _ = chunks;
        LANES
    }
}
#[cfg(feature = "vulkan")]
impl Device {
    fn policy(&self) -> Result<&Policy> {
        self.0
            .policy
            .as_ref()
            .ok_or_else(|| "a Vulkan device is required for tuning".into())
    }
    /// Choose the number of refreshed predicate grids per host poll.
    /// Only call this for an already eligible loop. The largest logical
    /// body extent must be recomputed after any shape or binding changes.
    pub fn indirect_batch(&self, largest: usize) -> usize {
        let fallback = Strategy::DEFAULT_BATCH as usize;
        let (Some(policy), None) = (&self.0.policy, &self.1) else {
            return fallback;
        };
        let Ok(state) = policy.state.read() else {
            return fallback;
        };
        if !state.enabled || largest == 0 || largest > i32::MAX as usize {
            return fallback;
        }
        let key = Workload {
            family: Family::Graph,
            precision: Precision::Integer,
            rank: 1,
            size: Size::of(largest),
            kernel: None,
        };
        let strategy = state
            .fixed
            .or_else(|| state.choices.get(&key).copied())
            .unwrap_or_default();
        if strategy.batch != Strategy::DEFAULT_BATCH {
            policy.selected.fetch_add(1, Ordering::Relaxed);
        }
        strategy.batch as usize
    }
    /// A validated non-default geometry opts in to the compact shader.
    /// Never treat an application-wide workgroup override as evidence
    /// for a schedule change. Only calibration uses a disposable override.
    pub(crate) fn tuned_gather(&self, n: usize, calibration: bool) -> bool {
        let (Some(policy), None) = (&self.0.policy, &self.1) else {
            return false;
        };
        let Ok(state) = policy.state.read() else {
            return false;
        };
        if !state.enabled || n == 0 || n > i32::MAX as usize {
            return false;
        }
        let key = Workload {
            family: Family::StructuredGather,
            precision: Precision::F64,
            rank: 1,
            size: Size::of(n),
            kernel: None,
        };
        match state.fixed {
            Some(fixed) => calibration && fixed != Strategy::default(),
            None => {
                matches!(state.choices.get(&key), Some(choice) if *choice != Strategy::default())
            }
        }
    }

    /// The live device-side list length is intentionally left on the
    /// accelerator. Size the queue from the largest bound record count.
    pub(crate) fn tuned_queue(
        &self,
        family: Family,
        records: usize,
        calibration: bool,
    ) -> Option<(usize, u32)> {
        let (Some(policy), None) = (&self.0.policy, &self.1) else {
            return None;
        };
        let state = policy.state.read().ok()?;
        if !state.enabled || records == 0 || records > i32::MAX as usize {
            return None;
        }
        let key = Workload {
            family,
            precision: Precision::F64,
            rank: 1,
            size: Size::of(records),
            kernel: None,
        };
        // Only disposable calibration inputs interpret a trial override
        // as a queue. An application-wide fixed workgroup is unrelated.
        let strategy = match state.fixed {
            Some(strategy) if calibration => strategy,
            Some(_) => return None,
            None => *state.choices.get(&key)?,
        };
        let geometry = strategy.queue_geometry()?;
        if strategy.batch > policy.limits.max_groups_per_axis {
            return None;
        }
        Some(geometry)
    }
    pub(crate) fn committed_queue(&self) {
        if let Some(policy) = &self.0.policy {
            policy.selected.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn tuning_profile(&self) -> Result<Status> {
        let p = self.policy()?;
        let state = p.state.read().map_err(|_| "unavailable launch policy")?;
        Ok(Status {
            enabled: state.enabled,
            fixed: state.fixed,
            profile: state.profile.clone(),
            cache: state.cache.clone(),
            adjusted_launches: p.selected.load(Ordering::Relaxed),
        })
    }
    pub fn reset_tuning(&self) -> Result<()> {
        self.policy()?.save(vec![], true)
    }
    pub fn set_strategy(&self, strategy: Option<Strategy>) -> Result<()> {
        let policy = self.policy()?;
        if let Some(value) = strategy {
            value.validate(&policy.limits)?;
        }
        policy
            .state
            .write()
            .map_err(|_| "unavailable launch policy")?
            .fixed = strategy;
        Ok(())
    }
}
impl Device {
    #[cfg(feature = "vulkan")]
    pub(crate) fn fuse_tail(&self, family: Family, precision: Precision) -> bool {
        // One lane owns exactly one scalar output per channel.
        self.select_tiny(family, precision, Strategy::linear(1, 1))
    }
    /// Select a read strategy immediately before reading an i32 and a
    /// floating-point scalar. Count one adjustment per selected pair.
    #[cfg(feature = "vulkan")]
    pub fn pair_scalar_reads(&self, precision: Precision) -> bool {
        matches!(precision, Precision::F32 | Precision::F64)
            && self.select_tiny(Family::Readback, precision, Strategy::paired_reads())
    }
    #[cfg(feature = "vulkan")]
    fn select_tiny(&self, family: Family, precision: Precision, candidate: Strategy) -> bool {
        let (Some(policy), None) = (&self.0.policy, &self.1) else {
            return false;
        };
        let Ok(state) = policy.state.read() else {
            return false;
        };
        let key = Workload {
            family,
            precision,
            rank: 1,
            size: Size::Tiny,
            kernel: None,
        };
        let strategy = state.fixed.or_else(|| state.choices.get(&key).copied());
        if state.enabled && strategy == Some(candidate) {
            policy.selected.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }
    #[cfg(feature = "vulkan")]
    pub fn adjusted_launches(&self) -> usize {
        match &self.0.policy {
            Some(p) => p.selected.load(Ordering::Relaxed),
            None => 0,
        }
    }
    /// Indirect branches have already materialized a grid for 128 lanes.
    /// Keep that grid and its lane count together even after a policy edit.
    #[doc(hidden)]
    pub fn plan_launch(&self, n: usize, shape: &[usize], kernel: Kernel) -> Result<Launch> {
        #[cfg(feature = "vulkan")]
        if let (Some(policy), None) = (&self.0.policy, &self.1) {
            let s = policy.choose(kernel, n, shape.len());
            if s != Strategy::default() {
                if let Some(launch) = plan(s, n, shape, kernel, policy.limits.max_groups_per_axis) {
                    policy.selected.fetch_add(1, Ordering::Relaxed);
                    return Ok(launch);
                }
            }
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = (shape, kernel);
        Ok(Launch {
            count: self.dispatch_count(n)?,
            dim: CubeDim::new_1d(LANES),
            items: 1,
            tiled: false,
        })
    }
}

#[cfg(feature = "vulkan")]
fn plan(s: Strategy, n: usize, shape: &[usize], kernel: Kernel, max: u32) -> Option<Launch> {
    let [x, y, z] = s.group;
    if max == 0 || n == 0 || n > i32::MAX as usize {
        return None;
    }
    let count = if y == 1 {
        if s.items != 1 && !kernel.multiple {
            return None;
        }
        let groups = (n as u32).div_ceil(x * s.items);
        let rows = groups.div_ceil(max);
        if rows > max {
            return None;
        }
        CubeCount::Static(groups.div_ceil(rows), rows, 1)
    } else {
        if !kernel.tiled || crate::launch_size(shape).ok() != Some(n) {
            return None;
        }
        let (rows, cols, depth) = match *shape {
            [h, w] if z == 1 => (h, w, 1),
            [d, h, w] => (h, w, d),
            _ => return None,
        };
        let a = (cols as u32).div_ceil(x);
        let b = (rows as u32).div_ceil(y);
        let c = (depth as u32).div_ceil(z);
        if a.max(b).max(c) > max {
            return None;
        }
        CubeCount::Static(a, b, c)
    };
    Some(Launch {
        count,
        dim: CubeDim::new_3d(x, y, z),
        items: s.items,
        tiled: y > 1,
    })
}
