// SPDX-License-Identifier: AGPL-3.0-only
//! Validated physical launch plans for generated numerical kernels.
//! The Rust ABI and all logical bounds checks are independent of the plan.
#[cfg(feature = "vulkan")]
pub mod timing;
use crate::{Device, Result, LANES};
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
    Atomic,
    Reduction,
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
}
impl Default for Strategy {
    fn default() -> Self {
        Self::linear(LANES, 1)
    }
}
impl Strategy {
    pub const fn linear(lanes: u32, items: u32) -> Self {
        Self {
            group: [lanes, 1, 1],
            items,
        }
    }
    pub const fn tile(x: u32, y: u32, z: u32) -> Self {
        Self {
            group: [x, y, z],
            items: 1,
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
pub(super) struct Policy {
    limits: crate::vulkan::Limits,
    fixed: RwLock<Option<Strategy>>,
    selected: AtomicUsize,
}
#[cfg(feature = "vulkan")]
impl Policy {
    pub(super) fn new(gpu: &crate::accelerator::Accelerator) -> Result<Option<Self>> {
        let Some(adapter) = gpu.adapter.as_ref() else {
            return Ok(None);
        };
        let limits = adapter.limits.clone();
        let fixed = match std::env::var("GPU_EXECUTION_WORKGROUP") {
            Ok(raw) => {
                let strategy = Strategy::linear(
                    raw.parse()
                        .map_err(|_| "expected an integer GPU_EXECUTION_WORKGROUP")?,
                    1,
                );
                strategy.validate(&limits)?;
                Some(strategy)
            }
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => return Err("invalid GPU_EXECUTION_WORKGROUP".into()),
        };
        Ok(Some(Self {
            limits,
            fixed: RwLock::new(fixed),
            selected: AtomicUsize::new(0),
        }))
    }
    fn choose(&self, _kernel: Kernel, _n: usize) -> Strategy {
        self.fixed.read().ok().and_then(|v| *v).unwrap_or_default()
    }
}
impl Device {
    #[cfg(feature = "vulkan")]
    pub fn set_strategy(&self, strategy: Option<Strategy>) -> Result<()> {
        let policy = self
            .0
            .policy
            .as_ref()
            .ok_or("strategy overrides require Vulkan")?;
        if let Some(value) = strategy {
            value.validate(&policy.limits)?;
        }
        *policy
            .fixed
            .write()
            .map_err(|_| "unavailable launch policy")? = strategy;
        Ok(())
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
            let s = policy.choose(kernel, n);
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
