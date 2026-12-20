// SPDX-License-Identifier: AGPL-3.0-only
//! Experimental FP64 CubeCL multigrid backend.
#![cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]

mod device;
mod kernels;
mod multigrid;
#[cfg(test)]
mod offline;
mod sparse;
mod surface;
#[cfg(feature = "vulkan")]
mod vulkan;
#[cfg(feature = "vulkan")]
pub use vulkan::{vulkan_adapters, VulkanAdapter};

use device::Device;
pub use device::Target;
use dw_core::{
    kcycle::backend::{CycleBackend, System},
    Result,
};
use multigrid::Hierarchy;

/// A session can be reused across solves, grids, timesteps and models.
/// Construction checks device capabilities before allocating model buffers.
pub struct Gpu {
    device: Device,
    hierarchy: Option<Hierarchy>,
    batches: usize,
    systems: usize,
}

impl Gpu {
    pub fn new(target: Target) -> Result<Self> {
        Ok(Self {
            device: Device::open(target)?,
            hierarchy: None,
            batches: 0,
            systems: 0,
        })
    }

    pub fn adapter(&self) -> &str {
        &self.device.client.properties().identity.name
    }

    pub fn driver(&self) -> Option<&str> {
        self.device.driver.as_deref()
    }

    pub fn runtime(&self) -> &str {
        self.device.client.name()
    }

    /// Completed batches, including synchronisation and readback.
    pub fn batches(&self) -> usize {
        self.batches
    }

    /// Number of frozen systems uploaded, including Picard refreshes.
    pub fn systems(&self) -> usize {
        self.systems
    }
}

impl CycleBackend for Gpu {
    fn begin(&mut self, system: System<'_>) -> Result<()> {
        let previous = self.hierarchy.take();
        validate(&system, self.device.max_len)?;
        let client = &self.device.client;
        let mut hierarchy = previous
            .filter(|h| h.matches(&system))
            .unwrap_or_else(|| Hierarchy::new(client, &system));
        hierarchy.load(client, system);
        self.hierarchy = Some(hierarchy);
        self.systems += 1;
        Ok(())
    }

    fn advance(&mut self, count: usize, output: &mut [f64]) -> Result<()> {
        let mut hierarchy = self
            .hierarchy
            .take()
            .ok_or("begin a GPU system before advancing")?;
        hierarchy.advance(&self.device.client, count, output)?;
        self.hierarchy = Some(hierarchy);
        self.batches += 1;
        Ok(())
    }
}

fn validate(system: &System<'_>, max_len: usize) -> Result<()> {
    let n = system.initial.len();
    if n > max_len {
        return Err(format!(
            "grid requires {n} FP64 entries per buffer, adapter limit is {max_len}"
        ));
    }
    if system.levels.is_empty()
        || n == 0
        || system.rhs.len() != n
        || system.levels[0].diagonal.len() != n
        || system.before.is_empty()
        || !(1..=u32::MAX as usize).contains(&system.coarse_iterations)
        || !system
            .initial
            .iter()
            .chain(system.rhs)
            .chain(system.before)
            .chain(system.after)
            .all(|x| x.is_finite())
    {
        return Err("invalid GPU input vectors or sweep settings".into());
    }
    let mut expected = None;
    for (depth, level) in system.levels.iter().enumerate() {
        let w = level.width;
        let n = level.diagonal.len();
        if w == 0
            || n == 0
            || (depth + 1 < system.levels.len() && n == 1)
            || !n.is_multiple_of(w)
            || [level.east.len(), level.south.len(), level.free.len()]
                .iter()
                .any(|&len| len != n)
            || expected.is_some_and(|shape| shape != (n / w, w))
        {
            return Err("invalid multigrid level shape".into());
        }
        expected = Some(((n / w).div_ceil(2), w.div_ceil(2)));
        for i in 0..n {
            let (e, s, d) = (level.east[i], level.south[i], level.diagonal[i]);
            if !e.is_finite()
                || !s.is_finite()
                || !d.is_finite()
                || e < 0.
                || s < 0.
                || d < 0.
                || (e > 0. && (i + 1).is_multiple_of(w))
                || (s > 0. && i >= n - w)
                || (level.free[i]
                    && d == 0.
                    && (e > 0.
                        || s > 0.
                        || (i > 0 && level.east[i - 1] > 0.)
                        || (i >= w && level.south[i - w] > 0.)))
            {
                return Err(format!("invalid stencil at index {i}"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dw_core::kcycle::{backend::Stencil, CycleKind};

    #[test]
    fn reject_unsafe_or_inconsistent_stencils_before_upload() {
        let level = Stencil {
            width: 2,
            east: &[1., 0., 1., 0.],
            south: &[1., 1., 0., 0.],
            diagonal: &[2.; 4],
            free: &[true; 4],
        };
        let mut system = System {
            levels: vec![level],
            initial: &[0.; 4],
            rhs: &[1.; 4],
            before: &[1.],
            after: &[1.],
            kind: CycleKind::V,
            fcg: true,
            coarse_iterations: 1,
        };
        assert!(validate(&system, 4).is_ok());
        assert!(validate(&system, 3).is_err());
        for bad in [
            Stencil { width: 0, ..level },
            Stencil { width: 3, ..level },
            Stencil {
                free: &[true; 3],
                ..level
            },
            Stencil {
                east: &[1.; 4],
                ..level
            },
            Stencil {
                south: &[1.; 4],
                ..level
            },
            Stencil {
                diagonal: &[f64::NAN; 4],
                ..level
            },
            Stencil {
                diagonal: &[0.; 4],
                ..level
            },
        ] {
            system.levels[0] = bad;
            assert!(validate(&system, 4).is_err());
        }
        system.levels = vec![level, level];
        assert!(validate(&system, 4).is_err());
    }
}
