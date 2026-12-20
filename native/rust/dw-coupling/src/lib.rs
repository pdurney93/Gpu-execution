// SPDX-License-Identifier: AGPL-3.0-only
//! FP64 flow and transport across model boundaries, with no runtime bindings.
#![forbid(unsafe_code)]
use dw_core::{sparse::SparseBackend, surface::SurfaceBackend, Result};

pub mod transport;

/// A coupled run can share one accelerator across both types of work.
/// Use dw_core::sparse::Cpu for the Rust reference implementations.
pub trait Backend: SparseBackend + SurfaceBackend {}
impl<T: SparseBackend + SurfaceBackend> Backend for T {}

fn field(values: &[f64], len: usize, name: &str, minimum: f64) -> Result<()> {
    if values.len() != len || values.iter().any(|&x| !x.is_finite() || x < minimum) {
        return Err(format!(
            "invalid {name}, expected {len} finite values >= {minimum}"
        ));
    }
    Ok(())
}

pub mod aquifer;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub rows: usize,
    pub cols: usize,
    pub dx_m: f64,
}

impl Grid {
    pub fn cells(self) -> Result<usize> {
        let n = self.rows.checked_mul(self.cols).ok_or("grid overflow")?;
        let area = self.area();
        if n == 0 || n > i32::MAX as usize / 7 || self.dx_m <= 0. || !area.is_finite() || area == 0.
        {
            return Err("invalid grid size or cell width".into());
        }
        Ok(n)
    }

    pub fn area(self) -> f64 {
        self.dx_m * self.dx_m
    }
}
pub mod catchment;
pub mod exchange;
