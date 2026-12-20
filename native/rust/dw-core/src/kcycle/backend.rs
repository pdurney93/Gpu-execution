// SPDX-License-Identifier: AGPL-3.0-only
//! Interface for offloading batches between independent host residual checks.
//! The numerical problem contains no model, material or file-format types.
use super::{Cycle, CycleKind, Result};

/// Row-major symmetric five-point stencil. Each undirected face is stored
/// once, with positive weights to be subtracted from the diagonal product.
/// Exterior face weights are zero. Non-free rows keep their initial value.
#[derive(Clone, Copy)]
pub struct Stencil<'a> {
    pub width: usize,
    pub east: &'a [f64],
    pub south: &'a [f64],
    pub diagonal: &'a [f64],
    pub free: &'a [bool],
}

/// A frozen linear system, finest grid first. Dimensions halve, rounding up.
/// Coarser levels solve homogeneous corrections. The host supplies all
/// operator coefficients, including any storage and boundary contributions.
pub struct System<'a> {
    pub levels: Vec<Stencil<'a>>,
    pub initial: &'a [f64],
    pub rhs: &'a [f64],
    pub before: &'a [f64],
    pub after: &'a [f64],
    pub coarse_iterations: usize,
    pub kind: CycleKind,
    pub fcg: bool,
}

/// A backend may retain buffers and Krylov directions across batches.
/// Every begin must discard previous directions and reload the operator.
/// Errors abort the solve, including failures during readback.
pub trait CycleBackend {
    fn begin(&mut self, system: System<'_>) -> Result<()>;
    fn advance(&mut self, count: usize, output: &mut [f64]) -> Result<()>;
}

impl Cycle {
    pub(super) fn system(&self, fcg: bool) -> System<'_> {
        System {
            levels: self
                .levels
                .iter()
                .map(|l| Stencil {
                    width: l.a.width,
                    east: &l.a.east,
                    south: &l.a.south,
                    diagonal: &l.a.diag,
                    free: &l.a.free,
                })
                .collect(),
            initial: &self.levels[0].x,
            rhs: &self.levels[0].rhs,
            before: &self.sweeps.before,
            after: &self.sweeps.after,
            coarse_iterations: self.sweeps.iterations,
            kind: self.sweeps.kind,
            fcg,
        }
    }
}
