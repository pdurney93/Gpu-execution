// SPDX-License-Identifier: AGPL-3.0-only
//! Native steady and transient 2D confined and water table solves on a square finite-volume mesh.
//! All arrays are row-major. Outside and inactive faces are impermeable.
pub mod newton;
use super::{backend::CycleBackend, each, fcg::Krylov, Cycle, CycleKind, Field, Grid, Result};

pub struct Model {
    pub shape: [usize; 2],
    pub dx: f64,
    pub active: Vec<i32>,
    pub fixed: Vec<i32>,
    pub values: Field,
    pub conductivity: Field,
    pub bottom: Field,
    pub top: Field,
    pub recharge: Field,
    pub initial_head: Field,
}

/// Head-dependent general-head boundaries. Conductance equals local
/// transmissivity times a nonnegative factor. Zero disables the cell.
pub struct GeneralHead {
    pub stage: Field,
    pub factor: Field,
}

/// Optional per-solve terms. The steady and transient convenience methods
/// remain available for models without general-head boundaries.
#[derive(Clone, Copy, Default)]
pub struct Conditions<'a> {
    pub storage: Option<Storage>,
    pub ghb: Option<&'a GeneralHead>,
}

/// Linear cell exchange in volume per unit time. A free row receives
/// conductance * (stage - head), independent of aquifer transmissivity.
/// A caller can combine multiple terms on a row by summing conductance
/// and taking the conductance-weighted stage.
#[derive(Clone, Copy)]
pub struct Exchange<'a> {
    pub conductance: &'a [f64],
    pub stage: &'a [f64],
}

#[derive(Clone, Copy, Default)]
struct Forcing<'a> {
    conditions: Conditions<'a>,
    exchange: Option<Exchange<'a>>,
}

/// One backward Euler step. Specific storage is per unit thickness.
#[derive(Clone, Copy, Debug)]
pub struct Storage {
    pub dt: f64,
    pub sy: f64,
    pub ss: f64,
}

impl Storage {
    // Exact integral of Sy * 1{bottom < h < top} + Ss * saturated_thickness.
    // Split the path at the two contacts to avoid cancellation in Phi(h)-Phi(old).
    fn change(self, h: f64, old: f64, bottom: f64, top: f64, confined: bool) -> (f64, f64) {
        if confined {
            return (0., self.ss * (top - bottom) * (h - old));
        }
        let a = old.clamp(bottom, top);
        let b = h.clamp(bottom, top);
        let ds = b - a;
        let partial = 0.5 * ((b - bottom) + (a - bottom)) * ds;
        let full = (top - bottom) * (h.max(top) - old.max(top));
        (self.sy * ds, self.ss * (partial + full))
    }

    fn coefficient(
        self,
        h: f64,
        old: f64,
        bottom: f64,
        top: f64,
        recharge: f64,
        confined: bool,
    ) -> f64 {
        if confined {
            return self.ss * (top - bottom);
        }
        if h == old {
            // At a contact use the one-sided derivative only for a forcing
            // directed into the storage interval. A flat, unforced plateau
            // must not masquerade as an anchor in a closed component.
            let inward = (h == bottom && recharge > 0.) || (h == top && recharge < 0.);
            let yield_term = if (bottom < h && h < top) || inward {
                self.sy
            } else {
                0.
            };
            return yield_term + self.ss * (h.clamp(bottom, top) - bottom);
        }
        let (sy, ss) = self.change(h, old, bottom, top, false);
        (sy + ss) / (h - old)
    }
}

#[derive(Clone, Debug)]
pub struct Controls {
    /// Fixed saturated thickness and elastic storage only. No head clipping.
    pub confined: bool,
    pub kind: CycleKind,
    /// Use each cycle as a flexible conjugate-gradient preconditioner.
    pub fcg: bool,
    pub max_levels: usize,
    pub min_coarse_cells: usize,
    pub max_cycles: usize,
    pub max_outer_iterations: usize,
    /// Begin Picard at the supplied head, without a separate linear predictor.
    /// Useful when a transient retry budget must cover every Picard update.
    pub warm_start_picard: bool,
    pub check_every_no: usize,
    /// Use weighted Jacobi with omega instead of the Chebyshev sequence.
    pub jacobi: bool,
    pub nu_pre: usize,
    pub nu_post: usize,
    pub nu_coarse: usize,
    pub rel_tol: f64,
    pub abs_tol_min: f64,
    pub dh_rms_tol: f64,
    pub inner_forcing_eta: f64,
    pub inner_head_residual_tol_min: f64,
    pub inner_head_residual_tol_max: f64,
    pub hclose: f64,
    /// Absolute flow closure in volume per time, and dimensionless relative closure.
    pub flow_atol: f64,
    pub flow_rtol: f64,
    pub omega: f64,
    pub omega_min: f64,
    pub omega_max: f64,
    pub max_head_change_per_outer_iteration: f64,
    pub min_saturated_thickness: f64,
    pub chebyshev_enabled: bool,
    pub chebyshev_order: usize,
    pub chebyshev_rejection_factor: f64,
    pub chebyshev_reset_factor: f64,
    pub cheby_lambda_min: f64,
    pub cheby_lambda_max: f64,
}

impl Default for Controls {
    fn default() -> Self {
        let mut controls = Self::input_defaults();
        controls.use_cpu_v_fcg();
        controls
    }
}

impl Controls {
    /// Match the confined API. One linear solve must pass the physical
    /// checks without relying on further nonlinear iterations for refinement.
    pub fn confined() -> Self {
        Self {
            confined: true,
            rel_tol: 1e-11,
            abs_tol_min: 1e-9,
            dh_rms_tol: 1e-7,
            ..Self::default()
        }
    }

    /// Untuned controls for explicit input-driven V, K and K-FCG profiles.
    pub fn input_defaults() -> Self {
        Self {
            confined: false,
            kind: CycleKind::V,
            fcg: false,
            max_levels: 5,
            min_coarse_cells: 500,
            max_cycles: 80,
            max_outer_iterations: 60,
            warm_start_picard: false,
            check_every_no: 5,
            jacobi: false,
            nu_pre: 2,
            nu_post: 2,
            nu_coarse: 30,
            rel_tol: 5e-7,
            abs_tol_min: 5e-7,
            dh_rms_tol: 1e-4,
            inner_forcing_eta: 0.1,
            inner_head_residual_tol_min: 1e-4,
            inner_head_residual_tol_max: 1e-2,
            hclose: 1e-4,
            flow_atol: 1e-8,
            flow_rtol: 1e-6,
            omega: 0.7,
            omega_min: 0.1,
            omega_max: 0.9,
            max_head_change_per_outer_iteration: 10.,
            min_saturated_thickness: 0.1,
            chebyshev_enabled: true,
            chebyshev_order: 3,
            chebyshev_rejection_factor: 1.2,
            chebyshev_reset_factor: 1.2,
            cheby_lambda_min: 0.1,
            cheby_lambda_max: 2.,
        }
    }
}

#[derive(Debug)]
pub struct Balance {
    /// Gross free-cell fluxes from prescribed heads, recharge and storage, in volume/time.
    pub inflow: f64,
    pub outflow: f64,
    /// Positive rates correspond to water entering storage.
    pub sy_rate: f64,
    /// Net rate entering free cells from general-head boundaries.
    pub ghb_rate: f64,
    pub ss_rate: f64,
    pub residual_rms: f64,
    pub max_head_residual: f64,
    pub max_cell_residual: f64,
    /// Ratios of absolute error to permitted error. All must be at most one.
    pub max_cell_ratio: f64,
    pub max_component_ratio: f64,
    pub budget_ratio: f64,
}

// Independent totals can exceed the residual by many orders of magnitude.
// Compensate each gross sum before computing the net water balance.
#[derive(Default)]
struct Total {
    sum: f64,
    correction: f64,
}
impl Total {
    fn add(&mut self, value: f64) {
        let y = value - self.correction;
        let t = self.sum + y;
        self.correction = (t - self.sum) - y;
        self.sum = t;
    }
}

#[derive(Default)]
struct Ledger {
    incoming: Total,
    outgoing: Total,
}
impl Ledger {
    fn book(&mut self, q: f64) {
        if q > 0. {
            self.incoming.add(q);
        } else {
            self.outgoing.add(-q);
        }
    }
    fn ratio(&self, c: &Controls) -> Result<f64> {
        let (a, b) = (self.incoming.sum, self.outgoing.sum);
        let ratio = (a - b).abs() / (c.flow_atol + c.flow_rtol * (0.5 * a + 0.5 * b));
        ensure!(ratio.is_finite(), "invalid component budget");
        Ok(ratio)
    }
}

struct Components {
    free: usize,
    id: Vec<usize>,
    prescribed: Vec<bool>,
}

/// The same reserved dry and inactive marker range as the layered backend.
pub fn valid_head(h: f64) -> bool {
    h.is_finite() && h.abs() < 1e20
}

pub struct Solution {
    pub head: Field,
    pub balance: Balance,
    pub outer_iterations: usize,
    pub cycles: usize,
    pub band_solves: usize,
    pub max_change: f64,
}

// All levels and scratch arrays belong to one nonlinear solve. Fixed
// masks and a fixed hierarchy make the buffers safe to reuse across steps
// of the Picard iteration. A new model or period gets a fresh workspace.
struct Workspace {
    accel: Krylov,
    cycle: Cycle,
    grids: Vec<Grid>,
    checked: Field,
    free: usize,
}
impl Workspace {
    fn new(c: &Controls, free: usize) -> Self {
        let smooth = |m| {
            if c.jacobi {
                return vec![c.omega as f32; m];
            }
            weights(m, c.cheby_lambda_min, c.cheby_lambda_max)
                .iter()
                .map(|v| *v as f32)
                .collect()
        };
        let mut cycle = Cycle::new(smooth(c.nu_pre), smooth(c.nu_post), c.nu_coarse);
        cycle.sweeps.kind = c.kind;
        if c.fcg {
            cycle.sweeps.after.reverse();
        }
        Self {
            cycle,
            grids: Vec::new(),
            accel: Krylov::default(),
            checked: Vec::new(),
            free,
        }
    }
    fn recycle(&mut self, head: Field) {
        if let Some(level) = self.cycle.levels.first_mut() {
            level.x = head;
        }
    }
}

impl Workspace {
    fn refresh(&mut self, h: &[f64], rhs: &[f64], c: &Controls) -> Result<()> {
        let cycle = &mut self.cycle;
        let grids = &mut self.grids;
        let is_new = cycle.levels.is_empty();
        if is_new {
            while grids.len() < c.max_levels {
                let fine = grids.last().unwrap();
                let [ny, nx] = fine.shape.map(|d| d.div_ceil(2));
                if nx.min(ny) < 4 || nx * ny < c.min_coarse_cells {
                    break;
                }
                grids.push(fine.coarsen([ny, nx]));
            }
            let mut state = Some((h.to_vec(), rhs.to_vec()));
            for grid in grids.iter_mut() {
                cycle.push_level(grid, state.take())?;
            }
        } else {
            for level in 1..grids.len() {
                let (fine, coarse) = grids.split_at_mut(level);
                fine[level - 1].update_coarse(&mut coarse[0]);
            }
            for (level, grid) in cycle.levels.iter_mut().zip(grids.iter()) {
                level.a.assemble(grid);
            }
            let fine = &mut cycle.levels[0];
            fine.x.clone_from_slice(h);
            if grids[0].storage.is_some() {
                fine.rhs.copy_from_slice(rhs);
            }
        }
        Ok(())
    }

    fn iterate(
        &mut self,
        h: &[f64],
        c: &Controls,
        limit: usize,
        backend: &mut Option<&mut dyn CycleBackend>,
    ) -> Result<(Inner, bool, f64, f64)> {
        let Self {
            cycle,
            accel,
            checked,
            free,
            ..
        } = self;
        let free = *free;
        for level in &mut cycle.levels {
            let a = &mut level.a;
            each(&mut a.inv, |i, v| {
                *v = if a.free[i] && a.diag[i] > 0. {
                    1. / a.diag[i]
                } else {
                    1.
                };
            });
        }
        let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / free as f64).sqrt();
        let fine = &mut cycle.levels[0];
        fine.residual();
        let initial = rms(&fine.tmp);
        ensure!(initial.is_finite(), "non-finite initial residual");
        let mut abs = c.abs_tol_min;
        if initial > 0. && initial <= abs {
            abs /= fine.a.inv.iter().copied().fold(1., f64::max);
        }
        let tol = abs.max(initial * c.rel_tol);
        if let Some(device) = backend {
            device.begin(cycle.system(c.fcg))?;
        } else {
            accel.restart();
        }
        let mut count = 0;
        checked.resize(h.len(), 0.);
        checked.copy_from_slice(h);
        loop {
            let batch = c.check_every_no.min(limit - count);
            if let Some(device) = backend {
                let f = &mut cycle.levels[0];
                device.advance(batch, &mut f.x)?;
                ensure!(
                    f.x.iter()
                        .enumerate()
                        .all(|(i, &x)| x.is_finite() && (f.a.free[i] || x == h[i])),
                    "invalid backend result or changed boundary"
                );
            } else if c.fcg {
                accel.advance(cycle, batch)?;
            } else {
                cycle.advance(batch)?;
            }
            count += batch;
            let f = &mut cycle.levels[0];
            f.residual();
            let norm = rms(&f.tmp);
            ensure!(norm.is_finite(), "non-finite linear residual");
            // Dev requires both head change gates on a successful
            // residual check, including the confined startup solve.
            let converged = norm <= tol && {
                let mut peak = 0_f64;
                let mut sum = 0.;
                for (&x, &old) in f.x.iter().zip(checked.iter()) {
                    let change = x - old;
                    peak = peak.max(change.abs());
                    sum += change * change;
                }
                peak <= 5. * c.dh_rms_tol && (sum / free as f64).sqrt() <= c.dh_rms_tol
            };
            if converged || count == limit {
                let mut usable = converged;
                if !converged {
                    let (mut dh2, mut err2, mut delta2, mut peak) = (0., 0., 0., 0_f64);
                    for i in 0..h.len() {
                        if f.a.free[i] {
                            dh2 += (f.x[i] - checked[i]).powi(2);
                            err2 += (f.tmp[i] * f.a.inv[i]).powi(2);
                            let delta = f.x[i] - h[i];
                            peak = peak.max(delta.abs());
                            delta2 += delta * delta;
                        }
                    }
                    let scale = (delta2 / free as f64).sqrt().max(0.1 * peak);
                    let eta = (c.inner_forcing_eta * scale)
                        .clamp(c.inner_head_residual_tol_min, c.inner_head_residual_tol_max);
                    usable = (dh2 / free as f64).sqrt() <= c.dh_rms_tol
                        || (err2 / free as f64).sqrt() <= eta;
                }
                return Ok((
                    Inner {
                        head: std::mem::take(&mut f.x),
                        cycles: count,
                        usable,
                    },
                    converged,
                    norm,
                    tol,
                ));
            }
            checked.copy_from_slice(&f.x);
        }
    }
}

/// Reuse the native hierarchy within a confined solve or Picard step.
/// The host supplies fresh transmissivity and heads on each call and
/// retains responsibility for the nonlinear acceptance and water ledger.
pub struct FrozenVfcg {
    work: Workspace,
    settings: Controls,
    rhs: Field,
}

pub struct FrozenResult {
    pub head: Field,
    pub cycles: usize,
    pub levels: usize,
    pub converged: bool,
    pub residual: f64,
    pub tolerance: f64,
    pub head_residual: f64,
    pub rms_change: f64,
    pub max_change: f64,
}

impl FrozenVfcg {
    pub fn new(
        shape: [usize; 2],
        active: Vec<i32>,
        fixed: Vec<i32>,
        rhs: Field,
        settings: Controls,
    ) -> Result<Self> {
        settings.validate()?;
        let n = rhs.len();
        ensure!(
            shape[0].checked_mul(shape[1]) == Some(n)
                && shape[0].min(shape[1]) > 6
                && active.len() == n
                && fixed.len() == n
                && active.iter().chain(&fixed).all(|&m| m == 0 || m == 1)
                && rhs.iter().all(|r| r.is_finite()),
            "invalid frozen grid"
        );
        ensure!(
            settings.kind == CycleKind::V && settings.fcg,
            "expected V-FCG controls"
        );
        let free = (0..n).filter(|&i| active[i] != 0 && fixed[i] == 0).count();
        ensure!(free > 0, "no free cells");
        let mut work = Workspace::new(&settings, free);
        work.grids
            .push(Grid::steady(shape, vec![0.; n], active, fixed, vec![0.; n]));
        Ok(Self {
            work,
            settings,
            rhs,
        })
    }

    pub fn solve(
        &mut self,
        transmissivity: Field,
        head: Field,
        limit: usize,
    ) -> Result<FrozenResult> {
        self.solve_with_storage(transmissivity, head, limit, None)
    }

    /// Supply the integrated storage diagonal and full effective RHS at
    /// every linearisation. Keep the topology when the time term changes.
    pub fn solve_with_storage(
        &mut self,
        transmissivity: Field,
        head: Field,
        limit: usize,
        storage: Option<(Field, Field)>,
    ) -> Result<FrozenResult> {
        let n = self.rhs.len();
        let grid = &mut self.work.grids[0];
        ensure!(
            head.len() == n
                && transmissivity.len() == n
                && limit > 0
                && (0..n).all(|i| valid_head(head[i])
                    && transmissivity[i].is_finite()
                    && (grid.active[i] == 0 || transmissivity[i] > 0.)),
            "invalid frozen operator"
        );
        let (diagonal, rhs) = match storage {
            Some((diagonal, rhs)) => {
                ensure!(
                    diagonal.len() == n
                        && rhs.len() == n
                        && rhs.iter().all(|r| r.is_finite())
                        && diagonal.iter().enumerate().all(|(i, &d)| d.is_finite()
                            && d >= 0.
                            && (d == 0. || (grid.active[i] != 0 && grid.fixed[i] == 0))),
                    "invalid frozen storage or right-hand side"
                );
                (Some(diagonal), Some(rhs))
            }
            None => (None, None),
        };
        let changed_mode = grid.storage.is_some() != diagonal.is_some();
        grid.transmissivity = transmissivity;
        grid.storage = diagonal;
        if changed_mode && !self.work.cycle.levels.is_empty() {
            // The operators own the grid's inverse and prescribed buffers.
            // Refresh their coefficients in place, resizing just the storage
            // hierarchy. Steady refresh normally leaves the source untouched.
            for coarse in &mut self.work.grids[1..] {
                coarse.storage = rhs.as_ref().map(|_| vec![0.; coarse.active.len()]);
            }
            if rhs.is_none() {
                self.work.cycle.levels[0].rhs.copy_from_slice(&self.rhs);
            }
        }
        self.work
            .refresh(&head, rhs.as_ref().unwrap_or(&self.rhs), &self.settings)?;
        let (inner, converged, residual, tolerance) =
            self.work.iterate(&head, &self.settings, limit, &mut None)?;
        let fine = &self.work.cycle.levels[0];
        let (mut dh2, mut e2, mut peak) = (0., 0., 0_f64);
        for i in 0..n {
            if fine.a.free[i] {
                let dh = inner.head[i] - self.work.checked[i];
                peak = peak.max(dh.abs());
                dh2 += dh * dh;
                e2 += (fine.tmp[i] * fine.a.inv[i]).powi(2);
            }
        }
        self.work.recycle(head);
        let free = self.work.free as f64;
        Ok(FrozenResult {
            head: inner.head,
            cycles: inner.cycles,
            levels: self.work.grids.len(),
            converged,
            residual,
            tolerance,
            head_residual: (e2 / free).sqrt(),
            rms_change: (dh2 / free).sqrt(),
            max_change: peak,
        })
    }
}

struct Inner {
    head: Field,
    cycles: usize,
    usable: bool,
}

fn weights(order: usize, lo: f64, hi: f64) -> Field {
    (0..order)
        .map(|i| {
            let angle = std::f64::consts::PI * (2 * i + 1) as f64 / (2 * order) as f64;
            1. / (0.5 * (hi + lo) - 0.5 * (hi - lo) * angle.cos())
        })
        .collect()
}

impl Controls {
    /// Release CPU profile. Leave all acceptance thresholds unchanged.
    pub fn use_cpu_v(&mut self, transient: bool) {
        self.fcg = false;
        self.kind = CycleKind::V;
        self.max_levels = 6;
        self.min_coarse_cells = 64;
        self.nu_pre = 2;
        self.nu_post = if transient { 2 } else { 3 };
        self.nu_coarse = 30;
        self.check_every_no = 2;
        self.jacobi = false;
        self.cheby_lambda_min = 0.1;
        self.cheby_lambda_max = 2.;
        self.omega = 1.;
        self.omega_max = 1.;
    }

    /// Two mirrored sweeps on either side of the coarse correction.
    pub fn use_cpu_v_fcg(&mut self) {
        self.use_cpu_v(true);
        self.fcg = true;
    }

    /// Check tolerances and iteration limits before solving or applying constraints.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_levels > 0
                && self.max_cycles > 0
                && self.max_outer_iterations > 0
                && self.check_every_no > 0
                && self.nu_coarse > 0
                && (1..=64).contains(&self.nu_pre)
                && (1..=64).contains(&self.nu_post)
                && (1..=64).contains(&self.chebyshev_order),
            "invalid iteration controls"
        );
        ensure!(
            [
                self.abs_tol_min,
                self.dh_rms_tol,
                self.inner_forcing_eta,
                self.inner_head_residual_tol_min,
                self.inner_head_residual_tol_max,
                self.hclose,
                self.flow_atol,
                self.omega,
                self.omega_min,
                self.omega_max,
                self.max_head_change_per_outer_iteration,
                self.min_saturated_thickness,
                self.chebyshev_rejection_factor,
                self.chebyshev_reset_factor,
                self.cheby_lambda_min,
                self.cheby_lambda_max
            ]
            .iter()
            .all(|&v| v.is_finite() && v > 0.)
                && (0.0..1.).contains(&self.rel_tol)
                && (0.0..1.).contains(&self.flow_rtol)
                && self.omega_min <= self.omega
                && self.omega <= self.omega_max
                && self.omega_max <= 1.
                && self.inner_head_residual_tol_min <= self.inner_head_residual_tol_max
                && self.cheby_lambda_min < self.cheby_lambda_max,
            "invalid convergence or relaxation controls"
        );
        Ok(())
    }
}

fn neighbours(i: usize, w: usize, n: usize) -> impl Iterator<Item = usize> {
    [
        (i % w != w - 1).then_some(i + 1),
        (!i.is_multiple_of(w)).then(|| i - 1),
        (i >= w).then(|| i - w),
        (i < n - w).then_some(i + w),
    ]
    .into_iter()
    .flatten()
}

impl Balance {
    fn accepted(&self, c: &Controls) -> bool {
        self.max_head_residual <= c.hclose.min(1e-6)
            && self.max_cell_ratio <= 1.
            && self.max_component_ratio <= 1.
            && self.budget_ratio <= 1.
    }
}

impl Model {
    // Each connected component needs a prescribed head or positive
    // storage at the previous state. Storage anchors closed basins.
    fn validate(&self, c: &Controls, forcing: Forcing<'_>) -> Result<Components> {
        let Conditions { storage, ghb } = forcing.conditions;
        let exchange = forcing.exchange;
        c.validate()?;
        if let Some(storage) = forcing.conditions.storage {
            ensure!(
                storage.dt.is_finite()
                    && storage.dt > 0.
                    && (0.0..=1.).contains(&storage.sy)
                    && (!c.confined || storage.sy == 0.)
                    && storage.ss.is_finite()
                    && storage.ss >= 0.,
                "invalid storage or step length"
            );
        }
        let [height, w] = self.shape;
        let n = height.checked_mul(w).ok_or("mesh dimensions overflow")?;
        ensure!(
            n > 0
                && self.dx > 0.
                && (self.dx * self.dx).is_finite()
                && self.active.len() == n
                && self.fixed.len() == n
                && [
                    &self.values,
                    &self.conductivity,
                    &self.bottom,
                    &self.top,
                    &self.recharge,
                    &self.initial_head
                ]
                .iter()
                .all(|v| v.len() == n),
            "invalid geometry or field dimensions"
        );
        if let Some(b) = exchange {
            ensure!(
                b.stage.len() == n && b.conductance.len() == n,
                "invalid exchange dimensions"
            );
            for (i, &d) in b.conductance.iter().enumerate() {
                ensure!(
                    d.is_finite()
                        && d >= 0.
                        && valid_head(b.stage[i])
                        && (d * b.stage[i]).is_finite()
                        && (d == 0. || (self.active[i] == 1 && self.fixed[i] == 0)),
                    "invalid exchange at cell {i}"
                );
            }
        }
        if let Some(b) = ghb {
            ensure!(
                b.stage.len() == n && b.factor.len() == n,
                "invalid general-head dimensions"
            );
            for (i, &factor) in b.factor.iter().enumerate() {
                ensure!(
                    factor.is_finite() && factor >= 0.,
                    "invalid general-head factor"
                );
                if factor > 0. {
                    ensure!(
                        self.active[i] == 1 && self.fixed[i] == 0 && valid_head(b.stage[i]),
                        "general-head boundary requires a free cell and valid stage"
                    );
                    let conductance =
                        self.conductivity[i] * (self.top[i] - self.bottom[i]) * factor;
                    ensure!(
                        conductance.is_finite()
                            && conductance > 0.
                            && (conductance * b.stage[i]).is_finite(),
                        "invalid general-head conductance"
                    );
                }
            }
        }
        let mut free = 0;
        for i in 0..n {
            ensure!(
                matches!(self.active[i], 0 | 1)
                    && matches!(self.fixed[i], 0 | 1)
                    && self.active[i] >= self.fixed[i],
                "invalid boundary or active mask"
            );
            if self.active[i] == 0 {
                continue;
            }
            let thick = self.top[i] - self.bottom[i];
            ensure!(
                self.conductivity[i] > 0.
                    && thick > 0.
                    && (c.confined || thick >= c.min_saturated_thickness)
                    && (self.conductivity[i] * thick).is_finite()
                    && (self.recharge[i] * self.dx * self.dx).is_finite()
                    && valid_head(self.initial_head[i]),
                "invalid active cell"
            );
            if self.fixed[i] != 0 {
                ensure!(valid_head(self.values[i]), "invalid prescribed head");
            } else {
                free += 1;
            }
        }
        ensure!(free > 0, "no free cells");
        // Only unknowns connect equations. Two regions separated by fixed
        // heads need separate budgets even if they share a prescribed cell.
        let mut id = vec![usize::MAX; n];
        let mut prescribed = Vec::new();
        let mut stack = Vec::new();
        for start in 0..n {
            if self.active[start] == 0 || self.fixed[start] != 0 || id[start] != usize::MAX {
                continue;
            }
            let label = prescribed.len();
            let (mut fixed, mut stored) = (false, false);
            id[start] = label;
            stack.push(start);
            while let Some(i) = stack.pop() {
                fixed |= ghb.is_some_and(|b| b.factor[i] > 0.)
                    || exchange.is_some_and(|b| b.conductance[i] > 0.);
                if let Some(sto) = storage {
                    let h = self.initial_head[i];
                    stored |= sto.coefficient(
                        h,
                        h,
                        self.bottom[i],
                        self.top[i],
                        self.recharge[i],
                        c.confined,
                    ) > 0.
                        || (sto.sy > 0.
                            && ((h < self.bottom[i] && self.recharge[i] > 0.)
                                || (h > self.top[i] && self.recharge[i] < 0.)));
                }
                for j in neighbours(i, w, n) {
                    if self.active[j] == 0 {
                        continue;
                    }
                    if self.fixed[j] != 0 {
                        fixed = true;
                    } else if id[j] == usize::MAX {
                        id[j] = label;
                        stack.push(j);
                    }
                }
            }
            ensure!(fixed || stored, "unanchored active component");
            prescribed.push(fixed);
        }
        Ok(Components {
            free,
            id,
            prescribed,
        })
    }

    fn transmissivity(&self, h: &[f64], c: &Controls) -> Field {
        let mut t = vec![0.; h.len()];
        self.fill_transmissivity(h, c, &mut t);
        t
    }

    fn fill_transmissivity(&self, h: &[f64], c: &Controls, t: &mut [f64]) {
        each(t, |i, v| {
            if self.active[i] != 0 {
                let thickness = self.top[i] - self.bottom[i];
                let sat = if c.confined {
                    thickness
                } else {
                    (h[i] - self.bottom[i]).clamp(c.min_saturated_thickness, thickness)
                };
                *v = self.conductivity[i] * sat;
            }
        });
    }

    // Reassemble from the accepted nonlinear heads. Sum each face as
    // C * (h_neighbour - h_cell), independently of the matrix-vector kernel.
    fn balance(
        &self,
        h: &[f64],
        c: &Controls,
        components: &Components,
        forcing: Forcing<'_>,
    ) -> Result<Balance> {
        let Conditions { storage, ghb } = forcing.conditions;
        let exchange = forcing.exchange;
        let t = self.transmissivity(h, c);
        let (mut sum, mut max) = (0., 0_f64);
        let (mut max_cell_residual, mut max_cell_ratio) = (0_f64, 0_f64);
        let mut total = Ledger::default();
        let mut ghb_rate = Total::default();
        let mut anchored = components.prescribed.clone();
        let mut ledgers: Vec<_> = anchored.iter().map(|_| Ledger::default()).collect();
        let (mut sy_rate, mut ss_rate) = (Total::default(), Total::default());
        for i in 0..h.len() {
            if self.active[i] == 0 || self.fixed[i] != 0 {
                continue;
            }
            ensure!(valid_head(h[i]), "invalid calculated head");
            let component = components.id[i];
            let mut book = |q| {
                ledgers[component].book(q);
                total.book(q);
            };
            let mut r = self.recharge[i] * self.dx * self.dx;
            let mut gross = r.abs();
            book(r);
            let mut d = 0.;
            if let Some(b) = ghb.filter(|b| b.factor[i] > 0.) {
                let cond = t[i] * b.factor[i];
                let q = cond * (b.stage[i] - h[i]);
                r += q;
                gross += q.abs();
                d += cond;
                book(q);
                ghb_rate.add(q);
            }
            if let Some(b) = exchange {
                let q = b.conductance[i] * (b.stage[i] - h[i]);
                r += q;
                gross += q.abs();
                d += b.conductance[i];
                book(q);
            }
            if let Some(sto) = storage {
                let old = self.initial_head[i];
                let (sy, ss) = sto.change(h[i], old, self.bottom[i], self.top[i], c.confined);
                let scale = self.dx * self.dx / sto.dt;
                sy_rate.add(sy * scale);
                ss_rate.add(ss * scale);
                anchored[component] |= (c.confined || h[i] > self.bottom[i])
                    && (sto.ss > 0. || (sto.sy > 0. && h[i] < self.top[i]));
                r -= (sy + ss) * scale;
                gross += (sy.abs() + ss.abs()) * scale;
                book(-sy * scale);
                book(-ss * scale);
                d += sto.coefficient(
                    h[i],
                    old,
                    self.bottom[i],
                    self.top[i],
                    self.recharge[i],
                    c.confined,
                ) * scale;
            }
            for j in neighbours(i, self.shape[1], h.len()) {
                if self.active[j] == 0 {
                    continue;
                }
                let face = 2. / (1. / t[i] + 1. / t[j]);
                let flux = face * (h[j] - h[i]);
                if self.fixed[j] != 0 {
                    book(flux);
                }
                r += flux;
                gross += flux.abs();
                d += face;
            }
            ensure!(
                d > 0. && d.is_finite() && r.is_finite() && gross.is_finite(),
                "invalid face flux"
            );
            max_cell_residual = max_cell_residual.max(r.abs());
            max_cell_ratio = max_cell_ratio.max(r.abs() / (c.flow_atol + c.flow_rtol * gross));
            sum += r * r;
            max = max.max(r.abs() / d);
        }
        let (inflow, outflow) = (total.incoming.sum, total.outgoing.sum);
        let mut max_component_ratio = 0_f64;
        for (ledger, has_anchor) in ledgers.iter().zip(anchored) {
            let ratio = if has_anchor {
                ledger.ratio(c)?
            } else {
                f64::INFINITY
            };
            max_component_ratio = max_component_ratio.max(ratio);
        }
        ensure!(
            sum.is_finite() && inflow.is_finite() && outflow.is_finite(),
            "invalid budget"
        );
        Ok(Balance {
            inflow,
            outflow,
            sy_rate: sy_rate.sum,
            ghb_rate: ghb_rate.sum,
            ss_rate: ss_rate.sum,
            residual_rms: (sum / components.free as f64).sqrt(),
            max_cell_residual,
            max_cell_ratio,
            max_component_ratio,
            budget_ratio: total.ratio(c)?,
            max_head_residual: max,
        })
    }

    // Fewer than seven rows or columns cannot produce even one 4x4
    // coarse grid. Order across the short axis, then factor the resulting
    // SPD band. Solve for a correction so the RHS uses head differences,
    // not the subtraction of two large diagonal products.
    fn band_step(
        &self,
        h: &[f64],
        rhs: &[f64],
        c: &Controls,
        forcing: Forcing<'_>,
    ) -> Result<Inner> {
        let Conditions { storage, ghb } = forcing.conditions;
        let exchange = forcing.exchange;
        let [ny, nx] = self.shape;
        let width = ny.min(nx);
        let n = h.len();
        let index = |k: usize| if ny < nx { (k % ny) * nx + k / ny } else { k };
        let order = |i: usize| if ny < nx { (i % nx) * ny + i / nx } else { i };
        let t = self.transmissivity(h, c);
        // l[k][d] is L[k,k-d], including the diagonal at d=0.
        let mut l = vec![[0.; 7]; n];
        let mut delta = vec![0.; n];
        for k in 0..n {
            let i = index(k);
            if self.active[i] == 0 || self.fixed[i] != 0 {
                l[k][0] = 1.;
                continue;
            }
            let mut r = rhs[i];
            let mut diagonal = 0.;
            if let Some(sto) = storage {
                let old = self.initial_head[i];
                let (bottom, top) = (self.bottom[i], self.top[i]);
                let (sy, ss) = sto.change(h[i], old, bottom, top, c.confined);
                let scale = self.dx * self.dx / sto.dt;
                r -= (sy + ss) * scale;
                diagonal =
                    scale * sto.coefficient(h[i], old, bottom, top, self.recharge[i], c.confined);
            }
            if let Some(b) = ghb.filter(|b| b.factor[i] > 0.) {
                let cond = t[i] * b.factor[i];
                r += cond * (b.stage[i] - h[i]);
                diagonal += cond;
            }
            if let Some(b) = exchange {
                r += b.conductance[i] * (b.stage[i] - h[i]);
                diagonal += b.conductance[i];
            }
            for j in neighbours(i, nx, n) {
                if self.active[j] == 0 {
                    continue;
                }
                let a = 2. / (1. / t[i] + 1. / t[j]);
                r += a * (h[j] - h[i]);
                diagonal += a;
                let col = order(j);
                if col < k && self.fixed[j] == 0 {
                    l[k][k - col] = -a;
                }
            }
            let start = k.saturating_sub(width);
            for j in start..k {
                let mut v = l[k][k - j];
                for p in start..j {
                    v -= l[k][k - p] * l[j][j - p];
                }
                v /= l[j][0];
                l[k][k - j] = v;
                diagonal -= v * v;
                r -= v * delta[j];
            }
            ensure!(
                diagonal > 0. && diagonal.is_finite(),
                "singular or invalid band operator"
            );
            l[k][0] = diagonal.sqrt();
            delta[k] = r / l[k][0];
        }
        let mut head = h.to_vec();
        for k in (0..n).rev() {
            for j in k + 1..n.min(k + width + 1) {
                delta[k] -= l[j][j - k] * delta[j];
            }
            delta[k] /= l[k][0];
            head[index(k)] += delta[k];
            ensure!(delta[k].is_finite(), "invalid band correction");
        }
        Ok(Inner {
            head,
            cycles: 0,
            usable: true,
        })
    }

    fn linear(
        &self,
        (h, rhs): (&[f64], &[f64]),
        backend: &mut Option<&mut dyn CycleBackend>,
        c: &Controls,
        limit: usize,
        work: &mut Workspace,
        forcing: Forcing<'_>,
    ) -> Result<Inner> {
        let Conditions { storage, ghb } = forcing.conditions;
        let exchange = forcing.exchange;
        if self.shape[0].min(self.shape[1]) <= 6 {
            return self.band_step(h, rhs, c, forcing);
        }
        let grids = &mut work.grids;
        let is_new = grids.is_empty();
        if is_new {
            let mut grid = Grid::steady(
                self.shape,
                vec![0.; h.len()],
                self.active.clone(),
                self.fixed.clone(),
                self.values.clone(),
            );
            if let Some(b) = ghb {
                for (i, &f) in b.factor.iter().enumerate() {
                    grid.ghb[i] = i32::from(f > 0.);
                    grid.factor[i] = f;
                }
            }
            if storage.is_some() || ghb.is_some() || exchange.is_some() {
                grid.storage = Some(vec![0.; h.len()]);
            }
            grids.push(grid);
        }
        let fine = &mut grids[0];
        self.fill_transmissivity(h, c, &mut fine.transmissivity);
        if let Some(sto) = storage {
            let diagonal = fine.storage.as_mut().unwrap();
            each(diagonal, |i, v| {
                if self.active[i] != 0 && self.fixed[i] == 0 {
                    *v = sto.coefficient(
                        h[i],
                        self.initial_head[i],
                        self.bottom[i],
                        self.top[i],
                        self.recharge[i],
                        c.confined,
                    ) * (self.dx * self.dx)
                        / sto.dt;
                }
            });
        }
        if let Some(b) = exchange {
            // Recreate the diagonal on each linearisation. Its storage
            // part has just been refreshed if this is a transient solve.
            let diagonal = fine.storage.as_mut().unwrap();
            if storage.is_none() {
                diagonal.copy_from_slice(b.conductance);
            } else {
                each(diagonal, |i, d| *d += b.conductance[i]);
            }
        }
        work.refresh(h, rhs, c)?;
        if let Some(diagonal) = &work.grids[0].storage {
            each(&mut work.cycle.levels[0].rhs, |i, v| {
                if diagonal[i] != 0. {
                    if let Some(b) = exchange {
                        *v += (diagonal[i] - b.conductance[i]) * self.initial_head[i]
                            + b.conductance[i] * b.stage[i];
                    } else {
                        *v += diagonal[i] * self.initial_head[i];
                    }
                }
                if let Some(b) = ghb.filter(|b| b.factor[i] > 0.) {
                    *v += work.grids[0].transmissivity[i] * b.factor[i] * b.stage[i];
                }
            });
        }
        let (inner, converged, _, _) = work.iterate(h, c, limit, backend)?;
        ensure!(
            !c.confined || converged,
            "confined linear solve did not converge"
        );
        Ok(inner)
    }

    /// Assemble, solve, and independently check the final fluxes. To use
    /// multiple workers call inside `dw_core::worker_pool(n)?.install(...)`.
    pub fn solve(&self, c: &Controls) -> Result<Solution> {
        self.solve_with(c, Conditions::default())
    }

    /// Use initial_head as the accepted previous state. Storage is evaluated
    /// at each Picard iterate, with the same old head for the entire step.
    pub fn solve_step(&self, c: &Controls, storage: Storage) -> Result<Solution> {
        self.solve_with(
            c,
            Conditions {
                storage: Some(storage),
                ghb: None,
            },
        )
    }

    /// Solve a steady or transient problem with optional general-head data.
    pub fn solve_with(&self, c: &Controls, conditions: Conditions<'_>) -> Result<Solution> {
        self.solve_on(c, conditions, None)
    }

    /// Optionally delegate multigrid batches. The host still owns assembly,
    /// nonlinear updates, the narrow-grid band solver and physical checks.
    pub fn solve_on(
        &self,
        c: &Controls,
        conditions: Conditions<'_>,
        backend: Option<&mut dyn CycleBackend>,
    ) -> Result<Solution> {
        self.solve_with_exchange(c, conditions, None, None, backend)
    }

    /// Solve with an extra linear exchange and an optional numerical seed.
    /// Storage always references the accepted `self.initial_head`, even
    /// when an active-set iteration supplies a different starting guess.
    pub fn solve_with_exchange(
        &self,
        c: &Controls,
        conditions: Conditions<'_>,
        exchange: Option<Exchange<'_>>,
        guess: Option<&[f64]>,
        mut backend: Option<&mut dyn CycleBackend>,
    ) -> Result<Solution> {
        let forcing = Forcing {
            conditions,
            exchange,
        };
        let components = self.validate(c, forcing)?;
        let free = components.free;
        let n = self.active.len();
        let mut h = if let Some(seed) = guess {
            ensure!(
                seed.len() == n
                    && seed
                        .iter()
                        .enumerate()
                        .all(|(i, &x)| self.active[i] == 0 || valid_head(x)),
                "invalid initial guess"
            );
            seed.to_vec()
        } else {
            self.initial_head.clone()
        };
        let mut rhs = vec![0.; n];
        for i in 0..n {
            if self.active[i] == 0 {
                h[i] = 0.;
            } else if self.fixed[i] != 0 {
                h[i] = self.values[i];
                rhs[i] = h[i];
            } else {
                rhs[i] = self.recharge[i] * self.dx * self.dx;
            }
        }
        let mut work = Workspace::new(c, free);
        let predictor = c.confined || !c.warm_start_picard;
        let mut cycles = 0;
        if predictor {
            let start = self.linear(
                (&h, &rhs),
                &mut backend,
                c,
                c.max_cycles,
                &mut work,
                forcing,
            )?;
            cycles = start.cycles;
            work.recycle(std::mem::replace(&mut h, start.head));
        }
        if c.confined {
            let balance = self.balance(&h, c, &components, forcing)?;
            ensure!(
                balance.accepted(c),
                "confined solution failed physical acceptance"
            );
            let max_change = h
                .iter()
                .zip(&self.initial_head)
                .enumerate()
                .filter(|(i, _)| self.active[*i] != 0 && self.fixed[*i] == 0)
                .map(|(_, (a, b))| (a - b).abs())
                .fold(0., f64::max);
            return Ok(Solution {
                head: h,
                balance,
                cycles,
                max_change,
                outer_iterations: 0,
                band_solves: usize::from(cycles == 0),
            });
        }
        for i in 0..n {
            if predictor && self.active[i] != 0 && self.fixed[i] == 0 {
                h[i] = h[i].clamp(self.bottom[i] + c.min_saturated_thickness, self.top[i]);
            }
        }
        let weight = weights(c.chebyshev_order, 0.1, 1.);
        let mut prev = vec![0.; n];
        let mut update = vec![0.; n];
        let mut last = f64::INFINITY;
        let mut failure = String::new();
        let mut accepted = 0;
        let mut streak = 0;
        let mut increases = 0;
        let mut omega = c.omega;
        let cap = c.max_head_change_per_outer_iteration;
        for outer in 1..=c.max_outer_iterations {
            let limit = if last > 1. {
                10
            } else if last > 1e-2 {
                25
            } else {
                60
            };
            let inner = self.linear((&h, &rhs), &mut backend, c, limit, &mut work, forcing)?;
            cycles += inner.cycles;
            if inner.usable {
                accepted += 1;
            } else {
                prev.fill(0.);
            }
            let accelerated = c.chebyshev_enabled && accepted >= 2 && inner.usable;
            let mut alpha = omega;
            if accelerated {
                alpha =
                    (omega * weight[(outer - 2) % weight.len()]).clamp(c.omega_min, c.omega_max);
            }
            let (change, clipped) = loop {
                let beta = 0.2 * (alpha - omega).max(0.);
                let mut max = 0_f64;
                let mut clipped = false;
                for i in 0..n {
                    let v = alpha * (inner.head[i] - h[i]) + beta * prev[i];
                    ensure!(v.is_finite(), "non-finite nonlinear update");
                    update[i] = v.clamp(-cap, cap);
                    clipped |= v != update[i];
                    max = max.max(((h[i] + update[i]) - h[i]).abs());
                }
                if alpha != omega && (clipped || max > c.chebyshev_rejection_factor * last) {
                    alpha = omega;
                    continue;
                }
                break (max, clipped);
            };
            work.recycle(inner.head);
            if change > c.chebyshev_rejection_factor * last {
                omega = c.omega_min.max(0.5 * omega);
                streak = 0;
            } else {
                streak += 1;
                if streak >= 3 {
                    omega = c.omega_max.min(1.1 * omega);
                    streak = 0;
                }
            }
            each(&mut h, |i, v| *v += update[i]);
            std::mem::swap(&mut prev, &mut update);
            if change > last {
                increases += 1;
            } else {
                increases = 0;
            }
            if change > c.chebyshev_reset_factor * last || increases > 2 {
                prev.fill(0.);
                increases = 0;
            } else if clipped {
                prev.fill(0.);
            }
            last = change;
            if change < c.hclose && inner.usable {
                let balance = self.balance(&h, c, &components, forcing)?;
                if balance.accepted(c) {
                    return Ok(Solution {
                        head: h,
                        balance,
                        outer_iterations: outer,
                        cycles,
                        band_solves: if cycles == 0 {
                            outer + usize::from(predictor)
                        } else {
                            0
                        },
                        max_change: change,
                    });
                }
                failure = format!(", last checked head residual {:e}, flow closure ratios (cell, component, model) {:e}, {:e}, {:e}",balance.max_head_residual,balance.max_cell_ratio,balance.max_component_ratio,balance.budget_ratio);
            }
        }
        Err(format!(
            "Picard did not converge in {} iterations, last change {last:e}{failure}",
            c.max_outer_iterations
        ))
    }
}

impl Grid {
    fn steady(
        shape: [usize; 2],
        transmissivity: Field,
        active: Vec<i32>,
        fixed: Vec<i32>,
        values: Field,
    ) -> Self {
        let n = transmissivity.len();
        Self {
            shape,
            transmissivity,
            active,
            fixed,
            values,
            ghb: vec![0; n],
            factor: vec![0.; n],
            inverse: vec![1.; n],
            storage: None,
        }
    }

    fn coarsen(&self, shape: [usize; 2]) -> Self {
        let n = shape[0] * shape[1];
        let mut coarse = Self::steady(shape, vec![0.; n], vec![0; n], vec![0; n], vec![0.; n]);
        coarse.storage = self.storage.as_ref().map(|_| vec![0.; n]);
        self.update_coarse(&mut coarse);
        coarse
    }

    fn update_coarse(&self, coarse: &mut Self) {
        let [h, w] = self.shape;
        let [ch, cw] = coarse.shape;
        let (active, fixed, t, storage) = (
            &mut coarse.active,
            &mut coarse.fixed,
            &mut coarse.transmissivity,
            &mut coarse.storage,
        );
        if let Some(s) = storage.as_mut() {
            s.fill(0.);
        }
        for j in 0..ch {
            for k in 0..cw {
                let i = j * cw + k;
                let (mut count, mut valid, mut denom) = (0, 0, 0.);
                for y in 2 * j..h.min(2 * j + 2) {
                    let mut row = 0.;
                    for x in 2 * k..w.min(2 * k + 2) {
                        let f = y * w + x;
                        valid += 1;
                        if self.active[f] != 0 {
                            count += 1;
                            fixed[i] |= self.fixed[f];
                            row += 1. / self.transmissivity[f];
                            // Sum the integrated storage and boundary diagonals.
                            // Coarse levels solve a homogeneous correction, so no
                            // prescribed stage belongs on their right-hand side.
                            if let (Some(s), Some(coarse)) = (&self.storage, storage.as_mut()) {
                                coarse[i] += s[f];
                                if self.ghb[f] != 0 {
                                    coarse[i] += self.transmissivity[f] * self.factor[f];
                                }
                            }
                        }
                    }
                    denom += row;
                }
                if 2 * count >= valid {
                    active[i] = 1;
                    t[i] = f64::from(count) / denom;
                } else {
                    fixed[i] = 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_cannot_hide_a_cell_or_component_error() {
        let mut m = Model {
            shape: [1, 5],
            dx: 1.,
            active: vec![1; 5],
            fixed: vec![1, 0, 1, 0, 1],
            values: vec![5.; 5],
            conductivity: vec![2.; 5],
            bottom: vec![0.; 5],
            top: vec![10.; 5],
            recharge: vec![0., 1., 0., -1., 0.],
            initial_head: vec![5.; 5],
        };
        let c = Controls::default();
        for split in [true, false] {
            m.fixed[2] = i32::from(split);
            let components = m.validate(&c, Forcing::default()).unwrap();
            let b = m
                .balance(&m.initial_head, &c, &components, Forcing::default())
                .unwrap();
            assert_eq!(b.budget_ratio, 0.);
            assert_eq!(b.max_component_ratio > 1., split);
            assert!(b.max_cell_ratio > 1.);
        }
        m.recharge.fill(0.);
        let b = m.solve(&c).unwrap().balance;
        assert_eq!(b.max_cell_ratio, 0.);
        assert_eq!(b.budget_ratio, 0.);
    }

    #[test]
    fn v_transfer_is_adjoint_at_even_and_odd_edges() {
        for shape in [[22, 24], [23, 24], [22, 25], [23, 25]] {
            let [h, w] = shape;
            let n = h * w;
            let mut g = Grid::steady(shape, vec![1.; n], vec![1; n], vec![0; n], vec![0.; n]);
            g.active[7] = 0;
            g.fixed[w + 2] = 1;
            let coarse = g.coarsen([h.div_ceil(2), w.div_ceil(2)]);
            let mut cycle = Cycle::new(vec![0.7], vec![0.7], 4);
            cycle.push(g, Some((vec![0.; n], vec![0.; n]))).unwrap();
            cycle.push(coarse, None).unwrap();
            let (fine, rest) = cycle.levels.split_first_mut().unwrap();
            let coarse = &mut rest[0];
            for (i, r) in fine.tmp.iter_mut().enumerate() {
                if fine.a.free[i] {
                    *r = (13 * i % 17) as f64 - 8.;
                }
            }
            for (i, x) in coarse.x.iter_mut().enumerate() {
                if coarse.a.free[i] {
                    *x = (7 * i % 19) as f64 - 9.;
                }
            }
            fine.restrict_v(coarse);
            fine.correct(coarse, CycleKind::V);
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            assert_eq!(dot(&fine.x, &fine.tmp), dot(&coarse.x, &coarse.rhs));
        }
    }
}
