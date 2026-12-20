// SPDX-License-Identifier: AGPL-3.0-only
//! Construction from physical arrays in DIS (layer, row, column) order.
//! Rates are signed into the aquifer. Recharge is a depth per unit time.
use crate::{Field, Grid, Model, Result, Stress};

pub type Cell = [usize; 3];
pub type Barrier = (Cell, Cell, f64);

pub struct Layers {
    pub shape: Cell,
    pub dx: Field,
    pub dy: Field,
    pub interfaces: Field,
    pub active: Vec<bool>,
    pub fixed: Vec<bool>,
    pub pass_through: Option<Vec<bool>>,
    pub barriers: Vec<Barrier>,
}

fn index([nz, ny, nx]: Cell, [k, y, x]: Cell) -> Result<usize> {
    ensure!(k < nz && y < ny && x < nx, "cell outside the grid");
    Ok((k * ny + y) * nx + x)
}

impl Layers {
    pub fn grid(self) -> Result<Grid> {
        let [nz, ny, nx] = self.shape;
        let n = nx
            .checked_mul(ny)
            .and_then(|a| a.checked_mul(nz))
            .ok_or("grid overflow")?;
        ensure!(
            n > 0
                && n <= i32::MAX as usize
                && self.active.len() == n
                && self.fixed.len() == n
                && self.dx.len() == nx
                && self.dy.len() == ny
                && self.interfaces.len() == n + nx * ny
                && self.pass_through.as_ref().is_none_or(|v| v.len() == n),
            "invalid layered dimensions"
        );
        let mut status = Vec::with_capacity(n);
        for i in 0..n {
            let active = self.active[i];
            let pass = self.pass_through.as_ref().is_some_and(|p| p[i]);
            ensure!(!self.fixed[i] || active, "fixed cells must be active");
            ensure!(!active || !pass, "pass-through cells cannot be active");
            if !active {
                let mut h = self.interfaces[i] - self.interfaces[i + ny * nx];
                if self.pass_through.is_some() && !(h.is_finite() && h > 0.) {
                    h = 1.;
                }
                let v = self.dx[i % nx] * self.dy[i / nx % ny] * h;
                ensure!(v > 0. && v.is_finite(), "invalid excluded cell volume");
            }
            status.push(if pass {
                -1
            } else {
                i32::from(active) + i32::from(self.fixed[i])
            });
        }
        let mut barriers = Vec::with_capacity(self.barriers.len());
        for (i, j, v) in self.barriers {
            barriers.push((index(self.shape, i)?, index(self.shape, j)?, v));
        }
        Ok(Grid {
            shape: self.shape,
            dx: self.dx,
            dy: self.dy,
            interfaces: self.interfaces,
            status,
            barriers,
        })
    }
}

pub fn conductivity(n: usize, fields: [&[f64]; 3]) -> Result<Field> {
    ensure!(
        fields.iter().all(|f| f.len() == n) && n <= i32::MAX as usize,
        "invalid conductivity dimensions"
    );
    let mut k = Vec::with_capacity(3 * n);
    for i in 0..n {
        k.extend([fields[0][i], fields[1][i], fields[2][i]]);
    }
    Ok(k)
}

#[derive(Clone, Copy)]
pub enum Package {
    Ghb,
    Drn,
    Riv,
}

/// Validated dense fields. An explicit mask selects cells for a scalar
/// conductance, but cannot silently discard non-zero per-cell values.
impl Model {
    pub fn boundary(
        &self,
        kind: Package,
        mut fields: Vec<Field>,
        uniform: bool,
        mask: Option<&[bool]>,
    ) -> Result<Vec<Field>> {
        let n = self.size();
        ensure!(
            fields.len() == (if matches!(kind, Package::Riv) { 3 } else { 2 })
                && mask.is_none_or(|v| v.len() == n),
            "invalid boundary dimensions"
        );
        ensure!(
            !uniform || fields[0].len() == 1,
            "expected scalar conductance"
        );
        for v in &mut fields {
            if v.len() == 1 {
                v.resize(n, v[0]);
            }
            ensure!(v.len() == n, "invalid boundary length");
        }
        for i in 0..n {
            let c = fields[0][i];
            ensure!(
                c >= 0. && fields.iter().all(|v| v[i].is_finite()),
                "invalid boundary value"
            );
            let selected = mask.map_or(c > 0., |v| v[i]);
            if !selected {
                ensure!(uniform || c == 0., "nonzero conductance outside mask");
                for v in &mut fields {
                    v[i] = 0.;
                }
                continue;
            }
            ensure!(
                self.grid.status[i] == 1,
                "boundary requires an active, non-prescribed cell"
            );
            if c > 0. {
                let h = fields[1][i];
                ensure!(
                    fields[1..].iter().all(|v| v[i].abs() < 1e20) && (c * h).is_finite(),
                    "invalid conducting boundary"
                );
                if matches!(kind, Package::Riv) {
                    let b = fields[2][i];
                    ensure!(
                        h >= b && (c * (h - b)).is_finite(),
                        "invalid river stage or bottom"
                    );
                }
            }
        }
        Ok(fields)
    }
    pub fn check_field(&self, name: &str, v: &[f64]) -> Result<()> {
        if name == "recharge" {
            ensure!(v.len() == self.receivers.len(), "invalid recharge shape");
            for (&q, &cell) in v.iter().zip(self.receivers.iter()) {
                ensure!(
                    q.is_finite()
                        && (q == 0. || cell < self.size() && (q * self.area[cell]).is_finite()),
                    "invalid recharge or missing receiver"
                );
            }
            return Ok(());
        }
        ensure!(
            v.len() == self.size() && matches!(name, "initial" | "values" | "source"),
            "invalid cell field"
        );
        for (&x, &s) in v.iter().zip(&self.grid.status) {
            ensure!(
                x.is_finite()
                    && match name {
                        "initial" => s <= 0 || x.abs() < 1e20,
                        "values" => s != 2 || x.abs() < 1e20,
                        _ => s > 0 || x == 0.,
                    },
                format!("invalid {name} field")
            );
        }
        Ok(())
    }
    pub fn from_layers(layers: Layers, fields: [&[f64]; 3], threads: usize) -> Result<Self> {
        let grid = layers.grid()?;
        let k = conductivity(grid.status.len(), fields)?;
        Self::new(grid, k, threads)
    }

    pub fn well_cells(&self, coords: &[i64]) -> Result<Vec<usize>> {
        let (triples, extra) = coords.as_chunks::<3>();
        ensure!(extra.is_empty(), "expected well cell triples");
        triples
            .iter()
            .map(|&c| {
                ensure!(
                    c.iter().all(|&x| x >= 0 && x <= i32::MAX as i64),
                    "invalid well cell"
                );
                let i = index(self.grid.shape, c.map(|x| x as usize))?;
                ensure!(self.grid.status[i] > 0, "inactive well");
                Ok(i)
            })
            .collect()
    }

    /// Use the same map for the RHS and its directional derivative. Gross
    /// rates are accumulated before cancellation, including duplicate wells.
    pub fn forcing(
        &self,
        mut rhs: Field,
        factor: f64,
        depth: &[f64],
        cells: &[usize],
        rates: &[f64],
    ) -> Result<Forcing> {
        let n = self.size();
        ensure!(
            rhs.len() == n
                && factor.is_finite()
                && depth.len() == self.receivers.len()
                && cells.len() == rates.len(),
            "invalid source dimensions or factor"
        );
        let mut gross = Vec::with_capacity(n);
        let mut recharge = vec![0.; n];
        for (i, x) in rhs.iter_mut().enumerate() {
            ensure!(self.grid.status[i] > 0 || *x == 0., "inactive source");
            *x *= factor;
            gross.push(x.abs());
        }
        for (&i, &r) in self.receivers.iter().zip(depth) {
            if r == 0. {
                continue;
            }
            ensure!(i < n, "no recharge receiver");
            let q = r * self.area[i];
            recharge[i] = q;
            rhs[i] += q;
            gross[i] += q.abs();
        }
        for (&i, &q) in cells.iter().zip(rates) {
            ensure!(i < n && self.grid.status[i] > 0, "invalid well location");
            rhs[i] += q;
            gross[i] += q.abs();
        }
        for (g, x) in gross.iter_mut().zip(&rhs) {
            ensure!(g.is_finite() && x.is_finite(), "nonfinite source");
            *g = g.max(x.abs());
        }
        Ok(Forcing {
            source: rhs,
            gross,
            recharge,
        })
    }
    pub fn forcing_transpose(&self, weights: &[f64], cells: &[usize]) -> Result<(Field, Field)> {
        let n = self.size();
        ensure!(
            weights.len() == n
                && weights.iter().all(|x| x.is_finite())
                && cells.iter().all(|&i| i < n && self.grid.status[i] > 0),
            "invalid source pullback"
        );
        let depth: Field = self
            .receivers
            .iter()
            .map(|&i| if i < n { weights[i] * self.area[i] } else { 0. })
            .collect();
        ensure!(
            depth.iter().all(|x| x.is_finite()),
            "nonfinite recharge pullback"
        );
        Ok((depth, cells.iter().map(|&i| weights[i]).collect()))
    }

    /// Reconstruct the integrated aquifer ledger independently of the Newton
    /// residual. Rates are positive into the cell except storage and divergence.
    /// The coupled driver supplies recharge, wells, CHD and streams only.
    pub fn coupled_budget(
        &self,
        mut recharge: Field,
        cells: &[usize],
        wells: &[f64],
    ) -> Result<CellBalance> {
        let a = self.state()?;
        let s = self.step.as_ref().ok_or("missing accepted forcing")?;
        let n = self.size();
        ensure!(
            recharge.len() == n
                && cells.len() == wells.len()
                && s.stresses.is_empty()
                && s.ghb.iter().all(|&c| c == 0.),
            "invalid coupled budget inputs"
        );
        let mut gross: Field = recharge.iter().map(|q| q.abs()).collect();
        for (&i, &q) in cells.iter().zip(wells) {
            ensure!(i < n && self.grid.status[i] == 1, "invalid coupled well");
            recharge[i] += q;
            gross[i] += q.abs();
        }
        ensure!(
            recharge == s.source,
            "coupled forcing differs from accepted source"
        );
        let mut divergence = vec![0.; n];
        // Use the actual endpoint even when a vertical face spans inactive layers.
        for ((i, j, _), &q) in self.faces().zip(&a.flux) {
            divergence[i] += q;
            divergence[j] -= q;
        }
        for reach in &a.route.reaches {
            if let Some(i) = reach.cell {
                recharge[i] -= reach.gain;
                gross[i] += reach.gain.abs();
            }
        }
        let mut chd = vec![0.; n];
        for i in 0..n {
            if self.grid.status[i] == 2 {
                chd[i] = a.residual[i];
            }
            recharge[i] += chd[i] - divergence[i] - a.storage[i];
            gross[i] += chd[i].abs() + divergence[i].abs() + a.storage[i].abs();
        }
        Ok(CellBalance {
            residual: recharge,
            gross,
            chd,
        })
    }

    pub fn exchanges(&self) -> Result<Exchanges> {
        let a = self.state()?;
        let s = self.step.as_ref().ok_or("missing accepted forcing")?;
        let n = self.size();
        let mut e = Exchanges {
            source: s.source.clone(),
            ghb: vec![0.; n],
            residual: vec![0.; n],
            chd: vec![0.; n],
            flux: vec![0.; 3 * n],
        };
        for ((i, _, d), v) in self.faces().zip(&a.flux) {
            e.flux[3 * i + d] = *v;
        }
        for i in 0..n {
            if self.grid.status[i] == 2 {
                e.chd[i] = a.residual[i];
            } else if self.grid.status[i] == 1 {
                e.residual[i] = -a.residual[i];
                e.ghb[i] = s.ghb[i] * (a.head[i] - s.ghb_head[i]);
            }
        }
        Ok(e)
    }
}
pub struct CellBalance {
    pub residual: Field,
    pub gross: Field,
    pub chd: Field,
}
pub struct Forcing {
    pub source: Field,
    pub gross: Field,
    pub recharge: Field,
}
pub struct Exchanges {
    pub source: Field,
    pub ghb: Field,
    pub chd: Field,
    pub residual: Field,
    pub flux: Field,
}

/// Independent Gaussian prior for the log multipliers.
pub struct Prior {
    pub penalty: f64,
    pub gradient: Field,
}
impl Prior {
    pub fn combine(&self, cost: f64, mut gradient: Field) -> Result<(f64, Field)> {
        ensure!(
            self.gradient.len() == gradient.len(),
            "invalid prior dimension"
        );
        for (g, d) in gradient.iter_mut().zip(&self.gradient) {
            *g += d;
        }
        let value = cost + self.penalty;
        ensure!(
            value.is_finite() && gradient.iter().all(|x| x.is_finite()),
            "nonfinite objective"
        );
        Ok((value, gradient))
    }
}
impl Model {
    /// Multiply all three original axes by exp(z). Never compound a previous
    /// trial or replace the baseline on a failed or ordinary K update.
    pub fn update_log_k(&mut self, control: &[f64], weight: &[f64]) -> Result<Prior> {
        let n = self.size();
        ensure!(
            [control, weight]
                .iter()
                .all(|v| v.len() == 1 || v.len() == n),
            "invalid parameter dimensions"
        );
        let mut penalty = 0.;
        let mut gradient = Vec::with_capacity(n);
        let mut k = Vec::with_capacity(3 * n);
        for (i, base) in self.reference_k.as_chunks::<3>().0.iter().enumerate() {
            let z = control[if control.len() == 1 { 0 } else { i }];
            let w = weight[if weight.len() == 1 { 0 } else { i }];
            let factor = z.exp();
            ensure!(
                z.is_finite() && w.is_finite() && w >= 0. && factor.is_normal(),
                "invalid control or prior"
            );
            for &original in base {
                let scaled = original * factor;
                ensure!(
                    scaled.is_finite() && (original == 0. || scaled.is_normal()),
                    "unrepresentable conductivity"
                );
                k.push(scaled);
            }
            let wz = w * z;
            penalty += 0.5 * wz * wz;
            gradient.push(w * wz);
            ensure!(
                penalty.is_finite() && (w * wz).is_finite(),
                "unrepresentable prior"
            );
        }
        self.update_k(k)?;
        Ok(Prior { penalty, gradient })
    }
    /// Snapshot for an external auditor.
    pub fn conductivity_fields(&self) -> [Field; 3] {
        let mut fields = std::array::from_fn(|_| Vec::with_capacity(self.size()));
        for a in self.k.as_chunks::<3>().0 {
            for i in 0..3 {
                fields[i].push(a[i]);
            }
        }
        fields
    }
}

/// Columnar package inputs. Preserve the public CSR order, including rows
/// with zero conductance in sparse packages and collocated entries.
#[derive(Default)]
pub struct StressTable {
    pub rows: Vec<Stress>,
    pub ends: [usize; 4],
}
pub struct Columns {
    /// None for full-grid DRN/RIV. Sparse DRN/RIV/WEL take cell triples.
    /// Segmented EVT uses flat cells and CSR offsets into its knot pairs.
    pub cells: Option<Vec<i64>>,
    pub fields: Vec<Field>,
    pub offsets: Vec<i64>,
}
impl Model {
    pub fn stress_table(&self, packages: [Option<Columns>; 4]) -> Result<StressTable> {
        let mut table = StressTable::default();
        for (kind, pkg) in packages.into_iter().enumerate() {
            if let Some(Columns {
                cells,
                fields,
                offsets,
            }) = pkg
            {
                let start = table.rows.len();
                let cells = match cells {
                    Some(raw) if kind == 3 => Some(raw.into_iter().map(|i| i as usize).collect()),
                    Some(raw) => Some(self.well_cells(&raw)?),
                    None => None,
                };
                let m = cells.as_ref().map_or(self.size(), Vec::len);
                if kind == 3 {
                    ensure!(
                        cells.is_some()
                            && fields.len() == 2
                            && fields[0].len() == 4 * m
                            && fields[1].len() % 2 == 0
                            && offsets.len() == m + 1
                            && offsets[0] == 0
                            && offsets[m] == (fields[1].len() / 2) as i64
                            && offsets.windows(2).all(|w| w[0] <= w[1]),
                        "invalid EVT columns"
                    );
                } else {
                    ensure!(
                        (kind < 2 || cells.is_some())
                            && fields.len() == (if kind == 0 { 2 } else { 3 })
                            && fields.iter().all(|v| v.len() == m),
                        "invalid stress columns"
                    );
                }
                for j in 0..m {
                    if cells.is_none() && fields[0][j] == 0. {
                        continue;
                    }
                    let cell = cells.as_ref().map_or(j, |v| v[j]);
                    let mut values = [0.; 4];
                    let mut knots = Vec::new();
                    if kind == 3 {
                        values.copy_from_slice(&fields[0][4 * j..4 * j + 4]);
                        for p in offsets[j] as usize..offsets[j + 1] as usize {
                            knots.push((fields[1][2 * p], fields[1][2 * p + 1]));
                        }
                    } else {
                        for (i, v) in fields.iter().enumerate() {
                            values[i] = v[j];
                        }
                        if kind == 2 {
                            values.swap(1, 2);
                        }
                    }
                    table.rows.push(Stress {
                        cell,
                        kind,
                        values,
                        knots,
                    });
                }
                if cells.is_some() {
                    // The reference CSR is stable for duplicate entries.
                    table.rows[start..].sort_by_key(|row| row.cell);
                }
            }
            table.ends[kind] = table.rows.len();
        }
        self.check_stresses(&table.rows)?;
        Ok(table)
    }
}

/// Public order, with incoming connections and cross-sections in CSR order.
/// Active or prescribed-stage packages without diversion edges.
pub struct Channels {
    pub fixed_stage: Option<Field>,
    pub geometry: Field,
    pub mapped: Vec<i64>,
    pub coordinates: [Vec<i64>; 3],
    pub offsets: Vec<i64>,
    pub parents: Vec<i64>,
    pub fractions: Field,
    pub upstream_fraction: Option<Field>,
    pub sections: Field,
    pub section_offsets: Vec<i64>,
    pub forcing: [Field; 3],
    pub previous: Option<[Field; 2]>,
    pub conversion: f64,
    pub dt: f64,
    pub weight: f64,
    pub depth_tolerance: f64,
}
fn valid_offsets(offsets: &[i64], n: usize, end: usize) -> bool {
    offsets.len() == n + 1
        && offsets[0] == 0
        && offsets[n] == end as i64
        && offsets.windows(2).all(|v| v[0] <= v[1])
}
impl Model {
    /// Stable topological traversal and public-order index for each output.
    /// A reach over a fixed or inactive cell routes without aquifer exchange.
    pub fn channels(
        &self,
        packages: Vec<Channels>,
    ) -> Result<(crate::routing::Network, Vec<usize>)> {
        use crate::routing::{Network, Reach};
        use std::collections::VecDeque;
        let mut network = Network::default();
        let mut public = Vec::new();
        for p in packages {
            let (geometry, tail) = p.geometry.as_chunks::<7>();
            let n = geometry.len();
            let start = public.len();
            let (points, extra) = p.sections.as_chunks::<3>();
            ensure!(
                n > 0
                    && tail.is_empty()
                    && extra.is_empty()
                    && valid_offsets(&p.section_offsets, n, points.len())
                    && valid_offsets(&p.offsets, n, p.parents.len())
                    && p.parents.len() == p.fractions.len()
                    && p.upstream_fraction.as_ref().is_none_or(|v| v.len() == n)
                    && p.forcing.iter().all(|v| v.len() == n)
                    && p.fixed_stage
                        .as_ref()
                        .is_none_or(|v| v.len() == n && p.dt == 0.)
                    && p.coordinates.iter().all(|v| v.len() == p.mapped.len())
                    && p.previous
                        .as_ref()
                        .is_none_or(|v| v.iter().all(|a| a.len() == n))
                    && (p.dt == 0. || p.previous.is_some()),
                "invalid channel columns"
            );
            let mut cells = vec![None; n];
            for (j, &id) in p.mapped.iter().enumerate() {
                let c = p.coordinates.each_ref().map(|v| v[j]);
                ensure!(
                    id >= 0 && id < n as i64 && c.iter().all(|&x| x >= 0 && x <= i32::MAX as i64),
                    "invalid reach location"
                );
                let i = index(self.grid.shape, c.map(|x| x as usize))?;
                cells[id as usize] = (self.grid.status[i] == 1).then_some(i);
            }
            let incoming = |i: usize| p.offsets[i] as usize..p.offsets[i + 1] as usize;
            let fraction = |i: usize, j: usize| {
                p.upstream_fraction
                    .as_ref()
                    .map_or(p.fractions[j], |v| v[i])
            };
            let mut children = vec![vec![]; n];
            let mut degree = vec![0; n];
            let mut total = vec![0.; n];
            let mut ready = VecDeque::new();
            for i in 0..n {
                degree[i] = incoming(i).len();
                if degree[i] == 0 {
                    ready.push_back(i);
                }
                for j in incoming(i) {
                    let a = p.parents[j];
                    let w = fraction(i, j);
                    ensure!(
                        a >= 0 && a < n as i64 && w >= 0. && w.is_finite(),
                        "invalid channel split"
                    );
                    children[a as usize].push(i);
                    total[a as usize] += w;
                }
            }
            let tol = if p.upstream_fraction.is_some() {
                1e-6
            } else {
                1e-12
            };
            ensure!(
                children
                    .iter()
                    .zip(&total)
                    .all(|(v, &w)| v.is_empty() || (w - 1.).abs() <= tol),
                "downstream fractions must sum to one"
            );
            let mut rank = vec![0; n];
            while let Some(i) = ready.pop_front() {
                rank[i] = public.len();
                public.push(start + i);
                let parents = incoming(i)
                    .map(|j| {
                        let a = p.parents[j] as usize;
                        (rank[a], fraction(i, j) / total[a])
                    })
                    .collect();
                let section = points
                    [p.section_offsets[i] as usize..p.section_offsets[i + 1] as usize]
                    .to_vec();
                network.reaches.push(Reach {
                    fixed_stage: p.fixed_stage.as_ref().map(|v| v[i]),
                    cell: cells[i],
                    geometry: geometry[i],
                    parents,
                    forcing: p.forcing.each_ref().map(|v| v[i]),
                    conversion: p.conversion,
                    old: p.previous.as_ref().map_or([0.; 2], |a| [a[0][i], a[1][i]]),
                    dt: p.dt,
                    weight: p.weight,
                    depth_tolerance: p.depth_tolerance,
                    section,
                });
                for &j in &children[i] {
                    degree[j] -= 1;
                    if degree[j] == 0 {
                        ready.push_back(j);
                    }
                }
            }
            ensure!(public.len() == start + n, "cycle in stream network");
        }
        network.validate(&self.grid.status)?;
        Ok((network, public))
    }
}

/// One stress period in physical units. Scalar fields have length one.
/// A transient period must explicitly supply the previous head.
#[derive(Default)]
pub struct Period {
    pub initial: Field,
    pub fixed: Field,
    pub rhs: Field,
    pub factor: Option<f64>,
    pub depth: Field,
    pub wells: Vec<i64>,
    pub rates: Field,
    pub ghb: Field,
    pub ghb_head: Field,
    pub previous: Field,
    pub ss: Field,
    pub sy: Field,
    pub convertible: Vec<i32>,
    pub dt: f64,
    pub channels: Vec<Channels>,
}

fn expand<T: Clone + Default>(mut x: Vec<T>, n: usize) -> Result<Vec<T>> {
    if x.is_empty() {
        x.resize(n, T::default());
    } else if x.len() == 1 {
        x.resize(n, x[0].clone());
    }
    ensure!(x.len() == n, "expected scalar or full field");
    Ok(x)
}

pub struct Prepared {
    pub step: crate::Step,
    pub recharge: Field,
    pub gross: Field,
    pub order: Vec<usize>,
}
impl Model {
    /// Build one complete step. Absent sources, storage and GHB are zero.
    /// The default initial guess is the prescribed head field.
    pub fn prepare_period(&self, p: Period, table: &StressTable) -> Result<Prepared> {
        let n = self.size();
        ensure!(
            p.dt == 0. || !p.previous.is_empty(),
            "transient period requires previous heads"
        );
        ensure!(
            p.ghb.is_empty() == p.ghb_head.is_empty(),
            "GHB requires conductance and head"
        );
        let fixed = expand(p.fixed, n)?;
        let initial = if p.initial.is_empty() {
            fixed.clone()
        } else {
            expand(p.initial, n)?
        };
        let previous = if p.previous.is_empty() {
            initial.clone()
        } else {
            expand(p.previous, n)?
        };
        let depth = expand(p.depth, self.receivers.len())?;
        let cells = self.well_cells(&p.wells)?;
        let f = self.forcing(
            expand(p.rhs, n)?,
            p.factor.unwrap_or(1.),
            &depth,
            &cells,
            &p.rates,
        )?;
        let (streams, order) = self.channels(p.channels)?;
        let step = crate::Step {
            initial,
            fixed,
            previous,
            source: f.source,
            ghb: expand(p.ghb, n)?,
            ghb_head: expand(p.ghb_head, n)?,
            ss: expand(p.ss, n)?,
            sy: expand(p.sy, n)?,
            convertible: expand(p.convertible, n)?,
            dt: p.dt,
            stresses: table.rows.clone(),
            streams,
        };
        Ok(Prepared {
            step,
            recharge: f.recharge,
            gross: f.gross,
            order,
        })
    }
}
