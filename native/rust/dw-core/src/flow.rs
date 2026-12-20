// SPDX-License-Identifier: AGPL-3.0-only
mod sparse_layered;
use crate::{
    linear::{fgmres, Hierarchy, Solution},
    routing::{Network, Route},
    Result,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, Weak};

pub type Field = Vec<f64>;

#[inline]
pub(crate) fn half_resistance(d: usize, dx: f64, dy: f64, height: f64, k: f64) -> f64 {
    let length = match d {
        0 => dx / height,
        1 => dy / height,
        _ => height,
    };
    length * 0.5 / k
}
#[derive(Clone)]
pub struct Grid {
    pub shape: [usize; 3],
    pub dx: Field,
    pub dy: Field,
    pub interfaces: Field,
    /// 0 inactive, 1 unknown, 2 prescribed, -1 pass-through.
    pub status: Vec<i32>,
    pub barriers: Vec<(usize, usize, f64)>,
}
#[derive(Clone)]
pub struct Step {
    pub initial: Field,
    pub fixed: Field,
    pub source: Field,
    pub ghb: Field,
    pub ghb_head: Field,
    pub convertible: Vec<i32>,
    pub previous: Field,
    pub ss: Field,
    pub sy: Field,
    pub dt: f64,
    pub stresses: Vec<Stress>,
    pub streams: Network,
}
#[derive(Clone)]
pub struct Stress {
    pub cell: usize,
    pub kind: usize,
    pub values: [f64; 4],
    pub knots: Vec<(f64, f64)>,
}
impl Stress {
    // Returns outward flow, head tangent and direct parameter partials.
    pub fn eval(&self, h: f64) -> (f64, f64, [f64; 4]) {
        let [c, a, b, f] = self.values;
        let mut p = [0.; 4];
        let slope = match self.kind {
            0 => {
                p[0] = (h - a).max(0.);
                p[1] = if h > a { -c } else { 0. };
                -p[1]
            }
            1 => {
                p[0] = h.max(b) - a;
                p[1] = -c;
                p[2] = if h > b { 0. } else { c };
                c - p[2]
            }
            2 => {
                let t = ((h - a) / (b - a)).clamp(0., 1.);
                p[0] = t * t * (3. - 2. * t);
                let s = c * 6. * t * (1. - t) / (b - a);
                p[1] = -s * (1. - t);
                p[2] = -s * t;
                s
            }
            _ => {
                if h >= a {
                    return (c * f, 0., [f, 0., 0., c]);
                }
                if a - h >= b {
                    return (0., 0., p);
                }
                let t = (a - h) / b;
                // MF6 linear EVT uses the full maximum below the surface.
                if self.knots.is_empty() {
                    return (c * (1. - t), c / b, [1. - t, -c / b, c * t / b, 0.]);
                }
                let (mut left, mut right) = ((0., f), (1., 0.));
                for &k in &self.knots {
                    if a - h <= b * k.0 {
                        right = k;
                        break;
                    }
                    left = k;
                }
                let m = (right.1 - left.1) / (right.0 - left.0);
                p[0] = if t <= 0. {
                    f
                } else if t >= 1. {
                    0.
                } else {
                    left.1 + (t - left.0) * m
                };
                let s = if t > 0. && t < 1. { -c * m / b } else { 0. };
                p[1] = -s;
                p[2] = s * t;
                if left.0 == 0. {
                    p[3] = c * (1. - t.max(0.) / right.0).max(0.);
                }
                s
            }
        };
        (c * p[0], slope, p)
    }
}
#[derive(Clone, Copy)]
pub struct Controls {
    pub max_outer: usize,
    pub max_linear: usize,
    pub restart: usize,
    pub relative: f64,
    pub absolute: f64,
    pub head_tol: f64,
    pub linear_tol: f64,
    pub force_gmres: bool,
    /// After acceptance, try to improve relative balance to this fraction
    /// of the threshold. Retain the accepted iterate on roundoff stagnation.
    pub polish_fraction: f64,
}
impl Default for Controls {
    fn default() -> Self {
        Self {
            max_outer: 80,
            max_linear: 400,
            restart: 24,
            relative: 1e-10,
            absolute: 1e-12,
            head_tol: 1e-8,
            linear_tol: 1e-10,
            force_gmres: false,
            polish_fraction: 0.9,
        }
    }
}
// The grid has at most i32::MAX cells. Keep endpoint IDs compact and
// share immutable connectivity even across conductivity replacements.
#[derive(Clone, Copy)]
pub(crate) struct Link {
    cells: [u32; 2],
    axis: u8,
    long: bool,
    barrier: u32,
}
impl Link {
    #[inline]
    pub fn indices(&self) -> (usize, usize, usize) {
        (
            self.cells[0] as usize,
            self.cells[1] as usize,
            self.axis as usize,
        )
    }
    #[inline]
    pub fn wall(&self) -> Option<usize> {
        (self.barrier != u32::MAX).then_some(self.barrier as usize)
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Face {
    pub c: f64,
    pub dk: [f64; 2],
    pub dw: f64,
}
pub struct Model {
    pub(crate) grid: Arc<Grid>,
    pub(crate) ids: Arc<Vec<usize>>,
    pub(crate) slots: Arc<Vec<usize>>,
    pub(crate) links: Arc<Vec<Link>>,
    has_long: bool,
    incidence: Arc<OnceLock<Vec<Incident>>>,
    pub(crate) faces: Arc<Vec<Face>>,
    pub(crate) height: Arc<Field>,
    pub(crate) area: Arc<Field>,
    pub(crate) receivers: Arc<Vec<usize>>,
    pub(crate) mg: Hierarchy,
    pub(crate) accepted: Option<State>,
    pub(crate) step: Option<Arc<Step>>,
    pub(crate) opts: Controls,
    pub(crate) symmetric: bool,
    pub(crate) k: Arc<Field>,
    pub(crate) reference_k: Arc<Field>,
    pub(crate) pool: Arc<crate::ThreadPool>,
    sparse: Option<sparse_layered::Backend>,
    revision: u64,
}
// FGMRES repeatedly needs only packed row indices and the two face
// derivatives. u32::MAX is a fixed endpoint. Free rows fit in i32.
#[derive(Clone, Copy)]
struct LinearFace {
    rows: [u32; 2],
    slope: [f64; 2],
}

// A gather avoids racing the two scatter writes per face. The physical
// grid enumerates incoming faces from above, north and west, followed
// by outgoing east, south and below. Preserve that exact order for both
// Jacobian actions, even across pass-through layers and fixed heads.
struct Incident {
    incoming: [u32; 3],
    outgoing: [u32; 3],
}
impl Incident {
    fn action(&self, faces: &[LinearFace], x: &[f64], v: f64, mut y: f64, transpose: bool) -> f64 {
        for &e in &self.incoming {
            if let Some(f) = faces.get(e as usize) {
                let u = x.get(f.rows[0] as usize).copied().unwrap_or_default();
                if transpose {
                    y += f.slope[1] * (u - v);
                } else {
                    y -= f.slope[0] * u + f.slope[1] * v;
                }
            }
        }
        for &e in &self.outgoing {
            if let Some(f) = faces.get(e as usize) {
                let u = x.get(f.rows[1] as usize).copied().unwrap_or_default();
                if transpose {
                    y += f.slope[0] * (v - u);
                } else {
                    y += f.slope[0] * v + f.slope[1] * u;
                }
            }
        }
        y
    }
}
pub struct State {
    pub head: Field,
    pub residual: Field,
    pub storage: Field,
    pub flux: Field,
    pub route: Route,
    fixed_stage: bool,
    pub stress: Field,
    pub physical: f64,
    pub relative: f64,
    pub head_rms: f64,
    pub worst: f64,
    pub signed: f64,
    pub(crate) sat: Vec<(f64, f64)>,
    pub(crate) diag: Field,
    linear_faces: Vec<LinearFace>,
    pub(crate) dstorage: Vec<[f64; 3]>,
}
impl State {
    fn apply_serial(
        &self,
        ids: &[usize],
        slots: &[usize],
        x: &[f64],
        y: &mut [f64],
        transpose: bool,
    ) {
        for (p, &i) in ids.iter().enumerate() {
            y[p] = self.diag[i] * x[p];
        }
        for face in &self.linear_faces {
            let [i, j] = face.rows.map(|x| x as usize);
            let sl = face.slope;
            let xi = x.get(i).copied().unwrap_or_default();
            let xj = x.get(j).copied().unwrap_or_default();
            if transpose {
                if i < y.len() {
                    y[i] += sl[0] * (xi - xj);
                }
                if j < y.len() {
                    y[j] += sl[1] * (xi - xj);
                }
            } else {
                let q = sl[0] * xi + sl[1] * xj;
                if i < y.len() {
                    y[i] += q;
                }
                if j < y.len() {
                    y[j] -= q;
                }
            }
        }
        self.route.action(slots, x, y, transpose);
    }

    #[inline]
    pub(crate) fn face_slope(&self, e: usize, full: f64) -> [f64; 2] {
        if self.linear_faces.is_empty() {
            [full, -full]
        } else {
            self.linear_faces[e].slope
        }
    }
    #[inline]
    pub(crate) fn storage_slope(&self, i: usize) -> [f64; 3] {
        self.dstorage.get(i).copied().unwrap_or([0.; 3])
    }
}
#[derive(Debug)]
pub struct Report {
    pub outer: usize,
    pub iterations: usize,
    pub relative: f64,
    pub pcg: bool,
    pub trials: usize,
    pub revision: u64,
}

fn sat(t: f64, b: f64, h: f64, convert: bool) -> (f64, f64) {
    if !convert {
        return (1., 0.);
    }
    let r = ((h - b) / t).clamp(0., 1.);
    let eps = 1e-6;
    let s = 1. / (1. - eps);
    if r < eps {
        (0.5 * s * r * r / eps, s * r / (eps * t))
    } else if r < 1. - eps {
        (s * r + 0.5 * (1. - s), s / t)
    } else {
        (
            1. - 0.5 * s * (1. - r).powi(2) / eps,
            s * (1. - r) / (eps * t),
        )
    }
}
impl Model {
    /// Reuse this model's bounded team for coupled surface and soil work.
    pub fn worker_pool(&self) -> Arc<crate::ThreadPool> {
        Arc::clone(&self.pool)
    }

    pub fn new(grid: Grid, k: Field, threads: usize) -> Result<Self> {
        let [nz, ny, nx] = grid.shape;
        let n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or("grid overflow")?;
        ensure!(
            n > 0
                && n <= i32::MAX as usize
                && grid.status.len() == n
                && grid.dx.len() == nx
                && grid.dy.len() == ny
                && grid.interfaces.len() == n + nx * ny,
            "invalid grid dimensions"
        );
        ensure!(threads > 0 && threads <= 1024, "invalid thread count");
        ensure!(
            grid.dx
                .iter()
                .chain(&grid.dy)
                .all(|v| *v > 0. && v.is_finite())
                && grid.interfaces.iter().all(|v| v.is_finite()),
            "invalid grid geometry"
        );
        let mut slots = vec![usize::MAX; n];
        let active = grid.status.iter().filter(|&&s| s > 0).count();
        ensure!(active > 0, "empty domain");
        let mut ids = Vec::with_capacity(active);
        let mut black = Vec::with_capacity(active / 2);
        let mut height = vec![0.; n];
        let mut area = vec![0.; n];
        let mut receivers = vec![n; nx * ny];
        let dimensions = grid.shape.iter().filter(|&&v| v > 1).count();
        let mut links = Vec::with_capacity(active * dimensions);
        let mut has_long = false;
        for i in 0..n {
            ensure!((-1..=2).contains(&grid.status[i]), "invalid status");
            if grid.status[i] <= 0 {
                continue;
            }
            if grid.status[i] == 1 {
                if crate::linear::colour(i, nx, ny) == 0 {
                    ids.push(i);
                } else {
                    black.push(i);
                }
            }
            height[i] = grid.interfaces[i] - grid.interfaces[i + nx * ny];
            area[i] = grid.dx[i % nx] * grid.dy[i / nx % ny];
            let v = height[i] * area[i];
            ensure!(v > 0. && v.is_finite(), "invalid active cell");
            let col = i % (nx * ny);
            receivers[col] = receivers[col].min(i);
            for (d, stride) in [1, nx, nx * ny].into_iter().enumerate() {
                if (d == 0 && i % nx == nx - 1) || (d == 1 && i / nx % ny == ny - 1) {
                    continue;
                }
                let mut j = i + stride;
                if d == 2 {
                    while j < n && grid.status[j] == -1 {
                        j += stride;
                    }
                }
                if j < n && grid.status[j] > 0 {
                    let long = j != i + stride;
                    has_long |= long;
                    links.push(Link {
                        cells: [i as u32, j as u32],
                        axis: d as u8,
                        long,
                        barrier: u32::MAX,
                    });
                }
            }
        }
        if !grid.barriers.is_empty() {
            let mut map = HashMap::new();
            for (id, &(i, j, a)) in grid.barriers.iter().enumerate() {
                ensure!(
                    a.is_finite()
                        && a != 0.
                        && id < u32::MAX as usize
                        && map.insert((i.min(j), j.max(i)), id as u32).is_none(),
                    "invalid barrier"
                );
            }
            for link in &mut links {
                let (i, j, d) = link.indices();
                if d < 2 {
                    link.barrier = map.remove(&(i, j)).unwrap_or(u32::MAX);
                }
            }
            ensure!(map.is_empty(), "HFB requires active horizontal neighbours");
        }
        ids.extend(black);
        for (i, &p) in ids.iter().enumerate() {
            slots[p] = i;
        }
        let mg = Hierarchy::new(ids.clone(), grid.shape);
        let pool = crate::worker_pool(threads)?;
        let mut model = Self {
            grid: Arc::new(grid),
            ids: Arc::new(ids),
            slots: Arc::new(slots),
            links: Arc::new(links),
            has_long,
            incidence: Arc::default(),
            faces: Arc::default(),
            height: Arc::new(height),
            area: Arc::new(area),
            receivers: Arc::new(receivers),
            mg,
            accepted: None,
            step: None,
            opts: Controls::default(),
            symmetric: false,
            k: Arc::default(),
            reference_k: Arc::default(),
            pool: Arc::new(pool),
            sparse: None,
            revision: 0,
        };
        model.update_k(k)?;
        model.reference_k = Arc::clone(&model.k);
        Ok(model)
    }
    pub fn state(&self) -> Result<&State> {
        self.accepted.as_ref().ok_or("no accepted state".into())
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn rows(&self) -> usize {
        self.ids.len()
    }
    pub fn size(&self) -> usize {
        self.grid.status.len()
    }
    pub fn update_k(&mut self, k: Field) -> Result<()> {
        ensure!(
            k.len() == self.size() * 3
                && k.as_chunks::<3>()
                    .0
                    .iter()
                    .zip(&self.grid.status)
                    .all(|(v, &s)| v.iter().all(|&a| a.is_finite() && (s <= 0 || a > 0.))),
            "invalid conductivity"
        );
        let [_, ny, nx] = self.grid.shape;
        // Build a replacement in one pass. A failed update cannot change
        // the prior operator, accepted state, or a shared replay workspace.
        let mut faces = vec![Face::default(); self.links.len()];
        let build = |(link, f): (&Link, &mut Face)| -> Result<()> {
            let (i, j, d) = link.indices();
            let half = |p: usize| {
                half_resistance(
                    d,
                    self.grid.dx[p % nx],
                    self.grid.dy[p / nx % ny],
                    self.height[p],
                    k[3 * p + d],
                )
            };
            let (a, b) = (half(i), half(j));
            let width = match d {
                0 => self.grid.dy[i / nx % ny],
                1 => self.grid.dx[i % nx],
                _ => self.area[i],
            };
            let mut r = a + b;
            let mut m = 1.;
            let mut dw = 0.;
            if let Some(id) = link.wall() {
                let v = self.grid.barriers[id].2;
                if v > 0. {
                    let w = 2. / (v * (self.height[i] + self.height[j]));
                    r += w;
                    dw = w / r / v;
                } else {
                    m = -v;
                    dw = 1. / v;
                }
            }
            let c = m * width / r;
            ensure!(c > 0. && c.is_finite(), "invalid conductivity on face");
            let dk = [c * (a / r) / k[3 * i + d], c * (b / r) / k[3 * j + d]];
            let dw = c * dw;
            ensure!(
                dk.iter().all(|v| v.is_finite()) && dw.is_finite(),
                "invalid face derivative"
            );
            *f = Face { c, dk, dw };
            Ok(())
        };
        if faces.len() >= 65536 && self.pool.current_num_threads() > 1 {
            self.pool.install(|| {
                self.links
                    .par_iter()
                    .zip(&mut faces)
                    .with_min_len(8192)
                    .try_for_each(build)
            })?;
        } else {
            self.links.iter().zip(&mut faces).try_for_each(build)?;
        }
        self.faces = Arc::new(faces);
        self.mg.invalidate();
        self.k = Arc::new(k);
        self.accepted = None;
        self.step = None;
        self.revision += 1;
        Ok(())
    }
    fn validate(&self, s: &Step, o: Controls) -> Result<()> {
        let n = self.size();
        ensure!(
            s.dt >= 0. && s.dt.is_finite() && s.convertible.len() == n,
            "invalid step"
        );
        ensure!(
            o.max_outer > 0
                && o.max_linear > 0
                && o.restart > 0
                && o.restart <= 256
                && [o.relative, o.absolute, o.head_tol, o.linear_tol]
                    .iter()
                    .all(|v| *v > 0. && v.is_finite())
                && o.linear_tol < 1.
                && o.polish_fraction > 0.
                && o.polish_fraction <= 1.,
            "invalid tolerances or iteration limits"
        );
        for x in [
            &s.initial,
            &s.fixed,
            &s.source,
            &s.ghb,
            &s.ghb_head,
            &s.previous,
            &s.ss,
            &s.sy,
        ] {
            ensure!(
                x.len() == n && x.iter().all(|v| v.is_finite()),
                "invalid step field"
            );
        }
        for i in 0..n {
            let bot = self.grid.interfaces[i + self.grid.shape[1] * self.grid.shape[2]];
            let status = self.grid.status[i];
            ensure!(
                s.ghb[i] >= 0.
                    && s.ss[i] >= 0.
                    && (0.0..=1.).contains(&s.sy[i])
                    && (0..=1).contains(&s.convertible[i]),
                "invalid storage or boundary"
            );
            ensure!(status > 0 || s.source[i] == 0., "inactive source");
            ensure!(
                status <= 0
                    || s.initial[i].abs() < 1e20 && (s.dt == 0. || s.previous[i].abs() < 1e20),
                "invalid active head"
            );
            ensure!(
                status != 2 || s.fixed[i].abs() < 1e20,
                "invalid prescribed head"
            );
            ensure!(
                s.ghb[i] == 0.
                    || s.ghb_head[i].abs() < 1e20 && (s.ghb[i] * s.ghb_head[i]).is_finite(),
                "invalid GHB head"
            );
            ensure!(status == 1 || s.ghb[i] == 0., "invalid GHB cell");
            ensure!(
                s.convertible[i] == 0
                    || ((status != 2 || s.fixed[i] >= bot)
                        && (s.ghb[i] == 0. || s.ghb_head[i] >= bot)),
                "convertible boundary below bottom"
            );
        }
        self.check_stresses(&s.stresses)?;
        s.streams.validate(&self.grid.status)
    }
    pub fn check_stresses(&self, stresses: &[Stress]) -> Result<()> {
        let n = self.size();
        for t in stresses {
            let [c, a, b, f] = t.values;
            ensure!(
                t.cell < n
                    && self.grid.status[t.cell] == 1
                    && t.kind < 4
                    && (t.kind == 3 || c == 0. || (a.abs() < 1e20 && b.abs() < 1e20))
                    && t.values.iter().all(|v| v.is_finite())
                    && c >= 0.,
                "invalid stress"
            );
            ensure!(
                match t.kind {
                    1 => a >= b,
                    2 => b > a,
                    3 =>
                        b >= 0.
                            && f.is_finite()
                            && t.knots
                                .iter()
                                .all(|&(x, y)| x > 0. && x < 1. && y.is_finite())
                            && t.knots.windows(2).all(|pair| pair[0].0 < pair[1].0),
                    _ => true,
                },
                "invalid stress thresholds"
            );
        }
        Ok(())
    }

    fn evaluate(&self, s: &Step, h: Field, pcg: bool) -> Result<State> {
        let n = self.size();
        ensure!(
            h.iter().all(|v| v.is_finite() && v.abs() < 1e20),
            "invalid head"
        );
        let convertible = s.convertible.contains(&1);
        // Confined saturation and PCG face derivatives are constants.
        // Keep the full physical residual and flux on every trial.
        let mut a = State {
            head: h,
            residual: vec![0.; n],
            storage: vec![0.; n],
            flux: vec![0.; self.faces.len()],
            route: Route::default(),
            fixed_stage: s.streams.reaches.iter().any(|r| r.fixed_stage.is_some()),
            stress: vec![],
            physical: 0.,
            relative: 0.,
            head_rms: 0.,
            worst: 0.,
            signed: 0.,
            sat: if convertible {
                vec![(1., 0.); n]
            } else {
                vec![]
            },
            diag: vec![0.; n],
            linear_faces: if pcg {
                Vec::new()
            } else {
                Vec::with_capacity(self.faces.len())
            },
            dstorage: if s.dt > 0. { vec![[0.; 3]; n] } else { vec![] },
        };
        let mut throughput = 0.;
        for i in 0..n {
            let status = self.grid.status[i];
            if status <= 0 {
                continue;
            }
            let h = a.head[i];
            let t = self.height[i];
            let bot = self.grid.interfaces[i + self.grid.shape[1] * self.grid.shape[2]];
            let cv = s.convertible[i] != 0;
            let (v, d) = sat(t, bot, h, cv);
            if convertible {
                a.sat[i] = (v, d);
            }
            a.residual[i] = -s.source[i];
            if status == 2 {
                continue;
            }
            let q = s.ghb[i] * (h - s.ghb_head[i]);
            a.diag[i] = s.ghb[i];
            a.residual[i] += q;
            throughput += s.source[i].abs() + q.abs();
            if s.dt > 0. {
                let prev = s.previous[i];
                let (old, ds) = sat(t, bot, prev, cv);
                let fac = self.area[i] * t / s.dt;
                let elastic =
                    fac * (v * (h - prev) + (v - old) * (prev - bot - 0.5 * t * (v + old)));
                let gravity = fac * (v - old);
                let slope = |x: f64, w: f64, g: f64| {
                    fac * (s.ss[i] * (w + g * (x - bot - t * w)) + s.sy[i] * g)
                };
                let uptake = elastic * s.ss[i] + gravity * s.sy[i];
                a.dstorage[i] = [-slope(prev, old, ds), elastic, gravity];
                a.storage[i] = uptake;
                a.residual[i] += uptake;
                a.diag[i] += slope(h, v, d);
                throughput += uptake.abs();
            }
        }
        for t in &s.stresses {
            let i = t.cell;
            let (q, d, _) = t.eval(a.head[i]);
            a.stress.push(q);
            a.residual[i] += q;
            a.diag[i] += d;
            throughput += q.abs();
        }
        a.route = s.streams.route(&a.head)?;
        for r in &a.route.reaches {
            if let Some(i) = r.cell {
                a.residual[i] += r.gain;
                throughput += r.gain.abs();
            }
        }
        let mut scale = a.diag.clone();
        for r in &a.route.reaches {
            if let Some(i) = r.cell {
                scale[i] += r.dgain[0];
            }
        }
        for (e, (link, f)) in self.links.iter().zip(self.faces.iter()).enumerate() {
            let (i, j, axis) = link.indices();
            let diff = a.head[i] - a.head[j];
            let c = if pcg {
                f.c
            } else {
                let left = diff > 0. || (diff == 0. && axis == 1);
                let (v, d) = if axis == 2 || !convertible {
                    (1., 0.)
                } else {
                    a.sat[if left { i } else { j }]
                };
                let c = f.c * v;
                let extra = f.c * d * diff;
                a.linear_faces.push(LinearFace {
                    rows: [self.slots[i] as u32, self.slots[j] as u32],
                    slope: [
                        c + if left { extra } else { 0. },
                        -c + if left { 0. } else { extra },
                    ],
                });
                c
            };
            let q = c * diff;
            a.flux[e] = q;
            a.residual[i] += q;
            a.residual[j] -= q;
            scale[i] += c;
            scale[j] += c;
            if self.grid.status[i] != self.grid.status[j] {
                throughput += q.abs();
            }
        }
        let count = self.rows().max(1) as f64;
        for &i in self.ids.iter() {
            let r = a.residual[i];
            a.signed += r;
            a.relative += r.abs();
            a.physical += r * r;
            a.worst = a.worst.max(r.abs());
            if r != 0. {
                a.head_rms += (r / scale[i].max(1e-25)).powi(2);
            }
        }
        a.physical = (a.physical / count).sqrt();
        a.head_rms = (a.head_rms / count).sqrt();
        a.relative /= throughput.max(f64::MIN_POSITIVE);
        ensure!(
            a.physical.is_finite() && throughput.is_finite(),
            "non-finite water balance"
        );
        Ok(a)
    }
    fn prepare(&mut self, a: &State, check: bool) -> Result<()> {
        let mut anchors: Field = self.ids.iter().map(|&i| a.diag[i].max(0.)).collect();
        for r in &a.route.reaches {
            if let Some(i) = r.cell {
                anchors[self.slots[i]] += r.dgain[0].max(0.);
            }
        }
        // Actual wet connectivity must still be checked independently of
        // the cached saturated preconditioner. Positive storage or GHB in
        // every row already grounds every possible component.
        if check && anchors.iter().any(|&v| v <= 0.) {
            self.check_grounding(a, &anchors)?;
        }
        // Prescribed-stage layered flow can combine strong vertical
        // coupling with nearly dry horizontal faces. Use line smoothing
        // and refresh current coefficients only for this profile.
        let lines = a.fixed_stage && self.grid.shape[0] > 1;
        if self.mg.lines() != lines {
            self.mg = Hierarchy::build((*self.ids).clone(), self.grid.shape, lines);
        }
        if lines {
            self.mg.invalidate();
            // Include the upstream Newton derivative on the donor diagonal.
            // Check grounding above before adding these numerical restraints.
            for face in &a.linear_faces {
                let [l, r] = face.slope;
                let c = l.min(-r).max(0.);
                for (slot, extra) in face.rows.into_iter().zip([l - c, -r - c]) {
                    if let Some(d) = anchors.get_mut(slot as usize) {
                        *d += extra.max(0.);
                    }
                }
            }
        }
        let edges = self
            .links
            .iter()
            .zip(self.faces.iter())
            .enumerate()
            .map(|(e, (link, f))| {
                let (i, j, d) = link.indices();
                let c = if lines {
                    // Upwind saturation changes only the donor slope.
                    let [l, r] = a.face_slope(e, f.c);
                    l.min(-r).max(0.)
                } else {
                    f.c
                };
                (self.slots[i], self.slots[j], d, c, link.long)
            });
        self.mg.prepare(anchors, edges)
    }
    fn check_grounding(&self, a: &State, anchors: &[f64]) -> Result<()> {
        let n = self.rows();
        let mut labels: Vec<usize> = (0..n).collect();
        let mut grounded: Vec<bool> = anchors.iter().map(|&v| v > 0.).collect();
        fn root(p: &mut [usize], mut i: usize) -> usize {
            while i != p[i] {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        for (e, (link, f)) in self.links.iter().zip(self.faces.iter()).enumerate() {
            let [i, j] = link.cells.map(|p| self.slots[p as usize]);
            let [l, r] = a.face_slope(e, f.c);
            if l.min(-r) > 0. {
                if i < n && j < n {
                    let l = root(&mut labels, i);
                    let r = root(&mut labels, j);
                    labels[l] = r;
                } else if i.min(j) < n {
                    grounded[i.min(j)] = true;
                }
            }
        }
        let mut ok = vec![false; n];
        for (i, &v) in grounded.iter().enumerate() {
            if v {
                ok[root(&mut labels, i)] = true;
            }
        }
        for i in 0..n {
            ensure!(
                ok[root(&mut labels, i)],
                "ungrounded or dry singular component"
            );
        }
        Ok(())
    }
    pub(crate) fn linear(
        &mut self,
        a: &State,
        b: &[f64],
        transpose: bool,
        tol: f64,
    ) -> Result<Solution> {
        let opts = self.opts;
        if let Some(backend) = &self.sparse {
            return self
                .pool
                .install(|| self.solve_sparse_layered(backend, a, b, transpose, tol));
        }
        if self.symmetric {
            return self.pool.install(|| self.mg.pcg(b, tol, opts.max_linear));
        }
        // Allocate a row index only when it can be used by a threaded
        // nonsymmetric solve. The immutable topology is shared by replays.
        let incidence = (self.ids.len() >= 65536
            && self.pool.current_num_threads() > 1
            && self.links.len() <= u32::MAX as usize)
            .then(|| {
                self.incidence.get_or_init(|| {
                    let mut rows: Vec<_> = (0..self.ids.len())
                        .map(|_| Incident {
                            incoming: [u32::MAX; 3],
                            outgoing: [u32::MAX; 3],
                        })
                        .collect();
                    for (e, link) in self.links.iter().enumerate() {
                        let (i, j, d) = link.indices();
                        if let Some(r) = rows.get_mut(self.slots[i]) {
                            r.outgoing[d] = e as u32;
                        }
                        if let Some(r) = rows.get_mut(self.slots[j]) {
                            r.incoming[2 - d] = e as u32;
                        }
                    }
                    rows
                })
            });
        let mg = &mut self.mg;
        let (ids, slots) = (&self.ids, &self.slots);
        debug_assert_eq!(a.linear_faces.len(), self.faces.len());
        self.pool.install(|| {
            fgmres(mg, b, tol, opts.max_linear, opts.restart, |x, y| {
                if let Some(rows) = incidence {
                    y.par_iter_mut()
                        .enumerate()
                        .with_min_len(4096)
                        .for_each(|(p, out)| {
                            *out = rows[p].action(
                                &a.linear_faces,
                                x,
                                x[p],
                                a.diag[ids[p]] * x[p],
                                transpose,
                            );
                        });
                    a.route.action(slots, x, y, transpose);
                    return;
                }
                a.apply_serial(ids, slots, x, y, transpose);
            })
        })
    }
    fn trial(&mut self, s: &Step) -> Result<(State, Report)> {
        let mut h = s.initial.clone();
        let offset = self.grid.shape[1] * self.grid.shape[2];
        for i in 0..h.len() {
            match self.grid.status[i] {
                2 => h[i] = s.fixed[i],
                1 if s.convertible[i] != 0
                    && h[i] <= self.grid.interfaces[i + offset] + 1e-6 * self.height[i]
                    && s.source[i] > 0. =>
                {
                    h[i] = self.grid.interfaces[i + offset] + 0.01 * self.height[i];
                }
                1 => {}
                _ => h[i] = 0.,
            }
        }
        let opts = self.opts;
        let mut a = self.evaluate(s, h, self.symmetric)?;
        let mut report = Report {
            outer: 0,
            iterations: 0,
            relative: 0.,
            pcg: self.symmetric,
            trials: 0,
            revision: self.revision + 1,
        };
        let accepted = |state: &State| {
            (state.physical <= opts.absolute || state.relative <= opts.relative)
                && state.head_rms <= opts.head_tol
        };
        for outer in 0..=opts.max_outer {
            let done = accepted(&a);
            // For confined PCG, faces, storage tangent, GHB anchors and
            // grounding are constant within this solve. A new solve (even
            // at equilibrium) always prepares and checks its own operator.
            if outer == 0 || !self.symmetric {
                self.prepare(&a, done || outer == 0)?;
            }
            // A global RMS can hide a locally unbalanced row. Polish before
            // the independent audit, unless floating point has stalled.
            if done
                && (a.relative <= opts.relative * opts.polish_fraction
                    || a.worst <= opts.absolute
                    || outer == opts.max_outer)
            {
                return Ok((a, report));
            }
            if outer == opts.max_outer {
                break;
            }
            let b: Field = self.ids.iter().map(|&i| -a.residual[i]).collect();
            let tol = if self.symmetric {
                opts.linear_tol.max(1e-8)
            } else {
                opts.linear_tol.max(1e-6)
            };
            let dx = self.linear(&a, &b, false, tol)?;
            report.relative = dx.relative;
            report.iterations += dx.it;
            report.outer += 1;
            let mut length = 1.;
            let mut found = false;
            for _ in 0..28 {
                let mut trial = a.head.clone();
                for (&i, &x) in self.ids.iter().zip(&dx.x) {
                    trial[i] += length * x;
                }
                report.trials += 1;
                if let Ok(candidate) = self.evaluate(s, trial, self.symmetric) {
                    if candidate.physical < a.physical && (!done || accepted(&candidate)) {
                        a = candidate;
                        found = true;
                        break;
                    }
                }
                length *= 0.5;
            }
            if !found {
                if done {
                    return Ok((a, report));
                }
                return Err(format!(
                    "Newton line search stalled at RMS {:.4e}, relative {:.4e}",
                    a.physical, a.relative
                ));
            }
        }
        Err(format!(
            "outer iteration limit, physical RMS {:.4e}",
            a.physical
        ))
    }
    pub fn solve(&mut self, s: Step, opts: Controls) -> Result<Report> {
        self.validate(&s, opts)?;
        let old = (self.opts, self.symmetric);
        self.opts = opts;
        self.symmetric = self.sparse.is_none()
            && !opts.force_gmres
            && !s.convertible.contains(&1)
            && !self.has_long
            && s.streams.reaches.is_empty()
            && s.stresses.is_empty();
        match self.trial(&s) {
            Ok((a, report)) => {
                self.accepted = Some(a);
                self.step = Some(Arc::new(s));
                self.revision = report.revision;
                Ok(report)
            }
            Err(e) => {
                (self.opts, self.symmetric) = old;
                if let Some(a) = self.accepted.take() {
                    let outcome = self.prepare(&a, false);
                    self.accepted = Some(a);
                    outcome?;
                }
                Err(e)
            }
        }
    }
    pub fn faces(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.links.iter().map(Link::indices)
    }
}

pub struct Snapshot {
    // K allocations are unique to a model revision, except for its replay
    // workspaces. A weak reference identifies it without retaining stale K.
    operator: Weak<Field>,
    step: Arc<Step>,
    head: Field,
    opts: Controls,
    symmetric: bool,
}
impl Snapshot {
    pub fn memory_bytes(&self) -> usize {
        self.head.len() * (9 * 8 + 4)
            + self.step.stresses.len() * std::mem::size_of::<Stress>()
            + self.step.streams.reaches.len() * std::mem::size_of::<crate::routing::Reach>()
    }
}
impl Model {
    pub fn checkpoint(&self) -> Result<Snapshot> {
        Ok(Snapshot {
            operator: Arc::downgrade(&self.k),
            head: self.state()?.head.clone(),
            step: self.step.clone().unwrap(),
            opts: self.opts,
            symmetric: self.symmetric,
        })
    }
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        ensure!(
            s.operator.ptr_eq(&Arc::downgrade(&self.k)),
            "stale or unrelated checkpoint"
        );
        // Both the immutable step and the operator were validated on solve.
        // Recompute the residual and preconditioner for the restored heads.
        ensure!(s.head.len() == self.size(), "checkpoint mismatch");
        let a = self.evaluate(&s.step, s.head.clone(), s.symmetric)?;
        ensure!(
            (a.physical <= s.opts.absolute || a.relative <= s.opts.relative)
                && a.head_rms <= s.opts.head_tol,
            "invalid checkpoint residual"
        );
        self.prepare(&a, true)?;
        self.accepted = Some(a);
        self.step = Some(s.step.clone());
        self.opts = s.opts;
        self.symmetric = s.symmetric;
        self.revision += 1;
        Ok(())
    }
    pub fn log_k_gradient(&mut self, observations: &[(usize, f64, f64)]) -> Result<(f64, Field)> {
        let a = self.state()?;
        let mut seed = vec![0.; self.size()];
        let mut cost = 0.;
        for &(i, target, weight) in observations {
            ensure!(
                i < self.size()
                    && self.grid.status[i] > 0
                    && target.is_finite()
                    && weight.is_finite()
                    && weight >= 0.,
                "invalid observation"
            );
            let r = (a.head[i] - target) * weight;
            seed[i] += r * weight;
            cost += 0.5 * r * r;
        }
        let action = self.action(
            &HashMap::from([("head".into(), seed)]),
            &["conductivity".into()],
            true,
        )?;
        let g: Vec<f64> = action.values["conductivity"]
            .as_chunks::<3>()
            .0
            .iter()
            .zip(self.k.as_chunks::<3>().0.iter())
            .zip(&self.grid.status)
            .map(|((v, k), &status)| {
                if status > 0 {
                    v[0] * k[0] + v[1] * k[1] + v[2] * k[2]
                } else {
                    0.
                }
            })
            .collect();
        ensure!(
            cost.is_finite() && g.iter().all(|x| x.is_finite()),
            "nonfinite log K objective"
        );
        Ok((cost, g))
    }
}

impl Model {
    /// New workspace for replay. Forward receipts and solver state stay intact.
    pub fn workspace(&self) -> Result<Self> {
        // Immutable geometry, K and accepted steps can be shared. Conductivity
        // updates replace only face coefficients. Krylov scratch is per workspace.
        Ok(Self {
            grid: Arc::clone(&self.grid),
            ids: Arc::clone(&self.ids),
            slots: Arc::clone(&self.slots),
            links: Arc::clone(&self.links),
            has_long: self.has_long,
            incidence: Arc::clone(&self.incidence),
            faces: Arc::clone(&self.faces),
            height: Arc::clone(&self.height),
            area: Arc::clone(&self.area),
            receivers: Arc::clone(&self.receivers),
            mg: Hierarchy::new((*self.ids).clone(), self.grid.shape),
            accepted: None,
            step: None,
            opts: Controls::default(),
            symmetric: false,
            k: Arc::clone(&self.k),
            reference_k: Arc::clone(&self.k),
            pool: Arc::clone(&self.pool),
            sparse: self.sparse.clone(),
            revision: 1,
        })
    }
}
