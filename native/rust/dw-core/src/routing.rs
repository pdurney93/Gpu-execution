// SPDX-License-Identifier: AGPL-3.0-only
//! Implicit reach balances. Derivatives are of the accepted root, independent
//! of how many bisections were needed to bracket it.
use crate::Result;
use std::array::from_fn;
use std::ops::{Add, Div, Mul, Neg, Sub};

// h, inflow, runoff, rain, bed K, n, old upstream, old downstream, local root
type Slope = [f64; 9];
#[derive(Clone, Copy, Default)]
struct D(f64, Slope);
fn c(v: f64) -> D {
    D(v, [0.; 9])
}
fn var(v: f64, i: usize) -> D {
    let mut a = c(v);
    a.1[i] = 1.;
    a
}
impl Add for D {
    type Output = D;
    fn add(self, b: D) -> D {
        D(self.0 + b.0, from_fn(|i| self.1[i] + b.1[i]))
    }
}
impl Sub for D {
    type Output = D;
    fn sub(self, b: D) -> D {
        D(self.0 - b.0, from_fn(|i| self.1[i] - b.1[i]))
    }
}
impl Neg for D {
    type Output = D;
    fn neg(self) -> D {
        c(0.) - self
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl Mul for D {
    type Output = D;
    fn mul(self, b: D) -> D {
        D(self.0 * b.0, from_fn(|i| self.1[i] * b.0 + self.0 * b.1[i]))
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for D {
    type Output = D;
    fn div(self, b: D) -> D {
        let v = self.0 / b.0;
        D(v, from_fn(|i| (self.1[i] - v * b.1[i]) / b.0))
    }
}
impl D {
    fn pow(self, p: f64) -> D {
        if self.0 <= 0. {
            return c(0.);
        }
        let v = self.0.powf(p);
        D(v, self.1.map(|x| p * v / self.0 * x))
    }
    fn max(self, b: D) -> D {
        if self.0 > b.0 {
            self
        } else {
            b
        }
    }
}

#[derive(Default, Clone)]
pub struct Network {
    pub reaches: Vec<Reach>,
}
/// Reaches must be topologically ordered. Each upstream pair gives the
/// index of its parent and fraction of that parent's discharge.
#[derive(Clone)]
pub struct Reach {
    pub fixed_stage: Option<f64>,
    pub cell: Option<usize>,
    pub geometry: [f64; 7],
    pub parents: Vec<(usize, f64)>,
    pub forcing: [f64; 3],
    pub conversion: f64,
    pub old: [f64; 2],
    pub dt: f64,
    pub weight: f64,
    pub depth_tolerance: f64,
    pub section: Vec<[f64; 3]>,
}
#[derive(Default)]
pub struct Route {
    pub reaches: Vec<Endpoint>,
}
pub struct Endpoint {
    pub cell: Option<usize>,
    pub parents: Vec<(usize, f64)>,
    pub upstream: f64,
    pub depth: f64,
    pub gain: f64,
    pub out: f64,
    pub release: f64,
    pub courant: f64,
    pub dgain: Slope,
    pub dout: Slope,
    pub ddepth: Slope,
}
impl Network {
    pub fn validate(&self, status: &[i32]) -> Result<()> {
        let mut fractions = vec![0.; self.reaches.len()];
        for (j, r) in self.reaches.iter().enumerate() {
            if let Some(i) = r.cell {
                ensure!(status.get(i) == Some(&1), "invalid reach cell");
            }
            let [len, width, _, thick, k, slope, n] = r.geometry;
            ensure!(
                r.geometry
                    .iter()
                    .chain(&r.forcing)
                    .chain(&r.old)
                    .all(|x| x.is_finite())
                    && len > 0.
                    && width > 0.
                    && thick > 0.
                    && k >= 0.
                    && slope > 0.
                    && n > 0.
                    && r.conversion > 0.
                    && r.conversion.is_finite()
                    && r.depth_tolerance > 0.
                    && r.depth_tolerance.is_finite()
                    && r.old.iter().all(|&v| v >= 0.)
                    && r.dt.is_finite()
                    && r.fixed_stage.is_none_or(|s| s.is_finite() && r.dt == 0.)
                    && r.section
                        .iter()
                        .all(|p| p.iter().all(|x| x.is_finite()) && p[2] > 0.)
                    && r.section.windows(2).all(|p| p[1][0] >= p[0][0])
                    && r.forcing[0] >= 0.
                    && r.dt >= 0.
                    && (0.0..=1.).contains(&r.weight),
                "invalid stream data"
            );
            for &(i, w) in &r.parents {
                ensure!(i < j && w >= 0. && w.is_finite(), "invalid routing graph");
                fractions[i] += w;
            }
        }
        ensure!(
            fractions.iter().all(|&w| w == 0. || (w - 1.).abs() < 1e-10),
            "non-conservative reach split"
        );
        Ok(())
    }
    pub fn route(&self, h: &[f64]) -> Result<Route> {
        let mut reaches: Vec<Endpoint> = Vec::with_capacity(self.reaches.len());
        for r in &self.reaches {
            let u = r
                .parents
                .iter()
                .fold(r.forcing[0], |a, &(i, w)| a + w * reaches[i].out);
            reaches.push(r.solve(u, r.cell.map_or(0., |i| h[i]))?);
        }
        Ok(Route { reaches })
    }
}
fn smooth(d: D) -> D {
    if d.0 <= 0. {
        c(0.)
    } else if d.0 >= 1e-5 {
        c(1.)
    } else {
        let x = d * c(1e5);
        x * (c(2.) - x)
    }
}
impl Reach {
    // Flow, wetted perimeter and area.
    fn section_terms(&self, d: D, n: D) -> (D, D, D) {
        let [_, w, _, _, _, s, _] = self.geometry;
        let k = c(self.conversion * s.sqrt()) / n;
        if self.section.len() < 2 {
            return (k * c(w) * d.pow(5. / 3.) * smooth(d), c(w), c(w) * d);
        }
        let (mut q, mut per, mut area) = (c(0.), c(0.), c(0.));
        for (i, p) in self.section.windows(2).enumerate() {
            let [x, y, m] = p[0];
            let [xx, yy, _] = p[1];
            let (lo, hi) = (y.min(yy), y.max(yy));
            if d.0 <= lo {
                continue;
            }
            let sub = if d.0 >= hi { c(hi - lo) } else { d - c(lo) };
            let width = if hi > lo {
                sub * c((xx - x) / (hi - lo))
            } else {
                c(xx - x)
            };
            let a = width * ((d - c(hi)).max(c(0.)) + sub * c(0.5));
            let mut l = (width * width + sub * sub).pow(0.5);
            for (j, z, e) in [(i.wrapping_sub(1), x, y), (i + 2, xx, yy)] {
                if let Some(pt) = self.section.get(j) {
                    if pt[0] == z && pt[1] > e {
                        l = l + if d.0 < pt[1] { d - c(e) } else { c(pt[1] - e) };
                    }
                }
            }
            if l.0 > 0. {
                q = q + a * (a / l).pow(2. / 3.) / c(m);
            }
            area = area + a;
            per = per + l;
        }
        (q * k * smooth(d), per, area)
    }
    fn depth(&self, q: D, n: D) -> D {
        if q.0 <= 0. {
            return c(0.);
        }
        if self.section.len() < 2 {
            return (q * n / c(self.conversion * self.geometry[1] * self.geometry[5].sqrt()))
                .pow(0.6);
        }
        let (mut l, mut h) = (0., 1.);
        for _ in 0..60 {
            if self.section_terms(c(h), n).0 .0 >= q.0 {
                break;
            }
            h *= 2.;
        }
        for _ in 0..62 {
            let m = (l + h) * 0.5;
            if self.section_terms(c(m), n).0 .0 > q.0 {
                h = m;
            } else {
                l = m;
            }
        }
        let f = self.section_terms(var(h, 8), c(n.0)).0;
        let df = self.section_terms(c(h), n).0;
        D(h, from_fn(|i| (q.1[i] - df.1[i]) / f.1[8]))
    }
    fn solve(&self, up: f64, head: f64) -> Result<Endpoint> {
        let [len, _, top, thick, k, _, rough] = self.geometry;
        let u = var(up, 1);
        let rain = var(self.forcing[2], 3);
        let lateral = rain + var(self.forcing[1], 2).max(-u - rain);
        let total = u + lateral;
        let n = var(rough, 5);
        let h = var(head, 0).max(c(top - thick));
        let bed = if self.cell.is_some() {
            var(k, 4) * c(len / thick)
        } else {
            c(0.)
        };
        let exchange =
            |d: D| (smooth(d) * bed * self.section_terms(d, n).1 * (h - c(top) - d)).max(-total);
        // SIMPLE reaches specify the water surface. Conserve the incoming
        // supply through losing reaches, including the fully depleted branch.
        if let Some(stage) = self.fixed_stage {
            let mut d = c((stage - top).max(0.));
            let mut g = smooth(d) * bed * self.section_terms(d, n).1 * (h - (c(top) + d));
            if g.0 < -total.0 {
                g = -total;
                d = c(0.);
            }
            let out = total + g;
            ensure!(out.0 >= 0. && out.0.is_finite(), "invalid fixed-stage flow");
            return Ok(Endpoint {
                cell: self.cell,
                parents: self.parents.clone(),
                upstream: up,
                depth: d.0,
                out: out.0,
                gain: g.0,
                release: 0.,
                courant: 0.,
                dgain: g.1,
                dout: out.1,
                ddepth: d.1,
            });
        }
        let half = c(0.5);
        let qa = var(self.old[0], 6);
        let qb = var(self.old[1], 7);
        let du = self.depth(u, n);
        let area = |d: D| self.section_terms(d, n).2;
        let mut courant = 0.;
        let mut delta = c(0.);
        let mut old_area = c(0.);
        if self.dt > 0. {
            let guess = if qb.0 > 0. { qb } else { (u + qb) * half };
            let q = total + exchange((du + self.depth(guess, n)) * half);
            if q.0 > 0. {
                // Match the MF6 discrete branch test, including its finite
                // discharge increment. Hold this branch fixed for the VJP.
                let dq = 0.999 * self.depth_tolerance;
                let change = area(self.depth(q + c(dq), n)).0 - area(self.depth(q, n)).0;
                if change > 0. {
                    courant = dq / change * self.dt / len;
                }
            }
            delta = (area(du) - area(self.depth(qa, n))) * c(len / self.dt);
            if courant <= 1. {
                old_area = area(self.depth(qb, n));
            }
        }
        // The root is midpoint depth at steady state, downstream flow otherwise.
        let balance = |z: D| {
            if self.dt == 0. {
                let g = exchange(z);
                let q = self.section_terms(z, n).0;
                (q - u - (lateral + g) * half, z, total + g, g, c(0.))
            } else {
                let dd = self.depth(z, n);
                let depth = (du + dd) * half;
                let g = exchange(depth);
                let (flow, storage) = if courant > 1. {
                    (z - u, delta)
                } else {
                    (
                        (z - u) * c(self.weight) + (qb - qa) * c(1. - self.weight),
                        (delta + (area(dd) - old_area) * c(len / self.dt)) * half,
                    )
                };
                (flow + storage - lateral - g, depth, z, g, -storage)
            }
        };
        let mut lo = 0.;
        let mut hi = if self.dt == 0. {
            (head - top).max(1.)
        } else {
            total.0.max(1.)
        };
        for _ in 0..90 {
            if balance(c(hi)).0 .0 > 0. {
                break;
            }
            hi *= 2.;
        }
        ensure!(
            balance(c(hi)).0 .0 > 0. && balance(c(0.)).0 .0 < 1e-9,
            "unbracketed channel balance"
        );
        for _ in 0..88 {
            let m = 0.5 * (lo + hi);
            if m == lo || m == hi {
                break;
            }
            if balance(c(m)).0 .0 > 0. {
                hi = m;
            } else {
                lo = m;
            }
        }
        let root = if balance(c(lo)).0 .0.abs() < balance(c(hi)).0 .0.abs() {
            lo
        } else {
            hi
        };
        let f = balance(var(root, 8)).0;
        ensure!(
            f.0.abs() < 1e-10 * (1. + total.0.abs() + root.abs()),
            "reach continuity tolerance"
        );
        let z = if f.1[8] > 0. {
            D(root, from_fn(|i| if i < 8 { -f.1[i] / f.1[8] } else { 0. }))
        } else {
            c(root)
        };
        let (_, d, out, g, release) = balance(z);
        ensure!(out.0 >= 0. && out.0.is_finite(), "invalid routed flow");
        Ok(Endpoint {
            cell: self.cell,
            parents: self.parents.clone(),
            upstream: up,
            depth: d.0,
            out: out.0,
            gain: g.0,
            release: release.0,
            courant,
            dgain: g.1,
            dout: out.1,
            ddepth: d.1,
        })
    }
}
impl Route {
    pub(crate) fn action(&self, slots: &[usize], x: &[f64], y: &mut [f64], transpose: bool) {
        if self.reaches.is_empty() {
            return;
        }
        let mut q = vec![0.; self.reaches.len()];
        if transpose {
            for (i, r) in self.reaches.iter().enumerate().rev() {
                let g = r.cell.map_or(0., |p| x[slots[p]]);
                if let Some(p) = r.cell {
                    y[slots[p]] += r.dgain[0] * g + r.dout[0] * q[i];
                }
                let u = r.dgain[1] * g + r.dout[1] * q[i];
                for &(p, w) in &r.parents {
                    q[p] += w * u;
                }
            }
        } else {
            for (i, r) in self.reaches.iter().enumerate() {
                let h = r.cell.map_or(0., |p| x[slots[p]]);
                let u = r.parents.iter().map(|&(p, w)| w * q[p]).sum::<f64>();
                q[i] = r.dout[0] * h + r.dout[1] * u;
                if let Some(p) = r.cell {
                    y[slots[p]] += r.dgain[0] * h + r.dgain[1] * u;
                }
            }
        }
    }
}
