// SPDX-License-Identifier: AGPL-3.0-only
//! Implicit actions on the accepted physical balance F(h,m)=0.
//! Solve F_h dh = -F_m dm, or F_h^T lambda = Y_h^T w, then
//! return Y_m^T w - F_m^T lambda, including direct flux terms.
use crate::{Field, Model, Result, State, Step};
use std::collections::HashMap;
pub type Fields = HashMap<String, Field>;
pub struct Action {
    pub values: Fields,
    pub iterations: usize,
    pub relative: f64,
}
#[inline]
fn val(field: Option<&Field>, i: usize) -> f64 {
    field.map_or(0., |x| x[i])
}
#[inline]
fn add(field: &mut Option<&mut Field>, i: usize, v: f64) {
    if let Some(x) = field {
        x[i] += v;
    }
}
const INPUTS: &[&str] = &[
    "conductivity",
    "source",
    "fixed",
    "ghb_conductance",
    "ghb_head",
    "previous",
    "ss",
    "sy",
    "stress",
    "hfb",
    "sfr",
];
const OUTPUTS: &[&str] = &["head", "flux", "ghb", "stress", "sfr"];
fn partial(a: &State, i: usize, j: usize, axis: usize) -> f64 {
    let dh = a.head[i] - a.head[j];
    if axis == 2 || a.sat.is_empty() {
        dh
    } else {
        dh * a.sat[if dh > 0. { i } else { j }].0
    }
}

fn route_tangent(a: &State, d: &Fields, dh: &[f64], out: &mut Fields, mut rhs: Option<&mut [f64]>) {
    let seed = d.get("sfr");
    let mut target = out.get_mut("sfr");
    let mut routed = vec![0.; a.route.reaches.len()];
    for (i, r) in a.route.reaches.iter().enumerate() {
        let mut dir = [0.; 8];
        for j in 0..7 {
            dir[j + 1] = val(seed, i * 7 + j);
        }
        dir[0] = r.cell.map_or(0., |p| dh[p]);
        for &(p, w) in &r.parents {
            dir[1] += w * routed[p];
        }
        let apply = |s: &[f64]| s.iter().zip(dir).map(|(a, b)| a * b).sum::<f64>();
        routed[i] = apply(&r.dout);
        let gain = apply(&r.dgain);
        if let Some(ref mut b) = rhs {
            if let Some(p) = r.cell {
                b[p] -= gain;
            }
        }
        if let Some(x) = &mut target {
            x[4 * i..4 * i + 4].copy_from_slice(&[apply(&r.ddepth), routed[i], gain, dir[1]]);
        }
    }
}
fn route_reverse(
    a: &State,
    d: &Fields,
    mut heads: Option<&mut [f64]>,
    lambda: Option<&[f64]>,
    out: &mut Fields,
) {
    let seed = d.get("sfr");
    let mut target = out.get_mut("sfr");
    let mut routed = vec![0.; a.route.reaches.len()];
    for (i, r) in a.route.reaches.iter().enumerate().rev() {
        let depth = val(seed, 4 * i);
        let q = val(seed, 4 * i + 1) + routed[i];
        let gain = val(seed, 4 * i + 2) - lambda.zip(r.cell).map_or(0., |(l, p)| l[p]);
        let apply = |j: usize| depth * r.ddepth[j] + q * r.dout[j] + gain * r.dgain[j];
        let u = apply(1) + val(seed, 4 * i + 3);
        for &(p, w) in &r.parents {
            routed[p] += w * u;
        }
        if let Some(ref mut b) = heads {
            if let Some(p) = r.cell {
                b[p] += apply(0);
            }
        }
        add(&mut target, 7 * i, u);
        for j in 2..8 {
            add(&mut target, 7 * i + j - 1, apply(j));
        }
    }
}

impl Model {
    fn field_size(&self, s: &Step, name: &str, input: bool) -> Result<usize> {
        ensure!(
            if input { INPUTS } else { OUTPUTS }.contains(&name),
            format!("unsupported derivative field {name}")
        );
        Ok(match name {
            "conductivity" | "flux" => 3 * self.size(),
            "stress" => s.stresses.len() * if input { 4 } else { 1 },
            "hfb" => self.grid.barriers.len(),
            "sfr" => s.streams.reaches.len() * if input { 7 } else { 4 },
            _ => self.size(),
        })
    }
    pub fn action(&mut self, d: &Fields, fields: &[String], reverse: bool) -> Result<Action> {
        let s = self.step.as_ref().ok_or("no accepted state")?;
        for (k, v) in d {
            ensure!(
                v.len() == self.field_size(s, k, !reverse)? && v.iter().all(|x| x.is_finite()),
                "invalid derivative seed"
            );
        }
        let mut out = Fields::new();
        for key in fields {
            out.insert(key.clone(), vec![0.; self.field_size(s, key, reverse)?]);
        }
        let a = self.accepted.take().ok_or("no accepted state")?;
        let s = self.step.take().unwrap();
        let ans = self.differentiate(&a, &s, d, out, reverse);
        self.accepted = Some(a);
        self.step = Some(s);
        ans
    }
    fn differentiate(
        &mut self,
        a: &State,
        s: &Step,
        d: &Fields,
        mut out: Fields,
        reverse: bool,
    ) -> Result<Action> {
        let n = self.size();
        let mut h = vec![0.; n];
        let mut b = vec![0.; n];
        // Resolve names once. A sparse choice of inputs or outputs should
        // not require a string hash for every cell and face.
        let [heads, ghb, flux, stress] = ["head", "ghb", "flux", "stress"].map(|name| d.get(name));
        let [fixed, source, gh, gc, previous, ss, sy, k, wall] = [
            "fixed",
            "source",
            "ghb_head",
            "ghb_conductance",
            "previous",
            "ss",
            "sy",
            "conductivity",
            "hfb",
        ]
        .map(|name| d.get(name));
        if reverse {
            for (i, x) in b.iter_mut().enumerate() {
                if self.grid.status[i] > 0 {
                    *x = val(heads, i) + s.ghb[i] * val(ghb, i);
                }
            }
            if let Some(weights) = flux {
                for (e, (link, f)) in self.links.iter().zip(self.faces.iter()).enumerate() {
                    let (i, j, axis) = link.indices();
                    let [l, r] = a.face_slope(e, f.c);
                    let w = weights[3 * i + axis];
                    b[i] += w * l;
                    b[j] += w * r;
                }
            }
        } else {
            for i in 0..n {
                match self.grid.status[i] {
                    2 => h[i] = val(fixed, i),
                    1 => {
                        let [old, ds, dy] = a.storage_slope(i);
                        b[i] = val(source, i) + s.ghb[i] * val(gh, i)
                            - (a.head[i] - s.ghb_head[i]) * val(gc, i)
                            - old * val(previous, i)
                            - ds * val(ss, i)
                            - dy * val(sy, i);
                    }
                    _ => {}
                }
            }
            // Save the direct contribution in its output slot only if requested.
            let mut direct = out.get_mut("flux");
            if fixed.is_some() || k.is_some() || wall.is_some() {
                for (e, (link, f)) in self.links.iter().zip(self.faces.iter()).enumerate() {
                    let (i, j, axis) = link.indices();
                    let [l, r] = a.face_slope(e, f.c);
                    let dc = f.dk[0] * val(k, 3 * i + axis)
                        + f.dk[1] * val(k, 3 * j + axis)
                        + link.wall().map_or(0., |p| f.dw * val(wall, p));
                    let part = dc * partial(a, i, j, axis);
                    if let Some(x) = &mut direct {
                        x[3 * i + axis] = part;
                    }
                    let q = part + l * h[i] + r * h[j];
                    b[i] -= q;
                    b[j] += q;
                }
            }
        }
        if let Some(seed) = stress {
            for (p, t) in s.stresses.iter().enumerate() {
                let i = t.cell;
                let (_, slope, par) = t.eval(a.head[i]);
                if reverse {
                    b[i] += slope * seed[p];
                } else {
                    for j in 0..4 {
                        b[i] -= par[j] * seed[4 * p + j];
                    }
                }
            }
        }
        if reverse {
            route_reverse(a, d, Some(&mut b), None, &mut Fields::new());
        } else {
            route_tangent(a, d, &h, &mut Fields::new(), Some(&mut b));
        }
        let rhs: Field = self.ids.iter().map(|&i| b[i]).collect();
        let sol = self.linear(a, &rhs, reverse, self.opts.linear_tol)?;
        for (&i, &v) in self.ids.iter().zip(&sol.x) {
            h[i] = v;
        }
        if reverse {
            let [mut fixed, mut source, mut old, mut ss, mut sy, mut gh, mut gc, mut k, mut wall] =
                out.get_disjoint_mut([
                    "fixed",
                    "source",
                    "previous",
                    "ss",
                    "sy",
                    "ghb_head",
                    "ghb_conductance",
                    "conductivity",
                    "hfb",
                ]);
            if let Some(x) = &mut fixed {
                for (i, &status) in self.grid.status.iter().enumerate() {
                    if status == 2 {
                        x[i] = b[i];
                    }
                }
            }
            if source.is_some()
                || old.is_some()
                || ss.is_some()
                || sy.is_some()
                || gh.is_some()
                || gc.is_some()
            {
                for &i in self.ids.iter() {
                    let [dp, ds, dy] = a.storage_slope(i);
                    add(&mut source, i, h[i]);
                    add(&mut old, i, -h[i] * dp);
                    add(&mut ss, i, -h[i] * ds);
                    add(&mut sy, i, -h[i] * dy);
                    let w = val(ghb, i) - h[i];
                    add(&mut gh, i, -s.ghb[i] * w);
                    add(&mut gc, i, (a.head[i] - s.ghb_head[i]) * w);
                }
            }
            if k.is_some() || fixed.is_some() || wall.is_some() {
                for (e, (link, f)) in self.links.iter().zip(self.faces.iter()).enumerate() {
                    let (i, j, axis) = link.indices();
                    let w = val(flux, 3 * i + axis) - h[i] + h[j];
                    let q = w * partial(a, i, j, axis);
                    add(&mut k, 3 * i + axis, q * f.dk[0]);
                    add(&mut k, 3 * j + axis, q * f.dk[1]);
                    if let Some(p) = link.wall() {
                        add(&mut wall, p, q * f.dw);
                    }
                    if let Some(x) = &mut fixed {
                        let [l, r] = a.face_slope(e, f.c);
                        if self.grid.status[i] == 2 {
                            x[i] += h[j] * l;
                        }
                        if self.grid.status[j] == 2 {
                            x[j] -= h[i] * r;
                        }
                    }
                }
            }
        } else {
            if let Some(x) = out.get_mut("head") {
                x.copy_from_slice(&h);
            }
            if let Some(x) = out.get_mut("ghb") {
                for &i in self.ids.iter() {
                    x[i] =
                        s.ghb[i] * (h[i] - val(gh, i)) + (a.head[i] - s.ghb_head[i]) * val(gc, i);
                }
            }
            if let Some(x) = out.get_mut("flux") {
                for (e, (link, f)) in self.links.iter().zip(self.faces.iter()).enumerate() {
                    let (i, j, axis) = link.indices();
                    let [l, r] = a.face_slope(e, f.c);
                    let pos = 3 * i + axis;
                    x[pos] = x[pos] + l * h[i] + r * h[j];
                }
            }
        }
        if let Some(x) = out.get_mut("stress") {
            for (p, t) in s.stresses.iter().enumerate() {
                let i = t.cell;
                let (_, slope, par) = t.eval(a.head[i]);
                if reverse {
                    for j in 0..4 {
                        x[4 * p + j] = par[j] * (val(stress, p) - h[i]);
                    }
                } else {
                    x[p] =
                        slope * h[i] + (0..4).map(|j| par[j] * val(stress, 4 * p + j)).sum::<f64>();
                }
            }
        }
        if reverse {
            route_reverse(a, d, None, Some(&h), &mut out);
        } else {
            route_tangent(a, d, &h, &mut out, None);
        }
        ensure!(
            out.values().flatten().all(|v| v.is_finite()),
            "nonfinite derivative"
        );
        Ok(Action {
            values: out,
            iterations: sol.it,
            relative: sol.relative,
        })
    }
    pub fn objective_gradient(
        &mut self,
        residual: &[f64],
        weights: &[f64],
        fields: &[String],
    ) -> Result<(f64, Action)> {
        ensure!(
            residual.len() == self.size() && weights.len() == self.size(),
            "invalid loss shape"
        );
        let mut cost = 0.;
        let seed: Field = residual
            .iter()
            .zip(weights)
            .map(|(&r, &w)| {
                cost += 0.5 * (r * w).powi(2);
                r * w * w
            })
            .collect();
        ensure!(cost.is_finite(), "invalid objective");
        Ok((
            cost,
            self.action(&HashMap::from([("head".to_string(), seed)]), fields, true)?,
        ))
    }
}
