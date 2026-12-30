// SPDX-License-Identifier: AGPL-3.0-only
//! Two drag evaluations around the local mass exchange. Cell sources
//! act in metres, whereas all four accounting fields are cubic metres.
use super::*;

fn exchange<const N: usize>(
    a: &mut Local<N>,
    e: &Engine,
    l: Layout,
    i: usize,
    dt: f64,
    q: Vector<N>,
) -> (Vector<N>, Jet<N>) {
    let site = &e.mesh.sites[i];
    let p = e.mesh.physics;
    let n = a.input(l.param(i, 1), site.control.n);
    let rain = a.input(l.param(i, 2), site.control.rain);
    let sink = a.input(l.param(i, 3), site.control.sink);
    let mut q = crate::linear::drag_law(p.gravity, p.dry, false, q, n, 0.25 * dt);
    let added = 0.5 * dt * rain;
    let supply = q[0] + added;
    let zero = Jet::constant(0.);
    let taken = supply.min(0.5 * dt * sink);
    let h = supply - taken;
    if h.x <= p.dry || q[0].x == 0. {
        q = [h, zero, zero];
    } else if taken.x != 0. {
        let delta = added - taken;
        let mut inv = Jet::constant(2.) / (q[0] + h);
        if delta.x.abs() > 1e-5 * q[0].x {
            let r = delta / (q[0] + h);
            if r.x.abs() < 0.01 {
                let rr = r * r;
                inv = inv
                    * (Jet::constant(1.)
                        + rr * (Jet::constant(1. / 3.) + rr * (Jet::constant(0.2) + rr / 7.)));
            } else {
                let ratio = h / q[0];
                inv = ratio.unary(ratio.x.ln(), 1. / ratio.x) / delta;
            }
        }
        let x = taken * inv;
        let scale = if x.x < 1. / 256. {
            let one = Jet::constant(1.);
            one - x
                * (one
                    - x * (Jet::constant(0.5)
                        - x * (Jet::constant(1. / 6.) - x * (Jet::constant(1. / 24.) - x / 120.))))
        } else {
            (-x).exp()
        };
        q = [h, q[1] * scale, q[2] * scale];
    } else {
        q[0] = h;
    }
    (
        crate::linear::drag_law(p.gravity, p.dry, false, q, n, 0.25 * dt),
        taken * site.area,
    )
}

pub(super) fn start<const N: usize>(e: &Engine, l: Layout, i: usize, dt: f64, v: &mut [f64]) {
    let at = l.cell(i);
    if N != 1 && v[at..at + 4] == [0.; 4] {
        return;
    }
    let mut map = Local::<N>::new(v);
    let mut q = [Jet::constant(0.); 3];
    for j in 0..3 {
        q[j] = map.input(l.q(i)[j], e.state[i].q[j]);
    }
    let (q, loss) = exchange(&mut map, e, l, i, dt, q);
    map.output([at, at + 1, at + 2, at + 3], [q[0], q[1], q[2], loss]);
}

fn budget<const R: bool>(e: &Engine, l: Layout, raw: &[Interface], dt: f64, v: &mut [f64]) {
    for (p, &i) in e.active.ids.iter().enumerate() {
        let factor = e.donor[p];
        if factor >= 1. {
            continue;
        }
        let out = l.cell(i) + 15;
        if !R {
            v[out] = 0.;
        }
        let mut total = 0.;
        for link in e.mesh.row(i) {
            let f = e.active.edge[link.face()];
            if f == NONE {
                continue;
            }
            let q = raw[f].face.flux[0] * link.span;
            total += (if link.side() == 0 { q } else { -q }).max(0.);
        }
        add::<R>(v, out, l.cell(i), e.mesh.sites[i].area / (dt * total));
        for link in e.mesh.row(i) {
            let k = link.face();
            let rate = if link.side() == 0 {
                link.span
            } else {
                -link.span
            };
            let f = e.active.edge[k];
            if f != NONE && raw[f].face.flux[0] * rate > 0. {
                add::<R>(v, out, l.face(k), -factor * rate / total);
            }
        }
        if R {
            v[out] = 0.;
        }
    }
}

pub(super) fn donors<const R: bool>(
    e: &Engine,
    l: Layout,
    raw: &[Interface],
    dt: f64,
    v: &mut [f64],
) {
    if !R {
        budget::<false>(e, l, raw, dt, v);
    }
    for (&k, f) in e.active.faces.iter().zip(raw) {
        let flux = f.face.flux;
        let donor = e.mesh.edges[k].ends[usize::from(flux[0] < 0.)];
        if donor == NONE || e.donor[e.active.cell[donor]] >= 1. {
            continue;
        }
        let scale = l.cell(donor) + 15;
        for t in 0..3 {
            let field = l.face(k) + t;
            if R {
                add::<true>(v, field, scale, flux[t]);
            }
            v[field] *= e.donor[e.active.cell[donor]];
            if !R {
                add::<false>(v, field, scale, flux[t]);
            }
        }
    }
    if R {
        budget::<true>(e, l, raw, dt, v);
    }
}

// Gather the accepted signed face changes. The number of neighbours is
// arbitrary on split sides. Their contributions remain linear even at a
// hanging node, so no variable-width local Jacobian is required.
fn balance<const R: bool>(
    e: &Engine,
    l: Layout,
    i: usize,
    dt: f64,
    v: &mut [f64],
    active: bool,
    wet: bool,
) {
    let h = l.end;
    let area = e.mesh.sites[i].area;
    let first = l.cell(i);
    if active {
        add::<R>(v, h, first, 1.);
    }
    if wet {
        add::<R>(v, h + 1, first + 1, 1.);
        add::<R>(v, h + 2, first + 2, 1.);
    }
    for link in e.mesh.row(i) {
        let k = link.face();
        let p = e.active.edge[k];
        if p == NONE {
            continue;
        }
        let sign = if link.side() == 0 { -1. } else { 1. };
        let field = l.face(k);
        let value = sign * dt * link.span;
        let scale = value / area;
        if active {
            add::<R>(v, h, field, scale);
        }
        if wet {
            add::<R>(v, h + 1, field + 1, scale);
            add::<R>(v, h + 2, field + 2, scale);
            add::<R>(v, h + 1 + link.axis(), field + 3 + link.side(), -scale);
        }
        if k >= l.interior {
            let flow = value * e.faces[p].face.flux[0];
            if flow > 0. {
                add::<R>(v, 5 * l.n + i, field, value);
            }
            if flow < 0. {
                add::<R>(v, 6 * l.n + i, field, -value);
            }
        }
    }
    add::<R>(v, 3 * l.n + i, l.param(i, 2), dt * area);
    add::<R>(v, 4 * l.n + i, first + 3, 1.);
}

// Even off the primal support, a perturbation of rain or sink can
// change a ledger. Apply both half sources at h=rain=0, including
// min(supply, demand) choosing demand at a tie. The intervening zero
// volume clip has zero slope. No active face touches this cell.
fn isolated<const R: bool>(e: &Engine, l: Layout, i: usize, dt: f64, v: &mut [f64]) {
    let [h, x, y] = l.q(i);
    let rain = l.param(i, 2);
    let sink = l.param(i, 3);
    let added = 3 * l.n + i;
    let loss = 4 * l.n + i;
    let site = &e.mesh.sites[i];
    let factor = dt * site.area;
    if R {
        v[rain] += factor * v[added];
        if site.control.sink > 0. {
            v[rain] += factor * v[loss];
            v[h] = site.area * v[loss];
        } else {
            v[rain] += 0.5 * dt * v[h];
            v[sink] += factor * v[loss] - 0.5 * dt * v[h];
            v[h] = 0.;
        }
    } else {
        v[added] += factor * v[rain];
        if site.control.sink > 0. {
            v[loss] += site.area * v[h] + factor * v[rain];
            v[h] = 0.;
        } else {
            v[loss] += factor * v[sink];
            v[h] = 0.5 * dt * (v[rain] - v[sink]);
        }
    }
    v[x] = 0.;
    v[y] = 0.;
}

fn empty_cell(v: &[f64], i: usize, n: usize) -> bool {
    for j in 0..7 {
        if v[i + j * n] != 0. {
            return false;
        }
    }
    true
}

pub(super) fn finish<const N: usize, const R: bool>(e: &Engine, l: Layout, dt: f64, v: &mut [f64]) {
    for &k in &e.active.faces {
        if !R || v[l.volume(k)] != 0. {
            add::<R>(v, l.volume(k), l.face(k), e.mesh.edges[k].span * dt);
        }
    }
    for i in 0..l.n {
        // A face-volume seed is already on the face. Only depth, momentum
        // and the four cumulative exchanges can enter through this cell.
        if R && empty_cell(v, i, l.n) {
            continue;
        }
        let pos = e.active.cell[i];
        if pos == NONE {
            isolated::<R>(e, l, i, dt, v);
            continue;
        }
        let area = e.mesh.sites[i].area;
        let mut q = e.base[pos].q;
        let mut volume = q[0] * area;
        for link in e.mesh.row(i) {
            let f = e.active.edge[link.face()];
            if f == NONE {
                continue;
            }
            let face = e.faces[f].face;
            let mut flux = face.flux;
            let sign = if link.side() == 0 { -1. } else { 1. };
            volume += sign * (flux[0] * link.span * dt);
            flux[1 + link.axis()] -= face.pressure[link.side()];
            let factor = sign * dt * link.span / area;
            q[1] += factor * flux[1];
            q[2] += factor * flux[2];
        }
        q[0] = volume.max(0.) / area;
        let wet = q[0] > e.mesh.physics.dry;
        if !wet {
            q[1] = 0.;
            q[2] = 0.;
        }
        let h = l.end;
        v[h..h + 4].fill(0.);
        if !R {
            balance::<false>(e, l, i, dt, v, volume > 0., wet);
        } else {
            v[h + 3] = v[4 * l.n + i];
        }
        let mut map = Local::<N>::new(v);
        let mut state = [Jet::constant(0.); 3];
        for t in 0..3 {
            state[t] = map.input(h + t, q[t]);
        }
        let (a, loss) = exchange(&mut map, e, l, i, dt, state);
        let [depth, x, y] = l.q(i);
        map.output([depth, x, y, h + 3], [a[0], a[1], a[2], loss]);
        if R {
            balance::<true>(e, l, i, dt, v, volume > 0., wet);
        } else {
            v[4 * l.n + i] += v[h + 3];
        }
    }
}
