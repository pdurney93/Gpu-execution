// SPDX-License-Identifier: AGPL-3.0-only
//! Fixed-branch signed reconstruction including skew corrections.
use super::*;

fn limited<const N: usize>(a: Jet<N>, b: Jet<N>, mc: bool) -> Jet<N> {
    if a.x * b.x <= 0. {
        return Jet::constant(0.);
    }
    let m = if a.x.abs() < b.x.abs() { a } else { b };
    if !mc {
        m
    } else if 2. * m.x.abs() < 0.5 * (a.x + b.x).abs() {
        2. * m
    } else {
        0.5 * (a + b)
    }
}

fn slope<const N: usize>(a: Slope<N>, b: Slope<N>, mc: bool) -> Slope<N> {
    let mut z = limited(a[1], b[1], mc);
    let mut h = limited(a[0] + a[1], b[0] + b[1], mc);
    let bound = if a[1].x.abs() < b[1].x.abs() {
        a[1]
    } else {
        b[1]
    };
    if z.x.abs() > bound.x.abs() {
        h = h * (bound / z);
        z = bound;
    }
    [h, z, limited(a[2], b[2], mc), limited(a[3], b[3], mc)]
}

fn jump<const R: bool>(v: &mut [f64], l: Layout, id: usize, k: usize, weight: f64, q: Q) {
    let from = l.cell(k);
    add::<R>(v, id, from, weight);
    add::<R>(v, id + 1, l.param(k, 0), weight);
    for j in 1..3 {
        add::<R>(v, id + 1 + j, from + j, weight / q[0]);
        add::<R>(v, id + 1 + j, from, -weight * (q[j] / q[0]) / q[0]);
    }
}

fn spread<const R: bool>(e: &Engine, l: Layout, i: usize, v: &mut [f64]) {
    for link in e.mesh.row(i) {
        let j = link.other();
        if j == NONE || e.base[e.active.cell[j]].q[0] <= e.mesh.physics.dry {
            continue;
        }
        let id = l.end + 4 * (2 * link.axis() + 1 - link.side());
        jump::<R>(v, l, id, i, -link.metric, e.base[e.active.cell[i]].q);
        jump::<R>(v, l, id, j, link.metric, e.base[e.active.cell[j]].q);
    }
}

pub(super) fn apply<const N: usize, const R: bool>(
    e: &Engine,
    l: Layout,
    i: usize,
    dt: f64,
    v: &mut [f64],
) {
    let from = l.cell(i);
    let at = from + 4;
    if R && v[at..at + 11] == [0.; 11] {
        return;
    }
    // This includes the accepted first-order positivity trace.
    if e.mid[e.active.cell[i]].slopes == [[0.; 4]; 2] {
        if !R {
            v[at..at + 11].fill(0.);
        }
        for j in 0..3 {
            add::<R>(v, at + j, from + j, 1.);
        }
        if R {
            v[at..at + 11].fill(0.);
        }
        return;
    }
    let mesh = &e.mesh;
    let site = &mesh.sites[i];
    let q = e.base[e.active.cell[i]].q;
    let mut complete = site.complete;
    let mut mc = mesh.rule != 0;
    let mut d = [[0.; 4]; 4];
    for link in mesh.row(i) {
        let j = link.other();
        if j == NONE {
            continue;
        }
        let axis = link.axis();
        let other = e.base[e.active.cell[j]].q;
        if other[0] <= mesh.physics.dry {
            complete &= !(1 << axis);
            continue;
        }
        if mesh.rule == 2 && mc && math::compression(q, other, link, axis, mesh.physics.gravity) {
            mc = false;
        }
        let k = 2 * axis + 1 - link.side();
        let diff = [
            other[0] - q[0],
            mesh.sites[j].bed - site.bed,
            other[1] / other[0] - q[1] / q[0],
            other[2] / other[0] - q[2] / q[0],
        ];
        for t in 0..4 {
            d[k][t] += link.metric * diff[t];
        }
    }
    if R && (complete != 3 || site.skew == [0.; 4]) {
        pull(e, l, i, dt, v, d, mc, complete);
        return;
    }
    v[l.end..l.end + 16].fill(0.);
    if !R {
        spread::<false>(e, l, i, v);
    }
    let mut a = Local::<N>::new(v);
    let h = a.input(from, q[0]);
    let m = a.input(from + 1, q[1]);
    let n = a.input(from + 2, q[2]);
    let u = m / h;
    let w = n / h;
    let zero = [Jet::constant(0.); 4];
    let mut delta = [zero; 4];
    for j in 0..4 {
        for t in 0..4 {
            delta[j][t] = a.input(l.end + 4 * j + t, d[j][t]);
        }
    }
    let skew = site.skew;
    if complete == 3 && skew != [0.; 4] {
        let kx = 0.5 * (skew[0] + skew[1]);
        let ky = 0.5 * (skew[2] + skew[3]);
        let inv = 1. / (1. - kx * ky);
        for t in 0..4 {
            let x = 0.5 * (delta[0][t] + delta[1][t]);
            let y = 0.5 * (delta[2][t] + delta[3][t]);
            let gx = inv * (x - kx * y);
            let gy = inv * (y - ky * x);
            for j in 0..4 {
                delta[j][t] = delta[j][t] - skew[j] * if j < 2 { gy } else { gx };
            }
        }
    }
    let x = if complete & 1 != 0 {
        slope(delta[0], delta[1], mc)
    } else {
        zero
    };
    let y = if complete & 2 != 0 {
        slope(delta[2], delta[3], mc)
    } else {
        zero
    };
    let (tx, ty) = (0.5 * dt / site.width[0], 0.5 * dt / site.width[1]);
    let g = mesh.physics.gravity;
    let dh = -tx * (u * (x[0] - x[1]) + h * x[2]) - ty * (w * (y[0] - y[1]) + h * y[3]);
    let du = -tx * (u * x[2] + g * x[0]) - ty * w * y[2];
    let dw = -tx * u * x[3] - ty * (w * y[3] + g * y[0]);
    a.output(
        [
            at,
            at + 1,
            at + 2,
            at + 3,
            at + 4,
            at + 5,
            at + 6,
            at + 7,
            at + 8,
            at + 9,
            at + 10,
        ],
        [
            h + dh,
            m + (u * dh + h * du),
            n + (w * dh + h * dw),
            x[0],
            x[1],
            x[2],
            x[3],
            y[0],
            y[1],
            y[2],
            y[3],
        ],
    );
    if R {
        spread::<true>(e, l, i, v);
    }
}

// Regular cells and incomplete directions have no cross-axis skew
// correction. Transpose the midpoint directly, then reuse the structured
// limited free-surface and bed pullback. The full local Jacobian above
// remains the reference for skewed split faces.
fn pull(
    e: &Engine,
    l: Layout,
    i: usize,
    dt: f64,
    v: &mut [f64],
    mut d: [[f64; 4]; 4],
    mc: bool,
    complete: usize,
) {
    let id = e.active.cell[i];
    let [x, y] = e.mid[id].slopes;
    let [h, m, n] = e.base[id].q;
    let u = m / h;
    let w = n / h;
    let [dx, dy] = e.mesh.sites[i].width;
    let tx = -0.5 * dt / dx;
    let ty = -0.5 * dt / dy;
    let g = e.mesh.physics.gravity;
    let hx = x[0] - x[1];
    let hy = y[0] - y[1];
    let dh = tx * (u * hx + h * x[2]) + ty * (w * hy + h * y[3]);
    let du = tx * (u * x[2] + g * x[0]) + ty * w * y[2];
    let dw = tx * u * x[3] + ty * (w * y[3] + g * y[0]);

    let from = l.cell(i);
    let mut seed = Local::<19>::new(v).consume::<11>(from + 4);
    let [h0, dm, dn] = [seed[0], seed[1], seed[2]];
    let a = h0 + dm * u + dn * w;
    let b = h * dm;
    let c = h * dn;
    let horizontal = dm * dh + tx * (a * hx + b * x[2] + c * x[3]);
    let vertical = dn * dh + ty * (a * hy + b * y[2] + c * y[3]);
    v[from] += h0 + dm * du + dn * dw + a * (tx * x[2] + ty * y[3])
        - (horizontal * u + vertical * w) / h;
    v[from + 1] += dm + horizontal / h;
    v[from + 2] += dn + vertical / h;

    seed[3] += tx * (a * u + b * g);
    seed[4] -= tx * a * u;
    seed[5] += tx * (a * h + b * u);
    seed[6] += tx * c * u;
    seed[7] += ty * (a * w + c * g);
    seed[8] -= ty * a * w;
    seed[9] += ty * b * w;
    seed[10] += ty * (a * h + c * w);
    v[l.end..l.end + 16].fill(0.);
    for axis in 0..2 {
        if complete & (1 << axis) == 0 {
            continue;
        }
        let j = 2 * axis;
        let k = 3 + 4 * axis;
        d[j][0] += d[j][1];
        d[j + 1][0] += d[j + 1][1];
        let weights = [seed[k], seed[k + 1], seed[k + 2], seed[k + 3]];
        let sensitivities = crate::linear::limit_transpose(d[j], d[j + 1], mc, weights);
        for (side, mut row) in sensitivities.into_iter().enumerate() {
            row[1] += row[0];
            let at = l.end + 4 * (j + side);
            v[at..at + 4].copy_from_slice(&row);
        }
    }
    spread::<true>(e, l, i, v);
}
