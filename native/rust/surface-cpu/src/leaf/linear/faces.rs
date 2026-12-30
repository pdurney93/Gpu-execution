// SPDX-License-Identifier: AGPL-3.0-only
//! Signed hydrostatic cuts and local boundary laws. Interior Riemann
//! derivatives share the structured solver's contact-HLL implementation.
use super::*;
mod transpose;

fn side<const N: usize>(
    map: &mut Local<N>,
    e: &Engine,
    l: Layout,
    i: usize,
    x: f64,
    y: f64,
) -> (Vector<N>, Slope<N>, Jet<N>) {
    let mid = e.mid[e.active.cell[i]];
    let first = l.cell(i) + 4;
    let mut q = [Jet::constant(0.); 3];
    let mut d = [Jet::constant(0.); 4];
    for t in 0..3 {
        q[t] = map.input(first + t, mid.q[t]);
    }
    for t in 0..4 {
        d[t] = x * map.input(first + 3 + t, mid.slopes[0][t])
            + y * map.input(first + 7 + t, mid.slopes[1][t]);
    }
    let z = map.input(l.param(i, 0), e.mesh.sites[i].bed);
    (q, d, z)
}

fn cut<const N: usize>(
    q: Vector<N>,
    d: Slope<N>,
    rise: Jet<N>,
    axis: usize,
    dry: f64,
) -> Vector<N> {
    let dh = d[0] - d[1];
    let h = q[0] + dh;
    let depth = (h - rise.positive()).positive();
    let zero = Jet::constant(0.);
    if h.x <= dry || q[0].x <= dry {
        return [depth, zero, zero];
    }
    let r = Jet::constant(1.) / q[0];
    [
        depth,
        (q[1 + axis] + (q[0] - dh) * d[2 + axis]) * r,
        (q[2 - axis] + (q[0] - dh) * d[3 - axis]) * r,
    ]
}

fn power<const N: usize>(x: Jet<N>, exponent: f64) -> Jet<N> {
    let y = x.x.powf(exponent);
    x.unary(y, exponent * y / x.x)
}

fn inflow<const N: usize>(q: Jet<N>, sign: f64, inside: Vector<N>, g: f64) -> Vector<N> {
    let invariant = sign * inside[1] - 2. * (g * inside[0]).sqrt();
    let critical = power(g * q, 1. / 3.);
    let mut c = critical;
    if invariant.x < -critical.x {
        c = critical.max(-invariant / 2.);
        for _ in 0..6 {
            let speed = g * q / (c * c);
            c = c - (2. * c - speed + invariant) / (Jet::constant(2.) + 2. * speed / c);
        }
    }
    let h = c * c / g;
    [sign * q, q * (q / h) + 0.5 * g * h * h, Jet::constant(0.)]
}

fn normal<const N: usize>(factor: Jet<N>, sign: f64, inside: Vector<N>, g: f64) -> Vector<N> {
    let mut h = inside[0];
    let zero = Jet::constant(0.);
    if h.x <= 0. {
        return [zero; 3];
    }
    let mut u = sign * inside[1];
    let wave = (g * h).sqrt();
    if u.x < wave.x {
        let invariant = u + 2. * wave;
        if invariant.x <= 0. {
            u = zero;
        } else {
            let critical = invariant / 3.;
            let mut c = invariant / 2.;
            let exponent = f64::from(2.0_f32 / 3.);
            let gradient = f64::from(4.0_f32 / 3.);
            for _ in 0..5 {
                let speed = factor * power(c * c / g, exponent);
                c = critical.max(
                    c - (speed + 2. * c - invariant) / (Jet::constant(2.) + gradient * speed / c),
                );
            }
            h = c * c / g;
            u = (invariant - 2. * c).positive();
        }
    }
    let q = sign * h * u;
    [q, h * u * u + 0.5 * g * h * h, q * inside[2]]
}

pub(super) fn apply<const N: usize>(e: &Engine, l: Layout, k: usize, v: &mut [f64]) {
    let at = l.face(k);
    if N != 1 && v[at..at + 5] == [0.; 5] {
        return;
    }
    let edge = &e.mesh.edges[k];
    let [a, b] = edge.ends;
    let i = if a == NONE { b } else { a };
    let j = if b == NONE { a } else { b };
    if edge.kind <= 2 && e.mid[e.active.cell[i]].q[0] == 0. && e.mid[e.active.cell[j]].q[0] == 0. {
        v[at..at + 5].fill(0.);
        return;
    }
    if N != 1 && edge.kind == 0 {
        return transpose::pull(e, l, k, v);
    }
    let p = e.mesh.physics;
    let g = p.gravity;
    let zero = Jet::constant(0.);
    let mut map = Local::<N>::new(v);
    let [x, y, xx, yy] = edge.offset;
    let (ql, dl, zl) = side(&mut map, e, l, i, x, y);
    let (qr, dr, zr) = side(&mut map, e, l, j, xx, yy);
    let jump = if edge.kind == 0 {
        (zr - zl) + (dr[1] - dl[1])
    } else {
        zero
    };
    let mut left = cut(ql, dl, jump, edge.axis, p.dry);
    let mut right = cut(qr, dr, -jump, edge.axis, p.dry);
    let inside = if a == NONE { right } else { left };
    let control = if edge.kind >= 3 {
        map.input(l.exterior(k), edge.value)
    } else {
        zero
    };
    if edge.kind != 0 {
        let mut ghost = inside;
        if edge.kind == 1 {
            ghost[1] = -ghost[1];
        }
        if edge.kind == 3 {
            let h = (control - zl - if a == NONE { dr[1] } else { dl[1] }).positive();
            ghost = [h, zero, zero];
            if h.x > p.dry && inside[0].x > p.dry {
                for t in 1..3 {
                    ghost[t] = (inside[t] * inside[0] / inside[0]) * h * (Jet::constant(1.) / h);
                }
            }
        }
        if a == NONE {
            left = ghost;
        } else {
            right = ghost;
        }
    }
    let pressure = [
        g * (0.5 * left[0] * left[0] - dl[0] * (ql[0] + 0.5 * (dl[0] - dl[1]))),
        g * (0.5 * right[0] * right[0] - dr[0] * (qr[0] + 0.5 * (dr[0] - dr[1]))),
    ];
    let sign = if a == NONE { 1. } else { -1. };
    let mut flux = match edge.kind {
        4 => inflow(control, sign, inside, g),
        5 => normal(control, -sign, inside, g),
        _ => {
            let f = crate::linear::contact(left, right, g, p.dry, false);
            [f[0], f[1], f[2]]
        }
    };
    if edge.kind == 1 {
        flux = [zero, flux[1], zero];
    }
    if edge.kind == 2 && sign * flux[0].x > 0. {
        flux = [zero, pressure[usize::from(a == NONE)], zero];
    }
    if edge.axis == 1 {
        flux.swap(1, 2);
    }
    map.output(
        [at, at + 1, at + 2, at + 3, at + 4],
        [flux[0], flux[1], flux[2], pressure[0], pressure[1]],
    );
}
