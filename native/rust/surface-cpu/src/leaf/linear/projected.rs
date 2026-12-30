// SPDX-License-Identifier: AGPL-3.0-only
//! Fixed-branch actions for signed pressure faces. Differentiate the
//! converged volume system, using its original operator in both directions.
//! Adapted from FloodWarp by Lincoln Agritech Ltd and Patrick Durney.
use super::*;

fn abs<const N: usize>(value: Jet<N>) -> Jet<N> {
    if value.x > 0. {
        value
    } else if value.x < 0. {
        -value
    } else {
        Jet::constant(0.)
    }
}

#[derive(Clone, Copy)]
struct Side<const N: usize> {
    depth: Jet<N>,
    bed: Jet<N>,
    normal: Jet<N>,
    offset: Jet<N>,
    speed: Jet<N>,
}

fn side<const N: usize>(
    e: &Engine,
    l: Layout,
    map: &mut Local<N>,
    edge: &Edge,
    j: usize,
    tau: f64,
) -> Side<N> {
    let axis = edge.axis;
    let i = edge.ends[j];
    let pos = e.active.cell[i];
    let site = &e.mesh.sites[i];
    let h = map.input(l.cell(i), e.base[pos].q[0]);
    let bed = map.input(l.param(i, 0), site.bed);
    let p = &e.mid[pos];
    let start = l.cell(i) + 4;
    let depth = map.input(start, p.q[0]);
    let momentum = map.input(start + 1 + axis, p.q[1 + axis]);
    let mut d = [[Jet::constant(0.); 4]; 2];
    for t in 0..2 {
        for k in [0, 1, 2 + axis] {
            d[t][k] = map.input(start + 3 + 4 * t + k, p.slopes[t][k]);
        }
    }
    let normal = d[axis][0];
    let [x, y] = [edge.offset[2 * j], edge.offset[2 * j + 1]];
    let offset = edge.offset[2 * j + 1 - axis] * d[1 - axis][0];
    let mut delta = [Jet::constant(0.); 4];
    for k in [0, 1, 2 + axis] {
        delta[k] = x * d[0][k] + y * d[1][k];
    }
    let speed = (momentum + tau * e.mesh.physics.gravity * h * normal / site.width[axis]) / depth
        + (Jet::constant(1.) - (delta[0] - delta[1]) / depth) * delta[2 + axis];
    Side {
        depth: h,
        bed,
        normal,
        offset,
        speed,
    }
}

fn provisional<const N: usize>(e: &Engine, l: Layout, k: usize, dt: f64, v: &mut [f64]) {
    let at = l.face(k);
    if N != 1 && v[at..at + 5] == [0.; 5] {
        return;
    }
    let f = &e.mesh.edges[k];
    let axis = f.axis;
    let wa = e.mesh.sites[f.ends[0]].width[axis];
    let wb = e.mesh.sites[f.ends[1]].width[axis];
    let g = e.mesh.physics.gravity;
    let tau = 0.5 * dt;
    let mut map = Local::<N>::new(v);
    let a = side(e, l, &mut map, f, 0, tau);
    let b = side(e, l, &mut map, f, 1, tau);
    let dz = b.bed - a.bed;
    let jump = ((b.depth - a.depth) + dz) + (b.offset - a.offset);
    let h = 0.5 * (a.depth + b.depth - abs(dz));
    let speed = (wb * a.speed + wa * b.speed) / (wa + wb);
    let residual = jump - 0.5 * (a.normal + b.normal);
    let scale = tau * g * h / (0.5 * (wa + wb));
    let nu = Jet::constant(0.36 * wa.min(wb) / dt).min((g * h).sqrt());
    let flow = speed * h - 0.5 * nu.max(abs(speed)) * residual - scale * jump;
    let momentum = -0.5 * (nu - abs(speed)).positive() * h * (b.speed - a.speed);
    let weight = scale * tau * f.span;
    map.output(
        [at, at + 1, at + 2, at + 3, at + 4],
        [flow, momentum, weight, jump, h],
    );
}

pub(super) fn predict<const R: bool>(e: &Engine, l: Layout, dt: f64, v: &mut [f64]) {
    for &k in &e.active.faces {
        if e.pressure.is_some()
            && k < l.interior
            && e.faces[e.active.edge[k]].limit == f64::INFINITY
        {
            if R {
                provisional::<20>(e, l, k, dt, v);
            } else {
                provisional::<1>(e, l, k, dt, v);
            }
        } else if R {
            faces::apply::<25>(e, l, k, v);
        } else {
            faces::apply::<1>(e, l, k, v);
        }
    }
}

fn correct_face<const N: usize>(
    e: &Engine,
    p: &Projection,
    l: Layout,
    index: usize,
    dt: f64,
    v: &mut [f64],
) {
    let k = p.faces[index];
    let at = l.face(k);
    if N != 1 && v[at..at + 5] == [0.; 5] {
        return;
    }
    let f = &e.mesh.edges[k];
    let [a, b] = f.ends;
    let [i, j] = [p.row[a], p.row[b]];
    let mut map = Local::<N>::new(v);
    let start = l.end + 16;
    let da = map.input(start + i, p.cycle.delta[i]);
    let db = map.input(start + j, p.cycle.delta[j]);
    let raw = p.candidate[index];
    let value = map.input(at, raw.flux[0]);
    let momentum = map.input(at + 1, raw.flux[1]);
    let weight = map.input(at + 2, raw.flux[2]);
    let jump = map.input(at + 3, raw.pressure[0]) + 0.5 * (db - da);
    let depth = (map.input(at + 4, raw.pressure[1]) + 0.25 * (da + db)).positive();
    let flow = value - weight * (db - da) / (dt * f.span);
    let up = usize::from(flow.x < 0.);
    let cell = f.ends[up];
    let face = &e.mid[e.active.cell[cell]];
    let mid = l.cell(cell) + 4;
    let h = map.input(mid, face.q[0]);
    let mut flux = [flow; 3];
    for t in 1..3 {
        let q = map.input(mid + t, face.q[t]);
        let x = map.input(mid + 4 + t, face.slopes[0][1 + t]);
        let y = map.input(mid + 8 + t, face.slopes[1][1 + t]);
        let delta = f.offset[2 * up] * x + f.offset[2 * up + 1] * y;
        flux[t] = flow * (q / h + delta);
    }
    let axis = f.axis;
    let wa = e.mesh.sites[a].width[axis];
    let wb = e.mesh.sites[b].width[axis];
    let force = e.mesh.physics.gravity * depth * jump / (wa + wb);
    flux[1 + axis] = flux[1 + axis] + momentum;
    map.output(
        [at, at + 1, at + 2, at + 3, at + 4],
        [flux[0], flux[1], flux[2], -wa * force, wb * force],
    );
}

pub(super) fn correct<const R: bool>(e: &Engine, l: Layout, dt: f64, v: &mut [f64]) {
    let p = e.pressure.as_ref().unwrap();
    if R {
        v[l.end + 16..].fill(0.);
    }
    for (index, &k) in p.faces.iter().enumerate() {
        if e.faces[e.active.edge[k]].limit == f64::INFINITY {
            if R {
                correct_face::<14>(e, p, l, index, dt, v);
            } else {
                correct_face::<1>(e, p, l, index, dt, v);
            }
        }
    }
}

// A = area + B^T W B. The load includes the provisional flow through
// every side, including explicit interfaces and exterior boundaries.
// Isolated rows have zero load even if an exterior flux is prescribed.
fn assemble<const R: bool>(
    p: &mut Projection,
    m: &Mesh,
    set: &Active,
    faces: &[Interface],
    l: Layout,
    dt: f64,
    v: &mut [f64],
) {
    let first = l.end + 16;
    for (j, &i) in p.ids.iter().enumerate() {
        if !p.loaded[j] {
            continue;
        }
        let mut load = 0.;
        for link in m.row(i) {
            let at = l.face(link.face());
            let span = if link.side() == 0 {
                -link.span
            } else {
                link.span
            };
            if R {
                v[at] += dt * span * v[first + j];
            } else {
                load += v[at] * span;
            }
        }
        if !R {
            p.cycle.b[j] = dt * load;
        }
    }
    for &k in &p.faces {
        if faces[set.edge[k]].limit != f64::INFINITY {
            continue;
        }
        let [a, b] = m.edges[k].ends;
        let (i, j) = (p.row[a], p.row[b]);
        let difference = p.cycle.delta[j] - p.cycle.delta[i];
        let at = l.face(k) + 2;
        if R {
            v[at] += difference * (v[first + i] - v[first + j]);
        } else {
            let term = v[at] * difference;
            p.cycle.b[i] += term;
            p.cycle.b[j] -= term;
        }
    }
}

pub(super) fn solve<const R: bool>(
    p: &mut Projection,
    m: &Mesh,
    set: &Active,
    faces: &[Interface],
    l: Layout,
    dt: f64,
    v: &mut [f64],
) -> Result<()> {
    let first = l.end + 16;
    if R {
        p.cycle.b.copy_from_slice(&v[first..]);
    } else {
        p.cycle.b.fill(0.);
        assemble::<false>(p, m, set, faces, l, dt, v);
    }
    // Restore the converged primal increment after the derivative solve.
    // Reuse the exact original weights, hierarchy and true residual check.
    v[first..].copy_from_slice(&p.cycle.delta);
    let now = Instant::now();
    let (iters, ratio) = p.cycle.solve(0.)?;
    p.stats.solve += now.elapsed().as_secs_f64();
    p.stats.iterations += iters;
    p.stats.solves += usize::from(iters > 0);
    p.stats.ratio = p.stats.ratio.max(ratio);
    v[first..].swap_with_slice(&mut p.cycle.delta);
    if R {
        assemble::<true>(p, m, set, faces, l, dt, v);
    }
    Ok(())
}
