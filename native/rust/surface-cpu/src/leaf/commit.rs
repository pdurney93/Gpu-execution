// SPDX-License-Identifier: AGPL-3.0-only
//! Commit accepted sparse cells and face volumes directly in global order.
//! IDs are sorted, unique, and immutable until the next active-list rebuild.
//! Split the destination at the first ID on the right, balancing by actual
//! work without scanning the dry gaps or visiting any destination twice.
use super::*;

struct Scatter<'a, T, Info> {
    start: usize,
    ids: &'a [usize],
    offset: usize,
    output: &'a mut [T],
    info: Info,
}

fn split<T, Info: Copy>(
    job: Scatter<'_, T, Info>,
) -> (Scatter<'_, T, Info>, Option<Scatter<'_, T, Info>>) {
    if job.ids.len() <= 1024 {
        return (job, None);
    }
    let cut = job.ids.len() / 2;
    let (left, right) = job.ids.split_at(cut);
    let offset = right[0];
    let (first, second) = job.output.split_at_mut(offset - job.offset);
    let a = Scatter {
        start: job.start,
        ids: left,
        offset: job.offset,
        output: first,
        info: job.info,
    };
    let b = Scatter {
        start: job.start + cut,
        ids: right,
        offset,
        output: second,
        info: job.info,
    };
    (a, Some(b))
}

type Cells<'a> = Scatter<'a, State, (&'a [Update], &'a [bool])>;
type Faces<'a> = Scatter<'a, f64, (&'a [Interface], &'a [Edge], f64)>;

fn cells(job: Cells<'_>) -> bool {
    let (pending, core) = job.info;
    let mut expand = false;
    for (p, &i) in job.ids.iter().enumerate() {
        let dst = &mut job.output[i - job.offset];
        let out = pending[job.start + p];
        dst.q = out.q;
        for k in 0..4 {
            dst.totals[k] += out.exchange[k];
        }
        expand |= out.q[0] > 0. && !core[i];
    }
    expand
}

fn faces(job: Faces<'_>) -> bool {
    let (flux, edges, dt) = job.info;
    for (p, &k) in job.ids.iter().enumerate() {
        job.output[k - job.offset] += flux[job.start + p].face.flux[0] * edges[k].span * dt;
    }
    false
}

fn none() -> bool {
    false
}

pub(super) fn sparse(
    mesh: &Mesh,
    a: &Active,
    dt: f64,
    pending: &[Update],
    flux: &[Interface],
    state: &mut [State],
    volume: &mut [f64],
) -> bool {
    let water = Scatter {
        start: 0,
        ids: &a.ids,
        offset: 0,
        output: state,
        info: (pending, a.core.as_slice()),
    };
    let flow = Scatter {
        start: 0,
        ids: &a.faces,
        offset: 0,
        output: volume,
        info: (flux, mesh.edges.as_slice(), dt),
    };
    if a.ids.len() < 4096 || rayon::current_num_threads() == 1 {
        let expand = cells(water);
        faces(flow);
        return expand;
    }
    // Short-circuiting any() would miss updates after a front expands.
    rayon::iter::split(water, split)
        .map(cells)
        .chain(rayon::iter::split(flow, split).map(faces))
        .reduce(none, std::ops::BitOr::bitor)
}
