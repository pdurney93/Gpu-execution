// SPDX-License-Identifier: AGPL-3.0-only
//! Stream rows through the same predictor, face and provisional update
//! kernels. Each task owns all outputs of a horizontal strip. Its first
//! row needs traces from above, and its last needs a face from below.
//! Finish those after the respective barriers. Only the pending state
//! is written, so either a CFL retry or a draining donor can discard it.
use super::*;

type Faces = [Face; 2];
type Inputs<'a> = (Predictor<'a>, &'a State, &'a [f64], usize);
type Outputs<'a> = (
    (&'a mut [Trace], &'a mut [Faces]),
    (&'a mut [Water], &'a mut [Block]),
);

#[inline]
fn row<T, C>(start: usize, out: &mut [T], blocks: &mut [Block], ctx: &C, op: Kernel<C, T>) {
    for (i, (chunk, block)) in out.chunks_exact_mut(BLOCK).zip(blocks).enumerate() {
        if block.run {
            op(
                ctx,
                start + i * BLOCK + block.begin,
                &mut chunk[block.begin..block.end],
                block,
            );
        }
    }
}

fn inner(((index, ((traces, faces), (water, blocks))), inputs): ((usize, Outputs), Inputs)) {
    let (predictor, state, donor, size) = inputs;
    let (grid, first, trial, _) = predictor;
    let width = grid.stride;
    let origin = index * size;
    for k in (0..water.len()).step_by(width) {
        let slot = &mut blocks[k / BLOCK..(k + width) / BLOCK];
        row(
            origin + k,
            &mut traces[k..k + width],
            slot,
            &predictor,
            predict,
        );
        if k == 0 {
            continue;
        }
        let stage = (grid, state, &traces[..], trial, origin);
        row(origin + k, &mut faces[k..k + width], slot, &stage, flux);
        if k >= 2 * width {
            let top = k - width;
            let action = Update {
                grid,
                state,
                first,
                mid: traces,
                faces,
                donor,
                trial,
                origin,
            };
            row(
                origin + top,
                &mut water[top..k],
                &mut blocks[top / BLOCK..k / BLOCK],
                &action,
                propose,
            );
        }
    }
}

type Edge<'a, T> = (usize, (&'a mut [T], &'a mut [Block]));
type Stage<'a> = (&'a Grid, &'a State, &'a [Trace], Trial, usize);

fn top(((index, (faces, blocks)), (stage, size)): (Edge<Faces>, (Stage, usize))) {
    let width = stage.0.stride;
    row(index * size, &mut faces[..width], blocks, &stage, flux);
}

fn ends(((index, (water, blocks)), (action, size)): (Edge<Water>, (&Update, usize))) {
    let width = action.grid.stride;
    row(index * size, &mut water[..width], blocks, action, propose);
    let last = water.len() - width;
    if last != 0 {
        row(
            index * size + last,
            &mut water[last..],
            &mut blocks[last / BLOCK..],
            action,
            propose,
        );
    }
}

pub(super) fn run(
    predictor: Predictor,
    state: &State,
    donor: &[f64],
    traces: &mut [Trace],
    faces: &mut [Faces],
    water: &mut [Water],
    blocks: &mut [Block],
) {
    let (grid, first, trial, _) = predictor;
    let size = grid.stride * 32;
    let count = water.len().div_ceil(size);
    let inputs = (predictor, state, donor, size);
    traces
        .par_chunks_mut(size)
        .zip(faces.par_chunks_mut(size))
        .zip(
            water
                .par_chunks_mut(size)
                .zip(blocks.par_chunks_mut(size / BLOCK)),
        )
        .enumerate()
        .zip(rayon::iter::repeat_n(inputs, count))
        .for_each(inner);
    let stage = (grid, state, &traces[..], trial, 0);
    faces
        .par_chunks_mut(size)
        .zip(blocks.par_chunks_mut(size / BLOCK))
        .enumerate()
        .zip(rayon::iter::repeat_n((stage, size), count))
        .for_each(top);
    let action = Update {
        grid,
        state,
        first,
        mid: traces,
        faces,
        donor,
        trial,
        origin: 0,
    };
    water
        .par_chunks_mut(size)
        .zip(blocks.par_chunks_mut(size / BLOCK))
        .enumerate()
        .zip(rayon::iter::repeat_n((&action, size), count))
        .for_each(ends);
}

// Compression only needs the neighbouring depths and momenta. Evaluate
// strip interiors in local coordinates while three rows are still hot.
// The two seam rows need the adjacent strip and use global coordinates.
type Source<'a> = (&'a Grid, &'a State, Trial);
type Layers<'a> = ((&'a mut [First], &'a mut [u8]), &'a mut [Block]);

fn initial(((index, ((first, bits), blocks)), (ctx, size)): ((usize, Layers), (Source, usize))) {
    let width = ctx.0.stride;
    for k in (0..first.len()).step_by(width) {
        row(
            index * size + k,
            &mut first[k..k + width],
            &mut blocks[k / BLOCK..],
            &ctx,
            sources::<false>,
        );
        if k >= 2 * width {
            let start = k - width;
            row(
                start,
                &mut bits[start..k],
                &mut blocks[start / BLOCK..],
                &(ctx.0, &first[..]),
                shocks,
            );
        }
    }
}

type Screen<'a> = (&'a Grid, &'a [First]);
fn seams(((index, (bits, blocks)), (ctx, size)): (Edge<u8>, (Screen, usize))) {
    let width = ctx.0.stride;
    row(index * size, &mut bits[..width], blocks, &ctx, shocks);
    let last = bits.len() - width;
    if last > 0 {
        row(
            index * size + last,
            &mut bits[last..],
            &mut blocks[last / BLOCK..],
            &ctx,
            shocks,
        );
    }
}

pub(super) fn screen(ctx: Source, first: &mut [First], bits: &mut [u8], blocks: &mut [Block]) {
    let size = ctx.0.stride * 32;
    let count = first.len().div_ceil(size);
    first
        .par_chunks_mut(size)
        .zip(bits.par_chunks_mut(size))
        .zip(blocks.par_chunks_mut(size / BLOCK))
        .enumerate()
        .zip(rayon::iter::repeat_n((ctx, size), count))
        .for_each(initial);
    bits.par_chunks_mut(size)
        .zip(blocks.par_chunks_mut(size / BLOCK))
        .enumerate()
        .zip(rayon::iter::repeat_n(((ctx.0, &first[..]), size), count))
        .for_each(seams);
}
