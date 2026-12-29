// SPDX-License-Identifier: AGPL-3.0-only
//! Collapse verified A,B,A,B runs fitting a single workgroup. Only the
//! immutable index tables change between phases. Every original proof,
//! including both sets of index versions, remains a lease requirement.
use super::*;
use cubecl::prelude::Sequence;

fn compatible(first: &Dispatch, other: &Dispatch) -> bool {
    let Operation::Direct {
        plan,
        ports,
        params,
        scatter: None,
        counter: None,
    } = &first.operation
    else {
        return false;
    };
    let Operation::Direct {
        plan: b,
        ports: p,
        params: args,
        scatter: None,
        counter: None,
    } = &other.operation
    else {
        return false;
    };
    first.n == other.n
        && first.flags.is_empty()
        && other.flags.is_empty()
        && plan.tile.is_none()
        && plan.chunk.is_none()
        && plan.packet.is_none()
        && plan == b
        && ports == p
        && id(params) == id(args)
        && first.input.iter().map(id).eq(other.input.iter().map(id))
        && first.output.iter().map(id).eq(other.output.iter().map(id))
}

fn matches(a: &Dispatch, b: &Dispatch) -> bool {
    compatible(a, b)
        && a.indices
            .iter()
            .map(|(x, _)| id(x))
            .eq(b.indices.iter().map(|(x, _)| id(x)))
}

pub(super) fn span(commands: &[Candidate], limit: usize) -> usize {
    let [Candidate(first), Candidate(second), ..] = commands else {
        return 1;
    };
    if commands.len() < 4
        || first.n > crate::LANES as usize
        || first.indices.is_empty()
        || first.input.len() + 2 * first.indices.len() + first.output.len() + 3 > limit
        || !compatible(first, second)
    {
        return 1;
    }
    let mut count = 2;
    for pair in commands[2..].chunks_exact(2).take(7) {
        if !matches(first, &pair[0].0) || !matches(second, &pair[1].0) {
            break;
        }
        count += 2;
    }
    if count < 4 {
        1
    } else {
        count
    }
}

#[cube(launch)]
pub(super) fn alternate(
    params: &[f64],
    input: &Sequence<Box<[f64]>>,
    even: &Sequence<Box<[i32]>>,
    odd: &Sequence<Box<[i32]>>,
    output: &mut Sequence<Box<[f64]>>,
    flags: &mut Sequence<Box<[i32]>>,
    count: u32,
    pairs: u32,
    #[comptime] ports: Vec<Port>,
    #[comptime] plan: Structured,
) {
    for _ in 0..pairs {
        if UNIT_POS < count {
            let mut r = Array::<f64>::new(comptime!(plan.slots + 2));
            #[unroll]
            for i in 0..comptime!(plan.slots + 2) {
                r[i] = 0.0f64;
            }
            region(
                &mut r,
                params,
                input,
                even,
                output,
                flags,
                UNIT_POS,
                1i32,
                comptime!(ports.clone()),
                comptime!(plan.body.sections.to_vec()),
            );
        }
        // All lanes participate, including the tail of a partial group.
        sync_storage();
        if UNIT_POS < count {
            let mut r = Array::<f64>::new(comptime!(plan.slots + 2));
            #[unroll]
            for i in 0..comptime!(plan.slots + 2) {
                r[i] = 0.0f64;
            }
            region(
                &mut r,
                params,
                input,
                odd,
                output,
                flags,
                UNIT_POS,
                1i32,
                comptime!(ports.clone()),
                comptime!(plan.body.sections.to_vec()),
            );
        }
        sync_storage();
    }
}
