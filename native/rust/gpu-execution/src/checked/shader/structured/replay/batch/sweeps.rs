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

// Retain the original arithmetic of a certified, branch-free map. Only
// exact tid accesses may cross the dispatch boundary. No other lane can
// observe this lane's intermediate writes. Exclude multiply-add chains
// because a different compilation can contract an FP64 expression.
fn pointwise(plan: &Structured) -> bool {
    let [body] = plan.body.sections.as_ref() else {
        return false;
    };
    if !body.nested.is_empty() || plan.slots > 32 {
        return false;
    }
    let mut lane = [false; 32];
    let mut wrote = false;
    let mut product = false;
    let mut sum = false;
    for &[op, d, a, b] in &body.block {
        let dest = d as usize;
        if dest >= lane.len() {
            return false;
        }
        match op {
            TID => lane[dest] = true,
            MOV => lane[dest] = lane[a as usize],
            BOUNDS => {}
            LOAD | STORE if lane[b as usize] => {
                if op == STORE {
                    wrote = true;
                } else {
                    lane[dest] = false;
                }
            }
            ADD | SUB | MUL | LITERAL | IMMEDIATE | MIN | MAX => {
                lane[dest] = false;
                product |= op == MUL;
                sum |= op == ADD || op == SUB;
            }
            _ => return false,
        }
    }
    wrote && !(product && sum)
}

pub(super) fn repetitions(commands: &[Candidate]) -> usize {
    let [Candidate(first), Candidate(next), ..] = commands else {
        return 1;
    };
    if !first.indices.is_empty() || !matches(first, next) {
        return 1;
    }
    let Operation::Direct { plan, .. } = &first.operation else {
        return 1;
    };
    if !pointwise(plan) {
        return 1;
    }
    let mut count = 2;
    for candidate in commands.iter().skip(2).take(254) {
        if !matches(first, &candidate.0) {
            break;
        }
        count += 1;
    }
    count
}

#[cube(launch)]
pub(super) fn repeat_map(
    params: &[f64],
    input: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    output: &mut Sequence<Box<[f64]>>,
    flags: &mut Sequence<Box<[i32]>>,
    count: u32,
    repeats: u32,
    #[comptime] ports: Vec<Port>,
    #[comptime] plan: Structured,
) {
    if ABSOLUTE_POS < count as usize {
        for _ in 0..repeats {
            let mut r = Array::<f64>::new(comptime!(plan.slots + 2));
            #[unroll]
            for i in 0..comptime!(plan.slots + 2) {
                r[i] = 0.0f64;
            }
            region(
                &mut r,
                params,
                input,
                indices,
                output,
                flags,
                ABSOLUTE_POS as u32,
                1i32,
                comptime!(ports.clone()),
                comptime!(plan.body.sections.to_vec()),
            );
        }
    }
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
