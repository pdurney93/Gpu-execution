// SPDX-License-Identifier: AGPL-3.0-only
//! Aggregate an idempotent status update without a full packet bank.
//! Only an isolated maximum of one fixed positive value can use this
//! schedule. All other reductions retain their original order.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Marker {
    pub slot: usize,
    pub index: u32,
    pub value: u32,
}

pub(super) fn marker(ops: &[Inst], constants: &[f64]) -> Option<Marker> {
    let pc = ops.iter().position(|inst| inst[0] == F_ATOMIC_MAX)?;
    let [
        [LITERAL, _, address, _],
        [LITERAL, _, payload, _],
        [BOUNDS, ..],
        [F_ATOMIC_MAX, _, slot, _],
    ] = &ops[pc.checked_sub(3)?..=pc]
    else {
        return None;
    };
    let address = constants[*address as usize];
    let payload = constants[*payload as usize];
    if address != address as u32 as f64 || payload != payload as u32 as f64 || payload <= 0. {
        return None;
    }
    Some(Marker {
        slot: *slot as usize,
        index: address as u32,
        value: payload as u32,
    })
}

pub(super) fn verify(ops: &[Inst], constants: &[f64], key: &Key) -> bool {
    let Some(report) = marker(ops, constants) else {
        return false;
    };
    if !matches!(key.ports[report.slot], Port::Output(_))
        || report.index >= key.shapes[report.slot][0]
        || key.n <= 1
        || key
            .ports
            .iter()
            .any(|p| matches!(p, Port::Flag(_) | Port::Word(_)))
        || ops
            .iter()
            .any(|&[op, _, slot, _]| matches!(op, LOAD | STORE) && slot as usize == report.slot)
    {
        return false;
    }
    // Split at a join after the last load. The original validation proves
    // the prefix's exact addressing. The suffix has no indirect reads and
    // must be proved for both successors of every changing branch.
    let Some(last) = ops.iter().rposition(|inst| inst[0] == LOAD) else {
        return false;
    };
    let mut split = last + 1;
    let mut lanes = 0u32;
    let mut straight = true;
    for (pc, &[op, d, a, b]) in ops.iter().enumerate() {
        if matches!(op, JUMP | BRANCH_ZERO) && d as usize <= pc {
            return false;
        }
        if pc >= split {
            continue;
        }
        match op {
            JUMP | BRANCH_ZERO => {
                split = split.max(d as usize);
                straight = false;
            }
            BOUNDS => {}
            TID if straight => lanes |= 1 << d,
            MOV if straight && lanes & (1 << a) != 0 => lanes |= 1 << d,
            LOAD => {
                // A read of a mutable port must belong to the writing lane
                // even if the validation run skipped the later store.
                if matches!(key.ports[a as usize], Port::Output(_)) && lanes & (1 << b) == 0 {
                    return false;
                }
                lanes &= !(1 << d);
            }
            LITERAL
            | SIZE
            | MOV
            | NEG
            | ABS
            | SQRT
            | FINITE
            | NOT
            | FLOAT
            | ADD..=I_MOD
            | LANE_GET => lanes &= !(1 << d),
            _ => return false,
        }
    }
    let mut prefix = ops[..split].to_vec();
    prefix.push([END, 0, 0, 0]);
    independent(&prefix, constants, key)
        && check_paths(ops, constants, key, split, lanes, Some(report))
}

#[cube(launch)]
pub(super) fn collect(
    params: &[f64],
    input: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    output: &mut Sequence<Box<[f64]>>,
    flags: &mut Sequence<Box<[i32]>>,
    any: &mut [Atomic<u32>],
    count: u32,
    #[comptime] ports: Vec<Port>,
    #[comptime] plan: Structured,
) {
    let mut r = Array::<f64>::new(comptime!(plan.slots + 1));
    #[unroll]
    for i in 0..comptime!(plan.slots + 1) {
        r[i] = 0.0f64;
    }
    if ABSOLUTE_POS < count as usize {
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
        if r[comptime!(plan.slots)] != 0.0f64 {
            any[0].store(1u32);
        }
    }
}

#[cube(launch)]
pub(super) fn publish(any: &[u32], output: &mut [f64], index: u32, value: u32) {
    if any[0] != 0u32 {
        let i = index as usize;
        output[i] = output[i].max(value as f64);
    }
}
