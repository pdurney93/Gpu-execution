// SPDX-License-Identifier: AGPL-3.0-only
//! Identify a complete independent work queue after register allocation.
//! The front end may request one worker per direction even on a GPU.
//! Replacing the scalar stride and launch width together partitions the
//! same iterations. A dynamic ownership check is still mandatory.
use super::{operands, Operand};
use crate::{op::*, Code, Grid, Layout, WORDS};

type Inst = [u32; WORDS];
type Mask = u128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Queue {
    /// Scalar input whose value must be one at launch.
    pub step: usize,
    /// A grouped queue has one loop per original tid / step.
    pub grouped: bool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Value {
    #[default]
    Fixed,
    Zero,
    Step,
    Tid,
    WithinGroup,
    Positive,
}

impl Value {
    fn varies(self) -> bool {
        matches!(self, Self::Step | Self::Tid | Self::WithinGroup)
    }
}

fn bit(reg: u32) -> Option<Mask> {
    1u128.checked_shl(reg)
}

fn masks([op, d, a, b]: Inst) -> Option<(Mask, Mask)> {
    if op == LANE_SET {
        return None;
    }
    let mut reads = 0;
    let mut writes = 0;
    for (kind, field) in operands(Code::decode(op)?).into_iter().zip([d, a, b]) {
        match kind {
            Operand::Read => reads |= bit(field)?,
            Operand::Write => writes |= bit(field)?,
            Operand::ReadWrite => {
                reads |= bit(field)?;
                writes |= bit(field)?;
            }
            Operand::Lanes => {
                let width = field & 255;
                if width == 0 {
                    return None;
                }
                reads |= (bit(width)? - 1).checked_shl(field >> 8)?;
            }
            Operand::WriteLanes => {
                let width = field & 255;
                if width == 0 {
                    return None;
                }
                writes |= (bit(width)? - 1).checked_shl(field >> 8)?;
            }
            Operand::ReadWriteLanes => {
                let width = field & 255;
                if width == 0 {
                    return None;
                }
                let lanes = (bit(width)? - 1).checked_shl(field >> 8)?;
                reads |= lanes;
                writes |= lanes;
            }
            Operand::Immediate => {}
        }
    }
    Some((reads, writes))
}

fn varying(values: &[Value]) -> Mask {
    let mut mask = 0;
    for (slot, value) in values.iter().enumerate() {
        if value.varies() {
            mask |= 1u128 << slot;
        }
    }
    mask
}

// Registers assigned inside the loop must be defined before use on
// every path through a fresh iteration. Earlier iterations cannot carry
// state into the next one. A join takes the union of missing definitions
// on its incoming paths, including backedges of nested loops.
fn independent(
    ops: &[Inst],
    head: usize,
    end: usize,
    grid: Grid,
    values: &[Value],
    step: usize,
) -> Option<()> {
    let body = head + 5;
    let latch = end - 2;
    let cmp = bit(ops[head + 1][1])?;
    let stable = bit(ops[head][2])?
        | bit((grid.stride - 1) as u32)?
        | bit((grid.bound - 1) as u32)?
        | bit((grid.index - 1) as u32)?;
    if stable & cmp != 0 {
        return None;
    }
    let mut missing = varying(values) & !bit((grid.index - 1) as u32)? & !cmp;
    for &inst in &ops[body..latch] {
        let [op, d, a, _] = inst;
        if matches!(
            op,
            END | TID
                | I_FETCH_INC
                | I_ATOMIC_ADD
                | I_ATOMIC_LOAD
                | I_ATOMIC_CAS
                | I_ATOMIC_EXCH
                | I_ATOMIC_MAX
                | I_ATOMIC_OR
                | I_ATOMIC_MIN
                | I_ATOMIC_CAS_IDX
                | W_ATOMIC_ADD
                | W_ATOMIC_MAX
                | TILE_SUM
                | TILE_MAX
                | REQUIRE
                | F_ATOMIC_ADD
        ) || op == LOAD && a as usize == step
            || matches!(op, BRANCH_ZERO | JUMP) && !(body..=latch).contains(&(d as usize))
        {
            return None;
        }
        let (_, writes) = masks(inst)?;
        if writes & stable != 0 {
            return None;
        }
        missing |= writes;
    }
    let mut visited = vec![None; latch - body];
    let mut pending = vec![(body, missing)];
    let mut budget = 8 * (latch - body + 1);
    while let Some((pc, incoming)) = pending.pop() {
        if pc == latch {
            continue;
        }
        if budget == 0 {
            return None;
        }
        budget -= 1;
        let point = &mut visited[pc - body];
        let mut state = incoming;
        if let Some(seen) = *point {
            state |= seen;
            if state == seen {
                continue;
            }
        }
        *point = Some(state);
        let inst = ops[pc];
        let (reads, writes) = masks(inst)?;
        if reads & state != 0 {
            return None;
        }
        state &= !writes;
        if matches!(inst[0], JUMP | BRANCH_ZERO) {
            pending.push((inst[1] as usize, state));
        }
        if inst[0] != JUMP {
            pending.push((pc + 1, state));
        }
    }
    Some(())
}

impl Queue {
    /// Call on verified IR only. Recognition never stores scalar values or
    /// queue contents. A different launch must check its own step and size.
    pub fn recognize(
        ops: &[Inst],
        registers: u32,
        constants: &[f64],
        layouts: &[Layout],
    ) -> Option<Self> {
        if registers > 128 || ops.len() > 8192 || layouts.len() > 64 || ops.last()?[0] != END {
            return None;
        }
        let mut loops = Vec::new();
        for (pc, &[op, d, ..]) in ops.iter().enumerate().rev() {
            if op == JUMP && (d as usize) < pc {
                if let Some(&(outer, _, _)) = loops.last() {
                    if pc >= outer {
                        if (d as usize) < outer {
                            return None;
                        }
                        continue;
                    }
                }
                let g = Grid::ending_at(ops, pc + 1)?;
                let next = ops.get(pc + 1)?;
                if !(pc + 2 == ops.len() || next[0] == JUMP && next[1] as usize == ops.len() - 1) {
                    return None;
                }
                loops.push((d as usize, pc + 1, g));
            }
        }
        if loops.is_empty() || loops.len() > 2 {
            return None;
        }
        loops.reverse();
        for (slot, layout) in layouts.iter().enumerate() {
            if layout.rank == 0 {
                if let Some(grouped) = prefix(ops, constants, slot, &loops) {
                    return Some(Self {
                        step: slot,
                        grouped,
                    });
                }
            }
        }
        None
    }
}

fn prefix(
    ops: &[Inst],
    constants: &[f64],
    step: usize,
    loops: &[(usize, usize, Grid)],
) -> Option<bool> {
    let mut values = [Value::Fixed; 128];
    let mut grouped = None;
    let mut alternate = None;
    let mut at = 0;
    for &(head, end, grid) in loops {
        if at != 0 {
            let (pc, saved) = alternate.take()?;
            if pc != at {
                return None;
            }
            values = saved;
        }
        for (pc, &inst) in ops[at..head].iter().enumerate() {
            let [op, d, a, b] = inst;
            let (reads, writes) = masks(inst)?;
            let x = values.get(a as usize).copied().unwrap_or_default();
            let y = values.get(b as usize).copied().unwrap_or_default();
            let value = match op {
                TID => Value::Tid,
                LITERAL if *constants.get(a as usize)? == 0. => Value::Zero,
                LOAD if a as usize == step && y == Value::Zero => Value::Step,
                LOAD if a as usize == step => return None,
                MOV => x,
                GT if x == Value::Step && y == Value::Zero => Value::Positive,
                I_DIV if matches!(x, Value::Tid | Value::Zero) && y == Value::Step => Value::Fixed,
                I_MOD if x == Value::Tid && y == Value::Step => Value::WithinGroup,
                BRANCH_ZERO
                    if at == 0 && !x.varies() && alternate.is_none() && (d as usize) > pc =>
                {
                    alternate = Some((d as usize, values));
                    continue;
                }
                LITERAL | LOAD | BOUNDS | SIZE | EQ | NE | I_ADD | I_SUB | I_MUL | MUL | DIV
                | ADD | SUB | NEG
                    if reads & varying(&values) == 0 =>
                {
                    Value::Fixed
                }
                _ => return None,
            };
            if writes != 0 {
                values[d as usize] = value;
            }
        }
        if *values.get(grid.stride - 1)? != Value::Step
            || values.get(grid.bound - 1)?.varies()
            || *values.get(ops[head][2] as usize)? != Value::Positive
        {
            return None;
        }
        let by_group = match *values.get(grid.index - 1)? {
            Value::Tid => false,
            Value::WithinGroup => true,
            _ => return None,
        };
        if let Some(previous) = grouped {
            if previous != by_group {
                return None;
            }
        }
        grouped = Some(by_group);
        independent(ops, head, end, grid, &values, step)?;
        at = end + 1;
    }
    if alternate.is_some() || at != ops.len() {
        return None;
    }
    grouped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{verify, Access};

    fn recognize(ops: &[Inst]) -> Option<Queue> {
        let inputs = [
            Layout {
                rank: 0,
                width: 1,
                access: Access::Input,
            },
            Layout {
                rank: 1,
                width: 1,
                access: Access::Update,
            },
        ];
        verify(ops.as_flattened(), 8, 1, &inputs).unwrap();
        Queue::recognize(ops, 8, &[0.0], &inputs)
    }

    #[test]
    fn changing_stride_must_only_repartition_iterations() {
        let program = [
            [LITERAL, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [TID, 2, 0, 0],
            [SIZE, 3, 1, 0],
            [GT, 4, 1, 0],
            [BRANCH_ZERO, 8, 4, 0],
            [LT, 5, 2, 3],
            [JUMP, 9, 0, 0],
            [GT, 5, 2, 3],
            [BRANCH_ZERO, 15, 5, 0],
            [LOAD, 6, 1, 2],
            [ADD, 6, 6, 6],
            [STORE, 6, 1, 2],
            [I_ADD, 2, 2, 1],
            [JUMP, 5, 0, 0],
            [END, 0, 0, 0],
        ];
        assert_eq!(
            recognize(&program),
            Some(Queue {
                step: 0,
                grouped: false
            })
        );
        for variant in [
            [ADD, 6, 6, 1],          // stride participates in the result
            [ADD, 7, 6, 7],          // loop-carried value
            [JUMP, 15, 0, 0],        // early exit from the queue
            [TID, 6, 0, 0],          // observable original thread ID
            [F_ATOMIC_ADD, 6, 1, 2], // strict accumulation order
            [MOV, 3, 6, 0],          // changes the bound
        ] {
            let mut invalid = program;
            invalid[11] = variant;
            assert_eq!(recognize(&invalid), None, "{variant:?}");
        }
        let mut missing = program;
        missing[10] = [BRANCH_ZERO, 12, 5, 0];
        assert_eq!(recognize(&missing), None);
    }
}
