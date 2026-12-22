// SPDX-License-Identifier: AGPL-3.0-only
//! Forward private register copies before assigning physical slots. No
//! memory operation, conversion, arithmetic or bounds check is discarded.
use super::{allocate, blocks, operands, verify, Code, Instruction, Layout, Operand};
use crate::floating_atomic;

#[derive(Default, Clone, Copy)]
struct Definition {
    version: usize,
    source: Option<u32>,
}

fn replace_reads(code: &mut [Instruction], registers: usize) {
    let mut defs = vec![Definition::default(); registers];
    let (graph, _) = blocks(code);
    for block in graph {
        for (index, ins) in code[block.start..=block.end].iter_mut().enumerate() {
            let roles = operands(ins.code);
            // Each incoming edge can change the source. A copy is usable
            // only in the same basic block, with neither register changed.
            let fields = [&mut ins.dest, &mut ins.left, &mut ins.right];
            for (kind, field) in roles.into_iter().zip(fields) {
                if matches!(kind, Operand::Read) {
                    let copy = defs[*field as usize];
                    if let Some(source) = copy.source {
                        if copy.version > block.start
                            && defs[source as usize].version < copy.version
                        {
                            *field = source;
                        }
                    }
                }
            }
            // Read all operands before updating any definitions, including
            // the index of an indirect vector assignment.
            let version = block.start + index + 1;
            super::writes(ins, |slot| {
                defs[slot] = Definition {
                    version,
                    source: (ins.code == Code::MOV).then_some(ins.left),
                };
            });
        }
    }
}

fn conservative(code: &[Instruction], registers: usize) -> Vec<bool> {
    let mut live = vec![false; registers];
    let mut incoming = vec![Vec::new(); registers];
    let mut pending = Vec::new();
    for ins in code.iter() {
        if ins.code == Code::MOV {
            incoming[ins.dest as usize].push(ins.left);
            continue;
        }
        for (kind, value) in operands(ins.code)
            .into_iter()
            .zip([ins.dest, ins.left, ins.right])
        {
            match kind {
                Operand::Read | Operand::ReadWrite => pending.push(value),
                Operand::Lanes | Operand::ReadWriteLanes => {
                    let first = (value >> 8) as usize;
                    live[first..first + (value & 255) as usize].fill(true);
                }
                _ => {}
            }
        }
    }
    // Conservatively retain every definition of a live register, including
    // all possible dynamic lanes and values carried through loop backedges.
    for (i, used) in live.iter_mut().enumerate() {
        if *used {
            *used = false;
            pending.push(i as u32);
        }
    }
    while let Some(id) = pending.pop() {
        if !live[id as usize] {
            live[id as usize] = true;
            pending.extend_from_slice(&incoming[id as usize]);
        }
    }
    code.iter()
        .map(|ins| disposable(ins.code) && !live[ins.dest as usize])
        .collect()
}

fn disposable(op: Code) -> bool {
    matches!(op, Code::MOV | Code::LITERAL | Code::TID | Code::SIZE)
}

// Backwards liveness at block exits. A live value after a join keeps
// definitions on every incoming path. Indirect writes may leave any
// other lane untouched, so preserve the whole vector on either access.
fn dead_copies(code: &[Instruction], registers: usize) -> Vec<bool> {
    let (graph, _) = blocks(code);
    // Cap both storage and work for large inputs and deep loop nests.
    if graph.len().saturating_mul(registers) > 1_048_576 {
        return conservative(code, registers);
    }
    let mut exits = vec![vec![false; registers]; graph.len()];
    let mut live = vec![false; registers];
    let mut dead = vec![false; code.len()];
    for _ in 0..8 {
        let mut changed = false;
        for (id, block) in graph.iter().enumerate().rev() {
            live.copy_from_slice(&exits[id]);
            for pc in (block.start..=block.end).rev() {
                let ins = code[pc];
                dead[pc] = disposable(ins.code) && !live[ins.dest as usize];
                if dead[pc] {
                    continue;
                }
                // All definite writes use the first field. Kill before
                // marking reads so a self update retains the old value.
                for (role, value) in operands(ins.code)
                    .into_iter()
                    .zip([ins.dest, ins.left, ins.right])
                {
                    match role {
                        Operand::Write => live[value as usize] = false,
                        Operand::Read => live[value as usize] = true,
                        Operand::ReadWrite => live[value as usize] = true,
                        Operand::Lanes | Operand::ReadWriteLanes => {
                            let first = (value >> 8) as usize;
                            live[first..first + (value & 255) as usize].fill(true);
                        }
                        Operand::WriteLanes => {
                            let first = (value >> 8) as usize;
                            live[first..first + (value & 255) as usize].fill(false);
                        }
                        Operand::Immediate => {}
                    }
                }
            }
            for &pred in &block.predecessors {
                for (out, &needed) in exits[pred].iter_mut().zip(&live) {
                    if needed && !*out {
                        *out = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return dead;
        }
    }
    conservative(code, registers)
}

fn prune(code: &mut Vec<Instruction>, registers: usize) {
    let mut dead = dead_copies(code, registers);
    let mut target = vec![0; code.len() + 1];
    // Only thread forward edges. Never chase a cycle, even if the
    // original kernel consists entirely of unconditional jumps.
    for (pc, ins) in code.iter_mut().enumerate().rev() {
        if matches!(ins.code, Code::JUMP | Code::BRANCH_ZERO) && ins.dest as usize > pc {
            ins.dest = target[ins.dest as usize];
            dead[pc] = ins.dest == target[pc + 1];
        }
        target[pc] = if dead[pc] || (ins.code == Code::MOV && ins.dest == ins.left) {
            dead[pc] = true;
            target[pc + 1]
        } else if ins.code == Code::JUMP && ins.dest as usize > pc {
            ins.dest
        } else {
            pc as u32
        };
    }
    let mut next = Vec::with_capacity(code.len());
    let mut kept = 0;
    code.retain(|_| {
        let remove = dead[next.len()];
        next.push(kept);
        kept += u32::from(!remove);
        !remove
    });
    for ins in code {
        if matches!(ins.code, Code::BRANCH_ZERO | Code::JUMP) {
            ins.dest = next[ins.dest as usize];
        }
    }
}

pub(super) fn compact(work: &mut Vec<Instruction>, registers: usize) {
    replace_reads(work, registers);
    prune(work, registers);
}

/// Validate the complete input before removing copies. Keep the original
/// instruction schedule for floating atomic packets, whose grouping can
/// depend on the number of instructions issued between resumptions.
pub fn optimize(
    code: &[Instruction],
    registers: u32,
    literals: usize,
    bindings: &[Layout],
) -> Result<(Vec<u32>, u32), String> {
    if registers > 131072
        || code.len() > 131072
        || code.iter().any(|ins| floating_atomic(ins.code as u32))
    {
        return allocate(code, registers, literals, bindings);
    }
    let mut words = Vec::with_capacity(code.len() * crate::WORDS);
    for ins in code {
        words.extend(ins.words());
    }
    verify(&words, registers, literals, bindings)?;
    let mut work = code.to_vec();
    compact(&mut work, registers as usize);
    allocate(&work, registers, literals, bindings)
}

#[cfg(test)]
mod invalidation {
    use super::*;
    #[test]
    fn reads_after_in_place_updates_use_the_new_value() {
        use Code::*;
        for (code, dest, right) in [
            (I_ATOMIC_CAS, 1, 2),
            (I_ATOMIC_EXCH, 1, 2),
            (RNG_STEP, 1, 2),
            (RNG_STEP, 2, 1),
            (MESH_EVAL_POSITION, (1 << 8) | 3, 0),
        ] {
            let mut ops = [
                Instruction {
                    code: MOV,
                    dest: 1,
                    left: 0,
                    right: 0,
                },
                Instruction {
                    code,
                    dest,
                    left: 0,
                    right,
                },
                Instruction {
                    code: STORE,
                    dest: 1,
                    left: 0,
                    right: 2,
                },
                Instruction {
                    code: END,
                    dest: 0,
                    left: 0,
                    right: 0,
                },
            ];
            replace_reads(&mut ops, 4);
            assert_eq!(ops[2].dest, 1, "{code:?}");
        }
    }
}
