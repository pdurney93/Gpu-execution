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
            if matches!(roles[0], Operand::Write) {
                defs[ins.dest as usize] = Definition {
                    version,
                    source: (ins.code == Code::MOV).then_some(ins.left),
                };
            } else if ins.code == Code::LANE_SET {
                let first = (ins.left >> 8) as usize;
                let last = first + (ins.left & 255) as usize;
                defs[first..last].fill(Definition {
                    version,
                    source: None,
                });
            }
        }
    }
}

fn prune(code: &mut Vec<Instruction>, registers: usize) {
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
                Operand::Read => pending.push(value),
                Operand::Lanes => {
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
    let mut next = Vec::with_capacity(code.len());
    let mut kept = 0;
    code.retain(|ins| {
        next.push(kept);
        let remove = (ins.code == Code::MOV && ins.dest == ins.left)
            || (matches!(ins.code, Code::MOV | Code::LITERAL | Code::TID)
                && !live[ins.dest as usize]);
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
