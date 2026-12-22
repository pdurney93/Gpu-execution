// SPDX-License-Identifier: AGPL-3.0-only
//! Lower proven local component indices to ordinary private register
//! copies. Dynamic and invalid indices still go through the evaluator.
use super::{allocate, blocks, forward::compact, operands, Code, Instruction, Layout, Operand};
use crate::{floating_atomic, verify, QUANTUM};

fn direct_components(code: &mut [Instruction], registers: usize, literals: &[f64]) {
    let mut known = vec![None; registers];
    let (graph, _) = blocks(code);
    for block in graph {
        for (offset, ins) in code[block.start..=block.end].iter_mut().enumerate() {
            let pc = block.start + offset;
            // Never propagate across a join or a backedge. A vector write
            // through an unknown index can kill any component definition.
            if matches!(ins.code, Code::LANE_GET | Code::LANE_SET) {
                let width = ins.left & 255;
                let base = ins.left >> 8;
                if let Some((site, index)) = known[ins.right as usize] {
                    if site >= block.start && index < width {
                        let component = base + index;
                        if ins.code == Code::LANE_GET {
                            ins.left = component;
                        } else {
                            ins.left = ins.dest;
                            ins.dest = component;
                        }
                        ins.code = Code::MOV;
                        ins.right = 0;
                    }
                }
                if ins.code == Code::LANE_SET {
                    known[base as usize..(base + width) as usize].fill(None);
                }
            }
            if ins.code != Code::MOV {
                super::writes(ins, |slot| known[slot] = None);
            }
            if matches!(operands(ins.code)[0], Operand::Write) {
                known[ins.dest as usize] = match ins.code {
                    Code::LITERAL => {
                        let value = literals[ins.left as usize];
                        let index = value as u32;
                        (index < 255 && value == f64::from(index)).then_some((pc, index))
                    }
                    Code::MOV => known[ins.left as usize],
                    _ => None,
                };
            }
        }
    }
}

/// Return the physical code, its register count and the register count
/// determining the original packet window. Compacting must not change
/// which workers contribute to the same floating reduction.
pub fn specialize(
    source: &[Instruction],
    registers: u32,
    constants: &[f64],
    bindings: &[Layout],
) -> Result<(Vec<u32>, u32, u32), String> {
    let literals = constants.len();
    if registers > 131072 || source.len() > 131072 {
        let (words, count) = allocate(source, registers, literals, bindings)?;
        return Ok((words, count, count));
    }
    let packets = source.iter().any(|ins| floating_atomic(ins.code as u32));
    let original = if packets {
        Some(allocate(source, registers, literals, bindings)?)
    } else {
        let words: Vec<_> = source
            .iter()
            .copied()
            .flat_map(Instruction::words)
            .collect();
        verify(&words, registers, literals, bindings)?;
        None
    };
    let mut work = source.to_vec();
    direct_components(&mut work, registers as usize, constants);
    // In a forward-only program of at most one quantum, a packet can
    // close only on an atomic count or exit, never on an instruction
    // boundary halfway through a path. Else preserve every step.
    if !packets
        || (source.len() <= QUANTUM as usize
            && !source.iter().enumerate().any(|(pc, ins)| {
                matches!(ins.code, Code::BRANCH_ZERO | Code::JUMP) && ins.dest as usize <= pc
            }))
    {
        compact(&mut work, registers as usize);
    }
    let (words, count) = allocate(&work, registers, literals, bindings)?;
    if let Some((prior, window)) = original {
        if count > window {
            return Ok((prior, window, window));
        }
        return Ok((words, count, window));
    }
    Ok((words, count, count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lanes, Access, Code::*, WORDS};

    fn ins(code: Code, dest: u32, left: u32, right: u32) -> Instruction {
        Instruction {
            code,
            dest,
            left,
            right,
        }
    }

    #[test]
    fn component_proofs_stop_at_unknown_writes_and_join_points() {
        let pair = lanes(0, 2).unwrap();
        let mut code = [
            ins(LITERAL, 2, 0, 0),
            ins(LANE_SET, 2, pair, 2),
            ins(LANE_GET, 3, pair, 1),
            ins(TID, 4, 0, 0),
            ins(LANE_SET, 3, pair, 4),
            ins(LANE_GET, 3, pair, 1),
            ins(BRANCH_ZERO, 8, 4, 0),
            ins(LITERAL, 4, 0, 0),
            ins(LANE_GET, 3, pair, 4),
            ins(END, 0, 0, 0),
        ];
        direct_components(&mut code, 5, &[1.0]);
        assert_eq!(code[1], ins(MOV, 1, 2, 0));
        assert_eq!(code[2], ins(MOV, 3, 1, 0));
        assert_eq!(code[4].code, LANE_SET);
        assert_eq!(code[5].code, LANE_GET);
        assert_eq!(code[8].code, LANE_GET);
    }

    #[test]
    fn follow_forward_jumps_and_keep_every_reaching_definition() {
        let output = [Layout {
            rank: 1,
            width: 1,
            access: Access::Update,
        }];
        let mut code = [
            ins(TID, 0, 0, 0),
            ins(LITERAL, 1, 0, 0),
            ins(BRANCH_ZERO, 5, 0, 0),
            ins(LITERAL, 1, 1, 0),
            ins(JUMP, 8, 0, 0),
            ins(JUMP, 6, 0, 0),
            ins(LITERAL, 1, 2, 0),
            ins(JUMP, 8, 0, 0),
            ins(STORE, 1, 0, 0),
            ins(END, 0, 0, 0),
        ];
        let (words, _, _) = specialize(&code, 2, &[9., 1., 2.], &output).unwrap();
        let ops = words.as_chunks::<WORDS>().0;
        assert_eq!(ops.len(), 7);
        assert_eq!(ops[1][..2], [BRANCH_ZERO as u32, 4]);
        assert_eq!(ops[3][..2], [JUMP as u32, 5]);
        assert_eq!(ops[4][2], 2);
        // One path can now skip the overwrite. Its initial value is live.
        code[5].dest = 8;
        let (words, _, _) = specialize(&code, 2, &[9., 1., 2.], &output).unwrap();
        assert_eq!(words[WORDS..WORDS + 3], [LITERAL as u32, 1, 0]);
    }

    #[test]
    fn preserve_packet_order_and_invalid_component_failures() {
        let update = [Layout {
            rank: 1,
            width: 1,
            access: Access::Update,
        }];
        let mut code = vec![
            ins(TID, 0, 0, 0),
            ins(LITERAL, 1, 0, 0),
            ins(MOV, 2, 0, 0),
            ins(LANE_GET, 6, lanes(2, 4).unwrap(), 1),
            ins(F_ATOMIC_ADD, 6, 0, 0),
            ins(END, 0, 0, 0),
        ];
        let (_, original) = allocate(&code, 7, 1, &update).unwrap();
        let (words, count, window) = specialize(&code, 7, &[0.], &update).unwrap();
        assert!(words.len() < WORDS * code.len() && count < window);
        assert_eq!(window, original);
        for index in [-1., 0.5, 4., f64::NAN] {
            let (words, _, _) = specialize(&code, 7, &[index], &update).unwrap();
            assert!(words.chunks_exact(WORDS).any(|i| i[0] == LANE_GET as u32));
        }
        code.insert(5, ins(BRANCH_ZERO, 1, 6, 0));
        let (words, _, _) = specialize(&code, 7, &[0.], &update).unwrap();
        assert_eq!(words.len(), WORDS * code.len());
        code[5] = ins(JUMP, 6, 0, 0);
        code.splice(
            6..6,
            std::iter::repeat_n(ins(MOV, 6, 6, 0), QUANTUM as usize),
        );
        let (words, _, _) = specialize(&code, 7, &[0.], &update).unwrap();
        assert_eq!(words.len(), WORDS * code.len());
        code[3].left = lanes(5, 4).unwrap();
        assert!(specialize(&code, 7, &[0.], &update).is_err());
    }
}
