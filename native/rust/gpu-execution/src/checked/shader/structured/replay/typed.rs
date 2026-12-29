// SPDX-License-Identifier: AGPL-3.0-only
//! Lower a certified acyclic map to typed address and value operations.
//!
//! This is downstream of the access proof. A failed proof still takes the
//! full transactional path. All analysis runs at shader expansion, without
//! access to live array values. The resulting shader has no type tags.
use super::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
struct Step {
    inst: Inst,
    address: bool,
    integer: bool,
    mirror: bool,
}

#[derive(Debug, Clone)]
pub(super) struct Block {
    first: i32,
    next: i32,
    body: Vec<Step>,
}

pub(in crate::checked::shader::structured) fn eligible(sections: &[Section]) -> bool {
    for s in sections {
        if !s.nested.is_empty() {
            return false;
        }
        for &[op, d, ..] in &s.block {
            match op {
                TID
                | IMMEDIATE
                | LITERAL
                | MOV
                | SIZE
                | BOUNDS
                | LOAD
                | STORE
                | NEG
                | ABS
                | SQRT
                | FINITE
                | NOT
                | INT
                | FLOAT
                | ADD..=I_MOD => {}
                JUMP | BRANCH_ZERO if d as i32 > s.first => {}
                _ => return false,
            }
        }
    }
    true
}

fn successors(section: &Section) -> [Option<i32>; 2] {
    match section.block.last().copied() {
        Some([JUMP, d, ..]) => [Some(d as i32), None],
        Some([BRANCH_ZERO, d, ..]) => [Some(section.next), Some(d as i32)],
        _ => [Some(section.next), None],
    }
}

fn bit(index: u32) -> u32 {
    1u32 << index
}

// Each new definition kills its old type. A join can keep an integer
// register only if every incoming definition has that representation.
pub(super) fn lower(sections: &[Section], ports: &[Port]) -> Vec<Block> {
    let mut types = BTreeMap::from([(1, 0u32)]);
    let mut blocks = Vec::with_capacity(sections.len());
    for s in sections {
        let mut known = types.get(&s.first).copied().unwrap_or(0);
        let mut body = Vec::with_capacity(s.block.len());
        for &inst in &s.block {
            let [op, d, a, b] = inst;
            if op == BOUNDS {
                continue;
            }
            let address = matches!(op, LOAD | STORE) && known & bit(b) != 0;
            let integer = match op {
                TID | IMMEDIATE => true,
                LOAD => matches!(ports[a as usize], Port::Index(_)),
                MOV => known & bit(a) != 0,
                // I_MUL can produce a negative FP64 zero when used as
                // payload. Keep its original representation and signed zero.
                I_ADD | I_SUB | I_DIV | I_MOD => known & bit(a) != 0 && known & bit(b) != 0,
                _ => false,
            };
            if !matches!(op, STORE | BRANCH_ZERO | JUMP) {
                known &= !bit(d);
                if integer {
                    known |= bit(d);
                }
            }
            body.push(Step {
                inst,
                address,
                integer,
                mirror: false,
            });
        }
        for next in successors(s).into_iter().flatten() {
            let entry = types.entry(next).or_insert(known);
            *entry &= known;
        }
        blocks.push(Block {
            first: s.first,
            next: s.next,
            body,
        });
    }

    // Backward use-def pass over the same DAG. A definition needs an FP64
    // mirror only if a numeric consumer or a mixed join reads that version.
    let mut demand = BTreeMap::new();
    for (s, block) in sections.iter().zip(&mut blocks).rev() {
        let mut live = 0u32;
        for next in successors(s).into_iter().flatten() {
            live |= demand.get(&next).copied().unwrap_or(0u32);
        }
        for step in block.body.iter_mut().rev() {
            let [op, d, a, b] = step.inst;
            match op {
                JUMP => continue,
                BRANCH_ZERO => {
                    live |= bit(a);
                    continue;
                }
                STORE => {
                    live |= bit(d);
                    if !step.address {
                        live |= bit(b);
                    }
                    continue;
                }
                _ => {}
            }
            step.mirror = step.integer && live & bit(d) != 0;
            live &= !bit(d);
            if op == LOAD {
                if !step.address {
                    live |= bit(b);
                }
            } else if !step.integer && !matches!(op, LITERAL | SIZE) {
                live |= bit(a);
                if op >= ADD {
                    live |= bit(b);
                }
            }
        }
        demand.insert(s.first, live);
    }
    blocks
}

#[cube]
pub(super) fn emit(
    r: &mut Array<f64>,
    params: &[f64],
    input: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    output: &mut Sequence<Box<[f64]>>,
    flags: &mut Sequence<Box<[i32]>>,
    #[comptime] slots: usize,
    #[comptime] ports: Vec<Port>,
    #[comptime] blocks: Vec<Block>,
) {
    let mut index = Array::<i32>::new(slots);
    let mut cursor = 1i32;
    #[unroll]
    for i in 0..comptime!(blocks.len()) {
        if cursor == comptime!(blocks[i].first) {
            cursor = comptime!(blocks[i].next);
            #[unroll]
            for k in 0..comptime!(blocks[i].body.len()) {
                let op = comptime!(blocks[i].body[k].inst[0]);
                let d = comptime!(blocks[i].body[k].inst[1] as usize);
                let a = comptime!(blocks[i].body[k].inst[2] as usize);
                let b = comptime!(blocks[i].body[k].inst[3] as usize);
                if comptime!(op == LOAD || op == STORE) {
                    let slot = comptime!(ports[a].index());
                    let pos = if comptime!(blocks[i].body[k].address) {
                        index[b] as usize
                    } else {
                        r[b] as usize
                    };
                    if comptime!(op == STORE) {
                        if comptime!(matches!(ports[a], Port::Flag(_))) {
                            let out = flags.index_mut(slot);
                            out[pos] = r[d] as i32;
                        } else {
                            let out = output.index_mut(slot);
                            out[pos] = r[d];
                        }
                    } else if comptime!(matches!(ports[a], Port::Input(_))) {
                        r[d] = input[slot][pos];
                    } else if comptime!(matches!(ports[a], Port::Index(_))) {
                        index[d] = indices[slot][pos];
                    } else if comptime!(matches!(ports[a], Port::Output(_))) {
                        r[d] = output[slot][pos];
                    } else if comptime!(matches!(ports[a], Port::Flag(_))) {
                        r[d] = flags[slot][pos] as f64;
                    } else {
                        r[d] = params[comptime!(a * 4)];
                    }
                } else if comptime!(op == JUMP) {
                    cursor = d as i32;
                } else if comptime!(op == BRANCH_ZERO) {
                    if r[a] == 0.0f64 {
                        cursor = d as i32;
                    }
                } else if comptime!(op == SIZE) {
                    r[d] = params[comptime!(a * 4 + 1 + b)];
                } else if comptime!(op == LITERAL) {
                    r[d] = params[comptime!(ports.len() * 4 + a)];
                } else if comptime!(op == TID) {
                    index[d] = ABSOLUTE_POS as i32;
                } else if comptime!(op == IMMEDIATE) {
                    index[d] = comptime!(a as i32);
                } else if comptime!(blocks[i].body[k].integer) {
                    if comptime!(op == MOV) {
                        index[d] = index[a];
                    } else if comptime!(op == I_ADD) {
                        index[d] = index[a] + index[b];
                    } else if comptime!(op == I_SUB) {
                        index[d] = index[a] - index[b];
                    } else if comptime!(op == I_DIV) {
                        index[d] = index[a] / index[b];
                    } else {
                        index[d] = index[a] % index[b];
                    }
                } else {
                    arithmetic(r, comptime!(blocks[i].body[k].inst));
                }
                if comptime!(blocks[i].body[k].mirror) {
                    r[d] = index[d] as f64;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_addresses_need_no_float_mirror_until_payload_use() {
        let mut section = Section {
            first: 1,
            next: 7,
            cost: 6,
            nested: Vec::new(),
            block: vec![
                [TID, 0, 0, 0],
                [LOAD, 1, 0, 0],
                [BOUNDS, 1, 1, 0],
                [LOAD, 2, 1, 1],
                [STORE, 2, 2, 0],
                [STORE, 1, 3, 0],
            ],
        };
        let ports = [
            Port::Index(0),
            Port::Input(0),
            Port::Output(0),
            Port::Output(1),
        ];
        let plan = lower(&[section.clone()], &ports);
        let ops = &plan[0].body;
        assert_eq!(ops.len(), 5);
        assert!(ops[0].integer && !ops[0].mirror);
        assert!(ops[1].address && ops[1].integer && ops[1].mirror);
        assert!(ops[2].address && !ops[2].integer);
        section.block.pop();
        let plan = lower(&[section], &ports);
        assert!(!plan[0].body[1].mirror);
    }

    #[test]
    fn a_mixed_join_materializes_an_integer_as_fp64() {
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [MOV, 2, 0, 0],
            [BRANCH_ZERO, 5, 1, 0],
            [MOV, 2, 1, 0],
            [STORE, 2, 1, 0],
            [END, 0, 0, 0],
        ];
        let shader = Structured::lower(code.as_flattened(), 3, &[]).unwrap();
        assert!(eligible(&shader.body.sections));
        let plan = lower(&shader.body.sections, &[Port::Input(0), Port::Output(0)]);
        assert!(plan[0].body[2].mirror);
        assert!(plan[2].body[0].address);
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn multiple_outputs_recheck_changed_indices_and_rollback() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [STORE, 1, 2, 0],
            [BOUNDS, 1, 1, 0],
            [LOAD, 2, 1, 1],
            [STORE, 2, 3, 0],
            [END, 0, 0, 0],
        ];
        let program = Program::new(3, code.as_flattened(), &[]).with_structured_shader(true);
        let mut first = device.upload(&[7.; 5])?;
        let mut second = device.upload(&[8.; 5])?;
        for end in [1, 3, 2] {
            let indices = device.upload(&[2i32, 0, 1, 0, end])?;
            for value in [0.125, -3.25] {
                let values = [1., value, 5.25];
                let data = device.upload(&values)?;
                let old = (first.read()?, second.read()?);
                let result = program.execute(
                    &device,
                    5,
                    &mut [
                        Binding::Input(&indices, 1, 1),
                        Binding::Input(&data, 1, 1),
                        Binding::Update(&mut first, 1, 1),
                        Binding::Update(&mut second, 1, 1),
                    ],
                );
                if end == 3 {
                    assert!(result.is_err());
                    assert_eq!((first.read()?, second.read()?), old);
                } else {
                    result?;
                    assert_eq!(first.read()?, [2., 0., 1., 0., f64::from(end)]);
                    assert_eq!(second.read()?, [5.25, 1., value, 1., values[end as usize]]);
                }
            }
        }
        Ok(())
    }
}
