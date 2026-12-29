// SPDX-License-Identifier: AGPL-3.0-only
//! A binding-time proof for acyclic maps. Track an interval relative to
//! each worker. A mutable port belongs to disjoint records only if every
//! possible read and write agrees on its pitch and stays within its record.
//! Joins include both successors of payload-dependent branches.
use super::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Value {
    Real,
    // For worker i, step*i + lo <= value <= step*i + hi.
    Integer { step: i64, lo: i64, hi: i64 },
}
use Value::{Integer, Real};

impl Value {
    fn fixed(x: i64) -> Self {
        Integer {
            step: 0,
            lo: x,
            hi: x,
        }
    }

    fn literal(x: f64) -> Self {
        if x == f64::from(x as i32) {
            Self::fixed(x as i64)
        } else {
            Real
        }
    }

    fn constant(self) -> Option<i64> {
        match self {
            Integer { step: 0, lo, hi } if lo == hi => Some(lo),
            _ => None,
        }
    }

    fn range(self, n: usize) -> Option<(i64, i64)> {
        match self {
            Real => None,
            Integer { step, lo, hi } => {
                let last = step.checked_mul(n as i64 - 1)?;
                Some((lo.checked_add(last.min(0))?, hi.checked_add(last.max(0))?))
            }
        }
    }

    fn inside(self, n: usize, size: u32) -> bool {
        matches!(self.range(n), Some((lo, hi)) if lo >= 0 && hi < i64::from(size))
    }

    fn join(self, rhs: Self, n: usize) -> Self {
        if self == rhs {
            return self;
        }
        if let (
            Integer { step, lo, hi },
            Integer {
                step: b,
                lo: c,
                hi: d,
            },
        ) = (self, rhs)
        {
            if step == b {
                return Integer {
                    step,
                    lo: lo.min(c),
                    hi: hi.max(d),
                };
            }
        }
        match (self.range(n), rhs.range(n)) {
            (Some((a, b)), Some((c, d))) => Integer {
                step: 0,
                lo: a.min(c),
                hi: b.max(d),
            },
            _ => Real,
        }
    }

    fn integer_op(self, op: u32, rhs: Self, n: usize) -> Option<Self> {
        let (
            Integer { step, lo, hi },
            Integer {
                step: b,
                lo: c,
                hi: d,
            },
        ) = (self, rhs)
        else {
            return None;
        };
        let value = match op {
            I_ADD => Integer {
                step: step.checked_add(b)?,
                lo: lo + c,
                hi: hi + d,
            },
            I_SUB => Integer {
                step: step.checked_sub(b)?,
                lo: lo - d,
                hi: hi - c,
            },
            I_MUL if rhs.constant().is_some() => Integer {
                step: step.checked_mul(c)?,
                lo: (lo * c).min(hi * c),
                hi: (lo * c).max(hi * c),
            },
            I_MUL if self.constant().is_some() => return rhs.integer_op(op, self, n),
            I_DIV | I_MOD if c > 0 && c == d && b == 0 => {
                let (first, last) = self.range(n)?;
                if first < 0 {
                    return None;
                }
                if op == I_DIV {
                    Integer {
                        step: 0,
                        lo: first / c,
                        hi: last / c,
                    }
                } else if first == last {
                    Self::fixed(first % c)
                } else {
                    Integer {
                        step: 0,
                        lo: 0,
                        hi: last.min(c - 1),
                    }
                }
            }
            _ => return None,
        };
        let (low, high) = value.range(n)?;
        if low < i64::from(i32::MIN) || high > i64::from(i32::MAX) {
            return None;
        }
        if n == 1 {
            return Some(Integer {
                step: 0,
                lo: low,
                hi: high,
            });
        }
        Some(value)
    }

    fn limit(self, op: u32, rhs: Self, n: usize) -> Self {
        let (Some((a, b)), Some((c, d))) = (self.range(n), rhs.range(n)) else {
            return Real;
        };
        if op == MIN {
            Integer {
                step: 0,
                lo: a.min(c),
                hi: b.min(d),
            }
        } else {
            Integer {
                step: 0,
                lo: a.max(c),
                hi: b.max(d),
            }
        }
    }
}

fn access(
    key: &Key,
    slot: usize,
    index: Value,
    pitches: &mut [Option<i64>],
) -> std::result::Result<(), &'static str> {
    if !index.inside(key.n, key.shapes[slot][0]) {
        return Err("contract_flat_bounds");
    }
    if let Port::Output(port) = key.ports[slot] {
        if key.n > 1 {
            let Integer { step, lo, hi } = index else {
                return Err("contract_non_affine_output");
            };
            if lo < 0 || hi >= step {
                return Err("contract_cross_worker");
            }
            if *pitches[port].get_or_insert(step) != step {
                return Err("contract_mixed_pitch");
            }
        }
    }
    Ok(())
}

pub(super) fn prove(
    key: &Key,
    sections: &[Section],
    slots: usize,
    constants: &[f64],
) -> std::result::Result<(), &'static str> {
    if key.n == 0
        || key.n >= execution_ir::GROUP_MAX as usize
        || key
            .ports
            .iter()
            .any(|port| matches!(port, Port::Flag(_) | Port::Word(_)))
    {
        return Err("contract_storage");
    }
    let mut pitches = vec![None; key.ports.len()];
    let mut incoming = BTreeMap::from([(1, vec![Real; slots])]);
    for section in sections {
        if !section.nested.is_empty() {
            return Err("contract_loop");
        }
        let Some(mut regs) = incoming.remove(&section.first) else {
            continue;
        };
        let mut edges = [Some(section.next), None];
        for &[op, dst, a, b] in &section.block {
            let (d, a, b) = (dst as usize, a as usize, b as usize);
            let value = match op {
                TID if key.n == 1 => Value::fixed(0),
                TID => Integer {
                    step: 1,
                    lo: 0,
                    hi: 0,
                },
                IMMEDIATE => Value::fixed(a as i64),
                LITERAL => Value::literal(constants[a]),
                SIZE => Value::fixed(i64::from(key.shapes[a][b + 1])),
                BOUNDS => {
                    if !regs[d].inside(key.n, key.shapes[a][b + 1]) {
                        return Err("contract_axis_bounds");
                    }
                    continue;
                }
                LOAD if matches!(key.ports[a], Port::Scalar { .. }) => {
                    if regs[b].constant() != Some(0) {
                        return Err("contract_scalar_address");
                    }
                    Value::literal(key.scalar(a))
                }
                LOAD => {
                    access(key, a, regs[b], &mut pitches)?;
                    if matches!(key.ports[a], Port::Index(_)) {
                        Integer {
                            step: 0,
                            lo: i64::from(i32::MIN),
                            hi: i64::from(i32::MAX),
                        }
                    } else {
                        Real
                    }
                }
                STORE => {
                    if !matches!(key.ports[a], Port::Output(_)) {
                        return Err("contract_non_output");
                    }
                    access(key, a, regs[b], &mut pitches)?;
                    continue;
                }
                MOV => regs[a],
                INT if regs[a].range(key.n).is_some() => regs[a],
                I_ADD..=I_MOD => regs[a]
                    .integer_op(op, regs[b], key.n)
                    .ok_or("contract_integer_range")?,
                MIN | MAX => regs[a].limit(op, regs[b], key.n),
                NOT | FINITE | EQ..=GE => Integer {
                    step: 0,
                    lo: 0,
                    hi: 1,
                },
                NEG | ABS | SQRT | FLOAT | ADD..=POW => Real,
                BRANCH_ZERO => {
                    match regs[a].constant() {
                        Some(0) => edges = [Some(dst as i32), None],
                        None => edges[1] = Some(dst as i32),
                        _ => {}
                    }
                    continue;
                }
                JUMP => {
                    edges = [Some(dst as i32), None];
                    continue;
                }
                _ => return Err("contract_unsupported_operation"),
            };
            regs[d] = value;
        }
        for next in edges.into_iter().flatten() {
            if next <= section.first {
                return Err("contract_backedge");
            }
            if let Some(existing) = incoming.get_mut(&next) {
                for (prior, &new) in existing.iter_mut().zip(&regs) {
                    *prior = prior.join(new, key.n);
                }
            } else {
                incoming.insert(next, regs.clone());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector_key() -> Key {
        Key {
            n: 5,
            shapes: vec![[5, 5, 0, 0], [15, 5, 0, 0], [5, 5, 0, 0]],
            scalars: Vec::new(),
            indices: Vec::new(),
            ports: vec![Port::Input(0), Port::Output(0), Port::Index(0)],
        }
    }

    fn contract(key: &Key, code: &[Inst]) -> std::result::Result<(), &'static str> {
        let constants = [0., 1., 3., 4.];
        let shader = Structured::lower(code.as_flattened(), 8, &constants).unwrap();
        prove(key, &shader.body.sections, 8, &constants)
    }

    #[test]
    fn separate_records_and_axis_bounds_are_required_on_both_paths() {
        let mut key = vector_key();
        let mut code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [BOUNDS, 0, 1, 0],
            [LITERAL, 2, 2, 0],
            [I_MUL, 3, 0, 2],
            [STORE, 1, 1, 3],
            [BRANCH_ZERO, 10, 1, 0],
            [LITERAL, 4, 1, 0],
            [I_ADD, 5, 3, 4],
            [STORE, 1, 1, 5],
            [END, 0, 0, 0],
        ];
        assert_eq!(contract(&key, &code), Ok(()));
        key.shapes[1][1] = 4;
        assert_eq!(contract(&key, &code), Err("contract_axis_bounds"));
        key.shapes[1] = [24, 8, 0, 0];
        code[7][2] = 2;
        assert_eq!(contract(&key, &code), Err("contract_cross_worker"));
        code[9][3] = 0;
        assert_eq!(contract(&key, &code), Err("contract_mixed_pitch"));
        key.ports[0] = Port::Output(0);
        assert_eq!(contract(&key, &code), Err("contract_mixed_pitch"));
    }

    #[test]
    fn a_signed_index_needs_both_clamps() {
        let key = vector_key();
        let mut code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 2, 0],
            [LITERAL, 2, 0, 0],
            [LITERAL, 3, 3, 0],
            [MAX, 4, 1, 2],
            [MIN, 5, 4, 3],
            [LOAD, 6, 0, 5],
            [STORE, 6, 1, 0],
            [END, 0, 0, 0],
        ];
        assert!(contract(&key, &code).is_ok());
        code[6][3] = 4;
        assert_eq!(contract(&key, &code), Err("contract_flat_bounds"));
        code[6][3] = 5;
        code[5][2] = 1;
        assert_eq!(contract(&key, &code), Err("contract_flat_bounds"));
        code[5] = [I_ADD, 5, 1, 3];
        assert_eq!(contract(&key, &code), Err("contract_integer_range"));
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn vector_map_is_direct_only_for_a_valid_shape() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [BOUNDS, 0, 1, 0],
            [LITERAL, 2, 0, 0],
            [I_MUL, 3, 0, 2],
            [STORE, 1, 1, 3],
            [BRANCH_ZERO, 10, 1, 0],
            [LITERAL, 4, 1, 0],
            [I_ADD, 5, 3, 4],
            [STORE, 1, 1, 5],
            [END, 0, 0, 0],
        ];
        let program = Program::new(6, code.as_flattened(), &[3., 1.]).with_structured_shader(true);
        let mut output = device.upload(&[7.; 15])?;
        let mut expected = vec![7.; 15];
        for size in [5, 5, 6, 5] {
            let values = [0., 1., 2., 0., 4., 5.];
            let input = device.upload(&values[..size])?;
            let before = device.stats();
            let result = program.execute(
                &device,
                size,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Update(&mut output, 1, 3),
                ],
            );
            if size > 5 {
                assert!(result.is_err());
            } else {
                result?;
                if std::env::var("GPU_EXECUTION_CONTRACT").as_deref() == Ok("affine") {
                    let after = device.stats();
                    assert_eq!(after.dispatches - before.dispatches, 1);
                    assert_eq!(after.d2h_count, before.d2h_count);
                }
                for (row, &value) in values[..size].iter().enumerate() {
                    expected[3 * row] = value;
                    if value != 0. {
                        expected[3 * row + 1] = value;
                    }
                }
            }
            assert_eq!(output.read()?, expected);
        }
        Ok(())
    }
}
