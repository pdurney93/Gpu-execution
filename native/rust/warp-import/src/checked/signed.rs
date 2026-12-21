// SPDX-License-Identifier: AGPL-3.0-only
//! Definitely signed integer registers in a verified row program.
//! Keep the float representation for mixed uses and joins. A native
//! integer copy is only read if every predecessor has established it.
use execution_ir::{op::*, WORDS};
use std::fmt::Write;

type Inst = [u32; WORDS];

#[derive(Clone, Copy, Default)]
pub(super) struct Signed(u128);

impl Signed {
    pub fn has(self, slot: u32) -> bool {
        self.0 & (1u128 << slot) != 0
    }

    fn result(self, [op, _, a, b]: Inst, constants: &[f64], inputs: &[bool]) -> bool {
        match op {
            TID
            | SIZE
            | INT
            | BYTE
            | SHORT
            | USHORT
            | I_FETCH_INC
            | U_TO_INT
            | FINITE
            | IS_NAN
            | NOT
            | EQ..=GE
            | I_DIV..=I_SHR => true,
            LITERAL => {
                let value = constants[a as usize];
                value == value as i32 as f64
            }
            MOV => self.has(a),
            LOAD => inputs[a as usize],
            I_ADD | I_SUB | I_MUL => self.has(a) && self.has(b),
            _ => false,
        }
    }

    fn transfer(self, inst: Inst, constants: &[f64], inputs: &[bool]) -> Self {
        let [op, d, a, _] = inst;
        match op {
            BOUNDS | STORE | I_ATOMIC_MAX | I_ATOMIC_ADD | I_ATOMIC_OR | F_ATOMIC_ADD
            | F_ATOMIC_MIN | F_ATOMIC_MAX | JUMP | BRANCH_ZERO | END => self,
            LANE_SET => {
                let mask = ((1u128 << (a & 255)) - 1) << (a >> 8);
                Self(self.0 & !mask)
            }
            _ if self.result(inst, constants, inputs) => Self(self.0 | (1u128 << d)),
            _ => Self(self.0 & !(1u128 << d)),
        }
    }

    // Only called on verified programs with at most 96 registers.
    // Each PC can lose each bit at most once, including on backedges.
    pub fn analyze(ops: &[Inst], constants: &[f64], inputs: &[bool]) -> Vec<Self> {
        let mut entries = vec![None; ops.len()];
        // Both register files start at zero on every worker.
        let mut pending = vec![(0, Self(u128::MAX))];
        while let Some((pc, mut incoming)) = pending.pop() {
            if let Some(Self(prior)) = entries[pc] {
                incoming.0 &= prior;
                if incoming.0 == prior {
                    continue;
                }
            }
            entries[pc] = Some(incoming);
            let inst = ops[pc];
            let out = incoming.transfer(inst, constants, inputs);
            if matches!(inst[0], JUMP | BRANCH_ZERO) {
                pending.push((inst[1] as usize, out));
            }
            if !matches!(inst[0], END | JUMP) {
                pending.push((pc + 1, out));
            }
        }
        entries.into_iter().map(Option::unwrap_or_default).collect()
    }

    // Write the integer operation directly, retaining checked overflow
    // and the same signed remainder semantics as the generic evaluator.
    pub fn lower(self, code: &mut String, inst: Inst, constants: &[f64]) -> bool {
        let [op, d, a, b] = inst;
        let dst = d + 1;
        let expr = match op {
            TID => "worker as i32".to_owned(),
            LITERAL if self.result(inst, constants, &[]) => {
                format!("{}i32", constants[a as usize] as i32)
            }
            SIZE => format!("shape{a}[{}] as i32", 4 + b),
            BOUNDS if self.has(d) => {
                writeln!(
                    code,
                    "if ix[{dst}] as usize >= shape{a}[{}] as usize {{return 2;}}",
                    4 + b
                )
                .unwrap();
                return true;
            }
            MOV if self.has(a) => {
                writeln!(code, "ix[{dst}]=ix[{}];r[{dst}]=r[{}];", a + 1, a + 1).unwrap();
                return true;
            }
            I_ADD..=I_MOD if self.has(a) && self.has(b) => {
                let operation = match op {
                    I_ADD => "checked_add",
                    I_SUB => "checked_sub",
                    I_MUL => "checked_mul",
                    I_DIV => "checked_div",
                    _ => "checked_rem",
                };
                format!(
                    "match ix[{}].{operation}(ix[{}]){{Some(v)=>v,None=>return 6}}",
                    a + 1,
                    b + 1
                )
            }
            _ => return false,
        };
        writeln!(code, "ix[{dst}]={expr};r[{dst}]=ix[{dst}] as f64;").unwrap();
        true
    }

    pub fn mirror(self, code: &mut String, inst: Inst, constants: &[f64], inputs: &[bool]) {
        if self.result(inst, constants, inputs) {
            let d = inst[1] + 1;
            writeln!(code, "ix[{d}]=r[{d}] as i32;").unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lose_index_proof_at_merge_backedge_and_indirect_lane_write() {
        let ops = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [BRANCH_ZERO, 4, 0, 0],
            [LOAD, 1, 0, 0],
            [I_ADD, 2, 1, 0],
            [MOV, 3, 0, 0],
            [MOV, 4, 3, 0],
            [BRANCH_ZERO, 10, 0, 0],
            [MOV, 3, 2, 0],
            [JUMP, 6, 0, 0],
            [LANE_SET, 1, 2, 0],
            [END, 0, 0, 0],
        ];
        let facts = Signed::analyze(&ops, &[1.], &[false]);
        assert!(facts[3].has(1));
        assert!(!facts[4].has(1));
        assert!(!facts[5].has(2));
        assert!(!facts[6].has(3));
        assert!(facts[10].has(0));
        assert!(!facts[11].has(0));
        let integers = Signed::analyze(&ops, &[1.], &[true]);
        assert!(integers[6].has(3));
    }
}
