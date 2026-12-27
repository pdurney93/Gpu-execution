// SPDX-License-Identifier: AGPL-3.0-only
//! Join two independent per-index transforms, retaining the intermediate store.
use super::program::Program;
use execution_ir::{op::*, Access, Layout, WORDS};

impl Program<'_> {
    /// The caller must bind three disjoint, full-length scalar FP64 arrays.
    /// No indirect addressing, fallible arithmetic or control flow is allowed.
    pub fn fuse_pointwise(&self, next: &Program<'_>) -> Option<Program<'static>> {
        let mut code = vec![];
        let mut constants = vec![];
        let mut base = 0;
        let input = Layout {
            rank: 1,
            width: 1,
            access: Access::Input,
        };
        let update = Layout {
            access: Access::Update,
            ..input
        };
        for (slot, p) in [(0, self), (1, next)] {
            if p.registers > 32 || p.code.len() > 32 * WORDS || p.constants.len() > 32 {
                return None;
            }
            execution_ir::verify(&p.code, p.registers, p.constants.len(), &[input, update]).ok()?;
            let mut index = [false; 32];
            let mut loaded = false;
            let (ops, _) = p.code.as_chunks::<WORDS>();
            let ([END, ..], body) = ops.split_last()? else {
                return None;
            };
            for (ip, &[op, d, a, b]) in body.iter().enumerate() {
                if op == JUMP && d as usize == ip + 1 {
                    continue;
                }
                if op == BOUNDS && index[d as usize] && a <= 1 && b == 0 {
                    code.extend([BOUNDS, d + base, slot + a, 0]);
                    continue;
                }
                let tid = match op {
                    TID => true,
                    MOV => index[a as usize],
                    _ => false,
                };
                let args = match op {
                    TID => [0, 0],
                    LITERAL => [a + constants.len() as u32, 0],
                    NEG | ABS | MOV => [a + base, 0],
                    ADD | SUB | MUL | MIN | MAX => [a + base, b + base],
                    LOAD if a == 0 && index[b as usize] => {
                        loaded = true;
                        [slot, b + base]
                    }
                    STORE if a == 1 && index[b as usize] && ip + 1 == body.len() => {
                        [slot + 1, b + base]
                    }
                    _ => return None,
                };
                code.extend([op, d + base, args[0], args[1]]);
                index[d as usize] = tid;
            }
            if !loaded || body.last()?[0] != STORE {
                return None;
            }
            constants.extend_from_slice(&p.constants);
            base += p.registers;
        }
        code.extend([END, 0, 0, 0]);
        execution_ir::verify(&code, base, constants.len(), &[input, update, update]).ok()?;
        Some(Program::owned(base, code, constants))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn shift(by: f64, addr: u32) -> Program<'static> {
        Program::owned(
            3,
            vec![
                TID, 0, 0, 0, LOAD, 1, 0, 0, LITERAL, 2, 0, 0, ADD, 1, 1, 2, STORE, 1, 1, addr,
                END, 0, 0, 0,
            ],
            vec![by],
        )
    }
    #[test]
    fn only_per_index_pairs() {
        let a = shift(2.0, 0);
        assert!(a.fuse_pointwise(&shift(3.0, 2)).is_none());
        assert!(shift(1.0, 1).fuse_pointwise(&a).is_none());
        let fused = a.fuse_pointwise(&shift(3.0, 0)).unwrap();
        assert_eq!(&*fused.constants, &[2., 3.]);
        assert_eq!(fused.code.len(), 11 * WORDS);
    }
}
