// SPDX-License-Identifier: AGPL-3.0-only
//! Compile small independent work-list loops directly into CubeCL. The
//! instruction stream and block boundaries are compile-time inputs. The
//! shader has no opcode fetch, global register bank or per-tick dispatch.
use super::{
    machine::gpu::{checked_store, claim_read},
    Buffer, Device, Result,
};
use crate::tuning::{Family, Kernel, Precision};
use cubecl::prelude::*;
use execution_ir::{op::*, Grid, Queue, WORDS};

type Inst = [u32; WORDS];

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub(super) struct Plan {
    prefix: Vec<Inst>,
    body: Vec<Vec<Inst>>,
    slots: usize,
    index: usize,
    condition: usize,
    bound: usize,
    step: usize,
}

impl Plan {
    pub(super) fn new(code: &[u32], slots: u32, queue: Queue) -> Option<Self> {
        let (ops, _) = code.as_chunks::<WORDS>();
        if queue.grouped || slots > 48 || ops.len() > 640 || ops.len() < 24 {
            return None;
        }
        let cursor = Grid::recognize(ops)?;
        let head = ops[ops.len() - 2][1] as usize;
        let first = head + 5;
        let end = ops.len() - 3;
        let mut boundaries = std::collections::BTreeSet::from([first, end]);
        for (pc, &[op, d, ..]) in ops[..end].iter().enumerate() {
            match op {
                TID | LITERAL | MOV | SIZE | BOUNDS | LOAD | STORE | NEG | ABS | SQRT | FINITE
                | NOT | ADD | SUB | MUL | DIV | MIN | MAX | EQ | NE | LT | LE | GT | GE | I_ADD
                | I_SUB | I_MUL | I_DIV | I_MOD | I_AND | F_ATOMIC_MIN | F_ATOMIC_MAX => {}
                BRANCH_ZERO | JUMP if pc >= head && pc < first => {}
                BRANCH_ZERO | JUMP if pc >= first && (pc + 1..=end).contains(&(d as usize)) => {
                    boundaries.insert(pc + 1);
                    boundaries.insert(d as usize);
                }
                _ => return None,
            }
        }
        if boundaries.len() > 32 {
            return None;
        }
        let boundaries: Vec<_> = boundaries.into_iter().collect();
        let mut body = Vec::new();
        for pair in boundaries.windows(2) {
            let mut block = ops[pair[0]..pair[1]].to_vec();
            let [op, d, ..] = block.last_mut()?;
            if matches!(*op, BRANCH_ZERO | JUMP) {
                *d = boundaries.binary_search(&(*d as usize)).ok()? as u32;
            }
            body.push(block);
        }
        Some(Self {
            prefix: ops[..head].to_vec(),
            body,
            slots: slots as usize,
            index: cursor.index - 1,
            condition: ops[head + 1][1] as usize,
            bound: cursor.bound - 1,
            step: cursor.stride - 1,
        })
    }
    pub(super) fn run(
        &self,
        device: &Device,
        count: usize,
        table: &[u32],
        input: &Buffer<f64>,
        staged: &mut Buffer<f64>,
        tags: &mut Buffer<i32>,
    ) -> Result<i32> {
        let gpu = device.accelerator().ok_or("expected a device queue")?;
        let bind = device.resident(table)?;
        let report = device.scratch(2, 0i32)?;
        let launch = device.plan_launch(
            count,
            &[count],
            Kernel {
                id: 0,
                family: Family::Checked,
                precision: Precision::F64,
                multiple: false,
                tiled: false,
            },
        )?;
        direct::launch(
            &gpu.client,
            launch.count,
            launch.dim,
            bind.arg(),
            input.arg(),
            staged.arg(),
            tags.arg(),
            report.arg(),
            count as u32,
            self.clone(),
        );
        device.submitted();
        let status = report.read()?;
        if status[1] != count as i32 {
            return Err("incomplete compiled queue".into());
        }
        Ok(status[0])
    }
}

// A compile-time instruction selects one branch during expansion.
// The only dynamic branches left are the original conditions and
// validation guards. The owner can never refer to a reserved tag.
#[cube]
fn block(
    r: &mut Array<f64>,
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    owner: i32,
    #[comptime] ops: Vec<Inst>,
) -> i32 {
    let mut target = 0i32;
    #[unroll]
    for i in 0..comptime!(ops.len()) {
        let op = comptime!(ops[i][0]);
        let d = comptime!(ops[i][1] as usize);
        let a = comptime!(ops[i][2] as usize);
        let b = comptime!(ops[i][3] as usize);
        if comptime!(op == TID) {
            r[d] = (owner - 1i32) as f64;
        } else if comptime!(op == LITERAL) {
            r[d] = input[a];
        } else if comptime!(op == BRANCH_ZERO) {
            if target == 0i32 && r[a] == 0.0f64 {
                target = d as i32;
            }
        } else if comptime!(op == JUMP) {
            if target == 0i32 {
                target = d as i32;
            }
        } else if comptime!(op == SIZE || op == BOUNDS) {
            let length = bind[comptime!(a * 8 + 4 + b)] as f64;
            if comptime!(op == SIZE) {
                r[d] = length;
            } else {
                let index = r[d];
                if !(index >= 0.0f64 && index < length && index == index.floor()) {
                    target = -2i32;
                }
            }
        } else if comptime!(op == LOAD || op == STORE) {
            let index = r[b];
            let base = comptime!(a * 8);
            // A failed ownership claim may have changed a tag. This worker
            // must never touch another staged value after that failure.
            if target == 0i32
                && index >= 0.0f64
                && index < (bind[base + 1usize] as f64)
                && index == index.floor()
            {
                let local = index as usize;
                let pos = bind[base + 2usize] as usize + local;
                if comptime!(op == LOAD) {
                    let kind = bind[base + 3usize];
                    if kind == 0u32 {
                        r[d] = input[bind[base] as usize + local];
                    } else {
                        let mut error = 0i32;
                        if kind != crate::checked::STAGED_INPUT {
                            error = claim_read(tags, pos, owner);
                        }
                        if error == 0i32 {
                            r[d] = staged[pos];
                        } else {
                            target = -error;
                        }
                    }
                } else {
                    let error = checked_store(tags, pos, owner, bind[base + 7usize], r[d], staged);
                    if error != 0i32 {
                        target = -error;
                    }
                }
            } else {
                target = -2i32;
            }
        } else if comptime!(op == F_ATOMIC_MIN || op == F_ATOMIC_MAX) {
            // If a guarded reduction is actually reached, retry the
            // original packet schedule before publishing any writes.
            target = -5i32;
        } else {
            let x = r[a];
            let y = r[comptime!(if op < ADD { 0 } else { b })];
            if comptime!(op == MOV) {
                r[d] = x;
            } else if comptime!(op == NEG) {
                r[d] = -x;
            } else if comptime!(op == ABS) {
                r[d] = x.abs();
            } else if comptime!(op == SQRT) {
                r[d] = x.sqrt();
            } else if comptime!(op == FINITE) {
                r[d] = (x.abs() <= f64::MAX) as u32 as f64;
            } else if comptime!(op == NOT) {
                r[d] = (x == 0.0f64) as u32 as f64;
            } else if comptime!(op == ADD || op == I_ADD) {
                r[d] = x + y;
            } else if comptime!(op == SUB || op == I_SUB) {
                r[d] = x - y;
            } else if comptime!(op == MUL || op == I_MUL) {
                r[d] = x * y;
            } else if comptime!(op == DIV) {
                r[d] = x / y;
            } else if comptime!(op == MIN) {
                r[d] = x.min(y);
            } else if comptime!(op == MAX) {
                r[d] = x.max(y);
            } else if comptime!(op == EQ) {
                r[d] = (x == y) as u32 as f64;
            } else if comptime!(op == NE) {
                r[d] = (x != y) as u32 as f64;
            } else if comptime!(op == LT) {
                r[d] = (x < y) as u32 as f64;
            } else if comptime!(op == LE) {
                r[d] = (x <= y) as u32 as f64;
            } else if comptime!(op == GT) {
                r[d] = (x > y) as u32 as f64;
            } else if comptime!(op == GE) {
                r[d] = (x >= y) as u32 as f64;
            } else {
                if x >= -2147483648.0f64
                    && x < 2147483648.0f64
                    && y >= -2147483648.0f64
                    && y < 2147483648.0f64
                {
                    let left = x as i32;
                    let right = y as i32;
                    if comptime!(op == I_AND) {
                        r[d] = (left & right) as f64;
                    } else if right == 0i32 || (left == i32::MIN && right == -1i32) {
                        target = -6i32;
                    } else if comptime!(op == I_DIV) {
                        r[d] = (left / right) as f64;
                    } else {
                        r[d] = (left % right) as f64;
                    }
                } else {
                    target = -6i32;
                }
            }
            if comptime!(op == I_ADD || op == I_SUB || op == I_MUL) {
                if !(r[d] >= -2147483648.0f64 && r[d] < 2147483648.0f64) {
                    target = -6i32;
                }
            }
        }
    }
    target
}

#[cube(launch)]
fn direct(
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    report: &mut [Atomic<i32>],
    count: u32,
    #[comptime] plan: Plan,
) {
    let lane = ABSOLUTE_POS;
    if lane < count as usize {
        let owner = lane as i32 + 1i32;
        let mut r = Array::<f64>::new(comptime!(plan.slots));
        #[unroll]
        for i in 0..comptime!(plan.slots) {
            r[i] = 0.0f64;
        }
        let mut status = block(
            &mut r,
            bind,
            input,
            staged,
            tags,
            owner,
            comptime!(plan.prefix.clone()),
        );
        let index = comptime!(plan.index);
        let step = comptime!(plan.step);
        let bound = comptime!(plan.bound);
        let mut passes = 0u32;
        while status == 0i32
            && r[index] < r[bound]
            && passes < comptime!(execution_ir::MAX_TICKS as u32 - 1)
        {
            r[comptime!(plan.condition)] = 1.0f64;
            let mut jump = 0i32;
            #[unroll]
            for j in 0..comptime!(plan.body.len()) {
                if status == 0i32 && jump <= j as i32 {
                    let result = block(
                        &mut r,
                        bind,
                        input,
                        staged,
                        tags,
                        owner,
                        comptime!(plan.body[j].clone()),
                    );
                    if result < 0i32 {
                        status = result;
                    }
                    jump = result;
                }
            }
            r[index] += r[step];
            if !(r[index] < 2147483648.0f64) {
                status = -6i32;
            }
            passes += 1u32;
        }
        if r[index] < r[bound] && status == 0i32 {
            status = -1i32;
        }
        if status != 0i32 {
            report[0].fetch_max(status.abs());
        }
        report[1].fetch_add(1i32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::{take_compiled_path, Binding, CompiledPath, Program};

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn compiled_queue_preserves_transaction() -> Result<()> {
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let device = Device::open(target)?;
        let ops = [
            [LITERAL, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [TID, 2, 0, 0],
            [SIZE, 3, 1, 0],
            [LOAD, 9, 4, 0],
            [GT, 4, 1, 0],
            [BRANCH_ZERO, 9, 4, 0],
            [LT, 5, 2, 3],
            [JUMP, 10, 0, 0],
            [GT, 5, 2, 3],
            [BRANCH_ZERO, 25, 5, 0],
            [LOAD, 6, 1, 2],
            [BOUNDS, 6, 2, 0],
            [LOAD, 7, 2, 6],
            [GT, 8, 7, 0],
            [BRANCH_ZERO, 18, 8, 0],
            [ADD, 7, 7, 7],
            [JUMP, 19, 0, 0],
            [NEG, 7, 7, 0],
            [STORE, 7, 2, 6],
            [GT, 8, 7, 9],
            [BRANCH_ZERO, 23, 8, 0],
            [F_ATOMIC_MAX, 7, 3, 0],
            [I_ADD, 2, 2, 1],
            [JUMP, 6, 0, 0],
            [END, 0, 0, 0],
        ];
        let kernel = Program::new(10, ops.as_flattened(), &[0.]).with_queue(17, true)?;
        let mut indices: Vec<i32> = (0..513).rev().collect();
        let original: Vec<f64> = (-256..257).map(f64::from).collect();
        let mut expected = original.clone();
        for x in &mut expected {
            *x = if *x > 0.0 { *x * 2.0 } else { -*x };
        }
        for trial in 0..4 {
            let mut output = device.upload(&original)?;
            let mut peak = device.upload(&[0f64])?;
            let threshold = if trial == 1 { 511. } else { 5000. };
            if trial == 2 {
                indices[512] = indices[0];
                expected[512] *= 2.;
                expected[0] = original[0];
            }
            if trial == 3 {
                indices[512] = 513;
            }
            let map = device.upload(&indices)?;
            let result = kernel.execute(
                &device,
                1,
                &mut [
                    Binding::Scalar(1.),
                    Binding::Input(&map, 1, 1),
                    Binding::Update(&mut output, 1, 1),
                    Binding::Update(&mut peak, 1, 1),
                    Binding::Scalar(threshold),
                ],
            );
            let route = take_compiled_path();
            if trial == 3 {
                assert!(result.is_err());
                assert_eq!(output.read()?, original);
            } else {
                result?;
                assert_eq!(output.read()?, expected);
            }
            assert_eq!(peak.read()?, [if trial == 1 { 512. } else { 0. }]);
            if trial == 0 {
                assert_eq!(route, Some(CompiledPath::DirectQueue(17)));
            } else {
                assert_eq!(route, None);
            }
        }
        Ok(())
    }
}
