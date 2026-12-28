// SPDX-License-Identifier: AGPL-3.0-only
//! Lower a small verified program into nested blocks at shader expansion
//! time. Backedges can only return to the beginning of their own loop.
//! Forward exits may leave any number of enclosing loops. No operation
//! or branch target is loaded from an instruction buffer on the device.
use super::*;
mod chunk;
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Section {
    // Targets are one based. Zero means fallthrough and negatives are errors.
    first: i32,
    next: i32,
    block: Vec<Inst>,
    nested: Vec<Section>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(in crate::checked) struct Structured {
    slots: usize,
    large: bool,
    fuel: u32,
    sections: Vec<Section>,
    finish: i32,
    chunk: Option<chunk::Chunk>,
}

impl Structured {
    /// Called only on verified code. Bound compilation and register cost
    /// independently of the dynamic loop trip counts.
    pub(in crate::checked) fn new(code: &[u32], slots: u32) -> Option<Self> {
        let (ops, tail) = code.as_chunks::<WORDS>();
        if !tail.is_empty()
            || slots > 96
            || !(2..=2560).contains(&ops.len())
            || ops.last()?[0] != END
            // pow64 expands to a sizeable polynomial and special cases.
            || ops.iter().filter(|op| op[0] == POW).count() > 2
        {
            return None;
        }
        let finish = ops.len() - 1;
        let mut starts = BTreeSet::from([0, finish]);
        let mut loops = Vec::new();
        for (pc, &[op, d, ..]) in ops[..finish].iter().enumerate() {
            match op {
                TID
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
                | ADD
                | SUB
                | MUL
                | DIV
                | POW
                | MIN
                | MAX
                | EQ
                | NE
                | LT
                | LE
                | GT
                | GE
                | I_ADD
                | I_SUB
                | I_MUL
                | I_DIV
                | I_MOD
                | I_AND
                | I_OR
                | I_XOR
                | I_SHL
                | I_SHR
                | BYTE
                | INT
                | SHORT
                | USHORT
                | FLOAT
                | LANE_GET
                | LANE_SET
                | U_CAST..=U_SHR
                | I_ATOMIC_OR
                | I_ATOMIC_ADD
                | I_ATOMIC_LOAD
                | I_ATOMIC_CAS
                | I_ATOMIC_EXCH
                | I_ATOMIC_MAX
                | I_FETCH_INC
                | RNG_INIT
                | RNG_INIT_ONE
                | RNG_STEP
                => {}
                BRANCH_ZERO | JUMP => {
                    let dest = d as usize;
                    if dest > finish || dest == pc {
                        return None;
                    }
                    if dest < pc {
                        if op != JUMP || loops.len() >= 8 {
                            return None;
                        }
                        loops.push((dest, pc));
                    }
                    starts.insert(dest);
                    starts.insert(pc + 1);
                }
                _ => return None,
            }
        }
        if starts.len() > 320 {
            return None;
        }
        for &(head, last) in &loops {
            // A branch entering the middle would skip the loop guard.
            for (pc, &[op, to, ..]) in ops.iter().enumerate() {
                if matches!(op, BRANCH_ZERO | JUMP)
                    && !(head..=last).contains(&pc)
                    && (head + 1..=last).contains(&(to as usize))
                {
                    return None;
                }
            }
        }
        let large = (loops.is_empty() && (ops.len() >= 32 || starts.len() > 6))
            || slots > 48
            || ops.len() > 320
            || loops.len() > 4
            || starts.len() > 40;
        // A 256-element chunk can take more than one quantum even with a
        // short loop body. Keep the same hard cap as the large shader path.
        let fuel = if large || super::super::program::chunked_loop(code) {
            8 * execution_ir::QUANTUM
        } else {
            execution_ir::QUANTUM
        };
        let starts: Vec<_> = starts.into_iter().collect();
        let mut sections = Vec::new();
        for pair in starts.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            let mut body = ops[from..to].to_vec();
            let [op, dest, ..] = body.last_mut()?;
            if matches!(*op, BRANCH_ZERO | JUMP) {
                *dest += 1;
            }
            sections.push(Section {
                first: (from + 1) as i32,
                next: (to + 1) as i32,
                block: body,
                nested: vec![],
            });
            let [op, d, ..] = ops[to - 1];
            if op == JUMP && (d as usize) < to - 1 {
                let first = d as i32 + 1;
                let mut idx = sections.len().checked_sub(1)?;
                while sections[idx].first != first {
                    idx = idx.checked_sub(1)?;
                }
                let nested = sections.split_off(idx);
                sections.push(Section {
                    first,
                    next: (to + 1) as i32,
                    block: vec![],
                    nested,
                });
            }
        }
        Some(Self {
            slots: slots as usize,
            large,
            fuel,
            chunk: match loops.as_slice() {
                &[(head, last)] if fuel >= 32_768 => {
                    chunk::Chunk::new(ops, slots, head, last, &sections)
                }
                _ => None,
            },
            sections,
            finish: (finish + 1) as i32,
        })
    }

    pub(in crate::checked) fn enabled(&self, mode: crate::checked::ShaderBudget) -> bool {
        use crate::checked::ShaderBudget;
        match mode {
            ShaderBudget::Disabled => false,
            ShaderBudget::Compact => !self.large,
            ShaderBudget::Large => true,
        }
    }
    pub(in crate::checked) fn prepare(
        device: &Device,
        n: usize,
        len: usize,
    ) -> Result<(Buffer<i32>, Buffer<i32>)> {
        let gpu = device.accelerator().ok_or("expected an accelerator")?;
        let tags = device.scratch_empty::<i32>(len)?;
        // Slot zero is the sticky error code. Spread large grids' completion
        // atomics over 64 counters to avoid a single contended address.
        let counters = if n >= 65_536 { 64 } else { 1 };
        let report = device.scratch_empty::<i32>(1 + counters)?;
        initialize::launch(
            &gpu.client,
            crate::accelerator::count(len.max(report.len())),
            CubeDim::new_1d(crate::LANES),
            tags.arg(),
            report.arg(),
        );
        device.submitted();
        Ok((tags, report))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::checked) fn run(
        &self,
        device: &Device,
        n: usize,
        table: &[u32],
        input: &Buffer<f64>,
        staged: &mut Buffer<f64>,
        tags: &mut Buffer<i32>,
        report: &mut Buffer<i32>,
    ) -> Result<i32> {
        let gpu = device.accelerator().ok_or("expected an accelerator")?;
        let bind = device.resident(table)?;
        let counters = report.len() - 1;
        // Shared arithmetic emitter takes this binding. Reduction opcodes
        // are excluded, so no lane accesses the placeholder.
        let partials = device.scratch_empty::<f64>(1)?;
        if let Some(chunk) = self.chunk.as_ref().filter(|chunk| {
            chunk.use_workgroup(n)
                && table.chunks_exact(execution_ir::HEADER).all(|h| h[3] != 2)
        }) {
            chunk::execute::launch(
                &gpu.client,
                CubeCount::Static(n as u32, 1, 1),
                CubeDim::new_1d(128),
                bind.arg(),
                input.arg(),
                staged.arg(),
                tags.arg(),
                partials.arg(),
                report.arg(),
                n as u32,
                chunk.clone(),
            );
        } else {
            let launch = device.plan_launch(
                n,
                &[n],
                Kernel {
                    id: 0,
                    family: Family::StructuredGather,
                    precision: Precision::F64,
                    multiple: false,
                    tiled: false,
                },
            )?;
            execute::launch(
                &gpu.client,
                launch.count,
                launch.dim,
                bind.arg(),
                input.arg(),
                staged.arg(),
                tags.arg(),
                partials.arg(),
                report.arg(),
                n as u32,
                self.clone(),
            );
        }
        device.submitted();
        let status = report.read()?;
        if status[1..]
            .iter()
            .enumerate()
            .any(|(i, &done)| done as usize != n / counters + usize::from(i < n % counters))
        {
            return Err("incomplete structured dispatch".into());
        }
        Ok(status[0])
    }
}

#[cube(launch)]
fn initialize(tags: &mut [i32], report: &mut [i32]) {
    let lane = ABSOLUTE_POS;
    if lane < tags.len() {
        tags[lane] = crate::checked::machine::UNTOUCHED;
    }
    if lane < report.len() {
        report[lane] = 0i32;
    }
}

// The only recursion is over a bounded tree during expansion. Dynamic
// loops consume one instruction budget per worker. On exhaustion the
// caller discards the transaction and resumes with the original program.
#[cube]
fn region(
    r: &mut Array<f64>,
    fuel: &mut Array<u32>,
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    owner: i32,
    start: i32,
    #[comptime] sections: Vec<Section>,
) -> i32 {
    let mut cursor = start;
    #[unroll]
    for i in 0..comptime!(sections.len()) {
        let first = comptime!(sections[i].first);
        if comptime!(sections[i].nested.is_empty()) {
            if cursor == first {
                let cost = comptime!(sections[i].block.len() as u32);
                if fuel[0usize] >= cost {
                    fuel[0usize] -= cost;
                    cursor = block(
                        r,
                        bind,
                        input,
                        staged,
                        tags,
                        owner,
                        partials,
                        report,
                        count,
                        comptime!(sections[i].block.clone()),
                    );
                    if cursor == 0i32 {
                        cursor = comptime!(sections[i].next);
                    }
                } else {
                    cursor = -1i32;
                }
            }
        } else {
            while cursor == first {
                cursor = region(
                    r,
                    fuel,
                    bind,
                    input,
                    staged,
                    tags,
                    partials,
                    report,
                    count,
                    owner,
                    cursor,
                    comptime!(sections[i].nested.clone()),
                );
            }
        }
    }
    cursor
}

#[cube(launch)]
fn execute(
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    #[comptime] plan: Structured,
) {
    let lane = ABSOLUTE_POS;
    if lane < count as usize {
        let mut r = Array::<f64>::new(comptime!(plan.slots));
        #[unroll]
        for i in 0..comptime!(plan.slots) {
            r[i] = 0.0f64;
        }
        let mut fuel = Array::<u32>::new(1usize);
        fuel[0usize] = comptime!(plan.fuel);
        let result = region(
            &mut r,
            &mut fuel,
            bind,
            input,
            staged,
            tags,
            partials,
            report,
            count,
            lane as i32 + 1i32,
            1i32,
            comptime!(plan.sections.clone()),
        );
        if result != comptime!(plan.finish) {
            report[0].fetch_max(result.abs().max(1i32));
        }
        report[1usize + (lane & (report.len() - 2usize))].fetch_add(1i32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::{take_compiled_path, Binding, CompiledPath, Program};

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn contended_exchange_and_cas() -> Result<()> {
        use crate::checked::ShaderBudget;
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let gpu = Device::open(target)?;
        let cpu = Device::cpu();
        for device in [&cpu, &gpu] {
            for structured in [false, true] {
                for (operation, initial, replacement) in [
                    (I_ATOMIC_CAS, 0, -17),
                    (I_ATOMIC_CAS, 42, -17),
                    (I_ATOMIC_EXCH, -4, 0),
                    (I_ATOMIC_EXCH, 0, 11),
                    (I_ATOMIC_EXCH, 13, -19),
                ] {
                    let mut code = vec![[LITERAL, 1, 0, 0]; 32];
                    code.extend([
                        [TID, 0, 0, 0],
                        [LITERAL, 2, 1, 0],
                        [operation, 1, 1, 2],
                        [STORE, 1, 2, 0],
                        [BOUNDS, 0, 0, 0],
                        [END, 0, 0, 0],
                    ]);
                    let constants = [0., replacement as f64];
                    let mut program = Program::new(3, code.as_flattened(), &constants);
                    if structured {
                        program = program.with_structured_shader_budget(ShaderBudget::Large);
                    }
                    for n in [1usize, 33, 513] {
                        let mut state = device.upload(&[initial])?;
                        let mut result = device.upload(&vec![77i32; n])?;
                        for size in [n - 1, n] {
                            let bound = device.upload(&vec![0i32; size])?;
                            take_compiled_path();
                            let run = program.execute(device, n, &mut [
                                Binding::Input(&bound, 1, 1),
                                Binding::Atomic(&mut state, 1),
                                Binding::Update(&mut result, 1, 1),
                            ]);
                            let path = take_compiled_path();
                            if size < n {
                                assert!(run.is_err());
                                assert_eq!(state.read()?, [initial]);
                                assert_eq!(result.read()?, vec![77; n]);
                                continue;
                            }
                            run?;
                            if structured && std::ptr::eq(device, &gpu) {
                                assert_eq!(path, Some(CompiledPath::DeviceStructured));
                            } else {
                                assert_eq!(path, None);
                            }
                            let last = if operation == I_ATOMIC_CAS && initial != 0 {
                                initial
                            } else {
                                replacement
                            };
                            assert_eq!(state.read()?, [last]);
                            let mut expected = vec![last; n];
                            expected[0] = initial;
                            let mut observed = result.read()?;
                            observed.sort();
                            expected.sort();
                            assert_eq!(observed, expected);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // Each worker repeatedly gathers a triplet. Dynamic vector loads
    // and a sign-dependent branch run inside the inner loop.
    const NESTED: [[u32; WORDS]; 32] = [
        [LITERAL, 0, 0, 0],
        [LITERAL, 1, 1, 0],
        [LITERAL, 2, 2, 0],
        [TID, 3, 0, 0],
        [LOAD, 4, 0, 0],
        [MOV, 5, 0, 0],
        [MOV, 6, 0, 0],
        [LOAD, 7, 1, 3],
        [LT, 8, 5, 4],
        [BRANCH_ZERO, 30, 8, 0],
        [MOV, 9, 0, 0],
        [LT, 10, 9, 2],
        [BRANCH_ZERO, 26, 10, 0],
        [I_ADD, 11, 7, 9],
        [BOUNDS, 11, 2, 0],
        [LOAD, 12, 2, 11],
        [ADD, 13, 12, 1],
        [ADD, 14, 13, 1],
        [LANE_GET, 15, (12 << 8) | 3, 9],
        [GT, 16, 15, 0],
        [BRANCH_ZERO, 23, 16, 0],
        [ADD, 6, 6, 15],
        [JUMP, 24, 0, 0],
        [SUB, 6, 6, 15],
        [I_ADD, 9, 9, 1],
        [JUMP, 11, 0, 0],
        [BOUNDS, 3, 3, 0],
        [STORE, 6, 3, 3],
        [I_ADD, 5, 5, 1],
        [JUMP, 8, 0, 0],
        [BOUNDS, 7, 2, 0],
        [END, 0, 0, 0],
    ];

    #[test]
    fn reject_branch_into_nested_loop_and_unhandled_op() {
        assert!(Structured::new(NESTED.as_flattened(), 17).is_some());
        let mut bad = NESTED;
        bad[9][1] = 13;
        assert!(Structured::new(bad.as_flattened(), 17).is_none());
        bad = NESTED;
        bad[16][0] = ACOS;
        assert!(Structured::new(bad.as_flattened(), 17).is_none());
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn nested_gather_budget_and_rollback() -> Result<()> {
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let device = Device::open(target)?;
        let program =
            Program::new(17, NESTED.as_flattened(), &[0., 1., 3.]).with_structured_shader(true);
        let values: Vec<f64> = (-10..=10).map(f64::from).collect();
        let field = device.upload(&values)?;
        for (passes, invalid) in [(3, false), (200, false), (2, true)] {
            let mut rows: Vec<i32> = (0..19).rev().collect();
            if invalid {
                rows[18] = 19;
            }
            let indices = device.upload(&rows)?;
            let mut out = device.upload(&[-1f64; 19])?;
            take_compiled_path();
            let result = program.execute(
                &device,
                19,
                &mut [
                    Binding::Scalar(passes as f64),
                    Binding::Input(&indices, 1, 1),
                    Binding::Input(&field, 1, 1),
                    Binding::Update(&mut out, 1, 1),
                ],
            );
            let path = take_compiled_path();
            let retry = crate::checked::take_device_retry();
            if passes == 200 {
                let retry = retry.expect("budget must discard the trial");
                assert_eq!(retry.schedule, "structured_shader");
                assert_eq!(retry.reason, "instruction budget");
            } else if !invalid {
                assert!(retry.is_none());
            }
            if invalid {
                assert!(result.is_err());
                assert_eq!(out.read()?, [-1.; 19]);
                assert_eq!(path, None);
                continue;
            }
            result?;
            let mut expected = Vec::new();
            for row in rows {
                let mut total = 0.;
                for i in 0..3 {
                    total += (values[row as usize + i] + i as f64).abs();
                }
                expected.push(total * passes as f64);
            }
            assert_eq!(out.read()?, expected);
            assert_eq!(
                path,
                (passes == 3).then_some(CompiledPath::DeviceStructured)
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn acyclic_lane_replacement_and_invalid_selector() -> Result<()> {
        use crate::checked::ShaderBudget;
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let device = Device::open(target)?;
        // Replace one of (1,2,3) with 8, then check all three entries
        // and the dynamic readback. Cover a partial workgroup.
        const TRIPLE: u32 = (2 << 8) | 3;
        let mut ops = vec![
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [LITERAL, 3, 1, 0],
            [LITERAL, 4, 2, 0],
            [LITERAL, 5, 3, 0],
            [LANE_SET, 5, TRIPLE, 1],
            [LANE_GET, 6, TRIPLE, 1],
        ];
        for _ in 0..4 {
            for component in 2..=4 {
                ops.push([MUL, 6, 6, 5]);
                ops.push([ADD, 6, 6, component]);
            }
        }
        ops.extend([[STORE, 6, 1, 0], [END, 0, 0, 0]]);
        let code = ops.as_flattened();
        let policy = Structured::new(code, 7).unwrap();
        assert!(!policy.enabled(ShaderBudget::Compact));
        let program = Program::new(7, code, &[1., 2., 3., 8.])
            .with_structured_shader_budget(ShaderBudget::Large);
        let mut selectors = Vec::new();
        let mut expected = Vec::new();
        for i in 0..35 {
            selectors.push((i % 3) as i32);
            let mut triple = [1., 2., 3.];
            triple[i % 3] = 8.;
            let mut value = 8.;
            for _ in 0..4 {
                for component in triple {
                    value = 8. * value + component;
                }
            }
            expected.push(value);
        }
        for last in [1, 3, -1] {
            selectors[34] = last;
            let input = device.upload(&selectors)?;
            let mut output = device.upload(&[-2f64; 35])?;
            take_compiled_path();
            let result = program.execute(
                &device,
                35,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Update(&mut output, 1, 1),
                ],
            );
            let path = take_compiled_path();
            let retry = crate::checked::take_device_retry();
            if last == 1 {
                result?;
                assert!(retry.is_none());
                assert_eq!(path, Some(CompiledPath::DeviceStructured));
                assert_eq!(output.read()?, expected);
            } else {
                let discarded = retry.expect("discard invalid lane updates");
                assert_eq!(discarded.schedule, "structured_shader");
                assert_eq!(discarded.reason, "index check");
                assert!(result.is_err());
                assert_eq!(path, None);
                assert_eq!(output.read()?, [-2.; 35]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn reservations_masks_and_late_integer_failure() -> Result<()> {
        use crate::checked::ShaderBudget;
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let device = Device::open(target)?;
        // Reserve one list slot and update a packed mask twice. Include
        // bit 31, a partial final word, signed casts and a late bad shift.
        const CODE: [[u32; WORDS]; 33] = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [LITERAL, 2, 1, 0],
            [LITERAL, 3, 2, 0],
            [LITERAL, 4, 3, 0],
            [I_DIV, 5, 0, 3],
            [I_MOD, 6, 0, 3],
            [LOAD, 7, 0, 0],
            [MOV, 8, 1, 0],
            [U_CAST, 9, 2, 0],
            [I_FETCH_INC, 10, 1, 1],
            [BOUNDS, 10, 2, 0],
            [STORE, 0, 2, 10],
            [LT, 11, 8, 4],
            [BRANCH_ZERO, 27, 11, 0],
            [U_CAST, 12, 7, 0],
            [U_SHL, 13, 9, 12],
            [U_TO_INT, 14, 13, 0],
            [I_ATOMIC_OR, 14, 3, 5],
            [I_ATOMIC_ADD, 2, 4, 1],
            [I_ATOMIC_MAX, 0, 5, 1],
            [I_SHL, 15, 2, 6],
            [I_XOR, 16, 15, 14],
            [USHORT, 17, 15, 0],
            [SHORT, 18, 17, 0],
            [I_ADD, 8, 8, 2],
            [JUMP, 13, 0, 0],
            [U_CAST, 19, 14, 0],
            [U_SHR, 20, 19, 12],
            [I_OR, 21, 16, 18],
            [I_ADD, 22, 21, 20],
            [STORE, 22, 6, 0],
            [END, 0, 0, 0],
        ];
        let code = CODE.as_flattened();
        let policy = Structured::new(code, 52).unwrap();
        assert!(!policy.enabled(ShaderBudget::Compact));
        assert!(policy.enabled(ShaderBudget::Large));
        let program = Program::new(52, code, &[0., 1., 32., 2.])
            .with_structured_shader_budget(ShaderBudget::Large);
        let expected: Vec<i32> = (0..35).collect();
        for (start, last) in [(0, 2), (0, 32), (i32::MAX, 2), (1, 2)] {
            let mut shifts = Vec::new();
            let mut signed = Vec::new();
            for &index in &expected {
                shifts.push(index % 32);
                signed.push((1i32 << (index % 32)) as i16 as i32 + 1);
            }
            shifts[34] = last;
            let input = device.upload(&shifts)?;
            let mut count = device.upload(&[start])?;
            let mut records = device.upload(&[-1i32; 35])?;
            let mut bits = device.upload(&[0u32, 8])?;
            let mut total = device.upload(&[3i32])?;
            let mut peak = device.upload(&[-1i32])?;
            let mut output = device.upload(&[-2i32; 35])?;
            take_compiled_path();
            let result = program.execute(
                &device,
                35,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Atomic(&mut count, 1),
                    Binding::Update(&mut records, 1, 1),
                    Binding::AtomicBits(&mut bits, 1),
                    Binding::Atomic(&mut total, 1),
                    Binding::Atomic(&mut peak, 1),
                    Binding::Update(&mut output, 1, 1),
                ],
            );
            let path = take_compiled_path();
            if start == 0 && last == 2 {
                result?;
                assert_eq!(path, Some(CompiledPath::DeviceStructured));
                let mut list = records.read()?;
                list.sort_unstable();
                assert_eq!(list, expected);
                assert_eq!(output.read()?, signed);
                assert_eq!(count.read()?, [35]);
                assert_eq!(bits.read()?, [u32::MAX, 15]);
                assert_eq!(total.read()?, [73]);
                assert_eq!(peak.read()?, [34]);
            } else {
                assert!(result.is_err());
                assert_eq!(path, None);
                assert_eq!(count.read()?, [start]);
                assert_eq!(records.read()?, [-1; 35]);
                assert_eq!(bits.read()?, [0, 8]);
                assert_eq!(total.read()?, [3]);
                assert_eq!(peak.read()?, [-1]);
                assert_eq!(output.read()?, [-2; 35]);
            }
        }
        Ok(())
    }
}
