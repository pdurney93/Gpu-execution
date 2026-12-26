// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{
    checked::{execute, op::*, Binding, Program},
    Device, Result, Target,
};

fn scatter(d: &Device) -> Result<()> {
    let n = 137;
    let mut permutation = (0..n as i32).rev().collect::<Vec<_>>();
    let mut rows = d.upload(&permutation)?;
    let x = d.upload(&(0..n as u16).collect::<Vec<_>>())?;
    let mut out = d.upload(&[-1.0; 137])?;
    let mut counter = d.upload(&[5])?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [LOAD, 2, 1, 0],
        [LITERAL, 3, 0, 0],
        [MUL, 4, 2, 3],
        [STORE, 4, 2, 1],
        [LITERAL, 5, 1, 0],
        [LITERAL, 6, 2, 0],
        [I_ATOMIC_ADD, 5, 3, 6],
        [LOAD, 2, 2, 1],
        [ADD, 2, 2, 5],
        [STORE, 2, 2, 1],
        [END, 0, 0, 0],
    ]
    .concat();
    for (index, count, expected) in [
        (136, 5, ""),
        (-1, 5, "index"),
        (137, 5, "index"),
        (1, 5, "more than"),
        (136, i32::MAX, "integer"),
        (136, 5, "conflict"),
    ] {
        permutation[0] = index;
        rows.write(&permutation)?;
        out.fill(-1.)?;
        counter.fill(count)?;
        let mut instructions = code.clone();
        if expected == "more than" {
            // Only test duplicate writes here. If the successful worker
            // also reloads the disputed output after the other claim,
            // a read/write conflict can take precedence on the device.
            instructions[9 * 4 + 2] = 1; // Read the immutable input.
        } else if expected == "conflict" {
            instructions[9 * 4 + 3] = 0;
        }
        let result = execute(
            d,
            n,
            7,
            &instructions,
            &[2., 1., 0.],
            &mut [
                Binding::Input(&rows, 1, 1),
                Binding::Input(&x, 1, 1),
                Binding::Update(&mut out, 1, 1),
                Binding::Atomic(&mut counter, 1),
            ],
        );
        if expected.is_empty() {
            result?;
            assert_eq!(counter.read()?, [142]);
            for (i, v) in out.read()?.into_iter().rev().enumerate() {
                assert_eq!(v, 2. * i as f64 + 1.);
            }
        } else {
            let message = result.unwrap_err();
            assert!(message.contains(expected), "{message} expected {expected}");
            assert_eq!(counter.read()?, [count]);
            assert_eq!(out.read()?, [-1.; 137]);
        }
    }
    Ok(())
}
fn resume(d: &Device) -> Result<()> {
    let mut out = d.upload(&[0i32; 7])?;
    let local = execution_ir::lanes(5, 2)?;
    let code = [
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LITERAL, 2, 1, 0],
        [LOAD, 3, 1, 1],
        [I_ADD, 1, 1, 2],
        [LT, 4, 1, 3],
        [BRANCH_ZERO, 8, 4, 0],
        [JUMP, 4, 0, 0],
        [LANE_SET, 1, local, 2],
        [LANE_GET, 4, local, 2],
        [I_ADD, 4, 4, 0],
        [STORE, 4, 0, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    execute(
        d,
        7,
        7,
        &code,
        &[0., 1.],
        &mut [Binding::Update(&mut out, 1, 1), Binding::Scalar(3179.)],
    )?;
    assert_eq!(out.read()?, [3179, 3180, 3181, 3182, 3183, 3184, 3185]);
    let before = d.stats();
    execute(
        d,
        7,
        7,
        &code,
        &[0., 1.],
        &mut [Binding::Update(&mut out, 1, 1), Binding::Scalar(50000.)],
    )?;
    // About 49 ticks. Status reads must be amortized without losing
    // failed or incomplete lanes inside a batch.
    assert!(d.stats().d2h_count - before.d2h_count <= 10);
    let expected = [50000, 50001, 50002, 50003, 50004, 50005, 50006];
    assert_eq!(out.read()?, expected);
    let mut fault = code.clone();
    fault[9 * 4 + 3] = 0; // tid 2..6 out of range, inside a multi-tick batch
    let err = execute(
        d,
        7,
        7,
        &fault,
        &[0., 1.],
        &mut [Binding::Update(&mut out, 1, 1), Binding::Scalar(17000.)],
    )
    .unwrap_err();
    assert!(err.contains("index"), "{err}");
    assert_eq!(out.read()?, expected);
    Ok(())
}
fn errors(d: &Device) -> Result<()> {
    let mut table = d.upload(&[9u8; 6])?;
    table.reshape(&[2, 3])?;
    let code = [
        [LITERAL, 0, 0, 0],
        [LITERAL, 1, 1, 0],
        [LITERAL, 2, 2, 0],
        [BOUNDS, 0, 0, 0],
        [LANE_SET, 1, execution_ir::lanes(3, 2)?, 0],
        [I_DIV, 5, 1, 2],
        [STORE, 5, 0, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    for (axis, value, denom) in [
        (2., 1., 1.),
        (f64::NAN, 1., 1.),
        (0., 1., 0.),
        (0., -2147483648., -1.),
        (0., 256., 1.),
        (0., -1., 1.),
        (1., f64::INFINITY, 1.),
    ] {
        assert!(execute(
            d,
            1,
            6,
            &code,
            &[axis, value, denom],
            &mut [Binding::Update(&mut table, 2, 1)]
        )
        .is_err());
        assert_eq!(table.read()?, [9; 6]);
    }
    let before = d.launches();
    for n in [
        0,
        usize::MAX,
        execution_ir::MAXIMUM as usize,
        execution_ir::MINIMUM as usize,
        execution_ir::SUM as usize,
    ] {
        assert!(execute(
            d,
            n,
            6,
            &code,
            &[1., 2., 1.],
            &mut [Binding::Update(&mut table, 2, 1)]
        )
        .is_err());
    }
    assert_eq!(before, d.launches());
    Ok(())
}
fn exceptional(d: &Device) -> Result<()> {
    let x = d.upload(&[0., -1., f64::INFINITY, f64::NEG_INFINITY, f64::NAN])?;
    let mut out = d.zeros::<i32>(5)?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [FINITE, 2, 1, 0],
        [IS_NAN, 3, 1, 0],
        [I_ADD, 4, 3, 3],
        [I_ADD, 4, 4, 2],
        [STORE, 4, 1, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    execute(
        d,
        5,
        5,
        &code,
        &[],
        &mut [Binding::Input(&x, 1, 1), Binding::Update(&mut out, 1, 1)],
    )?;
    assert_eq!(out.read()?, [1, 1, 0, 0, 2]);
    Ok(())
}
fn extended_math(d: &Device) -> Result<()> {
    // Each of these opcodes must independently select the full evaluator.
    // Switch back to the arithmetic variant on the very same device.
    let mut out = d.zeros::<f64>(1)?;
    for (op, value, expected) in [
        (LOG, 2.0f64, std::f64::consts::LN_2),
        (EXP, 1., std::f64::consts::E),
        (LOG2, 8., 3.),
        (ACOS, 0., std::f64::consts::FRAC_PI_2),
        (ATAN, -2.0, (-2.0f64).atan()),
        (TAN, 1.5, 1.5f64.tan()),
        (TANH, -0.125, (-0.125f64).tanh()),
        (CBRT, -27., -3.),
        (POW, 3., 9.),
        (MUL, 3., 6.),
    ] {
        let code = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [LITERAL, 2, 1, 0],
            [op, 3, 1, 2],
            [STORE, 3, 0, 0],
            [END, 0, 0, 0],
        ]
        .concat();
        execute(
            d,
            1,
            4,
            &code,
            &[value, 2.],
            &mut [Binding::Update(&mut out, 1, 1)],
        )?;
        let got = out.read()?[0];
        assert!(
            (got - expected).abs() < 1.0e-13,
            "operation {op} gave {got}"
        );
    }
    Ok(())
}
fn floating(d: &Device) -> Result<()> {
    // Mixed small, empty and hot bins. Nine identical operations force
    // a packet flush and a resume even when only a single worker runs.
    for n in [1usize, 4, 5, 1037] {
        let mut rows = vec![];
        let mut expected = [0.25f64, 0.5, -1.0, 7.25];
        for i in 0..n {
            let key = if i < 3 { i } else { 0 };
            rows.push(key as i32);
            expected[key] += 9.0 * (i as f64 + 1.);
        }
        let ids = d.upload(&rows)?;
        let mut out = d.upload(&[0.25f64, 0.5, -1., 7.25, 9., -2.])?;
        let mut code = vec![
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [ADD, 3, 0, 2],
            [LITERAL, 4, 1, 0],
            [LITERAL, 5, 2, 0],
        ];
        for _ in 0..9 {
            code.push([F_ATOMIC_ADD, 3, 1, 1]);
        }
        code.extend([
            [F_ATOMIC_MIN, 3, 1, 4],
            [F_ATOMIC_MAX, 3, 1, 5],
            [END, 0, 0, 0],
        ]);
        let words = code.concat();
        execute(
            d,
            n,
            6,
            &words,
            &[1., 4., 5.],
            &mut [Binding::Input(&ids, 1, 1), Binding::Update(&mut out, 1, 1)],
        )?;
        let answer = out.read()?;
        assert_eq!(answer[..4], expected);
        assert_eq!(answer[4..], [1., n as f64]);
        for bad in [[F_ATOMIC_MIN, 3, 1, 1], [STORE, 3, 1, 1], [LOAD, 3, 1, 1]] {
            code[15] = bad;
            assert!(execute(
                d,
                n,
                6,
                &code.concat(),
                &[1., 4., 5.],
                &mut [Binding::Input(&ids, 1, 1), Binding::Update(&mut out, 1, 1)]
            )
            .is_err());
            assert_eq!(out.read()?, answer);
        }
    }
    // Cancellation distinguishes a left fold from the stable 32-way
    // reduction. The direct and sorted paths must agree across the cutoff.
    for n in [32usize, 33, 65, 256, 257] {
        let mut values = vec![0.0f64; n];
        values[0] = 1e20;
        values[if n == 32 { 1 } else { 32 }] = -1e20;
        if n != 33 {
            values[if n == 32 { 2 } else { 33 }] = 1.0;
        }
        let src = d.upload(&values)?;
        let mut total = d.upload(&[2.0f64])?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [F_ATOMIC_ADD, 1, 1, 2],
            [END, 0, 0, 0],
        ]
        .concat();
        let start = d.stats();
        execute(
            d,
            n,
            3,
            &code,
            &[0.],
            &mut [
                Binding::Input(&src, 1, 1),
                Binding::Update(&mut total, 1, 1),
            ],
        )?;
        if d.target() != Target::Cpu && n <= 256 {
            assert_eq!(d.stats().d2h_count - start.d2h_count, 1);
        }
        let expected = if d.target() != Target::Cpu && n > 32 {
            2.
        } else if n == 33 {
            0.
        } else {
            1.
        };
        assert_eq!(total.read()?, [expected]);
    }
    let mut out = d.upload(&[9i32])?;
    assert!(execute(
        d,
        1,
        1,
        &[F_ATOMIC_ADD, 0, 0, 0, END, 0, 0, 0],
        &[],
        &mut [Binding::Update(&mut out, 1, 1)]
    )
    .is_err());
    assert_eq!(out.read()?, [9]);
    Ok(())
}
fn allocation(d: &Device) -> Result<()> {
    use execution_ir::{Access, Code, Instruction, Layout};
    use Code::*;
    fn ins(code: Code, dest: u32, left: u32, right: u32) -> Instruction {
        Instruction {
            code,
            dest,
            left,
            right,
        }
    }
    let lanes = execution_ir::lanes(14, 2)?;
    // Even lanes skip the first definition of r7 and must see zero.
    // The latch uses temporaries after the last lexical read of the
    // upper bound. The bound must survive into each new iteration.
    let mut source = [
        ins(TID, 0, 0, 0),
        ins(LITERAL, 1, 1, 0),
        ins(LITERAL, 2, 2, 0),
        ins(I_MOD, 3, 0, 2),
        ins(LITERAL, 4, 0, 0),
        ins(LITERAL, 5, 3, 0),
        ins(LITERAL, 6, 4, 0),
        ins(BRANCH_ZERO, 9, 3, 0),
        ins(MOV, 7, 6, 0),
        ins(I_ADD, 8, 7, 0),
        ins(I_ADD, 8, 8, 1),
        ins(I_ADD, 4, 4, 1),
        ins(LT, 9, 4, 5),
        ins(BRANCH_ZERO, 19, 9, 0),
        ins(I_MUL, 10, 4, 4),
        ins(I_SUB, 11, 10, 10),
        ins(I_ADD, 12, 11, 11),
        ins(MOV, 13, 12, 0),
        ins(JUMP, 10, 0, 0),
        ins(LANE_SET, 8, lanes, 3),
        ins(LANE_GET, 16, lanes, 3),
        ins(I_ADD, 17, 16, 1),
        ins(STORE, 17, 0, 0),
        ins(END, 0, 0, 0),
    ];
    let constants = [0., 1., 2., 1031., 37.];
    let layouts = [Layout {
        rank: 1,
        width: 1,
        access: Access::Update,
    }];
    let (compact, count) = execution_ir::allocate(&source, 18, constants.len(), &layouts)?;
    assert!(count < 18);
    let mut original = vec![];
    for item in source {
        original.extend(item.words());
    }
    let optimized = execution_ir::optimize(&source, 18, constants.len(), &layouts)?;
    assert!(optimized.0.len() < compact.len());
    for (words, registers) in [(original, 18), (compact, count), optimized] {
        let mut out = d.zeros::<i32>(137)?;
        execute(
            d,
            137,
            registers,
            &words,
            &constants,
            &mut [Binding::Update(&mut out, 1, 1)],
        )?;
        for (i, v) in out.read()?.into_iter().enumerate() {
            assert_eq!(v, i as i32 + 1032 + 37 * (i as i32 % 2));
        }
    }
    source[7].dest = 24;
    assert!(execution_ir::allocate(&source, 18, constants.len(), &layouts).is_err());
    assert!(execution_ir::optimize(&source, 18, constants.len(), &layouts).is_err());

    // Save a component, overwrite it indirectly, then use the saved
    // value through a chain of copies. The final copy is redundant.
    let mut indirect = [
        ins(LITERAL, 0, 0, 0),
        ins(LITERAL, 1, 1, 0),
        ins(LITERAL, 2, 2, 0),
        ins(MOV, 3, 1, 0),
        ins(LANE_SET, 2, execution_ir::lanes(1, 2)?, 0),
        ins(MOV, 4, 3, 0),
        ins(STORE, 4, 0, 0),
        ins(END, 0, 0, 0),
    ];
    let (words, n) = execution_ir::optimize(&indirect, 5, constants.len(), &layouts)?;
    assert_eq!(words.len(), 7 * execution_ir::WORDS);
    let mut out = d.zeros::<i32>(1)?;
    execute(
        d,
        1,
        n,
        &words,
        &constants,
        &mut [Binding::Update(&mut out, 1, 1)],
    )?;
    assert_eq!(out.read()?, [1]);
    // An invalid move cannot hide in an unused result.
    indirect[5] = ins(MOV, 4, 6, 0);
    assert!(execution_ir::optimize(&indirect, 5, constants.len(), &layouts).is_err());
    Ok(())
}
fn bounded_bank(d: &Device) -> Result<()> {
    // 64 workers fit in a 32 MiB bank including the atomic packet.
    // A whole-launch bank would exceed a 128 MiB buffer binding.
    let count = 273usize;
    let mut indices: Vec<i32> = (0..count as i32).collect();
    let mut rows = d.upload(&indices)?;
    let mut output = d.upload(&vec![-7.; count])?;
    let mut total = d.upload(&[3.0])?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [LITERAL, 2, 0, 0],
        [I_ADD, 65517, 0, 2],
        [STORE, 65517, 1, 1],
        [F_ATOMIC_ADD, 0, 2, 2],
        [END, 0, 0, 0],
    ]
    .concat();
    for (last, error) in [(256, ""), (0, "more than one"), (273, "index")] {
        indices[256] = last;
        rows.write(&indices)?;
        output.fill(-7.)?;
        total.fill(3.)?;
        let result = execute(
            d,
            count,
            65518,
            &code,
            &[0.],
            &mut [
                Binding::Input(&rows, 1, 1),
                Binding::Update(&mut output, 1, 1),
                Binding::Update(&mut total, 1, 1),
            ],
        );
        if error.is_empty() {
            result?;
            assert_eq!(total.read()?, [3. + 272. * 273. / 2.]);
            for (i, v) in output.read()?.into_iter().enumerate() {
                assert_eq!(v, i as f64);
            }
        } else {
            let reason = result.unwrap_err();
            assert!(reason.contains(error), "{reason}");
            assert_eq!(output.read()?, vec![-7.; count]);
            assert_eq!(total.read()?, [3.]);
        }
    }
    Ok(())
}

fn retained_inputs(d: &Device) -> Result<()> {
    let n = 37;
    let mut out = d.upload(&[99.0f64; 37])?;
    let mut code = [
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LITERAL, 2, 1, 0],
        [MOV, 1, 1, 0],
        [STORE, 1, 0, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    let mut literals = [0.0f64, 9.0];
    for stage in 0..6 {
        match stage {
            2 => literals[0] = -0.0,
            3 => code[14] = 2,
            4 => d.configure_scratch(0, 0)?,
            _ => {}
        }
        let before = d.stats();
        execute(
            d,
            n,
            3,
            &code,
            &literals,
            &mut [Binding::Update(&mut out, 1, 1)],
        )?;
        let after = d.stats();
        let expected = if stage < 3 { literals[0] } else { literals[1] };
        for value in out.read()? {
            assert_eq!(value.to_bits(), expected.to_bits(), "stage {stage}");
        }
        if stage == 1 {
            assert_eq!(after.h2d_count, before.h2d_count);
            assert_eq!(after.allocations, before.allocations);
        }
        if d.target() != Target::Cpu {
            match stage {
                2 => assert_eq!(after.h2d_bytes - before.h2d_bytes, size_of_val(&literals)),
                3 => assert_eq!(
                    after.h2d_bytes - before.h2d_bytes,
                    size_of_val(code.as_slice())
                ),
                4 | 5 => assert_eq!(after.h2d_count - before.h2d_count, 3),
                _ => {}
            }
        }
        if stage >= 4 {
            assert_eq!(d.scratch_stats()?.cached_entries, 0);
            assert_eq!(after.allocated_bytes, n * size_of::<f64>());
        }
        eprintln!(
            "checked replay stage={stage} uploads={} h2d={} allocations={} scratch_hits={}",
            after.h2d_count - before.h2d_count,
            after.h2d_bytes - before.h2d_bytes,
            after.allocations - before.allocations,
            after.scratch_hits - before.scratch_hits
        );
    }
    d.configure_scratch(256 * 1024 * 1024, 32)?;
    Ok(())
}

fn verified_replay(d: &Device) -> Result<()> {
    // The code uses different parts of the program on successive runs.
    let code = [
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LOAD, 2, 0, 1],
        [BRANCH_ZERO, 6, 2, 0],
        [LOAD, 3, 1, 0],
        [ADD, 2, 3, 2],
        [STORE, 2, 2, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    let p = Program::new(4, &code, &[0.]);
    let mut out = d.upload(&[-1.; 17])?;
    let a = d.upload(&[4.; 17])?;
    let short = d.upload(&[5.; 16])?;
    // A bad first request fails verification and cannot fix a signature.
    assert!(p
        .execute(
            d,
            17,
            &mut [
                Binding::Scalar(0.),
                Binding::Input(&a, 1, 1),
                Binding::Input(&out, 1, 1)
            ]
        )
        .is_err());
    p.execute(
        d,
        17,
        &mut [
            Binding::Scalar(0.),
            Binding::Input(&short, 1, 1),
            Binding::Update(&mut out, 1, 1),
        ],
    )?;
    assert_eq!(out.read()?, [0.; 17]);
    for (rank, width) in [(1, 2), (2, 1)] {
        let msg = p
            .execute(
                d,
                17,
                &mut [
                    Binding::Scalar(0.),
                    Binding::Input(&a, rank, width),
                    Binding::Update(&mut out, 1, 1),
                ],
            )
            .unwrap_err();
        assert!(msg.contains("binding 1"), "{msg}");
    }
    assert!(p
        .execute(
            d,
            17,
            &mut [
                Binding::Scalar(0.),
                Binding::Input(&a, 1, 1),
                Binding::Input(&out, 1, 1)
            ]
        )
        .unwrap_err()
        .contains("binding 2"));
    assert!(p.execute(d, 1, &mut []).unwrap_err().contains("count"));
    let foreign = Device::cpu().upload(&[3.; 17])?;
    assert!(p
        .execute(
            d,
            17,
            &mut [
                Binding::Scalar(2.),
                Binding::Input(&foreign, 1, 1),
                Binding::Update(&mut out, 1, 1)
            ]
        )
        .is_err());
    assert!(p
        .execute(
            d,
            17,
            &mut [
                Binding::Scalar(2.),
                Binding::Input(&short, 1, 1),
                Binding::Update(&mut out, 1, 1)
            ]
        )
        .unwrap_err()
        .contains("index"));
    assert!(p
        .execute_with_aliases(
            d,
            17,
            &mut [
                Binding::Scalar(2.),
                Binding::Input(&short, 1, 1),
                Binding::Update(&mut out, 1, 1)
            ],
            &[(1, 2)]
        )
        .is_err());
    assert_eq!(out.read()?, [0.; 17]);
    p.execute(
        d,
        16,
        &mut [
            Binding::Scalar(2.),
            Binding::Input(&short, 1, 1),
            Binding::Update(&mut out, 1, 1),
        ],
    )?;
    assert_eq!(&out.read()?[..16], &[7.; 16]);
    p.execute(
        d,
        17,
        &mut [
            Binding::Scalar(-3.),
            Binding::Input(&a, 1, 1),
            Binding::Update(&mut out, 1, 1),
        ],
    )?;
    assert_eq!(out.read()?, [1.; 17]);
    Ok(())
}

fn shared_readers(d: &Device) -> Result<()> {
    // Two full register windows and one tail worker. Everyone reads the
    // same slot twice. Only disjoint destinations may be committed.
    let n = 129;
    let mut rows: Vec<i32> = (1..=n as i32).collect();
    let mut map = d.upload(&rows)?;
    let mut output = d.upload(&vec![3i32; n + 1])?;
    let code = [
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LOAD, 2, 1, 1],
        [LOAD, 3, 1, 1],
        [I_ADD, 2, 2, 3],
        [LOAD, 3, 0, 0],
        [STORE, 2, 1, 3],
        [END, 0, 0, 0],
    ]
    .concat();
    let p = Program::new(65535, &code, &[0.]);
    for writer in [None, Some(n - 1), Some(0)] {
        output.fill(3)?;
        if let Some(i) = writer {
            rows[i] = 0;
            map.write(&rows)?;
            rows[i] = i as i32 + 1;
        }
        let result = p.execute(
            d,
            n,
            &mut [
                Binding::Input(&map, 1, 1),
                Binding::Update(&mut output, 1, 1),
            ],
        );
        if writer.is_some() {
            assert!(result.unwrap_err().contains("cross-worker"));
            assert_eq!(output.read()?, vec![3; n + 1]);
        } else {
            result?;
            let values = output.read()?;
            assert_eq!(values[0], 3);
            assert_eq!(values[1..], vec![6; n]);
        }
    }
    // An atomic binding cannot impersonate an input even with matching
    // type, width, rank and length. Nor can an alias act as another writer.
    let mut atomic = d.upload(&[9i32; 2])?;
    let mut staged = d.upload(&[7i32; 2])?;
    let source = d.upload(&[0i32; 2])?;
    let p = Program::new(1, &[END, 0, 0, 0], &[]);
    for aliases in [&[(0, 1)][..], &[(2, 1), (3, 2)]] {
        let err = p
            .execute_with_aliases(
                d,
                2,
                &mut [
                    Binding::Atomic(&mut atomic, 1),
                    Binding::Update(&mut staged, 1, 1),
                    Binding::Input(&source, 1, 1),
                    Binding::Input(&source, 1, 1),
                ],
                aliases,
            )
            .unwrap_err();
        assert!(err.contains("overlaps"), "{err}");
    }
    assert_eq!(atomic.read()?, [9, 9]);
    assert_eq!(staged.read()?, [7, 7]);
    Ok(())
}

fn reader_validation(d: &Device) -> Result<()> {
    let n = 139;
    let src = d.upload(&[19.0f64; 139])?;
    let mut dst = d.upload(&[-7.0f64; 139])?;
    let mut offsets = d.upload(&(0..139i32).rev().collect::<Vec<_>>())?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 1, 0],
        [LOAD, 2, 0, 1],
        [STORE, 2, 2, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    // One verified program changes its alias policy twice. Reverse reads
    // are legal out of place and conflict in place. Identity reads of an
    // updated element by its own worker are legal in both cases.
    let p = Program::new(3, &code, &[]);
    for aliases in [&[][..], &[(0, 2), (0, 2)], &[(0, 1)], &[(0, 0)]] {
        assert!(p
            .execute_with_aliases(
                d,
                n,
                &mut [
                    Binding::Alias(1, 1),
                    Binding::Input(&offsets, 1, 1),
                    Binding::Update(&mut dst, 1, 1),
                ],
                aliases
            )
            .is_err());
        assert_eq!(dst.read()?, [-7.; 139]);
    }
    for (reverse, alias) in [(true, false), (true, true), (false, true), (false, false)] {
        if !reverse {
            offsets.write(&(0..139i32).collect::<Vec<_>>())?;
        }
        dst.fill(-7.)?;
        let aliases: &[(usize, usize)] = if alias { &[(0, 2)] } else { &[] };
        let start = d.stats();
        let result = p.execute_with_aliases(
            d,
            n,
            &mut [
                if alias {
                    Binding::Alias(1, 1)
                } else {
                    Binding::Input(&src, 1, 1)
                },
                Binding::Input(&offsets, 1, 1),
                Binding::Update(&mut dst, 1, 1),
            ],
            aliases,
        );
        let end = d.stats();
        if d.target() != Target::Cpu {
            assert_eq!(end.validation_dispatches, start.validation_dispatches);
            assert_eq!(end.d2d_bytes, start.d2d_bytes);
            assert_eq!(end.d2h_count - start.d2h_count, 1);
            assert_eq!(end.d2h_bytes - start.d2h_bytes, 8);
        }
        if reverse && alias {
            let err = result.unwrap_err();
            assert!(err.contains("cross-worker"), "{err}");
        } else {
            result?;
        }
        assert_eq!(dst.read()?, [if alias { -7. } else { 19. }; 139]);
    }
    Ok(())
}

fn packed_words(d: &Device) -> Result<()> {
    let words = [
        0x80000000u32,
        0xc0000123,
        0x7fffffff,
        0xffffffff,
        0x00010000,
    ];
    let x = d.upload(&words)?;
    let mut y = d.zeros::<u32>(words.len())?;
    let mut high = d.zeros::<i32>(words.len())?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [LITERAL, 2, 0, 0],
        [LITERAL, 3, 1, 0],
        [U_SHR, 4, 1, 2],
        [U_TO_INT, 5, 4, 0],
        [STORE, 5, 2, 0],
        [U_SHL, 6, 4, 2],
        [U_AND, 7, 1, 3],
        [U_OR, 8, 6, 7],
        [U_TO_INT, 9, 8, 0],
        [U_CAST, 10, 9, 0],
        [STORE, 10, 1, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    for shift in [28., 32., -1., 1.5, f64::NAN] {
        y.fill(123)?;
        high.fill(-1)?;
        let result = execute(
            d,
            words.len(),
            11,
            &code,
            &[shift, 268435455.],
            &mut [
                Binding::Input(&x, 1, 1),
                Binding::Update(&mut y, 1, 1),
                Binding::Update(&mut high, 1, 1),
            ],
        );
        if shift == 28. {
            result?;
            assert_eq!(y.read()?, words);
            assert_eq!(high.read()?, [8, 12, 7, 15, 0]);
        } else {
            assert!(result.unwrap_err().contains("integer"));
            assert_eq!(y.read()?, [123; 5]);
            assert_eq!(high.read()?, [-1; 5]);
        }
    }
    Ok(())
}

// Two full windows and a tail of three. The full bank has 64 lanes,
// so the packet base is unaligned for that tail. Start with stale
// storage and change a register that the next window reads at entry.
fn window_initialization(d: &Device) -> Result<()> {
    let n = 131;
    let mut values = d.upload(&vec![-1.0f64; n])?;
    let mut total = d.upload(&[0.0f64])?;
    let code = [
        [TID, 0, 0, 0],
        [STORE, 1, 0, 0],
        [LITERAL, 1, 0, 0],
        [F_ATOMIC_ADD, 1, 1, 2],
        [END, 0, 0, 0],
    ]
    .concat();
    let program = Program::new(3, &code, &[1.]).with_window_registers(65518);
    d.trim_scratch();
    drop(d.scratch(64 * 7, 7.0f64)?);
    program.execute(
        d,
        n,
        &mut [
            Binding::Update(&mut values, 1, 1),
            Binding::Update(&mut total, 1, 1),
        ],
    )?;
    assert_eq!(values.read()?, vec![0.; n]);
    assert_eq!(total.read()?, [n as f64]);
    Ok(())
}

fn wide_words(d: &Device) -> Result<()> {
    if !(d.supports_u64() && d.supports_i64()) {
        return Ok(());
    }
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [LITERAL, 2, 0, 0],
        [W_ADD, 3, 1, 2],
        [STORE, 3, 1, 0],
        [LITERAL, 4, 1, 0],
        [W_ATOMIC_ADD, 3, 2, 4],
        [END, 0, 0, 0],
    ]
    .concat();
    // Include signed zero and NaN payloads when viewed as binary64. Exercise
    // both direct and segmented packet reductions and a failed transaction.
    let words = [i64::MIN, -1, -3, 1, i64::MAX, (1 << 60) + 3];
    for n in [6, 519] {
        let src: Vec<_> = words.iter().copied().cycle().take(n).collect();
        let input = d.upload(&src)?;
        let mut out = d.upload(&vec![0u64; n])?;
        let mut total = d.upload(&[i64::MAX])?;
        for slot in [1., 0.] {
            let result = execute(
                d,
                n,
                5,
                &code,
                &[f64::from_bits(1), slot],
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Update(&mut out, 1, 1),
                    Binding::Update(&mut total, 1, 1),
                ],
            );
            if slot == 1. {
                assert!(result.unwrap_err().contains("index"));
                assert_eq!(out.read()?, vec![0; n]);
                assert_eq!(total.read()?, [i64::MAX]);
            } else {
                result?;
            }
        }
        let expected: Vec<_> = src.iter().map(|&v| v.wrapping_add(1) as u64).collect();
        assert_eq!(out.read()?, expected);
        let sum = expected.iter().fold(i64::MAX, |x, &v| x.wrapping_add(v as i64));
        assert_eq!(total.read()?, [sum]);
        let mut floats = d.upload(&[1.0f64])?;
        assert!(execute(d, n, 5, &code, &[f64::from_bits(1), 0.], &mut [
            Binding::Input(&input, 1, 1),
            Binding::Update(&mut out, 1, 1),
            Binding::Update(&mut floats, 1, 1),
        ]).is_err());
    }
    Ok(())
}

fn exercise(d: &Device) -> Result<()> {
    wide_words(d)?;
    sine_and_exponential(d)?;
    f32_atomic_sum(d)?;
    delayed_packets(d)?;
    packed_words(d)?;
    retained_inputs(d)?;
    verified_replay(d)?;
    reader_validation(d)?;
    shared_readers(d)?;
    bounded_bank(d)?;
    allocation(d)?;
    scatter(d)?;
    extended_math(d)?;
    floating(d)?;
    resume(d)?;
    exceptional(d)?;
    errors(d)?;
    window_initialization(d)?;
    Ok(())
}

fn f32_atomic_sum(d: &Device) -> Result<()> {
    let mut sum = d.zeros::<f32>(1)?;
    let code = [
        [LITERAL, 0, 0, 0],
        [LITERAL, 1, 1, 0],
        [F_ATOMIC_ADD, 0, 0, 1],
        [END, 0, 0, 0],
    ]
    .concat();
    execute(
        d,
        8,
        2,
        &code,
        &[1.0, 0.0],
        &mut [Binding::Update(&mut sum, 1, 1)],
    )?;
    assert_eq!(sum.read()?, [8.0]);

    // A sparse packet still has just one destination. Skip empty lanes and
    // round the first addition before cancellation. No grouping readbacks.
    let mut values = vec![0.0f32; 300];
    values[1] = 1.0;
    values[135] = -16_777_216.0;
    values[299] = 2.0;
    let input = d.upload(&values)?;
    sum.fill(16_777_216.0)?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [BRANCH_ZERO, 5, 1, 0],
        [LITERAL, 2, 0, 0],
        [F_ATOMIC_ADD, 1, 1, 2],
        [END, 0, 0, 0],
    ]
    .concat();
    let before = d.stats();
    execute(
        d,
        values.len(),
        3,
        &code,
        &[0.0],
        &mut [Binding::Input(&input, 1, 1), Binding::Update(&mut sum, 1, 1)],
    )?;
    assert!(d.stats().d2h_count - before.d2h_count <= 1);
    assert_eq!(sum.read()?, [2.0]);
    Ok(())
}

fn sine_and_exponential(d: &Device) -> Result<()> {
    let angles = [-1.0f64, 0.0, 0.75, std::f64::consts::PI];
    let input = d.upload(&angles)?;
    let mut phase = d.zeros::<f64>(angles.len())?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [SIN, 2, 1, 0],
        [NEG, 3, 1, 0],
        [EXP, 4, 3, 0],
        [MUL, 5, 2, 4],
        [STORE, 5, 1, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    execute(
        d,
        angles.len(),
        6,
        &code,
        &[],
        &mut [
            Binding::Input(&input, 1, 1),
            Binding::Update(&mut phase, 1, 1),
        ],
    )?;
    for (actual, x) in phase.read()?.into_iter().zip(angles) {
        let expected = x.sin() * (-x).exp();
        assert!(
            (actual - expected).abs() < 4.0 * f64::EPSILON * expected.abs().max(1.0),
            "actual={actual} expected={expected} input={x}"
        );
    }
    Ok(())
}

fn integer_atomic_exchange(d: &Device) -> Result<()> {
    let mut state = d.upload(&[0i32])?;
    let mut result = d.upload(&[-1i32; 2])?;
    let code = [
        [LITERAL, 0, 0, 0], // index 0
        [LITERAL, 1, 0, 0], // expected 0
        [LITERAL, 2, 1, 0], // replacement 1
        [LITERAL, 3, 2, 0], // replacement 2
        [I_ATOMIC_CAS, 1, 0, 2],
        [STORE, 1, 1, 0],
        [I_ATOMIC_EXCH, 3, 0, 3],
        [LITERAL, 4, 1, 0], // result index 1
        [STORE, 3, 1, 4],
        [I_ATOMIC_LOAD, 5, 0, 0],
        [STORE, 5, 1, 0],
        [LITERAL, 6, 3, 0], // increment 3
        [LOAD, 5, 0, 0],
        [ADD, 5, 5, 6],
        [STORE, 5, 0, 0],
        [I_ATOMIC_LOAD, 5, 0, 0],
        [STORE, 5, 1, 0],
        [END, 0, 0, 0],
    ]
    .concat();
    execute(
        d,
        1,
        7,
        &code,
        &[0., 1., 2., 3.],
        &mut [
            Binding::Atomic(&mut state, 1),
            Binding::Update(&mut result, 1, 1),
        ],
    )?;
    assert_eq!(result.read()?, [5, 1]);
    assert_eq!(state.read()?, [5]);
    Ok(())
}

fn pcg_reference(state: u32) -> u32 {
    let b = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let c = ((b >> ((b >> 28) + 4)) ^ b).wrapping_mul(277_803_737);
    (c >> 22) ^ c
}

fn warp_random_state_and_value(d: &Device) -> Result<()> {
    let mut output = d.upload(&[0.0f32; 2])?;
    let code = [
        [LITERAL, 0, 0, 0],
        [LITERAL, 1, 1, 0],
        [RNG_INIT, 2, 0, 1],
        [RNG_STEP, 2, 0, 3],
        [LITERAL, 4, 2, 0],
        [STORE, 3, 0, 4],
        [RNG_INIT_ONE, 5, 0, 0],
        [RNG_STEP, 5, 0, 6],
        [LITERAL, 7, 3, 0],
        [STORE, 6, 0, 7],
        [END, 0, 0, 0],
    ]
    .concat();
    execute(
        d,
        1,
        8,
        &code,
        &[-42., 19., 0., 1.],
        &mut [Binding::Update(&mut output, 1, 1)],
    )?;
    let state = pcg_reference((-42i32 as u32).wrapping_add(pcg_reference(19)));
    let next = pcg_reference(state);
    let single = pcg_reference(-42i32 as u32);
    let single_next = pcg_reference(single);
    assert_eq!(
        output.read()?,
        [
            ((next >> 8) as f32) / 16_777_216.0,
            ((single_next >> 8) as f32) / 16_777_216.0,
        ]
    );
    Ok(())
}

#[test]
fn cpu() -> Result<()> {
    integer_atomic_exchange(&Device::cpu())?;
    warp_random_state_and_value(&Device::cpu())?;
    exercise(&Device::cpu())
}
#[test]
#[ignore = "requires an explicit accelerator"]
fn device() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(&Device::open(target)?)
}
// Lanes in different workgroups encounter their first packet on different
// ticks, then fill one packet and resume for a ninth contribution.
fn delayed_packets(d: &Device) -> Result<()> {
    let mut code = vec![
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LITERAL, 2, 1, 0],
        [LOAD, 3, 0, 0],
        [LITERAL, 4, 0, 0],
        [I_ADD, 4, 4, 2],
        [LT, 5, 4, 3],
        [BRANCH_ZERO, 9, 5, 0],
        [JUMP, 5, 0, 0],
        [I_ADD, 6, 0, 2],
    ];
    code.extend([[F_ATOMIC_ADD, 6, 1, 1]; 9]);
    code.extend([[STORE, 6, 2, 0], [END, 0, 0, 0]]);
    for n in [1usize, 137] {
        let mut limits = vec![8301i32; n];
        for (i, bound) in limits.iter_mut().enumerate() {
            *bound += (i % 3) as i32 * 4200;
        }
        let input = d.upload(&limits)?;
        let mut sum = d.upload(&[0.25f64])?;
        let mut out = d.zeros::<i32>(n)?;
        let start = d.stats();
        let mut args = [
            Binding::Input(&input, 1, 1),
            Binding::Update(&mut sum, 1, 1),
            Binding::Update(&mut out, 1, 1),
        ];
        execute(d, n, 7, &code.concat(), &[0., 1.], &mut args)?;
        if n == 1 {
            assert!(d.stats().d2h_count - start.d2h_count <= 7);
        }
        let expected = 0.25 + (9 * n * (n + 1) / 2) as f64;
        assert_eq!(sum.read()?, [expected]);
        let rows = (1..=n as i32).collect::<Vec<_>>();
        assert_eq!(out.read()?, rows);
        let mut fault = code.clone();
        fault[19][3] = 6; // Last worker writes out of range after a flush.
        let error = execute(
            d,
            n,
            7,
            &fault.concat(),
            &[0., 1.],
            &mut [
                Binding::Input(&input, 1, 1),
                Binding::Update(&mut sum, 1, 1),
                Binding::Update(&mut out, 1, 1),
            ],
        )
        .unwrap_err();
        assert!(error.contains("index"), "{error}");
        assert_eq!(sum.read()?, [expected]);
        assert_eq!(out.read()?, rows);
    }
    if d.target() != Target::Cpu {
        // A cancellation distinguishes tick order (0, 2, 1) from a
        // merged packet in lane order (0, 1, 2), which would lose 1.
        code.truncate(9);
        code.extend([[LOAD, 6, 2, 0], [F_ATOMIC_ADD, 6, 1, 1], [END, 0, 0, 0]]);
        let limits = d.upload(&[8301, 12501, 10401])?;
        let values = d.upload(&[1e20f64, 1., -1e20])?;
        let mut sum = d.zeros::<f64>(1)?;
        execute(
            d,
            3,
            7,
            &code.concat(),
            &[0., 1.],
            &mut [
                Binding::Input(&limits, 1, 1),
                Binding::Update(&mut sum, 1, 1),
                Binding::Input(&values, 1, 1),
            ],
        )?;
        assert_eq!(sum.read()?, [1.]);
    }
    Ok(())
}

#[cfg(feature = "spatial")]
#[test]
fn grid_cursor_survives_worker_resume_and_rejects_stale_owner() -> Result<()> {
    let d = Device::cpu();
    let grid = gpu_execution::warp_spatial::Resource::grid([4; 3], &[0.; 3], 1.)?;
    let constants = [grid.id() as f64, 0., 1.];
    let mut code = [
        [LITERAL, 0, 0, 0],
        [LITERAL, 1, 1, 0],
        [LITERAL, 2, 1, 0],
        [LITERAL, 3, 1, 0],
        [LITERAL, 4, 2, 0],
        [HASH_GRID_QUERY_NEW, 5, 5, 0],
    ]
    .concat();
    for _ in 0..4097 {
        code.extend([MOV, 1, 1, 0]);
    }
    code.extend([HASH_GRID_QUERY_NEXT, 6, 5, 0, STORE, 6, 0, 1, END, 0, 0, 0]);
    let mut out = d.upload(&[-2i32])?;
    execute(
        &d,
        1,
        7,
        &code,
        &constants,
        &mut [Binding::Update(&mut out, 1, 1)],
    )?;
    assert_eq!(out.read()?, [0]);
    drop(grid);
    out.fill(-2)?;
    let err = execute(
        &d,
        1,
        7,
        &code,
        &constants,
        &mut [Binding::Update(&mut out, 1, 1)],
    )
    .unwrap_err();
    assert!(err.contains("stale"), "{err}");
    assert_eq!(out.read()?, [-2]);
    Ok(())
}
#[test]
#[ignore = "uses mpmath and an explicit accelerator"]
fn device_sine_range() -> Result<()> {
    let output = std::process::Command::new("python3")
        .args([
            "-c",
            r#"
import mpmath as mp, math, random
mp.mp.prec = 1400
rng = random.Random(33)
xs = [0., -0., 5e-324, 1e-12, 1e6, 1e9, 1e12, 1e15, 1e18, 1.7976931348623157e308]
for i in range(1, 40):
    y = math.pi*i/2
    xs.extend([math.nextafter(y, 0), y, math.nextafter(y, math.inf)])
xs.extend(math.ldexp(rng.random(), rng.randrange(-1073, 1025)) for _ in range(1024))
for x in xs + [-x for x in xs]:
    print(x, float(mp.sin(x)) if x else x)
print('NaN NaN\ninf NaN\n-inf NaN')
"#,
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "sine reference failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let pairs: Vec<f64> = std::str::from_utf8(&output.stdout)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let angles: Vec<_> = pairs.iter().step_by(2).copied().collect();
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    let device = Device::open(target)?;
    let input = device.upload(&angles)?;
    let mut out = device.zeros::<f64>(angles.len())?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [SIN, 2, 1, 0],
        [STORE, 2, 1, 0],
        [END, 0, 0, 0],
    ];
    execute(
        &device,
        angles.len(),
        3,
        code.as_flattened(),
        &[],
        &mut [
            Binding::Input(&input, 1, 1),
            Binding::Update(&mut out, 1, 1),
        ],
    )?;
    let (mut abs, mut rel, mut ulp) = (0.0f64, 0.0f64, 0u64);
    for (pair, value) in pairs.chunks_exact(2).zip(out.read()?) {
        let (x, expected) = (pair[0], pair[1]);
        if !x.is_finite() {
            assert!(value.is_nan());
            continue;
        }
        assert!(value.abs() <= 1., "sin({x}) = {value}");
        if x == 0. {
            assert_eq!(x.to_bits(), value.to_bits());
        }
        let error = (value - expected).abs();
        abs = abs.max(error);
        if expected.is_normal() {
            rel = rel.max(error / expected.abs());
        }
        ulp = ulp.max(value.to_bits().abs_diff(expected.to_bits()));
    }
    println!("samples={} abs={abs:e} rel={rel:e} ulp={ulp}", angles.len());
    assert!(ulp <= 5);
    Ok(())
}
