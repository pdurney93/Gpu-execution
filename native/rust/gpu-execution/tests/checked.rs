// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{
    checked::{execute, op::*, Binding},
    Device, Result, Target,
};

fn scatter(d: &Device) -> Result<()> {
    let n = 137;
    let mut permutation = (0..n as i32).rev().collect::<Vec<_>>();
    let mut rows = d.upload(&permutation)?;
    let x = d.upload(&(0..n as u16).collect::<Vec<_>>())?;
    let mut out = d.upload(&[-1.0; 137])?;
    let mut counter = d.upload(&[5])?;
    let mut code = [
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
        if expected == "conflict" {
            code[9 * 4 + 3] = 0;
        }
        let result = execute(
            d,
            n,
            7,
            &code,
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
    for n in [0, usize::MAX, i32::MAX as usize] {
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
fn exercise(d: &Device) -> Result<()> {
    scatter(d)?;
    floating(d)?;
    resume(d)?;
    exceptional(d)?;
    errors(d)?;
    Ok(())
}
#[test]
fn cpu() -> Result<()> {
    exercise(&Device::cpu())
}
#[test]
#[ignore = "requires an explicit accelerator"]
fn device() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(&Device::open(target)?)
}
