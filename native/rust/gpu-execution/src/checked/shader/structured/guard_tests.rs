// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use crate::checked::{
    take_compiled_path, take_device_retry, Binding, CompiledPath, Program, ShaderBudget,
};

#[test]
#[ignore = "requires an explicit accelerator"]
fn guarded_exp_retries_the_whole_transaction() -> Result<()> {
    let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [LOAD, 2, 1, 0],
        [LITERAL, 3, 0, 0],
        [ADD, 2, 2, 3],
        [STORE, 2, 1, 0],
        [BRANCH_ZERO, 9, 1, 0],
        [EXP, 4, 1, 0],
        [STORE, 4, 1, 0],
        [END, 0, 0, 0],
    ];
    let mut oracle = Vec::new();
    for compiled in [false, true] {
        let program = Program::new(5, code.as_flattened(), &[1.]).with_structured_shader(compiled);
        let mut out = device.upload(&[2.; 37])?;
        for (index, trigger) in [0., 1., 0.].into_iter().enumerate() {
            let mut mask = [0.; 37];
            mask[36] = trigger;
            let input = device.upload(&mask)?;
            take_compiled_path();
            take_device_retry();
            program.execute(
                &device,
                37,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Update(&mut out, 1, 1),
                ],
            )?;
            if compiled {
                assert_eq!(out.read()?, oracle[index]);
                if trigger == 0. {
                    assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
                    assert!(take_device_retry().is_none());
                } else {
                    assert_eq!(take_device_retry().unwrap().reason, "guarded instruction");
                }
            } else {
                oracle.push(out.read()?);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn ordered_packet_and_exact_alias_share_ownership_checks() -> Result<()> {
    let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [LITERAL, 2, 0, 0],
        [LITERAL, 3, 1, 0],
        [F_ATOMIC_ADD, 1, 2, 2],
        [ADD, 1, 1, 3],
        [STORE, 1, 1, 0],
        [F_ATOMIC_ADD, 1, 2, 2],
        [END, 0, 0, 0],
    ];
    for n in [1, 31, 257, 1025] {
        let mut initial = Vec::new();
        for i in 0..n {
            initial.push([1e16, -1e16, 1.125, -0.5][i % 4]);
        }
        for offset in [0., 2.] {
            let literals = [offset, 1.];
            let mut expected = None;
            for budget in [ShaderBudget::Disabled, ShaderBudget::Large] {
                let mut x = device.upload(&initial)?;
                let mut total = device.upload(&[0.25])?;
                let program = Program::new(4, code.as_flattened(), &literals)
                    .with_structured_shader_budget(budget);
                take_compiled_path();
                let result = program.execute_with_aliases(
                    &device,
                    n,
                    &mut [
                        Binding::Alias(1, 1),
                        Binding::Update(&mut x, 1, 1),
                        Binding::Update(&mut total, 1, 1),
                    ],
                    &[(0, 1)],
                );
                let state = (x.read()?, total.read()?);
                if offset != 0. {
                    assert!(result.is_err());
                    assert_eq!(state, (initial.clone(), vec![0.25]));
                } else {
                    result?;
                    if let Some(previous) = &expected {
                        assert_eq!(&state, previous);
                        assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
                    } else {
                        expected = Some(state);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn word_updates_keep_every_bit_and_reject_bad_conversions() -> Result<()> {
    let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
    if !device.supports_i64() || !device.supports_u64() {
        return Ok(());
    }
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [LITERAL, 2, 0, 0],
        [W_FROM_INT, 2, 2, 0],
        [W_ADD, 3, 1, 2],
        [STORE, 3, 0, 0],
        [END, 0, 0, 0],
    ];
    let initial = [-1i64, 0, i64::MAX, i64::MIN, 0x7ff8000000000001];
    for value in [1., 0.5] {
        let mut x = device.upload(&initial)?;
        take_compiled_path();
        let result = Program::new(4, code.as_flattened(), &[value])
            .with_structured_shader(true)
            .execute(&device, initial.len(), &mut [Binding::Update(&mut x, 1, 1)]);
        if value == 1. {
            result?;
            assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
            assert_eq!(x.read()?, initial.map(|item| item.wrapping_add(1)));
        } else {
            assert!(result.is_err());
            assert_eq!(x.read()?, initial);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn sparse_mixed_packet_preserves_32_way_tree_and_prior() -> Result<()> {
    let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [LOAD, 2, 1, 0],
        [BRANCH_ZERO, 10, 2, 0],
        [LITERAL, 3, 0, 0],
        [F_ATOMIC_MIN, 1, 2, 3],
        [LITERAL, 3, 1, 0],
        [F_ATOMIC_ADD, 1, 2, 3],
        [F_ATOMIC_ADD, 1, 2, 3],
        [MOV, 1, 3, 0],
        [END, 0, 0, 0],
    ];
    let mut inputs = Vec::new();
    let mut mask = Vec::new();
    for i in 0..32801 {
        inputs.push([1e17, 1.125, -1e17, -3.][i % 4]);
        mask.push(if i % 5 == 0 { 0. } else { 1. });
    }
    for n in [33, 257, 641, 642, 1025, 32801] {
        let source = device.upload(&inputs[..n])?;
        let enabled = device.upload(&mask[..n])?;
        let mut expected = None;
        for budget in [ShaderBudget::Disabled, ShaderBudget::Large] {
            let mut total = device.upload(&[0.25; 32])?;
            let program = Program::new(4, code.as_flattened(), &[2., 31.])
                .with_structured_shader_budget(budget);
            take_compiled_path();
            program.execute(
                &device,
                n,
                &mut [
                    Binding::Input(&source, 1, 1),
                    Binding::Input(&enabled, 1, 1),
                    Binding::Update(&mut total, 1, 1),
                ],
            )?;
            let values = total.read()?;
            if let Some(reference) = &expected {
                assert_eq!(&values, reference, "workers={n}");
                assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
            } else {
                expected = Some(values);
            }
        }
    }
    Ok(())
}
