// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "spatial")]
use gpu_execution::{
    checked::{execute, op::*, Binding},
    resident::Resident,
    Device, Result, Target,
};

fn device() -> Result<Device> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    Device::open(target)
}

// Two constant root tiles meeting at x=0. No lower tree is needed.
fn grid() -> Vec<u8> {
    let mut data = vec![0; 864];
    data[..8].copy_from_slice(b"NanoVDB0");
    data[32..40].copy_from_slice(&864u64.to_le_bytes());
    data[636..640].copy_from_slice(&1u32.to_le_bytes());
    data[696..704].copy_from_slice(&64u64.to_le_bytes());
    data[760..764].copy_from_slice(&2u32.to_le_bytes());
    data[800..808].copy_from_slice(&(0xfffffu64 << 42).to_le_bytes());
    data[820..824].copy_from_slice(&2f32.to_le_bytes());
    data[852..856].copy_from_slice(&6f32.to_le_bytes());
    data
}

#[test]
#[ignore = "requires a selected accelerator"]
fn negative_cells_and_lifetime() -> Result<()> {
    let d = device()?;
    let mut data = grid();
    let volume = Resident::volume(&d, &data)?;
    data[808..816].copy_from_slice(&1024u64.to_le_bytes());
    assert!(Resident::volume(&d, &data).is_err());
    let id = volume.id();
    let mut output = d.upload(&[-99.0f64; 4])?;
    let mut code = vec![
        [LITERAL, 9, 0, 0],
        [LOAD, 0, 0, 9],
        [LITERAL, 1, 1, 0],
        [LITERAL, 2, 0, 0],
        [LITERAL, 3, 0, 0],
        [LITERAL, 4, 2, 0],
        [VOLUME_SAMPLE_GRAD_F, execution_ir::lanes(5, 4)?, 5, 0],
    ];
    for i in 0..4 {
        code.push([LITERAL, 9, 3 + i, 0]);
        code.push([STORE, 5 + i, 1, 9]);
    }
    code.push([END, 0, 0, 0]);
    let code = code.concat();
    let run = |out: &mut gpu_execution::Buffer<f64>, id, x, mode| {
        execute(
            &d,
            1,
            10,
            &code,
            &[0., x, mode, 0., 1., 2., 3.],
            &mut [Binding::Resource(id), Binding::Update(out, 1, 1)],
        )
    };
    run(&mut output, id, -0.25, 1.)?;
    assert_eq!(output.read()?, [5., 4., 0., 0.]);
    run(&mut output, id, -0.5, 0.)?;
    assert_eq!(output.read()?, [2., 0., 0., 0.]);
    assert!(run(&mut output, id, 0., 2.).is_err());
    assert_eq!(output.read()?, [2., 0., 0., 0.]);
    drop(volume);
    assert!(run(&mut output, id, 0., 1.).unwrap_err().contains("stale"));
    let replacement = Resident::volume(&d, &grid())?;
    assert_ne!(replacement.id(), id);
    run(&mut output, replacement.id(), 0., 1.)?;
    assert_eq!(output.read()?, [6., 0., 0., 0.]);
    Ok(())
}

#[test]
#[ignore = "requires a selected accelerator"]
fn triangle_separation() -> Result<()> {
    let d = device()?;
    let mut code = (0..18).map(|i| [LITERAL, i, i, 0]).collect::<Vec<_>>();
    code.extend([
        [INTERSECT_TRI_TRI, 18, 18, 0],
        [STORE, 18, 0, 0],
        [END, 0, 0, 0],
    ]);
    let code = code.concat();
    let mut out = d.upload(&[-1i32])?;
    for (other, expected) in [
        ([0.25, 0.25, 0., 1., 0., 0., 0., 1., 0.], 1),
        ([0.75, 0.75, 0., 1., 0.75, 0., 0.75, 1., 0.], 0),
        ([0.25, 0.25, -1., 0.25, 0.25, 1., 1., 1., 0.], 1),
        ([0., 0., 1., 1., 0., 1., 0., 1., 1.], 0),
    ] {
        let constants = [[0., 0., 0., 1., 0., 0., 0., 1., 0.], other].concat();
        execute(
            &d,
            1,
            19,
            &code,
            &constants,
            &mut [Binding::Update(&mut out, 1, 1)],
        )?;
        assert_eq!(out.read()?, [expected]);
    }
    Ok(())
}
