// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "spatial")]
use gpu_execution::{
    checked::{execute, op::*, Binding},
    resident::Resident,
    Buffer, Device, Result, Target,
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

fn nested_grid() -> Vec<u8> {
    let (root, upper) = (736usize, 832usize);
    let lower = upper + 270400;
    let leaf = lower + 33856;
    let size = leaf + 2144;
    let mut data = vec![0; size];
    data[..8].copy_from_slice(b"NanoVDB0");
    data[32..40].copy_from_slice(&(size as u64).to_le_bytes());
    data[636..640].copy_from_slice(&1u32.to_le_bytes());
    data[696..704].copy_from_slice(&64u64.to_le_bytes());
    data[760..764].copy_from_slice(&1u32.to_le_bytes());
    data[764..768].copy_from_slice(&1f32.to_le_bytes());
    // One root tile with an upper/lower/leaf chain at slot zero.
    data[808..816].copy_from_slice(&((upper - root) as i64).to_le_bytes());
    data[upper + 4128] = 1;
    data[upper + 8256..upper + 8264]
        .copy_from_slice(&((lower - upper) as i64).to_le_bytes());
    data[lower + 544] = 1;
    data[lower + 1088..lower + 1096]
        .copy_from_slice(&((leaf - lower) as i64).to_le_bytes());
    // The leaf value at (1, 1, 1) is seven; all other voxels are zero.
    let value = leaf + 96 + 4 * 73;
    data[value..value + 4].copy_from_slice(&7f32.to_le_bytes());
    // Identity inverse transform with translation (1, 2, 3).
    for offset in [332, 348, 364] {
        data[offset..offset + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    for (offset, value) in [(368, 1f32), (372, 2.), (376, 3.)] {
        data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    data
}

fn sample_code() -> Vec<u32> {
    let mut code = vec![
        [LITERAL, 9, 0, 0],
        [LOAD, 0, 0, 9],
        [LITERAL, 1, 1, 0],
        [LITERAL, 2, 3, 0],
        [LITERAL, 3, 4, 0],
        [LITERAL, 4, 2, 0],
        [
            VOLUME_SAMPLE_GRAD_F,
            execution_ir::lanes(5, 4).unwrap(),
            execution_ir::lanes(0, 5).unwrap(),
            0,
        ],
    ];
    for i in 0..4 {
        code.push([LITERAL, 9, 5 + i, 0]);
        code.push([STORE, 5 + i, 1, 9]);
    }
    code.push([END, 0, 0, 0]);
    code.concat()
}

fn sample(
    d: &Device,
    id: u64,
    output: &mut Buffer<f64>,
    point: [f64; 3],
    mode: f64,
) -> Result<()> {
    execute(
        d,
        1,
        10,
        &sample_code(),
        &[0., point[0], mode, point[1], point[2], 0., 1., 2., 3.],
        &mut [Binding::Resource(id), Binding::Update(output, 1, 1)],
    )
}

fn world_to_index(
    d: &Device,
    id: u64,
    output: &mut Buffer<f64>,
    point: [f64; 3],
) -> Result<()> {
    let mut code = vec![
        [LITERAL, 9, 0, 0],
        [LOAD, 0, 0, 9],
        [LITERAL, 1, 1, 0],
        [LITERAL, 2, 3, 0],
        [LITERAL, 3, 4, 0],
        [
            VOLUME_WORLD_TO_INDEX,
            execution_ir::lanes(5, 3).unwrap(),
            execution_ir::lanes(0, 4).unwrap(),
            0,
        ],
    ];
    for i in 0..3 {
        code.push([LITERAL, 9, 5 + i, 0]);
        code.push([STORE, 5 + i, 1, 9]);
    }
    code.push([END, 0, 0, 0]);
    execute(
        d,
        1,
        10,
        &code.concat(),
        &[0., point[0], 0., point[1], point[2], 0., 1., 2.],
        &mut [Binding::Resource(id), Binding::Update(output, 1, 1)],
    )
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
    let run = |out: &mut Buffer<f64>, id, x, mode| sample(&d, id, out, [x, 0., 0.], mode);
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

fn check_nested(d: &Device, id: u64) -> Result<()> {
    let mut output = d.upload(&[-99.0f64; 4])?;
    sample(d, id, &mut output, [0.5, 0.5, 0.5], 1.)?;
    assert_eq!(output.read()?, [0.875, 1.75, 1.75, 1.75]);
    sample(d, id, &mut output, [1., 1., 1.], 1.)?;
    assert_eq!(output.read()?, [7., -7., -7., -7.]);
    sample(d, id, &mut output, [1., 1., 1.], 0.)?;
    assert_eq!(output.read()?, [7., 0., 0., 0.]);
    sample(d, id, &mut output, [-1., -1., -1.], 1.)?;
    assert_eq!(output.read()?, [1., 0., 0., 0.]);
    let mut mapped = d.upload(&[-99.0f64; 3])?;
    world_to_index(d, id, &mut mapped, [4., 5., 6.])?;
    assert_eq!(mapped.read()?, [3., 3., 3.]);
    Ok(())
}

#[test]
fn nested_cpu_sampling_matches_analytical_values() -> Result<()> {
    let d = Device::cpu();
    let volume = gpu_execution::warp_spatial::Resource::volume(&nested_grid())?;
    check_nested(&d, volume.id())
}

#[test]
#[ignore = "requires a selected accelerator"]
fn nested_device_sampling_matches_cpu_and_analysis() -> Result<()> {
    let d = device()?;
    assert!(Resident::volume(&d, &nested_grid()[..832]).is_err());
    let volume = Resident::volume(&d, &nested_grid())?;
    check_nested(&d, volume.id())?;
    let cpu = Device::cpu();
    let reference = gpu_execution::warp_spatial::Resource::volume(&nested_grid())?;
    for point in [[0.5, 0.5, 0.5], [1., 1., 1.], [-1., -1., -1.]] {
        for mode in [0., 1.] {
            let mut actual = d.upload(&[-99.0f64; 4])?;
            let mut expected = cpu.upload(&[-99.0f64; 4])?;
            sample(&d, volume.id(), &mut actual, point, mode)?;
            sample(&cpu, reference.id(), &mut expected, point, mode)?;
            assert_eq!(actual.read()?, expected.read()?, "{point:?} mode {mode}");
        }
    }
    Ok(())
}

fn triangle_code() -> Vec<u32> {
    let mut code = (0..18).map(|i| [LITERAL, i, i, 0]).collect::<Vec<_>>();
    code.extend([
        [INTERSECT_TRI_TRI, 18, 18, 0],
        [STORE, 18, 0, 0],
        [END, 0, 0, 0],
    ]);
    code.concat()
}

fn intersects(d: &Device, other: [f64; 9]) -> Result<i32> {
    let constants = [[0., 0., 0., 1., 0., 0., 0., 1., 0.], other].concat();
    let mut out = d.upload(&[-1i32])?;
    execute(
        d,
        1,
        19,
        &triangle_code(),
        &constants,
        &mut [Binding::Update(&mut out, 1, 1)],
    )?;
    Ok(out.read()?[0])
}

#[test]
#[ignore = "requires a selected accelerator"]
fn triangle_separation() -> Result<()> {
    let d = device()?;
    for (other, expected) in [
        ([0.25, 0.25, 0., 1., 0., 0., 0., 1., 0.], 1),
        ([0.75, 0.75, 0., 1., 0.75, 0., 0.75, 1., 0.], 0),
        ([0.25, 0.25, -1., 0.25, 0.25, 1., 1., 1., 0.], 1),
        ([0., 0., 1., 1., 0., 1., 0., 1., 1.], 0),
    ] {
        assert_eq!(intersects(&d, other)?, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires a selected accelerator"]
fn triangle_separation_matches_cpu() -> Result<()> {
    let d = device()?;
    let cpu = Device::cpu();
    for other in [
        [-3., -3., 0., -2., -3., 0., -3., -2., 0.],
        [1., 0., 0., 1., 1., 0., 2., 0., 0.],
        [0., 1., 0., -1., 1., 0., 0., 2., 0.],
        [0., 0., 1., 1., 0., 1., 0., 1., 1.],
        [-0.5, -0.5, 0., 0.5, -0.5, 0., -0.5, 0.5, 0.],
        [0.25, 0.25, -2., 0.25, 0.25, 2., 2., 2., 0.],
    ] {
        assert_eq!(intersects(&d, other)?, intersects(&cpu, other)?, "{other:?}");
    }
    Ok(())
}
