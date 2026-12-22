// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{kernel, reduction::Reduce, Device, NeighbourGrid, Result, Target};

#[kernel]
fn mix(i: usize, values: &[u64], mask: u64, out: &mut [u64]) {
    out[i] = (values[i] ^ mask) >> 1u64;
}

fn integers(d: &Device) -> Result<()> {
    word_sizes(d)?;
    let values = [0u64, 1, (1 << 53) + 1, (1 << 63) + 3, u64::MAX];
    let key = 0x8123456789abcdefu64;
    let input = d.upload(&values)?;
    let mut out = d.zeros::<u64>(values.len())?;
    out.fill(u64::MAX)?;
    assert_eq!(out.read()?, [u64::MAX; 5]);
    out.copy_from(&input, 0, 0, values.len())?;
    assert_eq!(out.read()?, values);
    mix(d, values.len(), &input, key, &mut out)?;
    for (actual, value) in out.read()?.into_iter().zip(values) {
        assert_eq!(actual, (value ^ key) >> 1);
    }
    let mut bits = d.zeros::<u64>(1)?;
    input.reduce_into(&mut bits, Reduce::BitOr)?;
    assert_eq!(bits.read()?, [u64::MAX]);
    Ok(())
}

fn spatial(d: &Device) -> Result<()> {
    let vertices = d.upload(&[0f32, 0., 0., 2., 0., 0., 0., 4., 0.])?;
    let mut triangles = d.upload(&[0i32, 1, 2])?;
    let mut faces = d.upload(&[0i32, 0])?;
    let uv = d.upload(&[0.25f32, 0.5, 1., 0.])?;
    let mut positions = d.empty::<f32>(6)?;
    gpu_execution::mesh_positions(&vertices, &triangles, &faces, &uv, &mut positions)?;
    let checked = d.stats();
    gpu_execution::mesh_positions(&vertices, &triangles, &faces, &uv, &mut positions)?;
    assert_eq!(checked.d2h_count, d.stats().d2h_count);
    assert_eq!(positions.read()?, [1., 1., 0., 0., 0., 0.]);
    faces.write(&[0, -1])?;
    assert!(
        gpu_execution::mesh_positions(&vertices, &triangles, &faces, &uv, &mut positions).is_err()
    );
    faces.write(&[0, 0])?;
    triangles.write(&[0, 1, 3])?;
    assert!(
        gpu_execution::mesh_positions(&vertices, &triangles, &faces, &uv, &mut positions).is_err()
    );
    assert_eq!(positions.read()?, [1., 1., 0., 0., 0., 0.]);

    let mut input = d.upload(&[
        0f32, 0., 0., -1., 0., 0., 1., 0., 0., 9., 0., 0., 9., 0., 0., 42., 0., 0.,
    ])?;
    let grid = NeighbourGrid::build(&input, [1, 2, 3], 1.)?;
    input.fill(0.)?;
    let mut ids = d.zeros::<i32>(6)?;
    let before = d.stats();
    grid.nearest(&mut ids)?;
    grid.nearest(&mut ids)?;
    d.synchronize()?;
    let after = d.stats();
    assert!(after.dispatches >= before.dispatches + 2);
    assert_eq!(before.d2h_count, after.d2h_count);
    assert_eq!(before.h2d_count, after.h2d_count);
    assert_eq!(ids.read()?, [1, 0, 0, 4, 3, -1]);
    assert!(grid.nearest(&mut d.zeros::<i32>(5)?).is_err());
    for radius in [0., -1., f32::INFINITY, f32::NAN] {
        assert!(NeighbourGrid::build(&input, [3; 3], radius).is_err());
    }
    assert!(NeighbourGrid::build(&input, [i32::MAX; 3], 1.).is_err());
    let invalid = d.upload(&[f32::NAN, 0., 0.])?;
    assert!(NeighbourGrid::build(&invalid, [2; 3], 1.).is_err());
    let empty = NeighbourGrid::build(&d.zeros::<f32>(0)?, [1; 3], 1.)?;
    empty.nearest(&mut d.zeros::<i32>(0)?)?;
    Ok(())
}

#[test]
fn native_reference() -> Result<()> {
    let d = Device::cpu();
    spatial(&d)?;
    integers(&d)
}

#[test]
#[ignore = "requires DW_TEST_DEVICE on physical hardware"]
fn physical_spatial() -> Result<()> {
    let target: Target = std::env::var("DW_TEST_DEVICE")
        .expect("physical device")
        .parse()?;
    assert!(!matches!(target, Target::Cpu | Target::VulkanSoftware));
    spatial(&Device::open(target)?)
}

#[test]
#[ignore = "requires DW_TEST_DEVICE with uint64 arithmetic and storage"]
fn physical_integers() -> Result<()> {
    let target: Target = std::env::var("DW_TEST_DEVICE")
        .expect("physical device")
        .parse()?;
    assert!(!matches!(target, Target::Cpu | Target::VulkanSoftware));
    integers(&Device::open(target)?)
}

#[test]
fn gpu_only_rejects_host() {
    if std::env::var_os("GX_POLICY_CHILD").is_some() {
        assert!(Device::open(Target::Cpu).is_err());
        assert!(Device::open(Target::VulkanSoftware).is_err());
        assert!(Device::cpu().zeros::<u64>(1).is_err());
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "gpu_only_rejects_host"])
        .env("GX_POLICY_CHILD", "1")
        .env("GPU_EXECUTION_GPU_ONLY", "1")
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
#[ignore = "synchronized physical-device benchmark"]
fn benchmark_grid() -> Result<()> {
    use std::time::Instant;
    let target: Target = std::env::var("DW_TEST_DEVICE")
        .expect("physical device")
        .parse()?;
    assert!(!matches!(target, Target::Cpu | Target::VulkanSoftware));
    let d = Device::open(target)?;
    // Pairs at distance 0.25 on a cubic lattice with spacing 2.
    let mut xyz = Vec::new();
    for z in 0..32 {
        for y in 0..32 {
            for x in 0..32 {
                for shift in [0f32, 0.25] {
                    xyz.extend([2. * x as f32 + shift, 2. * y as f32, 2. * z as f32]);
                }
            }
        }
    }
    let n = xyz.len() / 3;
    let points = d.upload(&xyz)?;
    let mut out = d.empty::<i32>(n)?;
    d.synchronize()?;
    let initial = d.stats();
    let start = Instant::now();
    let grid = NeighbourGrid::build(&points, [64; 3], 0.5)?;
    d.synchronize()?;
    let build = start.elapsed();
    let built = d.stats();
    let start = Instant::now();
    grid.nearest(&mut out)?;
    d.synchronize()?;
    let first = start.elapsed();
    let before = d.stats();
    let start = Instant::now();
    for _ in 0..50 {
        grid.nearest(&mut out)?;
    }
    d.synchronize()?;
    let elapsed = start.elapsed();
    let after = d.stats();
    assert_eq!(after.d2h_count, before.d2h_count);
    assert_eq!(after.h2d_count, before.h2d_count);
    assert!(after.dispatches >= before.dispatches + 50);
    for (i, id) in out.read()?.into_iter().enumerate() {
        assert_eq!(id, (i ^ 1) as i32);
    }
    println!("adapter={:?} target={target:?} points={n} build={build:?} build_d2h_bytes={} first={first:?} mean={:?} points_per_second={:.0} peak_bytes={}",
        d.adapter(), built.d2h_bytes - initial.d2h_bytes, elapsed / 50,
        50. * n as f64 / elapsed.as_secs_f64(), after.peak_bytes);
    Ok(())
}
#[kernel]
fn signed_mix(i: usize, input: &[i64], mask: i64, output: &mut [i64]) {
    let x = input[i];
    if x < 0i64 {
        output[i] = (x ^ mask) >> 3i64;
    } else {
        output[i] = (x | mask) << 1i64;
    }
}

fn word_sizes(d: &Device) -> Result<()> {
    let words = [
        0u64,
        1,
        1 << 32,
        1 << 53,
        (1 << 53) + 1,
        1 << 63,
        (1 << 63) + 1,
        u64::MAX,
    ];
    let mask = (1i64 << 53) + 1;
    for n in [
        0, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1021, 100003,
    ] {
        let values: Vec<_> = words.iter().copied().cycle().take(n).collect();
        let input = d.upload(&values)?;
        let mut out = d.zeros::<u64>(n)?;
        if n == 0 {
            assert!(mix(d, n, &input, mask as u64, &mut out).is_err());
            continue;
        }
        mix(d, n, &input, mask as u64, &mut out)?;
        assert_eq!(
            out.read()?,
            values
                .iter()
                .map(|v| (v ^ mask as u64) >> 1)
                .collect::<Vec<_>>()
        );
        let signed: Vec<_> = values.iter().map(|&v| v as i64).collect();
        let input = d.upload(&signed)?;
        let mut out = d.zeros::<i64>(n)?;
        out.copy_from(&input, 0, 0, n)?;
        assert_eq!(out.read()?, signed);
        signed_mix(d, n, &input, mask, &mut out)?;
        assert_eq!(
            out.read()?,
            signed
                .iter()
                .map(|&x| if x < 0 {
                    (x ^ mask) >> 3
                } else {
                    (x | mask) << 1
                })
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
#[ignore = "development only, does not certify physical hardware"]
fn software_vulkan() -> Result<()> {
    let d = Device::open(Target::VulkanSoftware)?;
    spatial(&d)?;
    integers(&d)
}
