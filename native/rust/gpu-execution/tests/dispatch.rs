// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{kernel, Device, Result};

#[kernel]
fn advance(i: usize, acceleration: &[f64], velocity: &mut [f64], position: &mut [f64], dt: f64) {
    let v = velocity[i] + dt * acceleration[i];
    velocity[i] = v;
    position[i] += dt * v;
}

#[kernel]
fn coords(z: usize, y: usize, x: usize, data: &mut [i32]) {
    let index = (z * 5 + y) * 7 + x;
    data[index] = (z * 100 + y * 10 + x) as i32;
}

#[kernel]
fn scale(i: usize, data: &mut [f32], multiplier: f32) {
    data[i] *= multiplier;
}

fn exercise(device: &Device) -> Result<()> {
    let n = 259;
    let a = device.upload(&vec![2. + 2_f64.powi(-40); n])?;
    let mut v = device.zeros(n)?;
    let mut x = device.zeros(n)?;
    for _ in 0..8 {
        advance(device, n, &a, &mut v, &mut x, 0.125)?;
    }
    assert_eq!(v.read()?, a.read()?);
    assert_eq!(x.read()?, vec![(2. + 2_f64.powi(-40)) * 36. / 64.; n]);
    let mut indices = device.zeros(105)?;
    coords(device, [3, 5, 7], &mut indices)?;
    assert_eq!(
        indices.read()?,
        (0..105)
            .map(|i| 100 * (i / 35) + 10 * (i / 7 % 5) + i % 7)
            .collect::<Vec<_>>()
    );
    let mut f = device.upload(&[0.25f32, 1., 2.])?;
    scale(device, 2, &mut f, 3.)?;
    assert_eq!(f.read()?, [0.75, 3., 2.]);
    assert_eq!(device.launches(), 10);
    Ok(())
}

#[test]
fn host_execution_and_buffer_lifetime() -> Result<()> {
    exercise(&Device::cpu())
}

#[test]
fn bad_shapes_and_foreign_buffers_are_rejected_before_work() -> Result<()> {
    let d = Device::cpu();
    for dims in [
        &[][..],
        &[usize::MAX, 2],
        &[1, 0, 1],
        &[i32::MAX as usize, 2],
    ] {
        assert!(gpu_execution::launch_size(dims).is_err());
    }
    assert_eq!(gpu_execution::launch_size(&[3, 7, 11])?, 231);
    let mut v = d.zeros(2)?;
    let mut x = d.zeros(2)?;
    let a = d.upload(&[1., 1.])?;
    assert!(advance(&Device::cpu(), 2, &a, &mut v, &mut x, 1.).is_err());
    for n in [0, 3, usize::MAX] {
        assert!(advance(&d, n, &a, &mut v, &mut x, 1.).is_err());
    }
    assert!(d.zeros::<f64>(usize::MAX).is_err());
    assert!(v.write(&[2.]).is_err());
    assert_eq!(d.launches(), 0);
    assert_eq!(x.read()?, [0., 0.]);
    advance(&d.clone(), 2, &a, &mut v, &mut x, 1.)?;
    assert_eq!(x.read()?, [1., 1.]);
    Ok(())
}

#[test]
#[ignore = "requires explicit accelerator"]
fn device_execution() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    assert_ne!(target, gpu_execution::Target::Cpu);
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    assert!(matches!(
        gpu_execution::accelerator::count(0),
        cubecl::prelude::CubeCount::Static(0, 1, 1)
    ));
    exercise(&Device::open(target)?)
}
