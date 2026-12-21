// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result, Target};

warp_source!(
    phases,
    r#"
@wp.kernel
def phases(theta: wp.array[float], out: wp.array[wp.vec2]):
    i = wp.tid()
    out[i] = wp.vec2(wp.cos(theta[i]), wp.sin(theta[i]))
"#
);

warp_source!(
    rotate,
    r#"
@wp.kernel
def rotate(degrees: wp.array[float], out: wp.array[wp.vec3], inverse: wp.array[wp.vec3]):
    i = wp.tid()
    q = wp.quat_rpy(0.0, 0.0, wp.radians(degrees[i]))
    x = wp.vec3(1.0, 0.0, 0.0)
    out[i] = wp.quat_rotate(q, x)
    inverse[i] = wp.quat_rotate_inv(q, x)
"#
);

fn exercise(device: Device) -> Result<()> {
    let mut forward = device.empty(3)?;
    let mut inverse = device.empty(3)?;
    rotate(
        &device,
        1,
        &device.upload(&[90.0f32])?,
        &mut forward,
        &mut inverse,
    )?;
    for (actual, y) in [(forward.read()?, 1.), (inverse.read()?, -1.)] {
        assert!(actual[0].abs() < 1e-6);
        assert!((actual[1] - y).abs() < 1e-6);
        assert_eq!(actual[2], 0.);
    }
    use std::f32::consts::{FRAC_PI_2, PI};
    let angles = [-PI, -FRAC_PI_2, 0., 0.125, 1., PI];
    let mut out = device.empty(2 * angles.len())?;
    phases(&device, angles.len(), &device.upload(&angles)?, &mut out)?;
    for (pair, x) in out.read()?.chunks_exact(2).zip(angles) {
        assert!((pair[0] - x.cos()).abs() < 2.0 * f32::EPSILON);
        assert!((pair[1] - x.sin()).abs() < 2.0 * f32::EPSILON);
    }
    Ok(())
}

#[test]
fn host_phases() -> Result<()> {
    exercise(Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_phases() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(Device::open(target)?)
}
