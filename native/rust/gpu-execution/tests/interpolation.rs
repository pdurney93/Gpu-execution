// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result, Target};

warp_source!(
    blend,
    r#"
@wp.kernel
def blend(a: wp.array[wp.vec2], b: wp.array[wp.vec2], weights: wp.array[float], out: wp.array[wp.vec2], limit: int):
    i = wp.tid()
    t = weights[i]
    if t < limit:
        out[i] = wp.lerp(a[i], b[i], t)
    else:
        out[i] = wp.vec2(wp.lerp(a[i][0], b[i][0], t), t)
"#
);

fn exercise(device: Device) -> Result<()> {
    let weights = [-1., 0., 0.25, 1., 1.5];
    let left = device.upload(&[1., 3.].repeat(weights.len()))?;
    let right = device.upload(&[5., -1.].repeat(weights.len()))?;
    let mut out = device.empty(2 * weights.len())?;
    blend(
        &device,
        weights.len(),
        &left,
        &right,
        &device.upload(&weights)?,
        &mut out,
        1,
    )?;
    assert_eq!(out.read()?, [-3., 7., 1., 3., 2., 2., 5., 1., 7., 1.5]);
    Ok(())
}

#[test]
fn host_interpolation() -> Result<()> {
    exercise(Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_interpolation() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(Device::open(target)?)
}
