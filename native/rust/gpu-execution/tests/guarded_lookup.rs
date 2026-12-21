// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result, Target};
warp_source!(
    sample,
    r#"
@wp.func
def fetch(data: wp.array2d[wp.vec2], row: int, col: int):
    if row < 0 or row >= 2:
        return wp.vec2()
    if col < 0 or col >= 2:
        return wp.vec2()
    return data[row, col]

@wp.kernel
def sample(data: wp.array2d[wp.vec2], out: wp.array[wp.vec2], row: int):
    i = wp.tid()
    out[i] = fetch(data, row, i-1)
"#
);

fn exercise(d: Device) -> Result<()> {
    let mut data = d.upload(&[1., 2., 3., 4., 5., 6., 7., 8.])?;
    data.reshape_records(&[2, 2], 2)?;
    let mut out = d.empty(8)?;
    sample(&d, 4, &data, &mut out, 1)?;
    assert_eq!(out.read()?, [0., 0., 5., 6., 7., 8., 0., 0.]);
    for row in [-1, 2] {
        sample(&d, 4, &data, &mut out, row)?;
        assert_eq!(out.read()?, [0.; 8]);
    }
    data.reshape_records(&[1, 4], 2)?;
    assert!(sample(&d, 4, &data, &mut out, 1).is_err());
    Ok(())
}

#[test]
fn host_guarded_lookup() -> Result<()> {
    exercise(Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_guarded_lookup() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(Device::open(target)?)
}
