// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{Device, Result, Target};

fn reductions(d: &Device) -> Result<()> {
    let count = 100003;
    let v = d.upload(&vec![2f32; count])?;
    let mut sum = d.upload(&[9f32])?;
    v.inner_axis(&v, &[count], 1, None, None, &mut sum)?;
    assert_eq!(sum.read()?, [400012.]);
    let before = d.stats();
    v.inner_axis(&v, &[count], 1, None, Some(count - 1), &mut sum)?;
    let after = d.stats();
    assert_eq!(after.allocations, before.allocations);
    assert_eq!(after.d2h_bytes, before.d2h_bytes);
    assert_eq!(after.h2d_bytes, before.h2d_bytes);
    assert_eq!(sum.read()?, [400008.]);
    assert!(v.sum_axis(&[count - 1], 1, None, None, &mut sum).is_err());
    assert!(v
        .inner_axis(&v, &[count], 1, None, Some(count + 1), &mut sum)
        .is_err());
    assert_eq!(sum.read()?, [400008.]);
    let a = d.upload(&vec![0.5f64; 5 * 37 * 7 * 3])?;
    let mut dots = d.zeros::<f64>(35)?;
    let mut sums = d.zeros::<f64>(105)?;
    a.inner_axis(&a, &[5, 37, 7], 3, Some(1), Some(36), &mut dots)?;
    assert_eq!(dots.read()?, [27.; 35]);
    a.sum_axis(&[5, 37, 7], 3, Some(1), None, &mut sums)?;
    assert_eq!(sums.read()?, [18.5; 105]);
    let z = d.zeros::<f64>(0)?;
    z.inner_axis(&z, &[5, 0, 7], 3, Some(1), None, &mut dots)?;
    assert_eq!(dots.read()?, [0.; 35]);
    Ok(())
}
#[test]
fn reference() -> Result<()> {
    reductions(&Device::cpu())
}
#[test]
#[ignore = "requires an explicit accelerator"]
fn device() -> Result<()> {
    let t = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(t, Target::Cpu);
    reductions(&Device::open(t)?)
}
