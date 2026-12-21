// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result, Target};

// Regression for the audit's bridge/src/case.py. Identical row indices
// make skipped or duplicated evaluation observable through the total.
warp_source!(
    eager,
    r#"
@wp.kernel
def eager(rows: wp.array(dtype=wp.int32), a: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.where(i == 0, wp.atomic_add(a, rows[i], wp.float64(1.0)), wp.float64(-1.0))
"#
);
warp_source!(
    lazy,
    r#"
@wp.kernel
def lazy(rows: wp.array(dtype=wp.int32), a: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.atomic_add(a, rows[i], wp.float64(1.0)) if i == 0 else wp.float64(-1.0)
"#
);

fn exercise(device: Device) -> Result<()> {
    let rows = device.upload(&[0i32, 0])?;
    let mut total = device.zeros(1)?;
    let mut out = device.empty(2)?;
    eager(&device, 2, &rows, &mut total, &mut out)?;
    assert_eq!(total.read()?, [2.]);
    assert_eq!(out.read()?[1], -1.);
    let mut total = device.zeros(1)?;
    lazy(&device, 2, &rows, &mut total, &mut out)?;
    assert_eq!(total.read()?, [1.]);
    assert_eq!(out.read()?, [0., -1.]);
    Ok(())
}

#[test]
fn host_call_evaluation() -> Result<()> {
    exercise(Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_call_evaluation() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(Device::open(target)?)
}
