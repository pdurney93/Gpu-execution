// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result};

warp_source!(
    reduce_cells,
    r#"
@wp.kernel
def reduce_cells(
    x: wp.array2d(dtype=wp.float64),
    active: wp.array(dtype=wp.int32, ndim=2),
    bias: wp.array(dtype=wp.float64),
    peak: wp.array(dtype=wp.float64),
    total: wp.array(dtype=wp.float64),
):
    j, i = wp.tid()
    if active[j,i] == 0:
        return
    value = x[j,i] + bias[0]
    wp.atomic_max(peak, 0, value)
    wp.atomic_add(total, 0, value)
"#
);

warp_source!(
    fill,
    r#"
@wp.kernel(enable_backward=False)
def fill(data: wp.array(dtype=wp.int32), value: wp.int32):
    data[wp.tid()] = value
"#
);

fn run(d: &Device) -> Result<()> {
    let mut mask = d.zeros::<i32>(15)?;
    fill(d, 15, &mut mask, 1)?;
    let mut host = mask.read()?;
    assert_eq!(host, [1; 15]);
    host[14] = 0;
    mask.write(&host)?;
    let x = d.upload(&(0..15).map(|i| i as f64).collect::<Vec<_>>())?;
    let bias = d.upload(&[-1.])?;
    let mut peak = d.upload(&[-100.])?;
    let mut sum = d.upload(&[4.])?;
    reduce_cells(d, [3, 5], &x, &mask, &bias, &mut peak, &mut sum)?;
    assert_eq!(peak.read()?, [12.]);
    assert_eq!(sum.read()?, [81.]);
    assert!(reduce_cells(d, [3, 5], &x, &mask, &x, &mut peak, &mut sum).is_err());
    assert!(reduce_cells(d, [5, 4], &x, &mask, &bias, &mut peak, &mut sum).is_err());
    assert_eq!(sum.read()?, [81.]);
    Ok(())
}

#[test]
fn forward_import() -> Result<()> {
    run(&Device::cpu())
}

#[test]
#[ignore = "requires explicit accelerator"]
fn device_import() -> Result<()> {
    let t = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    assert_ne!(t, gpu_execution::Target::Cpu);
    run(&Device::open(t)?)
}
