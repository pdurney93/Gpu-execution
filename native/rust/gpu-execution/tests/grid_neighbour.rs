// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result, Target};

warp_source!(
    difference,
    r#"
COLUMNS = 4

@wp.kernel
def difference(x: wp.array2d[wp.vec2], y: wp.array2d[float]):
    i, j = wp.tid()
    if j == COLUMNS - 1:
        return
    y[i,j] = x[i,j+1][1] - x[i,j][1]
"#
);

fn exercise(d: Device) -> Result<()> {
    let mut x = d.upload(&[
        0., 2., 0., 3., 0., 7., 0., 8., 0., 5., 0., 9., 0., 6., 0., 5.,
    ])?;
    x.reshape_records(&[2, 4], 2)?;
    let mut y = d.upload(&[-5.; 8])?;
    y.reshape(&[2, 4])?;
    difference(&d, [2, 4], &x, &mut y)?;
    assert_eq!(y.read()?, [1., 4., 1., -5., 4., -3., -1., -5.]);
    // A shorter launch still reads one extra column.
    difference(&d, [2, 3], &x, &mut y)?;
    let mut short = d.zeros(12)?;
    short.reshape_records(&[2, 3], 2)?;
    assert!(difference(&d, [2, 3], &short, &mut y).is_err());
    // Beyond the excluded index, the guard is no longer a boundary.
    let mut long = d.zeros(20)?;
    long.reshape_records(&[2, 5], 2)?;
    let mut wide = d.zeros(10)?;
    wide.reshape(&[2, 5])?;
    assert!(difference(&d, [2, 5], &long, &mut wide).is_err());
    Ok(())
}

#[test]
fn host_grid_neighbour() -> Result<()> {
    exercise(Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_grid_neighbour() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(Device::open(target)?)
}
