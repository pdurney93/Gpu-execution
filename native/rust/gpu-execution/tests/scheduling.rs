// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(all(feature = "vulkan", feature = "warp"))]
use gpu_execution::{kernel, tuning::Strategy, warp_source, Device, Result};

warp_source!(
    increment,
    r#"
@wp.kernel
def increment(x:wp.array(dtype=wp.float32)):
    i=wp.tid()
    x[i]+=wp.float32(0.25)
"#
);
warp_source!(
    plane,
    r#"
@wp.kernel
def plane(dst:wp.array2d(dtype=wp.int32)):
    r,c=wp.tid()
    if c==0:
        return
    dst[r,c]+=r*1000+c
"#
);
#[kernel]
fn volume(z: usize, y: usize, x: usize, data: &mut [i32]) {
    let offset = (z * 11 + y) * 19 + x;
    data[offset] += (z * 10000 + y * 100 + x) as i32;
}
#[kernel]
fn skip(i: usize, data: &mut [i32]) {
    if i % 7 == 0 {
        return;
    }
    data[i] += 1;
}

fn volume_expected(i: usize) -> i32 {
    (i / (11 * 19) * 10000 + i / 19 % 11 * 100 + i % 19) as i32
}

#[test]
#[ignore = "requires an explicit Vulkan selector"]
fn generated_launches_change_geometry_without_dropping_or_repeating_items() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    let d = Device::open(target)?;
    for invalid in [
        Strategy::linear(0, 1),
        Strategy::linear(3, 1),
        Strategy::linear(64, 3),
        Strategy::tile(1024, 8, 4),
    ] {
        assert!(d.set_strategy(Some(invalid)).is_err());
    }
    let mut values = d.zeros(100003)?;
    for strategy in [
        Strategy::linear(64, 1),
        Strategy::linear(64, 2),
        Strategy::linear(32, 4),
    ] {
        d.set_strategy(Some(strategy))?;
        increment(&d, 100003, &mut values)?;
    }
    assert_eq!(values.read()?, vec![0.75; 100003]);
    let mut exits = d.zeros(101)?;
    skip(&d, 101, &mut exits)?;
    for (i, value) in exits.read()?.iter().enumerate() {
        assert_eq!(*value, i32::from(i % 7 != 0));
    }
    assert_eq!(d.adjusted_launches(), 3);
    d.set_strategy(Some(Strategy::tile(16, 8, 1)))?;
    let mut grid = d.zeros(37 * 23)?;
    grid.reshape_records(&[37, 23], 1)?;
    plane(&d, [37, 23], &mut grid)?;
    for (i, value) in grid.read()?.iter().enumerate() {
        let (r, c) = (i / 23, i % 23);
        assert_eq!(*value, if c == 0 { 0 } else { (r * 1000 + c) as i32 });
    }
    d.set_strategy(Some(Strategy::tile(8, 4, 4)))?;
    let mut field = d.zeros(5 * 11 * 19)?;
    volume(&d, [5, 11, 19], &mut field)?;
    assert_eq!(
        field.read()?,
        (0..5 * 11 * 19).map(volume_expected).collect::<Vec<_>>()
    );
    assert_eq!(d.adjusted_launches(), 5);
    d.set_strategy(None)?;
    Ok(())
}
