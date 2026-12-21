// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result, Target};

warp_source!(
    samples,
    r#"
@wp.kernel
def samples(seeds: wp.array[int], first: wp.array[wp.uint32], second: wp.array[wp.uint32],
            x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    a = wp.rand_init(seeds[i])
    b = wp.rand_init(seeds[i], -7)
    first[i] = a
    second[i] = b
    x[i] = wp.noise(a, wp.vec2(-3.25, 0.125))
    y[i] = wp.noise(b, -0.75)
"#
);

// Reference values from the same kernel on Warp 1.17.0 CPU. These
// exercise signed-coordinate flooring and wrapping seed arithmetic.
fn check(device: Device) -> Result<()> {
    let values = [0, 1, -1, i32::MIN, i32::MAX, 42];
    let n = values.len();
    let seeds = device.upload(&values)?;
    let mut first = device.empty(n)?;
    let mut second = device.empty(n)?;
    let mut x = device.empty(n)?;
    let mut y = device.empty(n)?;
    samples(&device, n, &seeds, &mut first, &mut second, &mut x, &mut y)?;
    assert_eq!(
        first.read()?,
        [129708002, 2831084092, 3861530882, 566699590, 3919530446, 1223963391]
    );
    assert_eq!(
        second.read()?,
        [1908727020, 3917744917, 3716702817, 258747350, 2723726863, 2816969746]
    );
    let expected_x = [
        -0.17947298,
        0.32541183,
        0.251296,
        0.025427505,
        -0.1680082,
        0.087624855,
    ];
    let expected_y = [
        0.040270954,
        0.040754966,
        0.09124307,
        -0.20133334,
        0.13979118,
        -0.08699876,
    ];
    for (observed, expected) in [(x.read()?, expected_x), (y.read()?, expected_y)] {
        for (actual, value) in observed.into_iter().zip(expected) {
            assert!((actual - value).abs() < 1.0e-6, "{actual} != {value}");
        }
    }
    Ok(())
}

#[test]
fn host_seeds_and_gradients() -> Result<()> {
    check(Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_seeds_and_gradients() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    check(Device::open(target)?)
}
