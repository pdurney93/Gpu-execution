// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{warp_source, Device, Result};

warp_source!(
    affine,
    r#"
@wp.kernel
def affine(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64), scale: wp.float64):
    i = wp.tid()
    if x[i] < wp.float64(0.0):
        y[i] = wp.float64(0.0)
    else:
        y[i] = x[i] * scale + wp.float64(1.0)
"#
);

fn main() -> Result<()> {
    let target = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let device = Device::open(target.parse()?)?;
    let x = device.upload(&[-1., 0., 1., 2.])?;
    let mut y = device.zeros(4)?;
    affine(&device, 4, &x, &mut y, 3.)?;
    let result = y.read()?;
    assert_eq!(result, [0., 1., 4., 7.]);
    println!("{} / imported affine / {result:?}", device.adapter());
    Ok(())
}
