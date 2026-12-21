// SPDX-License-Identifier: AGPL-3.0-only
//! Same computation and input as platform/affine.py, with no Python dependencies.
use gpu_execution::{kernel, Device, Result};

#[kernel]
fn affine(i: usize, x: &[f32], y: &mut [f32]) {
    y[i] = x[i] * 3.0f32 + 1.0f32;
}

fn main() -> Result<()> {
    let target = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let device = Device::open(target.parse()?)?;
    let input = [0.0, 1.0, 2.0, 3.0];
    let x = device.upload(&input)?;
    let mut y = device.zeros(input.len())?;
    affine(&device, input.len(), &x, &mut y)?;
    let result = y.read()?;
    assert_eq!(result, [1.0, 4.0, 7.0, 10.0]);
    println!("{} / {result:?}", device.adapter());
    Ok(())
}
