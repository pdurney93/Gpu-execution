// SPDX-License-Identifier: AGPL-3.0-only
//! Independent particles under gravity with a damped bounce.
use gpu_execution::{kernel, Device, Result};

#[kernel]
fn integrate(i: usize, height: &mut [f64], speed: &mut [f64], dt: f64) {
    let v = speed[i] - 9.81f64 * dt;
    let h = height[i] + dt * v;
    if h < 0.0 {
        height[i] = -h;
        speed[i] = -0.8f64 * v;
    } else {
        height[i] = h;
        speed[i] = v;
    }
}

fn main() -> Result<()> {
    let target = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let dev = Device::open(target.parse()?)?;
    let mut height = dev.upload(&[0.5, 1.0, 2.0])?;
    let mut speed = dev.zeros(3)?;
    for _ in 0..100 {
        integrate(&dev, 3, &mut height, &mut speed, 0.01)?;
    }
    println!(
        "{} / {} launches / heights {:?}",
        dev.adapter(),
        dev.launches(),
        height.read()?
    );
    Ok(())
}
