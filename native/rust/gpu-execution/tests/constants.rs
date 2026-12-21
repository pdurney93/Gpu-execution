// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result};

warp_source!(
    constants,
    r#"
import math as m
import numpy as np
WIDTH = 7
STEP = 2.0 * np.pi / (WIDTH - 1)
DT = STEP / m.sqrt(3.0)
MID = (0 - WIDTH) // 2
START = round(2.5)

@wp.kernel
def constants(values: wp.array[float], indices: wp.array[int]):
    i = wp.tid()
    values[i] = DT * wp.pi
    indices[i] = MID + START
"#
);

#[test]
fn host_precision_until_kernel_binding() -> Result<()> {
    let device = Device::cpu();
    let mut values = device.empty(1)?;
    let mut indices = device.empty(1)?;
    constants(&device, 1, &mut values, &mut indices)?;
    let dt = std::f64::consts::TAU / 6. / 3f64.sqrt();
    assert_eq!(values.read()?, [dt as f32 * std::f32::consts::PI]);
    assert_eq!(indices.read()?, [-2]);
    Ok(())
}
