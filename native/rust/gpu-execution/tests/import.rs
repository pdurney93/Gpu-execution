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
    packed(d)?;
    let source = d.upload(&[-3., 1., 5., f64::NAN])?;
    let mut dst = d.empty(4)?;
    filtered(d, 4, &source, &mut dst)?;
    assert_eq!(dst.read()?, [2.5, 1.25, 2.5, 0.]);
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

warp_source!(
    load_active,
    r#"
@wp.kernel
def load_active(order: wp.array(dtype=wp.int32), dense: wp.array(dtype=wp.float64), mask: wp.array(dtype=wp.int32), values: wp.array(dtype=wp.float64)):
    k = wp.tid()
    if mask.shape[0] == 0 or mask[k] != 0:
        values[k] = dense[order[k]]
"#
);

warp_source!(
    store_active,
    r#"
@wp.kernel
def store_active(values: wp.array(dtype=wp.float64), order: wp.array(dtype=wp.int32), dense: wp.array(dtype=wp.float64)):
    k = wp.tid()
    dense[order[k]] = values[k]
"#
);

fn packed(d: &Device) -> Result<()> {
    let mut order = d.upload(&[3, 0, 4])?;
    let dense = d.upload(&[11., 12., 13., 14., 15.])?;
    let mut values = d.zeros(3)?;
    let mask = d.zeros(0)?;
    let mut restored = d.zeros(5)?;
    load_active(d, 3, &order, &dense, &mask, &mut values)?;
    assert_eq!(values.read()?, [14., 11., 15.]);
    store_active(d, 3, &values, &order, &mut restored)?;
    let reads = d.stats().d2h_count;
    store_active(d, 3, &values, &order, &mut restored)?;
    assert_eq!(reads, d.stats().d2h_count);
    fill(d, 3, &mut order, 1)?;
    assert!(store_active(d, 3, &values, &order, &mut restored).is_err());
    assert_eq!(restored.read()?, [11., 0., 0., 14., 15.]);
    order.write(&[-1, 0, 1])?;
    assert!(load_active(d, 3, &order, &dense, &mask, &mut values).is_err());
    order.write(&[5, 0, 1])?;
    assert!(store_active(d, 3, &values, &order, &mut restored).is_err());
    Ok(())
}

warp_source!(
    filtered,
    r#"
Vector = wp.array(dtype=wp.float64)
_GAIN = wp.constant(wp.float64(1.25))

@wp.func
def bounded(x: wp.float64) -> wp.float64:
    return wp.clamp(x, wp.float64(-2.), wp.float64(2.))

@wp.func
def flux(amount: wp.float64):
    q = bounded(amount) * _GAIN
    if q < wp.float64(0.):
        return -q
    return q

@wp.kernel
def filtered(q: Vector, out: Vector):
    i = wp.tid()
    out[i] = wp.where(wp.isnan(q[i]), wp.float64(0.), flux(q[i]))
"#
);
