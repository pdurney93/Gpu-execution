// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result, Target};

warp_source!(
    accurate,
    r#"
@wp.kernel
def accurate(terms:wp.array(dtype=wp.float64), count:int, sums:wp.array(dtype=wp.float64), pair:wp.array(dtype=wp.vec2f)):
    i=wp.tid()
    total=wp.float64(0.0)
    error=wp.float64(0.0)
    xy=wp.vec2f()
    correction=wp.vec2f()
    for j in range(count):
        adjusted=terms[j]-error
        rounded=total+adjusted
        error=(rounded-total)-adjusted
        total=rounded
        value=wp.float32(terms[j])
        delta=wp.vec2f(value,-value)-correction
        combined=xy+delta
        correction=(combined-xy)-delta
        xy=combined
    sums[i]=total
    pair[i]=xy
"#
);

warp_source!(
    rounded_scale,
    r#"
@wp.kernel
def rounded_scale(x:wp.array(dtype=wp.vec2f),scale:wp.array(dtype=wp.float32),offset:wp.array(dtype=wp.vec2f),out:wp.array(dtype=wp.vec2f)):
    i=wp.tid()
    product=x[i]*scale[i]
    out[i]=product-offset[i]
"#
);

warp_source!(
    roundtrip,
    r#"
@wp.kernel
def roundtrip(x:wp.array(dtype=wp.float64), out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    out[i]=wp.float64(wp.float32(x[i]))
"#
);

warp_source!(
    cancellation,
    r#"
@wp.func
def recovered(x:wp.float64):
    rounded=wp.float64(1.)+x
    if rounded==wp.float64(0.):
        return wp.float64(-1.)
    return rounded-wp.float64(1.)

@wp.kernel
def cancellation(x:wp.array(dtype=wp.float64),a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64),c:wp.array(dtype=wp.float32),d:wp.array(dtype=wp.float64)):
    i=wp.tid()
    v=x[i]
    a[i]=recovered(v)
    b[i]=wp.float64(1.)-(v+wp.float64(1.))
    tmp=wp.float32(v)-wp.float32(1.)
    tmp+=wp.float32(1.)
    c[i]=tmp
    s=wp.float64(-1.)+v
    d[i]=s-wp.float64(-1.)
"#
);

fn check_cancellation(device: &Device) -> Result<()> {
    let values = [
        2f64.powi(-54),
        -2f64.powi(-55),
        2f64.powi(-26),
        -2f64.powi(-26),
        0.5,
        -2.25,
        f64::INFINITY,
        f64::NAN,
    ];
    let n = values.len();
    let mut a = device.empty(n)?;
    let mut b = device.empty(n)?;
    let mut c = device.empty(n)?;
    let mut d = device.empty(n)?;
    cancellation(
        device,
        n,
        &device.upload(&values)?,
        &mut a,
        &mut b,
        &mut c,
        &mut d,
    )?;
    let (a, b, c, d) = (a.read()?, b.read()?, c.read()?, d.read()?);
    for (i, v) in values.into_iter().enumerate() {
        if v.is_nan() {
            assert!(a[i].is_nan() && b[i].is_nan() && c[i].is_nan() && d[i].is_nan());
        } else {
            assert_eq!(a[i], (1. + v) - 1.);
            assert_eq!(b[i], 1. - (v + 1.));
            assert_eq!(c[i], (v as f32 - 1.) + 1.);
            assert_eq!(d[i], (-1. + v) - (-1.));
        }
    }
    Ok(())
}

fn exercise(target: Target) -> Result<()> {
    let d = Device::open(target)?;
    check_cancellation(&d)?;
    let inputs = [0.44f64, -0.123, 1.0 + 2.0f64.powi(-24), 16777217.0];
    let mut converted = d.zeros(inputs.len())?;
    roundtrip(&d, inputs.len(), &d.upload(&inputs)?, &mut converted)?;
    for (actual, original) in converted.read()?.iter().zip(inputs) {
        assert_eq!(*actual, f64::from(original as f32));
    }
    let base = 1.0f32 + 2.0f32.powi(-12);
    let rounded = base * base;
    let mut out = d.empty(2)?;
    rounded_scale(
        &d,
        1,
        &d.upload(&[base, -base])?,
        &d.upload(&[base])?,
        &d.upload(&[rounded, -rounded])?,
        &mut out,
    )?;
    assert_eq!(out.read()?, [0.0, 0.0]);
    let mut terms = vec![1.; 256];
    let mut y = d.zeros(1)?;
    let mut p = d.zeros(2)?;
    for x in [1e16, 16_777_216., -1e16, f64::INFINITY, f64::NAN] {
        terms[0] = x;
        accurate(&d, 1, &d.upload(&terms)?, 256, &mut y, &mut p)?;
        let result = y.read()?[0];
        let pair = p.read()?;
        if x.is_finite() {
            assert_eq!(result, x + 255.);
            let fp = (x as f32 as f64 + 255.) as f32;
            assert_eq!(pair, [fp, -fp]);
        } else {
            assert!(result.is_nan());
            assert!(pair[0].is_nan() && pair[1].is_nan());
        }
    }
    Ok(())
}
#[test]
fn compensated_host() -> Result<()> {
    exercise(Target::Cpu)
}
#[test]
#[ignore = "requires an explicit accelerator"]
fn compensated_device() -> Result<()> {
    exercise(
        std::env::var("DW_TEST_DEVICE")
            .expect("set DW_TEST_DEVICE")
            .parse()?,
    )
}
