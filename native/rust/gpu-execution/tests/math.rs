// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "warp")]
use gpu_execution::{warp_source, Device, Result, Target};
warp_source!(
    transcendentals,
    r#"
@wp.kernel
def transcendentals(x:wp.array(dtype=wp.float64),y:wp.array(dtype=wp.float64),
                    a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64),
                    c:wp.array(dtype=wp.float64),d:wp.array(dtype=wp.float64)):
    i=wp.tid()
    a[i]=wp.log(x[i])
    b[i]=wp.exp(x[i])
    c[i]=wp.pow(x[i],y[i])
    d[i]=wp.log2(x[i])
"#
);

fn compare(actual: f64, expected: f64, op: &str, x: f64, y: f64) -> f64 {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{op}({x},{y}) expected NaN, got {actual}");
        return 0.;
    }
    if !expected.is_finite() || expected == 0. {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{op}({x},{y})");
        return 0.;
    }
    let relative = (actual - expected).abs() / expected.abs();
    assert!(
        relative <= 3.0e-13,
        "{op}({x},{y}) got {actual:?}, expected {expected:?}, relative {relative}"
    );
    relative
}
warp_source!(
    small_float,
    r#"
@wp.kernel
def small_float(x:wp.array(dtype=wp.float32),out:wp.array(dtype=wp.float32)):
    i=wp.tid()
    a=x[i]
    v=wp.pow(a,wp.float32(1.5))
    out[i]=v+wp.log(a)+wp.log2(a)+wp.exp(a)+wp.floor(a)+wp.ceil(a)
"#
);

warp_source!(
    power_operator,
    r#"
@wp.kernel(module="portable_math")
def power_operator(x:wp.array[float], y:wp.array[float], out:wp.array[float]):
    i=wp.tid()
    out[i]=x[i] ** y[i]
"#
);

warp_source!(
    mixed_power,
    r#"
@wp.kernel
def mixed_power(x:wp.array(dtype=wp.float64), y:wp.array(dtype=wp.float32), out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    out[i]=wp.float64(wp.pow(wp.float32(x[i]),y[i]))
"#
);

warp_source!(
    cross_products,
    r#"
@wp.kernel
def cross_products(x:wp.array[wp.vec3], y:wp.array[wp.vec3], out:wp.array[wp.vec3]):
    i=wp.tid()
    a=x[i]
    b=y[i]
    out[i]=wp.cross(a,wp.cross(a,b))
"#
);

warp_source!(
    angles,
    r#"
@wp.kernel
def angles(x:wp.array(dtype=wp.float64),a:wp.array(dtype=wp.float64)):
    i=wp.tid()
    a[i]=wp.acos(x[i])
"#
);

fn exercise(device: &Device) -> Result<()> {
    let mut domain = vec![
        -1.0001,
        -1.,
        -1.0000000000000002,
        -0.,
        0.,
        1.,
        1.0001,
        1. + f64::EPSILON,
        f64::NEG_INFINITY,
        1. - f64::EPSILON / 2.,
        -1. + f64::EPSILON / 2.,
        f64::INFINITY,
        f64::NAN,
    ];
    for i in -1025..=1025 {
        domain.push(f64::from(i) / 1025.);
    }
    let mut angles_out = device.empty(domain.len())?;
    angles(
        device,
        domain.len(),
        &device.upload(&domain)?,
        &mut angles_out,
    )?;
    for (v, value) in angles_out.read()?.into_iter().zip(domain) {
        let expected = if value.is_nan() || value < -1. {
            std::f64::consts::PI
        } else if value > 1. {
            0.
        } else {
            value.acos()
        };
        let relative = compare(v, expected, "acos", value, 0.);
        assert!(relative <= 2e-15, "acos({value}) relative error {relative}");
    }
    let bases = [0.45f64, 0.1, 1.25, 0.12345, 1.00000003, -2., -3., -4., 0.];
    let powers = [7f32 / 3., 0.5, 1.3, -0.8, 7., -3., 2., 0.5, 1.7];
    let mut widened = device.empty(bases.len())?;
    mixed_power(
        device,
        bases.len(),
        &device.upload(&bases)?,
        &device.upload(&powers)?,
        &mut widened,
    )?;
    for ((x, y), value) in bases.into_iter().zip(powers).zip(widened.read()?) {
        compare(
            value,
            f64::from((x as f32).powf(y)),
            "widened powf",
            x,
            f64::from(y),
        );
    }
    let samples = [0.125f32, 0.5, 1., 1.1, 2.01, 3.5];
    let mut out = device.empty(samples.len())?;
    small_float(device, samples.len(), &device.upload(&samples)?, &mut out)?;
    for (v, x) in out.read()?.into_iter().zip(samples) {
        let reference = x.powf(1.5) + x.ln() + x.log2() + x.exp() + x.floor() + x.ceil();
        assert!((v - reference).abs() < 4. * f32::EPSILON * reference.abs().max(1.));
    }
    let bases = [
        -2.0f32,
        -2.,
        -2.,
        -0.,
        -0.,
        0.,
        f32::NEG_INFINITY,
        f32::NAN,
        1.,
    ];
    let exponents = [3., 2., 0.5, 3., -3., 0., -3., 0., f32::NAN];
    let mut out = device.empty(bases.len())?;
    power_operator(
        device,
        bases.len(),
        &device.upload(&bases)?,
        &device.upload(&exponents)?,
        &mut out,
    )?;
    for ((x, y), actual) in bases.into_iter().zip(exponents).zip(out.read()?) {
        let expected = x.powf(y);
        if expected.is_finite() && expected != 0. {
            assert!((actual - expected).abs() < 4. * f32::EPSILON * expected.abs());
        } else {
            compare(
                f64::from(actual),
                f64::from(expected),
                "**",
                f64::from(x),
                f64::from(y),
            );
        }
    }
    let mut cross_out = device.empty(3)?;
    cross_products(
        device,
        1,
        &device.upload(&[1.0f32, 0., 0.])?,
        &device.upload(&[1.0f32, 2., 3.])?,
        &mut cross_out,
    )?;
    assert_eq!(cross_out.read()?, [0., -2., -3.]);
    let mut x = vec![
        0.,
        -0.,
        -2.,
        -4.,
        -2.,
        1.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::NAN,
        0.125,
        0.99999999999999,
        1.00000000000001,
        1.0e-20,
        1.0e20,
        709.78,
        -709.,
        -1000.,
        -1.,
        0.,
        2.,
        0.1,
    ];
    let mut y = vec![
        0.,
        -3.,
        3.,
        2.,
        0.5,
        f64::NAN,
        2.,
        -1.,
        0.,
        1.,
        -1.5,
        123.5,
        -12.5,
        1.7,
        0.45,
        1.1,
        -1.,
        0.25,
        f64::INFINITY,
        -1.,
        -2.,
        f64::NEG_INFINITY,
    ];
    for i in 0..257 {
        x.push((i as f64 / 8. - 16.).exp());
        y.push(i as f64 / 43. - 2.5);
    }
    let near_one = x.len();
    for i in 0..=4096 {
        x.push(0.75 + (i as f64) / 8192.);
        y.push(-1.5);
    }
    let n = x.len();
    let mut a = device.empty(n)?;
    let mut b = device.empty(n)?;
    let mut c = device.empty(n)?;
    let mut d = device.empty(n)?;
    transcendentals(
        device,
        n,
        &device.upload(&x)?,
        &device.upload(&y)?,
        &mut a,
        &mut b,
        &mut c,
        &mut d,
    )?;
    let mut peak = [0.0f64; 4];
    let [log, exp, pow, log2] = [a.read()?, b.read()?, c.read()?, d.read()?];
    for i in 0..n {
        let (x, y) = (x[i], y[i]);
        if i >= near_one {
            assert!(
                log[i].to_bits().abs_diff(x.ln().to_bits()) <= 1,
                "ln({x}) = {} vs {}",
                log[i],
                x.ln()
            );
        }
        for (idx, v, w, key) in [
            (0, log[i], x.ln(), "log"),
            (1, exp[i], x.exp(), "exp"),
            (2, pow[i], x.powf(y), "pow"),
            (3, log2[i], x.log2(), "log2"),
        ] {
            peak[idx] = peak[idx].max(compare(v, w, key, x, y));
        }
    }
    // Recombining the two range-reduction products loses several hundred
    // ulps toward the high end of the finite exponential range.
    assert!(
        peak[1] <= 4. * f64::EPSILON,
        "exp relative error {}",
        peak[1]
    );
    println!("maximum finite relative errors for log, exp, pow and log2 {peak:?}");
    Ok(())
}
#[test]
fn host_math() -> Result<()> {
    exercise(&Device::cpu())
}
#[test]
#[ignore = "requires an explicit accelerator"]
fn device_math() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(&Device::open(target)?)
}
