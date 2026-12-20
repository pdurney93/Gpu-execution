// SPDX-License-Identifier: AGPL-3.0-only
//! Compare full-length channels with the automatic Warp map/reduce path.
//! Run one backend, size and method per process for independent peaks.
use gpu_execution::{kernel, reduction::Reduce, warp_source, Device, DeviceStats, Result, Target};
use serde_json::{json, Value};
use std::time::Instant;

warp_source!(
    fused,
    r#"
@wp.kernel
def fused(x:wp.array(dtype=wp.float32),s:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if i%7==4:
        return
    a=wp.float64(x[i])
    wp.atomic_add(s,0,a)
    wp.atomic_add(s,1,a*a)
"#
);

#[kernel]
fn contributions(i: usize, x: &[f32], first: &mut [f64], second: &mut [f64]) {
    let mut a = 0.0f64;
    if i % 7usize != 4usize {
        a = x[i] as f64;
    }
    first[i] = a;
    second[i] = a * a;
}

fn materialized(
    d: &Device,
    n: usize,
    x: &gpu_execution::Buffer<f32>,
    totals: &mut gpu_execution::Buffer<f64>,
) -> Result<()> {
    let mut first = d.scratch_empty(n)?;
    let mut second = d.scratch_empty(n)?;
    contributions(d, n, x, &mut first, &mut second)?;
    first.reduce_at(totals, 0, Reduce::Sum)?;
    second.reduce_at(totals, 1, Reduce::Sum)
}

fn elapsed(start: Instant, old: DeviceStats, d: &Device) -> Value {
    let seconds = start.elapsed().as_secs_f64();
    let s = d.stats();
    json!({"seconds":seconds,"dispatches":s.dispatches-old.dispatches,
        "validation_dispatches":s.validation_dispatches-old.validation_dispatches,
        "allocations":s.allocations-old.allocations,"allocated_bytes":s.allocated_bytes,"peak_bytes":s.peak_bytes,
        "scratch_hits":s.scratch_hits-old.scratch_hits,"synchronizations":s.synchronizations-old.synchronizations,
        "d2h_bytes":s.d2h_bytes-old.d2h_bytes,"h2d_bytes":s.h2d_bytes-old.h2d_bytes,
        "d2d_bytes":s.d2d_bytes-old.d2d_bytes})
}

fn compute(d: &Device, method: &str, n: usize, repeats: usize) -> Result<Value> {
    let start = Instant::now();
    let mut input = Vec::with_capacity(n);
    let mut exact = [0.0f64; 2];
    for i in 0..n {
        let v = (i % 23) as f64 / 16.0 - 0.6875;
        input.push(v as f32);
        if i % 7 != 4 {
            exact[0] += v;
            exact[1] += v * v;
        }
    }
    let construction = start.elapsed().as_secs_f64();
    let before = d.stats();
    let start = Instant::now();
    let x = d.from_vec(input)?;
    let mut totals = d.upload(&[3.0, -2.0])?;
    d.synchronize()?;
    let upload = elapsed(start, before, d);
    let before = d.stats();
    let start = Instant::now();
    let operation = match method {
        "materialized" => materialized,
        "fused" => fused,
        _ => return Err("expected materialized, fused or index".into()),
    };
    if let Err(message) = operation(d, n, &x, &mut totals) {
        if method == "materialized" && message.contains("allocation limit") {
            return Ok(
                json!({"validated":false,"outcome":"allocation_limit","reason":message,"upload":upload}),
            );
        }
        return Err(message);
    }
    d.synchronize()?;
    let cold = elapsed(start, before, d);
    let before = d.stats();
    let start = Instant::now();
    for _ in 0..repeats {
        operation(d, n, &x, &mut totals)?;
    }
    d.synchronize()?;
    let warm = elapsed(start, before, d);
    let before = d.stats();
    let start = Instant::now();
    let result = totals.read()?;
    let readback = elapsed(start, before, d);
    let count = (repeats + 1) as f64;
    let expected = [3.0 + count * exact[0], -2.0 + count * exact[1]];
    if result != expected {
        return Err(format!("sum mismatch {result:?}, expected {expected:?}"));
    }
    let pool = d.scratch_stats()?;
    Ok(
        json!({"validated":true,"outcome":"passed","result":result,"construction_seconds":construction,
        "upload":upload,"cold":cold,"warm_total":warm,"readback":readback,
        "cached_bytes":pool.cached_bytes,"cache_limit_bytes":pool.limit_bytes,
        "channel_elements":if method=="materialized"{n}else{n.div_ceil(32)}}),
    )
}

fn index(d: &Device, n: usize, repeats: usize) -> Result<Value> {
    let start = Instant::now();
    let data: Vec<_> = (0..n as i32).rev().collect();
    let construction = start.elapsed().as_secs_f64();
    let before = d.stats();
    let start = Instant::now();
    let map = d.from_vec(data)?;
    d.synchronize()?;
    let upload = elapsed(start, before, d);
    let before = d.stats();
    let start = Instant::now();
    map.validate_indices(d, n, n, true)?;
    d.synchronize()?;
    let cold = elapsed(start, before, d);
    let before = d.stats();
    let start = Instant::now();
    for _ in 0..repeats {
        map.validate_indices(d, n, n, true)?;
    }
    d.synchronize()?;
    let warm = elapsed(start, before, d);
    Ok(
        json!({"validated":true,"construction_seconds":construction,"upload":upload,"cold":cold,"warm_total":warm}),
    )
}

fn number(value: Option<String>) -> Result<usize> {
    let n = value
        .ok_or("missing size or repeat count")?
        .parse::<usize>()
        .map_err(parse_error)?;
    if n == 0 || n > i32::MAX as usize {
        return Err("size out of range".into());
    }
    Ok(n)
}
fn parse_error(err: std::num::ParseIntError) -> String {
    err.to_string()
}

fn main() -> Result<()> {
    let total = Instant::now();
    let mut args = std::env::args().skip(1);
    let device = args.next().ok_or("expected a device")?;
    let method = args.next().ok_or("expected a method")?;
    let n = number(args.next())?;
    let repeats = number(args.next())?;
    let target = device.parse::<Target>()?;
    let d = Device::open(target)?;
    let opened = total.elapsed().as_secs_f64();
    let run = if method == "index" {
        index(&d, n, repeats)?
    } else {
        compute(&d, &method, n, repeats)?
    };
    let elapsed = total.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"device":device,"adapter":d.adapter(),"method":method,"rows":n,"repeats":repeats,
        "release":!cfg!(debug_assertions),"open_seconds":opened,"run":run,"end_to_end_seconds":elapsed})
    );
    Ok(())
}
