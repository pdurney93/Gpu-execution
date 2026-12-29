// SPDX-License-Identifier: AGPL-3.0-only
//! Compare with platform/benchmark_direct.py --cases dot project.
//! Each sample starts with identical dyadic inputs. Include one explicit
//! wait in elapsed time. Read and verify every result outside that timer.
use gpu_execution::{reduction::TiledDot, Device, Result};
use serde_json::json;
use std::{env, time::Instant};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let name = args.next().ok_or("expected device, length, repetitions")?;
    let n: usize = args
        .next()
        .ok_or("missing length")?
        .parse()
        .map_err(invalid)?;
    let repetitions: usize = args
        .next()
        .ok_or("missing repetitions")?
        .parse()
        .map_err(invalid)?;
    if !(1..=16_777_216).contains(&n) || repetitions == 0 || args.next().is_some() {
        return Err("expected length 1..=16777216 and positive repetitions".into());
    }
    let d = Device::open(name.parse()?)?;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut expected = [0.; 2];
    let mut projected = Vec::with_capacity(n);
    for i in 0..n {
        let a = 1. + (i % 127) as f64 / 1024.;
        let b = 0.5 + (i % 31) as f64 / 512.;
        let z = 0.875 * a;
        x.push(a);
        y.push(b);
        projected.push(z);
        expected[0] += a * b;
        expected[1] += a * z;
    }
    let a = d.upload(&x)?;
    let b = d.upload(&y)?;
    let mut z = d.upload(&x)?;
    let coefficient = d.upload(&[0.125])?;
    let mut scalar = d.upload(&[0.])?;
    let mut product = TiledDot::new(&d, n)?;
    let mut samples = Vec::new();
    for round in 0..=repetitions {
        for position in 0..2 {
            let kind = (position + round) % 2;
            z.write(&x)?;
            d.synchronize()?;
            let before = d.stats();
            let t = Instant::now();
            if kind == 0 {
                product.dot(&a, &b, &mut scalar)?;
            } else {
                product.project(&mut z, &a, Some(&a), &coefficient, &mut scalar)?;
            }
            let submission = t.elapsed().as_nanos();
            d.synchronize()?;
            let elapsed = t.elapsed().as_nanos();
            let after = d.stats();
            let actual = scalar.read()?[0];
            let vector = z.read()?;
            if actual != expected[kind] || vector != *if kind == 0 { &x } else { &projected } {
                return Err("dyadic oracle failed".into());
            }
            samples.push(json!({"kind":(["dot","project"][kind]),"round":round,
                "position":position,"wall_ns":elapsed,"submit_ns":submission,
                "dispatches":after.dispatches-before.dispatches,
                "downloads":after.d2h_count-before.d2h_count,
                "allocations":after.allocations-before.allocations,
                "result":actual,"max_error":0.}));
        }
    }
    println!(
        "{}",
        json!({"adapter":d.adapter(),"n":n,"target":name,
        "shuffle":product.uses_shuffle(),"samples":samples,"peak_bytes":d.stats().peak_bytes})
    );
    Ok(())
}
fn invalid(error: std::num::ParseIntError) -> String {
    error.to_string()
}
