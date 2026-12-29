// SPDX-License-Identifier: AGPL-3.0-only
//! Check a full frozen V-cycle on an FP64RB01 hierarchy, including every
//! correction entry. All transfers and validation surround the timer.
mod support;
use gpu_execution::{Device, TwoColourCycle, TwoColourLevel};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{BufReader, Read},
    time::Instant,
};
use support::{field, indices, Result};

struct Input {
    red: usize,
    links: Vec<i32>,
    weights: Vec<f64>,
    diagonal: Vec<f64>,
    children: Vec<i32>,
    gain: f64,
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let d = Device::open(args.next().ok_or("expected device")?.parse()?)?;
    let mut input = BufReader::new(File::open(args.next().ok_or("expected fixture")?)?);
    let repeat: usize = args.next().ok_or("expected repetition count")?.parse()?;
    if repeat == 0 || args.next().is_some() {
        return Err("expected device, fixture, positive count".into());
    }
    let mut magic = [0; 8];
    input.read_exact(&mut magic)?;
    let desc = indices(&mut input, 2)?;
    if &magic != b"FP64RB01" || !(1..=64).contains(&desc[0]) || !(1..=1024).contains(&desc[1]) {
        return Err("invalid frozen cycle header".into());
    }
    let mut data = Vec::new();
    for _ in 0..desc[0] {
        let m = indices(&mut input, 4)?;
        if !(1..=16_777_216).contains(&m[0])
            || !(0..=m[0]).contains(&m[1])
            || !(1..=16).contains(&m[2])
            || !(0..=268_435_456).contains(&m[3])
        {
            return Err("invalid level size".into());
        }
        let n = m[0] as usize;
        let edges = n * m[2] as usize;
        data.push(Input {
            red: m[1] as usize,
            gain: field(&mut input, 1)?[0],
            links: indices(&mut input, edges)?,
            weights: field(&mut input, edges)?,
            diagonal: field(&mut input, n)?,
            children: indices(&mut input, m[3] as usize)?,
        });
    }
    let mut levels = Vec::new();
    let mut rows = Vec::new();
    for l in &data {
        levels.push(TwoColourLevel {
            red: l.red,
            links: &l.links,
            weights: &l.weights,
            diagonal: &l.diagonal,
            children: &l.children,
            gain: l.gain,
        });
        rows.push(l.diagonal.len());
    }
    let n = rows[0];
    let b = d.upload(&field(&mut input, n)?)?;
    let expected = field(&mut input, n)?;
    if input.read(&mut [0; 1])? != 0 {
        return Err("unexpected trailing data".into());
    }
    let mut plan = TwoColourCycle::new(&d, &levels, desc[1] as usize)?;
    let mut x = d.empty(n)?;
    let mut samples = Vec::new();
    let mut max_abs = 0f64;
    let mut max_rel = 0f64;
    let mut different = 0;
    let norm = expected.iter().copied().map(f64::abs).fold(0f64, f64::max);
    if norm == 0. {
        return Err("require a nontrivial reference".into());
    }
    let mut first = Vec::new();
    for round in 0..=repeat {
        d.synchronize()?;
        let before = d.stats();
        let start = Instant::now();
        plan.apply(&b, &mut x)?;
        let submit = start.elapsed().as_nanos();
        d.synchronize()?;
        let elapsed = start.elapsed().as_nanos();
        let after = d.stats();
        let actual = x.read()?;
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            if !a.is_finite() {
                return Err(format!("nonfinite correction at {i}").into());
            }
            if round == 0 {
                different += usize::from(a.to_bits() != e.to_bits());
                max_abs = max_abs.max((a - e).abs());
            } else if a.to_bits() != first[i] {
                return Err(format!("replay differs at {i}").into());
            }
        }
        if round == 0 {
            max_rel = max_abs / norm;
            if max_rel > 1.0e-12 {
                return Err(format!("relative infinity error {max_rel}").into());
            }
            first.extend(actual.into_iter().map(f64::to_bits));
        }
        samples.push(json!({"round":round,"submit_ns":submit,"wall_ns":elapsed,
            "dispatches":after.dispatches-before.dispatches,"allocations":after.allocations-before.allocations,
            "downloads":after.d2h_count-before.d2h_count}));
    }
    println!(
        "{}",
        json!({"adapter":d.adapter(),"levels":rows,"max_abs":max_abs,
        "relative_inf":max_rel,"different":different,"samples":samples,"peak_bytes":d.stats().peak_bytes})
    );
    Ok(())
}
