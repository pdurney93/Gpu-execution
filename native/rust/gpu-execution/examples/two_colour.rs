// SPDX-License-Identifier: AGPL-3.0-only
//! Check a full frozen V-cycle on an FP64RB01 hierarchy, including every
//! correction entry. All transfers and validation surround the timer.
mod support;
use gpu_execution::Device;
use serde_json::json;
use std::{env, fs::File, time::Instant};
use support::Result;

#[path = "support/cycle.rs"]
mod cycle;

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let d = Device::open(args.next().ok_or("expected device")?.parse()?)?;
    let input = File::open(args.next().ok_or("expected fixture")?)?;
    let repeat: usize = args.next().ok_or("expected repetition count")?.parse()?;
    if repeat == 0 || args.next().is_some() {
        return Err("expected device, fixture, positive count".into());
    }
    let cycle::Cycle {
        mut plan,
        b,
        expected,
        rows,
    } = cycle::read(&d, input)?;
    let n = rows[0];
    let b = d.from_vec(b)?;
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
