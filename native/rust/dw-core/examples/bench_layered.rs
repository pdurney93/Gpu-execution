// SPDX-License-Identifier: AGPL-3.0-only
//! Standalone release benchmark. Arguments are square side, workers, case,
//! and an optional vertical datum offset (metres).
//! Time native initialization, a K replacement, forward steps and the final
//! log-K adjoint. Fingerprints are for local baseline comparisons only.
use dw_core::{Controls, Grid, Model, Result, Step};
use std::time::Instant;

fn fingerprint(x: &[f64]) -> u64 {
    x.iter()
        .fold(0_u64, |h, v| (h ^ v.to_bits()).wrapping_mul(1099511628211))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let side: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(128);
    let threads = args.next().and_then(|v| v.parse().ok()).unwrap_or(1);
    let case = args.next().unwrap_or_else(|| "mixed".to_owned());
    let datum = args
        .next()
        .map_or(Ok(0.), |s| s.parse::<f64>())
        .map_err(|_| "invalid datum")?;
    let mixed = case == "mixed";
    let steady = case == "steady";
    if args.next().is_some()
        || !datum.is_finite()
        || (!steady && !mixed && case != "confined")
        || !(4..=2048).contains(&side)
    {
        return Err("usage: bench_layered SIDE THREADS steady|confined|mixed [DATUM]".into());
    }
    let plane = side * side;
    let n = 4 * plane;
    let grid = Grid {
        shape: [4, side, side],
        dx: vec![25.; side],
        dy: vec![25.; side],
        status: (0..n)
            .map(|i| {
                if i % side == 0 || i % side == side - 1 {
                    2
                } else {
                    1
                }
            })
            .collect(),
        interfaces: (0..5 * plane)
            .map(|i| datum + 10. - 10. * (i / plane) as f64)
            .collect(),
        barriers: vec![],
    };
    let k: Vec<_> = (0..n)
        .flat_map(|i| {
            let zone = (i % side / 13 + (i / side % side) / 17 + i / plane) % 4;
            let v = [0.8, 2., 7., 24.][zone];
            [v, v * 0.7, v * 0.1]
        })
        .collect();
    let new_k = k.iter().map(|v| v * 1.01).collect();
    let start = Instant::now();
    let mut model = Model::new(grid, k, threads)?;
    let setup = start.elapsed().as_secs_f64();
    let start = Instant::now();
    model.update_k(new_k)?;
    let update = start.elapsed().as_secs_f64();
    let fixed: Vec<_> = (0..n)
        .map(|i| datum + 7. - 2. * (i % side) as f64 / (side - 1) as f64)
        .collect();
    let mut prev = fixed.clone();
    let mut forward = 0.;
    let mut iterations = 0;
    let mut outer = 0;
    let mut checks = vec![];
    for &(dt, rate) in if steady {
        &[(0., 0.002)][..]
    } else {
        &[(1., 0.01), (7., -0.005), (30., 0.015)][..]
    } {
        let mut source = vec![0.; n];
        source[..plane].fill(rate);
        source[plane + plane / 2 + side / 2] = -5.;
        let step = Step {
            initial: prev.clone(),
            previous: prev,
            fixed: fixed.clone(),
            source,
            ghb: vec![0.; n],
            ghb_head: vec![0.; n],
            convertible: (0..n).map(|i| i32::from(mixed && i < plane)).collect(),
            ss: vec![1e-5; n],
            sy: vec![if mixed { 0.15 } else { 0. }; n],
            dt,
            stresses: vec![],
            streams: Default::default(),
        };
        let start = Instant::now();
        let report = model.solve(step, Controls::default())?;
        forward += start.elapsed().as_secs_f64();
        iterations += report.iterations;
        outer += report.outer;
        let a = model.state()?;
        checks.push((
            fingerprint(&a.head),
            fingerprint(&a.flux),
            fingerprint(&a.storage),
            a.relative,
            a.head_rms,
        ));
        prev = a.head.clone();
    }
    let start = Instant::now();
    let (loss, grad) = model.log_k_gradient(&[(plane / 2 + side / 2, datum + 5., 1.)])?;
    let adjoint = start.elapsed().as_secs_f64();
    let gradient = fingerprint(&grad);
    println!(
        "{case} {side} {threads} {setup:.6} {update:.6} {forward:.6} {adjoint:.6} \
         {iterations} {outer} {loss:.15e} {gradient:x} {checks:?}"
    );
    Ok(())
}
