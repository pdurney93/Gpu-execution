// SPDX-License-Identifier: AGPL-3.0-only
//! Replay a verified FP64ELL1 operator with and without a fused product.
//! Input contains a topology, coefficients, vectors and full reference
//! outputs. All I/O, uploads, allocation and verification are outside timing.
use gpu_execution::{reduction::TiledDot, Device, PackedStencil};
use serde_json::json;
use std::{env, fs::File, time::Instant};

mod support;
use support::Result;
#[path = "support/stencil.rs"]
mod stencil;

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let d = Device::open(args.next().ok_or("expected device")?.parse()?)?;
    let input = File::open(args.next().ok_or("expected fixture")?)?;
    let repeat: usize = args.next().ok_or("expected repetition count")?.parse()?;
    if repeat == 0 || args.next().is_some() {
        return Err("expected device, fixture, positive count".into());
    }
    let stencil::Stencil {
        width,
        order,
        links,
        fields,
        x,
        v,
        expected,
        product,
    } = stencil::read(input)?;
    let n = order.len();
    let op = PackedStencil::new(&d, &order, &links)?;
    let c = d.from_vec(fields)?;
    let x = d.from_vec(x)?;
    let v = d.from_vec(v)?;
    let mut w = d.empty(n)?;
    let mut result = d.empty(1)?;
    let mut dot = TiledDot::new(&d, n)?;
    let mut samples = Vec::new();
    for round in 0..=repeat {
        for position in 0..2 {
            let fused = (round + position) % 2 == 0;
            d.synchronize()?;
            let before = d.stats();
            let start = Instant::now();
            if fused {
                op.apply_dot(&c, &x, &mut w, &v, &mut dot, &mut result)?;
            } else {
                op.apply(&c, &x, &mut w)?;
                dot.dot(&w, &v, &mut result)?;
            }
            let submit = start.elapsed().as_nanos();
            d.synchronize()?;
            let elapsed = start.elapsed().as_nanos();
            let after = d.stats();
            let values = w.read()?;
            for (i, (&a, &b)) in expected.iter().zip(&values).enumerate() {
                if a.to_bits() != b.to_bits() {
                    return Err(format!("row {i} expected {a} got {b}").into());
                }
            }
            let actual = result.read()?[0];
            if actual.to_bits() != product.to_bits() {
                return Err(format!("dot expected {product} got {actual}").into());
            }
            samples.push(json!({"round":round,"position":position,"fused":fused,
                 "submit_ns":submit,"wall_ns":elapsed,"dispatches":after.dispatches-before.dispatches,
                 "allocations":after.allocations-before.allocations,"downloads":after.d2h_count-before.d2h_count}));
        }
    }
    println!(
        "{}",
        json!({"adapter":d.adapter(),"n":n,"width":width,"samples":samples,
        "product":product,"bitwise":true,"peak_bytes":d.stats().peak_bytes,"shuffle":dot.uses_shuffle()})
    );
    Ok(())
}
