// SPDX-License-Identifier: AGPL-3.0-only
//! Replay a verified FP64ELL1 operator with and without a fused product.
//! Input contains a topology, coefficients, vectors and full reference
//! outputs. All I/O, uploads, allocation and verification are outside timing.
use gpu_execution::{reduction::TiledDot, Device, PackedStencil};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{BufReader, Read},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn indices(reader: &mut impl Read, n: usize) -> Result<Vec<i32>> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut b = [0; 4];
        reader.read_exact(&mut b)?;
        v.push(i32::from_le_bytes(b));
    }
    Ok(v)
}
fn field(reader: &mut impl Read, n: usize) -> Result<Vec<f64>> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut b = [0; 8];
        reader.read_exact(&mut b)?;
        let value = f64::from_le_bytes(b);
        if !value.is_finite() {
            return Err("invalid numerical input".into());
        }
        v.push(value);
    }
    Ok(v)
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
    let sizes = indices(&mut input, 2)?;
    if &magic != b"FP64ELL1"
        || !(1..=16_777_216).contains(&sizes[0])
        || !(1..=16).contains(&sizes[1])
    {
        return Err("invalid stencil dimensions or version".into());
    }
    let n = sizes[0] as usize;
    let width = sizes[1] as usize;
    let bytes = 24 + n * (4 * (1 + width) + 8 * (5 + width));
    if input.get_ref().metadata()?.len() != bytes as u64 {
        return Err("incorrect payload length".into());
    }
    let op = PackedStencil::new(
        &d,
        &indices(&mut input, n)?,
        &indices(&mut input, width * n)?,
    )?;
    let c = d.upload(&field(&mut input, (width + 2) * n)?)?;
    let x = d.upload(&field(&mut input, n)?)?;
    let v = d.upload(&field(&mut input, n)?)?;
    let expected = field(&mut input, n)?;
    let product = field(&mut input, 1)?[0];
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
