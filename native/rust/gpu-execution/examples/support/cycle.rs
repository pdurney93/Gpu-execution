// SPDX-License-Identifier: AGPL-3.0-only
use crate::support::{field, indices, Result};
use gpu_execution::{Device, TwoColourCycle, TwoColourLevel};
use std::{
    fs::File,
    io::{BufReader, Read},
};
pub struct Cycle {
    pub plan: TwoColourCycle,
    pub b: Vec<f64>,
    pub expected: Vec<f64>,
    pub rows: Vec<usize>,
}

struct Input {
    red: usize,
    links: Vec<i32>,
    weights: Vec<f64>,
    diagonal: Vec<f64>,
    children: Vec<i32>,
    gain: f64,
}

pub fn read(d: &Device, file: File) -> Result<Cycle> {
    let mut input = BufReader::new(file);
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
    let b = field(&mut input, n)?;
    let expected = field(&mut input, n)?;
    if input.read(&mut [0; 1])? != 0 {
        return Err("unexpected trailing data".into());
    }
    let plan = TwoColourCycle::new(d, &levels, desc[1] as usize)?;
    Ok(Cycle {
        plan,
        b,
        expected,
        rows,
    })
}
