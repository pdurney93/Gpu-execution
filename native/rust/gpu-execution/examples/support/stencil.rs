// SPDX-License-Identifier: AGPL-3.0-only
use crate::support::{field, indices, Result};
use std::{
    fs::File,
    io::{BufReader, Read},
};

pub struct Stencil {
    pub width: usize,
    pub order: Vec<i32>,
    pub links: Vec<i32>,
    pub fields: Vec<f64>,
    pub x: Vec<f64>,
    pub v: Vec<f64>,
    pub expected: Vec<f64>,
    pub product: f64,
}

pub fn read(file: File) -> Result<Stencil> {
    let mut input = BufReader::new(file);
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
    let order = indices(&mut input, n)?;
    let links = indices(&mut input, width * n)?;
    let fields = field(&mut input, (width + 2) * n)?;
    let x = field(&mut input, n)?;
    let v = field(&mut input, n)?;
    let expected = field(&mut input, n)?;
    let product = field(&mut input, 1)?[0];
    Ok(Stencil {
        width,
        order,
        links,
        fields,
        x,
        v,
        expected,
        product,
    })
}
