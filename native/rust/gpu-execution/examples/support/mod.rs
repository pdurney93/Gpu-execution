// SPDX-License-Identifier: AGPL-3.0-only
use std::io::Read;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn indices(reader: &mut impl Read, n: usize) -> Result<Vec<i32>> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut b = [0; 4];
        reader.read_exact(&mut b)?;
        v.push(i32::from_le_bytes(b));
    }
    Ok(v)
}
pub fn field(reader: &mut impl Read, n: usize) -> Result<Vec<f64>> {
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
