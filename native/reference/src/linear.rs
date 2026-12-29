// SPDX-License-Identifier: AGPL-3.0-only
use rayon::prelude::*;
const BLOCK: usize = 32768;

fn dot_part(a: &[f64], b: &[f64]) -> f64 {
    let mut t = [0.; 4];
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        for j in 0..4 {
            t[j] += x[j] * y[j];
        }
    }
    let i = a.len() / 4 * 4;
    t.iter().sum::<f64>() + a[i..].iter().zip(&b[i..]).map(|(x, y)| x * y).sum::<f64>()
}
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Fixed blocks and a fixed reduction order across thread counts.
    if a.len() >= BLOCK * 2 && rayon::current_num_threads() > 1 {
        a.par_chunks(BLOCK)
            .zip(b.par_chunks(BLOCK))
            .map(|(x, y)| dot_part(x, y))
            .collect::<Vec<_>>()
            .into_iter()
            .sum()
    } else {
        a.chunks(BLOCK)
            .zip(b.chunks(BLOCK))
            .map(|(x, y)| dot_part(x, y))
            .sum()
    }
}
