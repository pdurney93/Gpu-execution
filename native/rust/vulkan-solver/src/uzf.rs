// SPDX-License-Identifier: AGPL-3.0-only
//! DWVK000K. A soil block follows the routing graph. Four slots per
//! soil, bounded wave storage, then packed lower triangular responses.
use crate::Result;

pub fn validate(
    table: &[[f64; 10]],
    rows: usize,
    transient: bool,
    base: usize,
    n: usize,
) -> Result<()> {
    if n == 0 || base + 1 + 4 * n > table.len() {
        return Err("invalid soil count".into());
    }
    let [count, cap, trail, dt, de, fe, steady, reset, seep, gw] = table[base];
    let et = table[base + 1][9];
    if count != n as f64
        || !(2. ..=1000000.).contains(&cap)
        || cap.fract() != 0.
        || !(1. ..=40000.).contains(&trail)
        || trail.fract() != 0.
        || dt <= 0.
        || de < 0.
        || fe < 0.
        || steady != u8::from(!transient) as f64
        || ![0., 1.].contains(&reset)
        || ![0., 1.].contains(&seep)
        || ![0., 1., 2.].contains(&gw)
        || ![0., 1., 2.].contains(&et)
    {
        return Err("invalid UZF controls".into());
    }
    let mut next = base + 1 + 4 * n + n * (cap as usize + 3) * (1 + usize::from(et > 0.));
    let mut end = 0;
    for i in 0..n {
        let pos = base + 1 + 4 * i;
        let [row, last, ptr, land, area, top, bottom, depress, _, mode] = table[pos];
        let [res, sat, exponent, k, ..] = table[pos + 1];
        let waves = table[pos + 2][1];
        if end == i {
            if last.fract() != 0. || last <= i as f64 || last > n as f64 {
                return Err("invalid vertical chain".into());
            }
            end = last as usize;
        } else if last != 0. || land != 0. {
            return Err("overlapping vertical chains".into());
        }
        if ptr != next as f64
            || row < -1.
            || row >= rows as f64
            || row.fract() != 0.
            || ![0., 1.].contains(&land)
            || mode != et
            || area <= 0.
            || top <= bottom
            || (land != 0. && depress <= 0.)
            || sat <= res
            || exponent <= 0.
            || k <= 0.
            || waves.fract() != 0.
            || waves < 1.
            || waves > cap
        {
            return Err("invalid UZF row, wave history or soil geometry".into());
        }
        next += (end - i - 1).div_ceil(5);
    }
    if next != table.len() {
        return Err("invalid UZF history length".into());
    }
    Ok(())
}
