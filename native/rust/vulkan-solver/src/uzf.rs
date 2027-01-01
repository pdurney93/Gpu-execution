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
    stride: usize,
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
    let mut next = base + 1 + 4 * n + n * (cap as usize + 3);
    // Older DWVK000K clients included an additional per-step ET
    // backup in every wave row. Its size is unambiguous from the
    // validated offset of the first triangular response.
    if stride > 0 {
        if cap as usize + 3 != stride {
            return Err("incompatible resident wave capacity".into());
        }
        next -= n * stride;
    } else if et > 0. && table[base + 1][2] != next as f64 {
        next += n * (cap as usize + 3);
    }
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

/// Derive all shader addresses from the validated first-period counts.
/// Slots zero and n+1 are part of the portable wave representation.
pub fn bind_seed(table: &mut [f64], base: usize, soils: usize, live: usize) -> Result<()> {
    let mut offset = 0;
    for i in 0..soils {
        let pos = 10 * (base + 1 + 4 * i);
        table[pos + 28] = offset as f64;
        offset += 4 * (table[pos + 21] as usize + 2);
    }
    if offset != live {
        return Err("live UZF seed length disagrees with counts".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate;

    fn column(legacy: bool) -> Vec<[f64; 10]> {
        // Two vertically connected soils, one packed downstream derivative.
        let stride = if legacy { 22 } else { 11 };
        let matrix = 10 + 2 * stride;
        let mut slots = vec![[0.; 10]; matrix + 1];
        slots[1] = [2., 8., 2., 1., 1e-6, 1e-9, 0., 0., 0., 1.];
        for (i, pos) in [2, 6].into_iter().enumerate() {
            let land = if i == 0 { 1. } else { 0. };
            slots[pos] = [
                i as f64,
                land * 2.,
                (matrix + i) as f64,
                land,
                10.,
                12.,
                0.,
                0.25,
                0.2,
                1.,
            ];
            slots[pos + 1][..4].copy_from_slice(&[0.1, 0.3, 4., 1.]);
            slots[pos + 2][1] = 1.;
        }
        slots
    }

    #[test]
    fn accepts_both_uptake_layouts_and_checks_each_response_address() {
        for legacy in [true, false] {
            let mut table = column(legacy);
            validate(&table, 2, true, 1, 2, 0).unwrap();
            table[6][2] -= 1.;
            assert!(validate(&table, 2, true, 1, 2, 0).is_err());
        }
    }

    #[test]
    fn rejects_inconsistent_chain_and_wave_counts() {
        for (position, field, value) in [(6, 1, 2.), (8, 1, 9.), (6, 9, 0.), (2, 0, 2.)] {
            let mut table = column(false);
            table[position][field] = value;
            assert!(validate(&table, 2, true, 1, 2, 0).is_err());
        }
    }
}
