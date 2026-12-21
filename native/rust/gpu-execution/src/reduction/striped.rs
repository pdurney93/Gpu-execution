// SPDX-License-Identifier: AGPL-3.0-only
//! Partial row dot products for blocked Krylov projections. Interleave
//! independent sums so both reads are contiguous. Each individual sum
//! still visits columns lane, lane + stride, ... in that exact order.

/// Validate the original grid-stride loop before CPU or device
/// execution. Unequal launch width and stride are legal. There may
/// be skipped columns, so use the final *reachable* address.
#[doc(hidden)]
pub fn check_striped_dots(
    lengths: [usize; 3],
    shape: [usize; 2],
    pitches: [i32; 2],
    count: i32,
    stride: i32,
) -> crate::Result<()> {
    let [matrix, vector, partials] = lengths;
    let [rows, lanes] = shape;
    let [input_pitch, output_pitch] = pitches;
    if rows == 0 || lanes == 0 {
        return Ok(());
    }
    if output_pitch <= 0
        || (output_pitch as usize) < lanes
        || !covers(partials, rows, output_pitch as usize, lanes)
    {
        return Err("partial dot output does not cover the launch".into());
    }
    if count <= 0 {
        // The source initializes every sum but never reads either input.
        return Ok(());
    }
    if stride <= 0 {
        return Err("partial dot stride must be positive".into());
    }
    let step = stride as usize;
    let end = (count - 1) as usize;
    let last = end - end % step + (end % step).min(lanes - 1);
    if (last as i32).checked_add(stride).is_none() {
        return Err("partial dot cursor exceeds int32".into());
    }
    if input_pitch <= 0
        || (input_pitch as usize) <= last
        || vector <= last
        || !covers(matrix, rows, input_pitch as usize, last + 1)
    {
        return Err("partial dot input does not cover the loop".into());
    }
    Ok(())
}

/// Try the CPU loop interchange for a rectangular grid of independent
/// FP64 partial dots. Pitches are in elements. The fallback owns all
/// unsupported dimensions and layouts. On false no output has changed.
#[must_use]
pub fn try_striped_dots(
    matrix: &[f64],
    vector: &[f64],
    partials: &mut [f64],
    shape: [usize; 2],
    pitches: [i32; 2],
    count: i32,
    stride: i32,
) -> bool {
    let [rows, lanes] = shape;
    let [input_pitch, output_pitch] = pitches;
    // The original loop uses signed 32-bit address arithmetic, including
    // one final increment which may step past the last live column.
    if rows == 0
        || stride <= 0
        || lanes != stride as usize
        || count <= 0
        || count.checked_add(stride - 1).is_none()
        || input_pitch < count
        || output_pitch < stride
    {
        return false;
    }
    let n = count as usize;
    let (input_pitch, output_pitch) = (input_pitch as usize, output_pitch as usize);
    if n > vector.len()
        || !covers(matrix.len(), rows, input_pitch, n)
        || !covers(partials.len(), rows, output_pitch, lanes)
    {
        return false;
    }
    let vector = &vector[..n];
    for row in 0..rows {
        let x = &matrix[row * input_pitch..][..n];
        let sums = &mut partials[row * output_pitch..][..lanes];
        sums.fill(0.);
        for (a, b) in x.chunks(lanes).zip(vector.chunks(lanes)) {
            for ((sum, &left), &right) in sums.iter_mut().zip(a).zip(b) {
                *sum += left * right;
            }
        }
    }
    true
}

fn covers(len: usize, rows: usize, pitch: usize, live: usize) -> bool {
    let Some(last) = (rows - 1).checked_mul(pitch) else {
        return false;
    };
    matches!(last.checked_add(live), Some(end) if end <= len && end <= i32::MAX as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_dots_do_not_touch_the_destination() {
        let mut out = [57.; 8];
        for (rows, lanes, pitches, n, step) in [
            (2, 3, [5, 4], 4, 3), // last input row truncated
            (2, 3, [4, 6], 4, 3), // last output row truncated
            (2, 3, [3, 4], 4, 3), // overlapping input rows
            (2, 3, [4, 2], 4, 3), // overlapping output rows
            (2, 3, [4, 4], 4, 0),
            (usize::MAX, 3, [4, 4], 4, 3),
            (1, 3, [i32::MAX, 3], i32::MAX, 3),
        ] {
            assert!(!try_striped_dots(
                &[2.; 8],
                &[3.; 4],
                &mut out,
                [rows, lanes],
                pitches,
                n,
                step
            ));
            assert_eq!(out, [57.; 8]);
        }
    }
}
