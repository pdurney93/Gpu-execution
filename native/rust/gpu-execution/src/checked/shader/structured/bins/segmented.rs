// SPDX-License-Identifier: AGPL-3.0-only
//! Ordered masked reductions. An independent segment is one destination
//! in one logical packet window. Store only the first-level roots, never
//! a dense copy of the compacted FP64 values.
use super::*;

// At most 2048 consecutive occupancy words per segment. Keep zero-length
// runs: they carry the offsets across arbitrarily long gaps.
#[cube(launch)]
pub(super) fn prefix(masks: &[u32], ends: &mut [i32], runs: u32) {
    let lane = UNIT_POS as usize;
    let first = lane * 16usize;
    let base = CUBE_POS * runs as usize;
    let mut sums: Shared<[i32]> = Shared::new_slice(128usize);
    let mut blocks: Shared<[i32]> = Shared::new_slice(8usize);
    let mut cumulative = Array::<i32>::new(16usize);
    let mut value = 0i32;
    #[unroll]
    for j in 0usize..16usize {
        if first + j < runs as usize {
            value += masks[base + first + j].count_ones() as i32;
        }
        cumulative[j] = value;
    }
    sums[lane] = value;
    sync_cube();
    if lane < 8usize {
        let mut partial = 0i32;
        for j in 0usize..16usize {
            let pos = 16usize * lane + j;
            let item = sums[pos];
            sums[pos] = partial;
            partial += item;
        }
        blocks[lane] = partial;
    }
    sync_cube();
    let mut offset = sums[lane];
    for j in 0usize..lane / 16usize {
        offset += blocks[j];
    }
    #[unroll]
    for j in 0usize..16usize {
        if first + j < runs as usize {
            ends[base + first + j] = offset + cumulative[j];
        }
    }
}

// Every run holds at most 32 terms, so at most one compacted group
// begins here. Read through later runs if the group straddles a gap.
// The final short group starts with its first term, never a padded zero.
#[cube(launch)]
pub(super) fn roots(
    packet: &[f64],
    masks: &[u32],
    ends: &[i32],
    values: &mut [f64],
    n: u32,
    runs: u32,
    width: u32,
    bins: u32,
    #[comptime] mode: i32,
) {
    let i = ABSOLUTE_POS;
    if i < masks.len() {
        let mut mask = masks[i];
        let end = ends[i] as usize;
        let start = end - mask.count_ones() as usize;
        let ordinal = (start + 31usize) / 32usize;
        let first = ordinal * 32usize;
        if first < end {
            let row = i / runs as usize;
            let row_start = row * runs as usize;
            let last = row_start + runs as usize;
            let count = (ends[last - 1usize] as usize - first).min(32usize);
            let address = (1usize + row % bins as usize) * n as usize
                + (row / bins as usize) * width as usize;
            for _ in start..first {
                mask &= mask - 1u32;
            }
            let mut word = i;
            let mut total = 0.0f64;
            for j in 0usize..count {
                while mask == 0u32 && word + 1usize < last {
                    word += 1usize;
                    mask = masks[word];
                }
                let pos = (word - row_start) * 32usize + mask.trailing_zeros() as usize;
                let term = packet[address + pos];
                if j == 0usize {
                    total = term;
                } else {
                    total = combine(total, term, mode.runtime());
                }
                mask &= mask - 1u32;
            }
            values[row_start + ordinal] = total;
        }
    }
}

// Fold 2048 roots down to 64 then two then one. The last window can
// be short or empty, but no group crosses a logical window boundary.
#[cube(launch)]
pub(super) fn finish(ends: &[i32], values: &mut [f64], runs: u32, #[comptime] mode: i32) {
    let lane = UNIT_POS as usize;
    let start = CUBE_POS * runs as usize;
    let roots = (ends[start + runs as usize - 1usize] as usize + 31usize) / 32usize;
    let first = 32usize * lane;
    let mut partial: Shared<[f64]> = Shared::new_slice(64usize);
    if first < roots {
        let mut acc = values[start + first];
        for j in first + 1usize..(first + 32usize).min(roots) {
            acc = combine(acc, values[start + j], mode.runtime());
        }
        partial[lane] = acc;
    }
    sync_cube();
    let count = (roots + 31usize) / 32usize;
    if first < count {
        let mut acc = partial[first];
        for j in first + 1usize..(first + 32usize).min(count) {
            acc = combine(acc, partial[j], mode.runtime());
        }
        partial[first] = acc;
    }
    sync_cube();
    if lane == 0usize && roots > 0usize {
        let mut result = partial[0usize];
        if count > 32usize {
            result = combine(result, partial[32usize], mode.runtime());
        }
        values[start] = result;
    }
}
