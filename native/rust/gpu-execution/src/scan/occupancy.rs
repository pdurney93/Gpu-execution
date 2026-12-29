// SPDX-License-Identifier: AGPL-3.0-only
//! Exclusive offsets for checked reduction packets. Only valid for bounded
//! nonnegative counts. All invocations participate in both barriers, even
//! for an incomplete tile. No subgroup width or floating point assumptions.
use crate::Buffer;
use cubecl::prelude::*;

const WIDTH: usize = 128;
const ITEMS: usize = 4;
const TILE: usize = WIDTH * ITEMS;

#[cube(launch)]
fn block(input: &[i32], output: &mut [i32], totals: &mut [i32]) {
    let mut partials: Shared<[i32]> = Shared::new_slice(128usize);
    let mut heads: Shared<[i32]> = Shared::new_slice(8usize);
    let mut prefix = Array::<i32>::new(4usize);
    let lane = UNIT_POS as usize;
    let first = ABSOLUTE_POS * 4usize;
    let mut sum = 0i32;
    #[unroll]
    for offset in 0usize..4usize {
        prefix[offset] = sum;
        if first + offset < input.len() {
            sum += input[first + offset];
        }
    }
    partials[lane] = sum;
    sync_cube();
    // Eight independent scans over disjoint contiguous ranges.
    if lane < 8usize {
        let mut total = 0i32;
        let start = lane * 16usize;
        for i in start..start + 16usize {
            let value = partials[i];
            partials[i] = total;
            total += value;
        }
        heads[lane] = total;
    }
    sync_cube();
    let mut base = 0i32;
    for j in 0usize..lane / 16usize {
        base += heads[j];
    }
    base += partials[lane];
    if lane == 127usize {
        totals[CUBE_POS] = base + sum;
    }
    #[unroll]
    for i in 0usize..4usize {
        if first + i < output.len() {
            output[first + i] = base + prefix[i];
        }
    }
}

#[cube(launch)]
fn adjust(starts: &[i32], output: &mut [i32]) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] += starts[i / 512usize];
    }
}

pub(super) fn scan(input: &Buffer<i32>, output: &mut Buffer<i32>) -> crate::Result<()> {
    let device = input.device();
    let gpu = device.accelerator().ok_or("expected an accelerator")?;
    let groups = input.len().div_ceil(TILE);
    let totals = device.scratch_empty(groups)?;
    output.invalidate();
    block::launch(
        &gpu.client,
        CubeCount::Static(groups as u32, 1, 1),
        CubeDim::new_1d(WIDTH as u32),
        input.arg(),
        output.arg(),
        totals.arg(),
    );
    device.submitted();
    if groups > 1 {
        let mut starts = device.scratch_empty(groups)?;
        scan(&totals, &mut starts)?;
        adjust::launch(
            &gpu.client,
            crate::accelerator::count(input.len()),
            CubeDim::new_1d(crate::LANES),
            starts.arg(),
            output.arg(),
        );
        device.submitted();
    }
    Ok(())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn partial_tiles_match_exclusive_prefixes() -> crate::Result<()> {
    let device = crate::Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
    for n in [1, 33, 511, 512, 513, 16385, 262145] {
        let mut input = Vec::new();
        let mut expected = Vec::new();
        let mut sum = 0i32;
        for i in 0..n {
            expected.push(sum);
            let count = if i % 7 == 0 { i % 257 } else { 0 };
            input.push(count);
            sum += count;
        }
        let source = device.upload(&input)?;
        let mut output = device.scratch(expected.len(), -1i32)?;
        scan(&source, &mut output)?;
        assert_eq!(output.read()?, expected);
    }
    Ok(())
}
