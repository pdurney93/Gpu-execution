// SPDX-License-Identifier: AGPL-3.0-only
//! Direct dispatch for an ordered FP64 sum of contiguous chunks. Prove
//! the complete addressing scheme before writing any caller-owned memory.
use super::*;
use crate::checked::Binding;

impl Structured {
    pub(in crate::checked) fn partial_sum(
        &self,
        device: &Device,
        n: usize,
        bindings: &mut [Binding<'_>],
        constants: &[f64],
    ) -> Result<bool> {
        let (src, count, dst) = match bindings {
            [Binding::Input(src, 1, 1), Binding::Scalar(count), Binding::Update(dst, 1, 1)] => {
                (*src, Some(*count), dst)
            }
            [Binding::Input(src, 1, 1), Binding::Update(dst, 1, 1)] => (*src, None, dst),
            _ => return Ok(false),
        };
        let Some(chunk) = &self.chunk else {
            return Ok(false);
        };
        if n > i32::MAX as usize / 256 || !chunk.plain_sum(constants, count.is_some()) {
            return Ok(false);
        }
        let (Some(src), Some(dst)) = (src.device_input(), dst.device_output()) else {
            return Ok(false);
        };
        let count = count.unwrap_or(src.len() as f64);
        let len = count as usize;
        if count != len as f64 || len > src.len() || n != len.div_ceil(256) || n > dst.len() {
            return Ok(false);
        }
        src.check(device, len, false, "partial sum input")?;
        dst.check(device, n, false, "partial sum output")?;
        src.dimensions(1, &[])?;
        dst.dimensions(1, &[])?;
        let gpu = device.accelerator().ok_or("expected an accelerator")?;
        // Bounds and disjoint writes are known. There is no speculative
        // branch, completion readback or write to the unused output tail.
        dst.invalidate();
        #[cfg(feature = "vulkan")]
        super::replay::batch::observe_sum(device, n, len, src, dst);
        launch(
            &gpu.client,
            crate::accelerator::count(extent(&gpu.client, n)),
            src.arg(),
            dst.arg(),
            len as u32,
        );
        device.submitted();
        Ok(true)
    }
}

// A consecutive read for each lane, followed by eight ordered left
// folds. The XOR permutes low column bits within each row so all eight
// readers use distinct banks. The input range proof also bounds first
// and the padded end of the two-dimensional workgroup grid.
fn cooperative(client: &Client, n: usize) -> bool {
    let hw = &client.properties().hardware;
    n >= 8
        && hw.max_shared_memory_size >= 16384
        && hw.max_units_per_cube >= 256
        && hw.max_cube_dim.0 >= 256
}

// Indirect counts are expressed in logical groups of LANES. The
// ordinary launch and recorded graph must choose identical geometry.
pub(super) fn extent(client: &Client, n: usize) -> usize {
    if cooperative(client, n) {
        n.div_ceil(8) * crate::LANES as usize
    } else {
        n
    }
}

pub(super) fn launch(client: &Client, count: CubeCount, src: BufferArg, dst: BufferArg, len: u32) {
    if cooperative(client, len.div_ceil(256) as usize) {
        rows::launch(client, count, CubeDim::new_1d(256), src, dst, len);
    } else {
        sum::launch(client, count, CubeDim::new_1d(crate::LANES), src, dst, len);
    }
}

#[cube(launch)]
fn rows(src: &[f64], dst: &mut [f64], count: u32) {
    let lane = UNIT_POS as usize;
    let start = CUBE_POS * 2048usize;
    let mut terms: Shared<[f64]> = Shared::new_slice(2048usize);
    #[unroll]
    for row in 0usize..8usize {
        let offset = row * 256usize;
        let index = start + offset + lane;
        if index < count as usize {
            terms[offset + (lane ^ row)] = src[index];
        }
    }
    sync_cube();
    let first = start + lane * 256usize;
    if lane < 8usize && first < count as usize {
        let size = (count as usize - first).min(256usize);
        let mut total = 0.0f64;
        for j in 0..size {
            total += terms[lane * 256usize + (lane ^ j)];
        }
        dst[first / 256usize] = total;
    }
}

#[cube(launch)]
fn sum(src: &[f64], dst: &mut [f64], count: u32) {
    let lane = ABSOLUTE_POS;
    let first = lane * 256usize;
    if first < count as usize {
        let mut total = 0.0f64;
        let last = (first + 256usize).min(count as usize);
        for j in first..last {
            total += src[j];
        }
        dst[lane] = total;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::Program;

    fn code() -> Vec<Inst> {
        vec![
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [I_MUL, 2, 0, 1],
            [LITERAL, 4, 1, 0],
            [LOAD, 6, 1, 4],
            [I_ADD, 3, 2, 1],
            [MIN, 3, 3, 6],
            [LITERAL, 5, 2, 0],
            [LITERAL, 6, 1, 0],
            [GT, 7, 5, 4],
            [BRANCH_ZERO, 13, 7, 0],
            [LT, 8, 2, 3],
            [JUMP, 14, 0, 0],
            [GT, 8, 2, 3],
            [BRANCH_ZERO, 22, 8, 0],
            [MOV, 8, 2, 0],
            [BOUNDS, 8, 0, 0],
            [LOAD, 9, 0, 8],
            [ADD, 10, 6, 9],
            [MOV, 6, 10, 0],
            [I_ADD, 2, 2, 5],
            [JUMP, 10, 0, 0],
            [STORE, 6, 2, 0],
            [END, 0, 0, 0],
        ]
    }

    #[test]
    fn prove_only_ordered_contiguous_sums() {
        let mut ops = code();
        let proven = |ops: &[Inst], width: f64| {
            Structured::new(ops.as_flattened(), 11)
                .and_then(|s| s.chunk)
                .is_some_and(|c| c.plain_sum(&[width, 0., 1.], true))
        };
        assert!(proven(&ops, 256.));
        assert!(!proven(&ops, 128.));
        ops[22][3] = 4;
        assert!(!proven(&ops, 256.));
    }

    fn array_count_code() -> Vec<Inst> {
        let mut ops = code();
        ops[4] = [SIZE, 6, 0, 0];
        ops[22][2] = 1;
        ops
    }

    #[test]
    fn shape_bound_must_read_input_and_write_distinct_output() {
        let mut ops = array_count_code();
        let values = [256., 0., 1.];
        let chunk = Structured::compile(ops.as_flattened(), 11, &values)
            .unwrap()
            .chunk
            .unwrap();
        assert!(chunk.plain_sum(&values, false));
        assert!(!chunk.plain_sum(&values, true));
        ops[4][2] = 1;
        let bad = Structured::compile(ops.as_flattened(), 11, &values)
            .unwrap()
            .chunk
            .unwrap();
        assert!(!bad.plain_sum(&values, false));
    }

    #[test]
    fn folded_lane_guard_preserves_the_sum_proof() {
        let mut ops = code();
        // A single logical lane stores if tid % 1 == 0 at tid / 1.
        ops.splice(
            22..23,
            [
                [LITERAL, 7, 2, 0],
                [I_MOD, 8, 0, 7],
                [LITERAL, 9, 1, 0],
                [EQ, 10, 8, 9],
                [BRANCH_ZERO, 30, 10, 0],
                [I_DIV, 8, 0, 7],
                [STORE, 6, 2, 8],
                [JUMP, 30, 0, 0],
            ],
        );
        let values = [256., 0., 1.];
        let plan = Structured::compile(ops.as_flattened(), 11, &values).unwrap();
        assert!(plan.chunk.unwrap().plain_sum(&values, true));
        ops[22][2] = 0;
        let changed = Structured::compile(ops.as_flattened(), 11, &values).unwrap();
        assert!(!changed.chunk.unwrap().plain_sum(&values, true));
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn coalesced_chunks_keep_order_and_mask_both_tails() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").expect("device").parse()?)?;
        let kernel = Program::owned(
            11,
            array_count_code().as_flattened().to_vec(),
            vec![256., 0., 1.],
        );
        for len in [1793, 2048, 2049, 3889, 65539] {
            let values: Vec<_> = [1.0e18, 1., -1.0e18, 3., -0.34, 0.7, 0.41]
                .into_iter()
                .cycle()
                .take(len)
                .collect();
            let mut expected = vec![0.0; len.div_ceil(256) + 1];
            let n = expected.len() - 1;
            expected[n] = 77.;
            for (index, value) in values.iter().enumerate() {
                expected[index / 256] += value;
            }
            let input = device.upload(&values)?;
            let mut output = device.upload(&vec![77.; n + 1])?;
            let before = device.stats();
            kernel.execute(
                &device,
                n,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Update(&mut output, 1, 1),
                ],
            )?;
            let after = device.stats();
            assert_eq!(after.dispatches, before.dispatches + 1);
            assert_eq!(after.synchronizations, before.synchronizations);
            assert_eq!(output.read()?, expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn ordered_sum_no_readback_and_invalid_count() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").expect("device").parse()?)?;
        let kernel = Program::owned(11, code().as_flattened().to_vec(), vec![256., 0., 1.]);
        let input = device.upload(&vec![2.; 513])?;
        let mut out = device.upload(&[9.; 4])?;
        let apply = |len, dst: &mut Buffer<f64>| {
            kernel.execute(
                &device,
                3,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Scalar(len),
                    Binding::Update(dst, 1, 1),
                ],
            )
        };
        let before = device.stats();
        apply(513., &mut out)?;
        assert_eq!(device.stats().synchronizations, before.synchronizations);
        assert_eq!(out.read()?, [512., 512., 2., 9.]);
        assert!(apply(514., &mut out).is_err());
        assert_eq!(out.read()?, [512., 512., 2., 9.]);
        let values: Vec<f64> = [1e18, 1., -1e18, 3.]
            .into_iter()
            .cycle()
            .take(271)
            .collect();
        let terms = device.upload(&values)?;
        for tail in 1..=15 {
            let len = 256 + tail;
            kernel.execute(
                &device,
                2,
                &mut [
                    Binding::Input(&terms, 1, 1),
                    Binding::Scalar(len as f64),
                    Binding::Update(&mut out, 1, 1),
                ],
            )?;
            let mut expected = [0., 0., 2., 9.];
            for (index, value) in values[..len].iter().enumerate() {
                expected[index / 256] += value;
            }
            assert_eq!(out.read()?, expected);
        }
        Ok(())
    }
}
