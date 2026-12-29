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
        let [Binding::Input(src, 1, 1), Binding::Scalar(count), Binding::Update(dst, 1, 1)] =
            bindings
        else {
            return Ok(false);
        };
        let Some(chunk) = &self.chunk else {
            return Ok(false);
        };
        if n > i32::MAX as usize / 256 || !chunk.plain_sum(constants) {
            return Ok(false);
        }
        let (Some(src), Some(dst)) = (src.device_input(), dst.device_output()) else {
            return Ok(false);
        };
        let len = *count as usize;
        if *count != len as f64 || len > src.len() || n != len.div_ceil(256) || n > dst.len() {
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
        sum::launch(
            &gpu.client,
            crate::accelerator::count(n),
            CubeDim::new_1d(crate::LANES),
            src.arg(),
            dst.arg(),
            len as u32,
        );
        device.submitted();
        Ok(true)
    }
}

#[cube(launch)]
pub(super) fn sum(src: &[f64], dst: &mut [f64], count: u32) {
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
                .is_some_and(|c| c.plain_sum(&[width, 0., 1.]))
        };
        assert!(proven(&ops, 256.));
        assert!(!proven(&ops, 128.));
        ops[22][3] = 4;
        assert!(!proven(&ops, 256.));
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
        assert!(plan.chunk.unwrap().plain_sum(&values));
        ops[22][2] = 0;
        let changed = Structured::compile(ops.as_flattened(), 11, &values).unwrap();
        assert!(!changed.chunk.unwrap().plain_sum(&values));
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
