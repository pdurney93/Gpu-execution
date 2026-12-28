// SPDX-License-Identifier: AGPL-3.0-only
//! Fuse one checked 256-lane FP64 tile sum into the producing shader.
//! Each group must target its own cell. Any missing or misplaced contribution
//! discards the trial so the ordinary packet machinery can handle the layout.
use super::*;

#[cube(launch)]
pub(super) fn execute(
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    source0: &[f64],
    source1: &[f64],
    source2: &[f64],
    source3: &[f64],
    #[comptime] slots: [usize; 4],
    #[comptime] plan: Structured,
    #[comptime] base: usize,
) {
    let lane = ABSOLUTE_POS;
    let local = UNIT_POS as usize;
    let mut r = Array::<f64>::new(comptime!(plan.slots + 2));
    #[unroll]
    for i in 0..comptime!(plan.slots + 1) {
        r[i] = 0.0f64;
    }
    r[comptime!(plan.slots + 1)] = -1.0f64;
    let mut fuel = Array::<u32>::new(1usize);
    // All lanes must contribute in the first interpreter quantum.
    fuel[0usize] = execution_ir::QUANTUM;
    if lane < count as usize {
        let result = region(
            &mut r,
            &mut fuel,
            bind,
            input,
            staged,
            tags,
            partials,
            report,
            count,
            lane as i32 + 1i32,
            1i32,
            source0,
            source1,
            source2,
            source3,
            slots,
            comptime!(plan.body.sections.to_vec()),
        );
        if result != comptime!(plan.finish) || r[comptime!(plan.slots + 1)] != CUBE_POS as f64 {
            report[0].fetch_max(result.abs().max(1i32));
        }
        report[1usize + (lane & (report.len() - 2usize))].fetch_add(1i32);
    }
    let total = reduce(r[comptime!(plan.slots)], count);
    if local == 0usize {
        let offset = bind[base + 2usize] as usize + CUBE_POS;
        let error = checked_store(tags, offset, lane as i32 + 1i32, 0u32, total, staged);
        if error != 0i32 {
            report[0].fetch_max(error);
        }
    }
}

#[cube]
pub(super) fn reduce(value: f64, count: u32) -> f64 {
    let local = UNIT_POS as usize;
    let mut terms: Shared<[f64]> = Shared::new_slice(264usize);
    // Pad each row by one element so the eight simultaneous reads in
    // a column use different banks. The padding holds each row's sum.
    terms[local + local / 32usize] = value;
    sync_cube();
    // Match the packet tree: eight left folds, then one fold of the
    // partials. Only a short final tile needs a bound on every term.
    let valid = (count as usize - CUBE_POS * 256usize).min(256usize);
    if local < 8usize {
        let start = local * 33usize;
        let mut value = terms[start];
        if valid == 256usize {
            #[unroll]
            for j in 1usize..32usize {
                value += terms[start + j];
            }
        } else {
            for j in 1usize..32usize {
                if local * 32usize + j < valid {
                    value += terms[start + j];
                }
            }
        }
        terms[start + 32usize] = value;
    }
    sync_cube();
    let mut total = 0.0f64;
    if local == 0usize {
        total = terms[32usize];
        #[unroll]
        for j in 1usize..8usize {
            if j * 32usize < valid {
                total += terms[j * 33usize + 32usize];
            }
        }
    }
    0.0f64 + total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::{take_compiled_path, take_device_retry, Binding, CompiledPath, Program};

    #[test]
    fn require_one_isolated_sum() {
        for extra in [[TILE_SUM, 0, 0, 1], [LOAD, 0, 0, 1], [STORE, 0, 0, 1]] {
            let code = [[TILE_SUM, 0, 0, 1], extra, [END, 0, 0, 0]];
            assert!(Structured::new(code.as_flattened(), 2).is_none());
        }
        let code = [[TILE_SUM, 0, 0, 1], [JUMP, 0, 0, 0], [END, 0, 0, 0]];
        assert!(Structured::new(code.as_flattened(), 2).is_none());
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn tile_order_retry_and_rollback() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").expect("device").parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [LOAD, 3, 1, 2],
            [I_DIV, 4, 0, 3],
            [TILE_SUM, 1, 2, 4],
            [END, 0, 0, 0],
        ];
        let plan = Program::owned(5, code.as_flattened().to_vec(), vec![0.]);
        let baseline = Program::new(5, code.as_flattened(), &[0.]).with_structured_shader(false);
        let values: Vec<f64> = (0..512)
            .map(|i| match i % 64 {
                0 => 1e18,
                32 => -1e18,
                _ => (i % 7) as f64,
            })
            .collect();
        let input = device.upload(&values)?;
        for (n, width) in [
            (512, 256.),
            (257, 256.),
            (511, 256.),
            (33, 256.),
            (512, 512.),
            (512, 128.),
        ] {
            let apply = |kernel: &Program<'_>, out: &mut Buffer<f64>| {
                kernel.execute(
                    &device,
                    n,
                    &mut [
                        Binding::Input(&input, 1, 1),
                        Binding::Scalar(width),
                        Binding::Update(out, 1, 1),
                    ],
                )
            };
            let mut expected = device.upload(&[17., 19.])?;
            let original = apply(&baseline, &mut expected);
            let mut result = device.upload(&[17., 19.])?;
            take_compiled_path();
            let trial = apply(&plan, &mut result);
            assert_eq!(original, trial);
            assert_eq!(result.read()?, expected.read()?);
            assert_eq!(take_device_retry().is_some(), width != 256.);
            if width == 256. {
                trial?;
                assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
            } else if width == 128. {
                assert!(trial.is_err());
                assert_eq!(result.read()?, [17., 19.]);
            }
        }
        Ok(())
    }
}
