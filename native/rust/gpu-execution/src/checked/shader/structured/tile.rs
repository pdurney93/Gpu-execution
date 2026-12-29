// SPDX-License-Identifier: AGPL-3.0-only
//! Fuse one checked 256-lane FP64 tile sum into the producing shader.
//! Each group must target its own cell. Any missing or misplaced contribution
//! discards the trial so the ordinary packet machinery can handle the layout.
use super::*;

// Use the same flattened two-dimensional geometry as graph replay.
// Rounding up a rectangular dispatch can introduce empty trailing groups.
pub(super) fn groups(n: usize) -> CubeCount {
    crate::accelerator::count(n.div_ceil(256) * crate::LANES as usize)
}

#[cube(launch)]
pub(super) fn execute(
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    capacity: u32,
    negative_zero: f64,
    direct: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    #[comptime] slots: Vec<Source>,
    #[comptime] plan: Structured,
    #[comptime] base: usize,
) {
    let lane = ABSOLUTE_POS;
    let local = UNIT_POS as usize;
    let mut r = Array::<f64>::new(comptime!(plan.slots + 3));
    r[comptime!(plan.slots + 2)] = negative_zero;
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
            direct,
            indices,
            comptime!(slots.clone()),
            comptime!(plan.body.sections.to_vec()),
        );
        if result != comptime!(plan.finish) || r[comptime!(plan.slots + 1)] != CUBE_POS as f64 {
            report[0].fetch_max(result.abs().max(1i32));
        }
        report[1usize + (lane & (report.len() - 2usize))].fetch_add(1i32);
    }
    let total = reduce(r[comptime!(plan.slots)], count, capacity);
    if local == 0usize && lane < count as usize {
        let offset = bind[base + 2usize] as usize + CUBE_POS;
        let error = checked_store(tags, offset, lane as i32 + 1i32, 0u32, total, staged);
        if error != 0i32 {
            report[0].fetch_max(error);
        }
    }
}

#[cube]
pub(super) fn reduce(value: f64, count: u32, capacity: u32) -> f64 {
    let local = UNIT_POS as usize;
    let mut terms: Shared<[f64]> = Shared::new_slice(264usize);
    // Pad each row by one element so the eight simultaneous reads in
    // a column use different banks. The padding holds each row's sum.
    terms[local + local / 32usize] = value;
    sync_cube();
    // Match the packet tree: eight left folds, then one fold of the
    // partials. Only a short final tile needs a bound on every term.
    let first = CUBE_POS * 256usize;
    let valid = (count as usize - first.min(count as usize)).min(256usize);
    let split = capacity as usize - first % capacity as usize;
    let mut total = 0.0f64;
    if split < valid {
        // Only boundary tiles take this path. The interpreter restarts
        // the 32-way tree at each packet window, then adds its root to
        // the staged destination. A tiny final packet folds into it
        // directly. In particular, do not combine the two sides first.
        if local == 0usize {
            for segment in 0usize..2usize {
                let mut begin = 0usize;
                let mut end = split;
                if segment == 1usize {
                    begin = split;
                    end = valid;
                }
                if segment == 1usize && count as usize - first - split <= 32usize {
                    for k in begin..end {
                        total += terms[k + k / 32usize];
                    }
                } else {
                    let mut root = 0.0f64;
                    let mut pos = begin;
                    while pos < end {
                        let mut part = terms[pos + pos / 32usize];
                        for k in pos + 1usize..(pos + 32usize).min(end) {
                            part += terms[k + k / 32usize];
                        }
                        if pos == begin {
                            root = part;
                        } else {
                            root += part;
                        }
                        pos += 32usize;
                    }
                    total += root;
                }
            }
        }
    } else if local < 8usize {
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
    if local == 0usize && split >= valid {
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
        // A retained window of 529 lanes crosses the third tile at
        // offset 17. Moving the boundary by even one term changes the
        // cancellation. Exercise tiny tails, a full tree and replay.
        let window = 7900;
        assert_eq!(packet_window(window), 529);
        let split = Program::new(5, code.as_flattened(), &[0.])
            .with_window_registers(window)
            .with_structured_shader(true);
        let reference = Program::new(5, code.as_flattened(), &[0.])
            .with_window_registers(window)
            .with_structured_shader(false);
        for n in [546usize, 561, 562, 2197] {
            let initial = vec![19.; n.div_ceil(256)];
            for unit in [1., 2.] {
                let mut values = vec![unit; n];
                for boundary in (529..n).step_by(529) {
                    values[boundary - 1] = 1e18;
                    values[boundary] = -1e18;
                }
                let input = device.upload(&values)?;
                let apply = |kernel: &Program<'_>, out: &mut Buffer<f64>, extent| {
                    kernel.execute(
                        &device,
                        extent,
                        &mut [
                            Binding::Input(&input, 1, 1),
                            Binding::Scalar(256.),
                            Binding::Update(out, 1, 1),
                        ],
                    )
                };
                let mut expected = device.upload(&initial)?;
                let mut result = device.upload(&initial)?;
                apply(&reference, &mut expected, n)?;
                let before = device.stats();
                apply(&split, &mut result, n)?;
                assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
                if unit == 2. {
                    assert_eq!(before.synchronizations, device.stats().synchronizations);
                }
                assert_eq!(result.read()?, expected.read()?, "n={n}");
                if n == 2197 {
                    let mut untouched = device.upload(&initial)?;
                    assert!(apply(&split, &mut untouched, n + 1).is_err());
                    assert_eq!(untouched.read()?, initial);
                    take_device_retry();
                }
            }
        }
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

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn tile_product_rounds_before_subtraction() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").expect("device").parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LOAD, 2, 1, 0],
            [LOAD, 3, 2, 0],
            [MUL, 1, 1, 2],
            [SUB, 3, 3, 1],
            [LITERAL, 4, 0, 0],
            [I_DIV, 4, 0, 4],
            [TILE_SUM, 3, 3, 4],
            [END, 0, 0, 0],
        ];
        let a = device.upload(&[1. + f64::EPSILON; 773])?;
        let b = device.upload(&[1. - f64::EPSILON; 773])?;
        let c = device.upload(&[1.; 773])?;
        let mut out = device.upload(&[7.; 4])?;
        let kernel = Program::new(5, code.as_flattened(), &[256.])
            .with_window_registers(7900)
            .with_structured_shader(true);
        for _ in 0..2 {
            kernel.execute(
                &device,
                773,
                &mut [
                    Binding::Input(&a, 1, 1),
                    Binding::Input(&b, 1, 1),
                    Binding::Input(&c, 1, 1),
                    Binding::Update(&mut out, 1, 1),
                ],
            )?;
            assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
            assert_eq!(out.read()?, [0.; 4]);
        }
        Ok(())
    }
}
