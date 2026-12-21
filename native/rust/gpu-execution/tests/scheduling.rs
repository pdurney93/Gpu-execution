// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(all(feature = "vulkan", feature = "warp"))]
use gpu_execution::{kernel, tuning::Strategy, warp_source, Device, Result};

warp_source!(
    increment,
    r#"
@wp.kernel
def increment(x:wp.array(dtype=wp.float32)):
    i=wp.tid()
    x[i]+=wp.float32(0.25)
"#
);
warp_source!(
    plane,
    r#"
@wp.kernel
def plane(dst:wp.array2d(dtype=wp.int32)):
    r,c=wp.tid()
    if c==0:
        return
    dst[r,c]+=r*1000+c
"#
);
warp_source!(
    field_add,
    r#"
@wp.kernel
def field_add(dst:wp.array2d(dtype=wp.int32)):
    r,c=wp.tid()
    dst[r,c]+=r*1000+c+1
"#
);
#[kernel]
fn volume(z: usize, y: usize, x: usize, data: &mut [i32]) {
    let offset = (z * 11 + y) * 19 + x;
    data[offset] += (z * 10000 + y * 100 + x) as i32;
}
#[kernel]
fn skip(i: usize, data: &mut [i32]) {
    if i % 7 == 0 {
        return;
    }
    data[i] += 1;
}

fn volume_expected(i: usize) -> i32 {
    (i / (11 * 19) * 10000 + i / 19 % 11 * 100 + i % 19) as i32
}

#[test]
#[ignore = "requires an explicit Vulkan selector"]
fn generated_launches_change_geometry_without_dropping_or_repeating_items() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    let d = Device::open(target)?;
    for invalid in [
        Strategy::linear(0, 1),
        Strategy::linear(3, 1),
        Strategy::linear(64, 3),
        Strategy::tile(1024, 8, 4),
    ] {
        assert!(d.set_strategy(Some(invalid)).is_err());
    }
    let mut values = d.zeros(100003)?;
    for strategy in [
        Strategy::linear(64, 1),
        Strategy::linear(64, 2),
        Strategy::linear(32, 4),
    ] {
        d.set_strategy(Some(strategy))?;
        increment(&d, 100003, &mut values)?;
    }
    assert_eq!(values.read()?, vec![0.75; 100003]);
    let mut exits = d.zeros(101)?;
    skip(&d, 101, &mut exits)?;
    for (i, value) in exits.read()?.iter().enumerate() {
        assert_eq!(*value, i32::from(i % 7 != 0));
    }
    assert_eq!(d.adjusted_launches(), 3);
    d.set_strategy(Some(Strategy::tile(16, 8, 1)))?;
    let mut grid = d.zeros(37 * 23)?;
    grid.reshape_records(&[37, 23], 1)?;
    plane(&d, [37, 23], &mut grid)?;
    for (i, value) in grid.read()?.iter().enumerate() {
        let (r, c) = (i / 23, i % 23);
        assert_eq!(*value, if c == 0 { 0 } else { (r * 1000 + c) as i32 });
    }
    d.set_strategy(Some(Strategy::tile(8, 4, 4)))?;
    let mut field = d.zeros(5 * 11 * 19)?;
    volume(&d, [5, 11, 19], &mut field)?;
    assert_eq!(
        field.read()?,
        (0..5 * 11 * 19).map(volume_expected).collect::<Vec<_>>()
    );
    d.set_strategy(Some(Strategy::linear(64, 4)))?;
    volume(&d, [5, 11, 19], &mut field)?;
    for (i, value) in field.read()?.iter().enumerate() {
        assert_eq!(*value, 2 * volume_expected(i));
    }
    grid.fill(0)?;
    field_add(&d, [37, 23], &mut grid)?;
    // The early exit in plane precludes multi-item scheduling.
    plane(&d, [37, 23], &mut grid)?;
    for (i, value) in grid.read()?.iter().enumerate() {
        let (r, c) = (i / 23, i % 23);
        let coordinate = (r * 1000 + c) as i32;
        assert_eq!(*value, 1 + coordinate * if c == 0 { 1 } else { 2 });
    }
    assert_eq!(d.adjusted_launches(), 7);
    d.set_strategy(None)?;
    Ok(())
}

struct Disposable(gpu_execution::Buffer<f32>);
impl Disposable {
    fn create(d: &Device) -> Result<Self> {
        Ok(Self(d.zeros(10003)?))
    }
}
impl gpu_execution::tuning::Trial for Disposable {
    fn clear(&mut self) -> Result<()> {
        self.0.fill(0.)
    }
    fn run(&mut self, d: &Device) -> Result<()> {
        increment(d, self.0.len(), &mut self.0)
    }
    fn bits(&self) -> Result<Vec<u64>> {
        let mut bits = Vec::new();
        for value in self.0.read()? {
            if !value.is_finite() {
                return Err("nonfinite increment".into());
            }
            bits.push(u64::from(value.to_bits()));
        }
        Ok(bits)
    }
}

#[test]
#[ignore = "requires an explicit Vulkan selector"]
fn kernel_calibration_is_private_and_incremental() -> Result<()> {
    use gpu_execution::tuning::{Family, Options, Precision, Size};
    use std::process::Command;
    // Run with a private directory, without mutating process-wide variables
    // or overwriting the developer's or hardware acceptance suite's profile.
    if std::env::var_os("GPU_TEST_TUNER_CHILD").is_none() {
        let dir = tempfile::tempdir().unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "kernel_calibration_is_private_and_incremental",
            ])
            .env("GPU_TEST_TUNER_CHILD", "yes")
            .env("GPU_EXECUTION_TUNING_DIR", dir.path())
            .env("GPU_EXECUTION_TUNING", "auto")
            .env_remove("GPU_EXECUTION_WORKGROUP")
            .status()
            .unwrap();
        assert!(status.success());
        return Ok(());
    }
    let target = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    let d = Device::open(target)?;
    let original = d.upload(&[4., 2., -1.])?;
    let options = Options {
        family: Some(Family::Elementwise),
        precision: Some(Precision::F32),
        size: Some(Size::Small),
        ..Default::default()
    };
    let choice = d.tune_kernel(Disposable::create, &options)?.unwrap();
    assert!(choice.workload.kernel.is_some());
    assert_eq!(choice.elements, 10003);
    assert!(choice.tested >= 2);
    assert!(d.tune_kernel(Disposable::create, &options)?.is_none());
    assert_eq!(original.read()?, [4., 2., -1.]);
    assert_eq!(d.tune(&options)?.trials.len(), 1);
    let reopened = Device::open(target)?;
    assert_eq!(reopened.tuning_profile()?.profile.choices.len(), 2);
    assert_eq!(reopened.tune(&options)?.reused, 1);
    let mut input = reopened.zeros(10003)?;
    increment(&reopened, 10003, &mut input)?;
    assert_eq!(input.read()?, vec![0.25; 10003]);
    assert_eq!(
        reopened.adjusted_launches(),
        usize::from(choice.strategy != Strategy::default())
    );
    reopened.reset_tuning()?;
    assert!(Device::open(target)?
        .tuning_profile()?
        .profile
        .choices
        .is_empty());
    Ok(())
}

#[test]
#[ignore = "requires an explicit Vulkan selector"]
fn fused_sum_tails_retain_the_exact_tree_and_accumulator() -> Result<()> {
    use gpu_execution::reduction::Reduce;
    let target = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    let d = Device::open(target)?;
    macro_rules! compare {
        ($ty:ty) => {
            for n in [32, 33, 63, 64, 65, 97, 127, 128, 129] {
                let pattern: [$ty; 7] = [1e18, 1.125, -1e18, -2.2, 0.3125, -0., 1e-10];
                let mut data: Vec<_> = pattern.into_iter().cycle().take(n).collect();
                let x = d.upload(&data)?;
                data.reverse();
                let y = d.upload(&data)?;
                let mut answers = vec![];
                let mut dispatches = vec![];
                for strategy in [Strategy::default(), Strategy::linear(1, 1)] {
                    d.set_strategy(Some(strategy))?;
                    let mut a = d.upload(&[0.25 as $ty, 3.75 as $ty])?;
                    let mut b = d.upload(&[-1.5 as $ty])?;
                    let before = d.stats();
                    x.reduce_at(&mut a, 1, Reduce::Sum)?;
                    x.sum_pair(&y, &mut a, &mut b)?;
                    let after = d.stats();
                    dispatches.push(after.dispatches - before.dispatches);
                    assert_eq!(before.d2h_bytes, after.d2h_bytes);
                    let a = a.read()?;
                    let b = b.read()?;
                    answers.push([a[0].to_bits(), a[1].to_bits(), b[0].to_bits()]);
                }
                assert_eq!(answers[0], answers[1], "length {n}");
                if (33..=128).contains(&n) {
                    assert_eq!(dispatches, [4, 2]);
                } else {
                    assert_eq!(dispatches[0], dispatches[1]);
                }
            }
        };
    }
    compare!(f32);
    if d.tuning_profile()?.profile.hardware.fp64 {
        compare!(f64);
    }
    d.set_strategy(None)?;
    Ok(())
}

#[test]
#[ignore = "requires an explicit Vulkan selector"]
fn conditional_batches_preserve_partial_iterations_and_change_poll_counts() -> Result<()> {
    use gpu_execution::tuning::{Family, Options, Size};
    let target = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    let d = Device::open(target)?;
    let options = Options {
        family: Some(Family::Graph),
        size: Some(Size::Tiny),
        ..Default::default()
    };
    for invalid in [0, 3, 64] {
        assert!(d.set_strategy(Some(Strategy::batched(invalid))).is_err());
    }
    d.set_strategy(Some(Strategy::batched(16)))?;
    let report = d.benchmark(&options)?;
    assert_eq!(report.comparisons.len(), 1);
    let row = &report.comparisons[0];
    assert_eq!(row.max_abs_error, 0.);
    for (run, submitted, reads) in [(&row.generic, 40, 5), (&row.selected, 48, 3)] {
        let (start, end) = (&run.initial, &run.finished);
        assert_eq!(
            end.predicate_dispatches - start.predicate_dispatches,
            submitted
        );
        assert_eq!(
            end.indirect_submissions - start.indirect_submissions,
            2 * submitted
        );
        assert_eq!(end.d2h_bytes - start.d2h_bytes, 4 * reads);
        assert_eq!(end.h2d_bytes, start.h2d_bytes);
    }
    assert_eq!(row.selected.adjusted_launches, 1);
    assert_eq!(d.indirect_batch(0), 8);
    d.set_strategy(None)?;
    Ok(())
}

#[test]
#[ignore = "requires an explicit Vulkan selector"]
fn paired_scalar_reads_preserve_values_and_reduce_fences() -> Result<()> {
    use gpu_execution::tuning::{Family, Options, Precision};
    let target = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    let d = Device::open(target)?;
    let options = Options {
        family: Some(Family::Readback),
        ..Default::default()
    };
    d.set_strategy(Some(Strategy::paired_reads()))?;
    let report = d.benchmark(&options)?;
    assert_eq!(
        report.comparisons.len(),
        if d.tuning_profile()?.profile.hardware.fp64 {
            2
        } else {
            1
        }
    );
    for row in report.comparisons {
        assert_eq!(row.max_abs_error, 0.);
        let bytes = if row.workload.precision == Precision::F64 {
            12
        } else {
            8
        };
        for (run, fences) in [(&row.generic, 2), (&row.selected, 1)] {
            let (a, b) = (&run.initial, &run.finished);
            assert_eq!(
                b.synchronizations - a.synchronizations,
                fences * run.repeats + 1
            );
            assert_eq!(b.d2h_count - a.d2h_count, 2 * run.repeats);
            assert_eq!(b.d2h_bytes - a.d2h_bytes, bytes * run.repeats);
            assert_eq!(
                b.paired_readbacks - a.paired_readbacks,
                run.adjusted_launches
            );
            assert_eq!(b.dispatches, a.dispatches);
        }
        assert_eq!(row.selected.adjusted_launches, row.selected.repeats);
    }
    Ok(())
}

#[test]
#[ignore = "requires explicit Vulkan target"]
fn checked_width_keeps_workers_packet_order_and_bounds() -> Result<()> {
    use gpu_execution::checked::{op::*, Binding, Program};
    let target = std::env::var("DW_TEST_DEVICE")
        .map_err(|e| e.to_string())?
        .parse()?;
    let d = Device::open(target)?;
    // Stay in the direct packet path so independently tuned grouping
    // kernels cannot contribute to the adjusted launch count.
    let n = 251;
    let values: Vec<_> = [1.0e18f64, 1., -1.0e18, 1.25, -0.5]
        .into_iter()
        .cycle()
        .take(n)
        .collect();
    let x = d.upload(&values)?;
    let mut y = d.zeros::<f64>(n)?;
    let mut sum = d.zeros::<f64>(1)?;
    let code = [
        [TID, 0, 0, 0],
        [LOAD, 1, 0, 0],
        [STORE, 1, 1, 0],
        [LITERAL, 2, 0, 0],
        [F_ATOMIC_ADD, 1, 2, 2],
        [END, 0, 0, 0],
    ]
    .concat();
    let program = Program::new(3, &code, &[0.]);
    let mut expected = None;
    for (strategy, changed) in [
        (Strategy::default(), false),
        (Strategy::linear(64, 1), true),
        (Strategy::linear(64, 2), false),
        (Strategy::tile(8, 8, 1), false),
    ] {
        d.set_strategy(Some(strategy))?;
        y.fill(f64::NAN)?;
        sum.fill(0.)?;
        let before = d.adjusted_launches();
        program.execute(
            &d,
            n,
            &mut [
                Binding::Input(&x, 1, 1),
                Binding::Update(&mut y, 1, 1),
                Binding::Update(&mut sum, 1, 1),
            ],
        )?;
        assert_eq!(d.adjusted_launches() - before, usize::from(changed));
        assert_eq!(y.read()?, values);
        let total = sum.read()?[0];
        assert!(total.is_finite());
        assert_eq!(*expected.get_or_insert(total.to_bits()), total.to_bits());
    }
    let condition = d.upload(&[0i32])?;
    let (disabled, _) = d.indirect_branches(&condition, &[n])?;
    y.fill(-1.)?;
    let error = program
        .execute(
            &disabled,
            n,
            &mut [
                Binding::Input(&x, 1, 1),
                Binding::Update(&mut y, 1, 1),
                Binding::Update(&mut sum, 1, 1),
            ],
        )
        .unwrap_err();
    assert!(error.contains("direct launch"));
    assert_eq!(y.read()?, vec![-1.; n]);
    Ok(())
}
