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
