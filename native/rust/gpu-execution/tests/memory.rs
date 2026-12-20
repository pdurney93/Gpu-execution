// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{
    reduction::{Reduce, Reducible},
    Device, Result, Target,
};

fn exercise(d: &Device) -> Result<()> {
    let mut a = d.empty::<f64>(1031)?;
    a.fill(-2.)?;
    let mut b = d.zeros::<f64>(1033)?;
    b.copy_from(&a, 1, 0, 1031)?;
    assert!(b.copy_from(&a, 4, 0, 1031).is_err());
    assert!(a.copy_from(&Device::cpu().zeros(2)?, 0, 0, 2).is_err());
    let mut acc = d.empty::<f64>(1)?;
    acc.fill(7.)?;
    assert!(f64::pass(&a, &mut acc, Reduce::Sum, Some(0)).is_err());
    assert!(f64::pass(&a, &mut acc, Reduce::Sum, None).is_err());
    assert!(a.reduce_at(&mut acc, 1, Reduce::Sum).is_err());
    let before = d.stats();
    b.reduce_into(&mut acc, Reduce::Sum)?;
    let warm = d.stats();
    assert_eq!(warm.dispatches - before.dispatches, 3);
    for _ in 0..9 {
        b.reduce_into(&mut acc, Reduce::Sum)?;
    }
    let repeated = d.stats();
    assert_eq!(repeated.allocations, warm.allocations);
    assert_eq!(repeated.scratch_hits - warm.scratch_hits, 18);
    assert_eq!(repeated.h2d_bytes, 0);
    assert_eq!(repeated.d2h_bytes, 0);
    assert_eq!(repeated.synchronizations, 0);
    if d.target() != Target::Cpu {
        assert_eq!(repeated.d2d_count, 1);
        assert_eq!(repeated.d2d_bytes, 1031 * 8);
    }
    assert_eq!(acc.read()?, [7. - 2062. * 10.]);
    assert_eq!(b.read()?[1032], 0.);
    d.trim_scratch();
    assert!(d.stats().allocated_bytes < repeated.peak_bytes);
    let mut high = d.upload(&[-100.])?;
    a.reduce_into(&mut high, Reduce::Max)?;
    assert_eq!(high.read()?, [-2.]);
    let edge = d.upload(&[f64::NEG_INFINITY, -4., f64::NAN, -7., f64::INFINITY])?;
    edge.reduce_into(&mut high, Reduce::Max)?;
    assert_eq!(high.read()?, [f64::INFINITY]);
    edge.reduce_into(&mut high, Reduce::Min)?;
    assert_eq!(high.read()?, [f64::NEG_INFINITY]);
    edge.reduce_into(&mut high, Reduce::Sum)?;
    assert!(high.read()?[0].is_nan());
    assert!(edge.reduce_into(&mut high, Reduce::BitOr).is_err());
    let mut flags = d.upload(&[16i32])?;
    let mask = d.upload(&[1, 0, 2, 1, 4])?;
    mask.reduce_into(&mut flags, Reduce::BitOr)?;
    let empty = d.empty::<i32>(0)?;
    empty.reduce_into(&mut flags, Reduce::Sum)?;
    assert!(empty.read()?.is_empty());
    assert_eq!(flags.read()?, [23]);
    let stats = d.stats();
    if d.target() != Target::Cpu {
        assert_eq!(stats.h2d_bytes, 72);
        assert_eq!(stats.d2h_bytes, (1033 + 5) * 8 + 4);
    }
    if d.supports_i64() {
        let mut wide = d.empty::<i64>(33)?;
        let initial = 1_i64 << 35;
        wide.fill(initial)?;
        let mut mirror = d.zeros(33)?;
        mirror.copy_from(&wide, 0, 0, 33)?;
        let mut total = d.upload(&[-1_i64])?;
        mirror.reduce_into(&mut total, Reduce::Sum)?;
        assert_eq!(total.read()?, [33 * initial - 1]);
    } else {
        assert!(d.empty::<i64>(1).is_err());
    }
    d.synchronize()?;
    Ok(())
}
#[test]
fn memory_and_reductions() -> Result<()> {
    exercise(&Device::cpu())
}
#[test]
#[ignore = "requires an explicit accelerator"]
fn device_memory_and_reductions() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(&Device::open(target)?)
}
