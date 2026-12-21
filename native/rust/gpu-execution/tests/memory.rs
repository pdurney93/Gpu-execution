// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{
    reduction::{Reduce, Reducible},
    Device, Result, Target,
};

#[gpu_execution::kernel(ordered)]
fn reserve(i: usize, keys: &[i32], #[minimum(4)] totals: &mut [i32], ranks: &mut [i32]) {
    let key = keys[i];
    if key >= 0 {
        ranks[i] = totals[key as usize];
        totals[key as usize] += 1i32;
    }
}

#[gpu_execution::kernel]
fn code_mask(i: usize, flag: &[u8], out: &mut [u8]) {
    out[i] = flag[i] ^ 0xa5u8;
}
#[gpu_execution::kernel]
fn partition(
    i: usize,
    #[independent(1)] offsets: &[i32],
    #[independent(1)] rows: &[i32],
    #[segmented(offsets, rows)] out: &mut [i32],
) {
    for slot in offsets[i]..offsets[i + 1] {
        out[rows[slot as usize] as usize] = i as i32;
    }
}
#[gpu_execution::kernel]
fn move_packed(
    i: usize,
    rows: &[i32],
    #[gather(rows)] x: &[i32],
    #[scatter(rows)] out: &mut [i32],
) {
    let j = rows[i] as usize;
    out[j] = x[j] + 1;
}

fn check_partition(d: &Device) -> Result<()> {
    let mut ids = d.upload(&[2, 0, 3])?;
    let x = d.upload(&[10, 11, 12, 13])?;
    let mut dest = d.zeros(6)?;
    let initial = d.stats();
    move_packed(d, 3, &ids, &x, &mut dest)?;
    let warm = d.stats();
    let checks = if d.target() == Target::Cpu { 0 } else { 1 };
    assert_eq!(warm.d2h_count - initial.d2h_count, checks);
    move_packed(d, 3, &ids, &x, &mut dest)?;
    assert_eq!(warm.d2h_count, d.stats().d2h_count);
    // In bounds for the output but out of bounds for the shorter input.
    ids.write(&[0, 4, 2])?;
    assert!(move_packed(d, 3, &ids, &x, &mut dest).is_err());
    ids.write(&[2, 2, 0])?;
    assert!(move_packed(d, 3, &ids, &x, &mut dest).is_err());
    assert_eq!(dest.read()?, [11, 0, 13, 14, 0, 0]);
    let mut offsets = d.upload(&[0, 2, 2, 4])?;
    let mut rows = d.upload(&[2, 0, 1, 3])?;
    let mut y = d.zeros(4)?;
    partition(d, 3, &offsets, &rows, &mut y)?;
    let warm = d.stats();
    partition(d, 3, &offsets, &rows, &mut y)?;
    assert_eq!(d.stats().d2h_bytes, warm.d2h_bytes);
    assert_eq!(y.read()?, [0, 2, 0, 2]);
    let count = d.launches();
    rows.write(&[2, 0, 1, 2])?;
    assert!(partition(d, 3, &offsets, &rows, &mut y).is_err());
    rows.write(&[2, 0, 1, 3])?;
    offsets.write(&[0, 2, 1, 4])?;
    assert!(partition(d, 3, &offsets, &rows, &mut y).is_err());
    offsets.write(&[0, 2, 4, 5])?;
    assert!(partition(d, 3, &offsets, &rows, &mut y).is_err());
    assert_eq!(d.launches(), count);
    assert_eq!(y.read()?, [0, 2, 0, 2]);
    assert_eq!(y.read()?, [0, 2, 0, 2]);
    Ok(())
}
fn validate_large_map(d: &Device) -> Result<()> {
    let n = 100003usize;
    let mut rows = d.upload(&(0..n as i32).rev().collect::<Vec<_>>())?;
    let cold = d.stats();
    rows.validate_indices(d, n, n, true)?;
    let warm = d.stats();
    if d.target() != Target::Cpu {
        assert_eq!(warm.d2h_bytes - cold.d2h_bytes, 4);
        assert_eq!(warm.validation_dispatches - cold.validation_dispatches, 3);
    }
    rows.validate_indices(d, n, n, false)?;
    assert_eq!(d.stats().d2h_bytes, warm.d2h_bytes);
    rows.fill(1)?;
    assert!(rows.validate_indices(d, n, n, true).is_err());
    let mut links = d.upload(&[0, 1, 0, 2, 1, 3, 2, 3])?;
    links.reshape(&[4, 2])?;
    let mut selected = d.upload(&[0, 2])?;
    selected.validate_independent(d, 2, 4, &links)?;
    let warm = d.stats();
    selected.validate_independent(d, 2, 4, &links)?;
    assert_eq!(warm.d2h_bytes, d.stats().d2h_bytes);
    links.write(&[0, 2, 0, 2, 1, 3, 2, 3])?;
    assert!(selected.validate_independent(d, 2, 4, &links).is_err());
    links.write(&[0, 1, 0, 2, 1, 3, 2, 3])?;
    selected.validate_independent(d, 2, 4, &links)?;
    links.write(&[-1, 1, 0, 2, 1, -1, 2, 3])?;
    selected.validate_line_links(d, 2, 4, &links, true)?;
    let warm = d.stats();
    selected.validate_line_links(d, 2, 4, &links, true)?;
    assert_eq!(warm.d2h_bytes, d.stats().d2h_bytes);
    assert!(selected.validate_independent(d, 2, 4, &links).is_err());
    links.write(&[-1, 2, 0, 2, 1, -1, 2, 3])?;
    assert!(selected.validate_line_links(d, 2, 4, &links, true).is_err());
    links.write(&[0, 1, 0, 2, 1, 3, 2, 3])?;
    selected.write(&[1, 2])?;
    assert!(selected.validate_independent(d, 2, 4, &links).is_err());
    selected.write(&[1, 1])?;
    assert!(selected.validate_independent(d, 2, 4, &links).is_err());
    selected.write(&[-1, 7])?;
    assert!(selected.validate_independent(d, 2, 4, &links).is_err());
    selected.validate_indices(d, 0, 0, true)?;
    Ok(())
}
fn strided_records(d: &Device) -> Result<()> {
    use gpu_execution::StridedLayout;
    assert!(StridedLayout::new(&[2, 3], &[1, 1], 0, 1).is_err());
    assert!(StridedLayout::new(&[5], &[0], 0, 2).is_err());
    assert!(StridedLayout::new(&[3], &[usize::MAX], 0, 3).is_err());
    let layout = StridedLayout::new(&[2, 3], &[1, 4], 1, 2)?;
    let mut root = d.from_vec((0..24i32).collect())?;
    let mut stage = d.zeros(12)?;
    let before = d.stats();
    stage.copy_strided(&root, layout, false)?;
    let after = d.stats();
    assert_eq!(after.d2h_bytes, before.d2h_bytes);
    if d.target() != Target::Cpu {
        assert_eq!(after.d2d_bytes - before.d2d_bytes, 48);
    }
    assert_eq!(stage.read()?, [2, 3, 10, 11, 18, 19, 4, 5, 12, 13, 20, 21]);
    stage.fill(-1)?;
    root.copy_strided(&stage, layout, true)?;
    let expected = [
        0, 1, -1, -1, -1, -1, 6, 7, 8, 9, -1, -1, -1, -1, 14, 15, 16, 17, -1, -1, -1, -1, 22, 23,
    ];
    assert_eq!(root.read()?, expected);
    let out_of_bounds = StridedLayout::new(&[2, 3], &[1, 4], 3, 2)?;
    assert!(root.copy_strided(&stage, out_of_bounds, true).is_err());
    assert_eq!(root.read()?, expected);
    let empty = StridedLayout::new(&[2, 0], &[0, 1], 0, 1)?;
    d.zeros(0)?.copy_strided(&root, empty, false)?;
    Ok(())
}
fn scalar_pair(d: &Device) -> Result<()> {
    let flag = d.upload(&[1_i32])?;
    let mut value = d.upload(&[-3.125_f64])?;
    let start = d.stats();
    assert_eq!(flag.read_scalar_pair(&value)?, (1, -3.125));
    if d.target() != Target::Cpu {
        let end = d.stats();
        assert_eq!(end.synchronizations - start.synchronizations, 1);
        assert_eq!(end.d2h_count - start.d2h_count, 2);
        assert_eq!(end.d2h_bytes - start.d2h_bytes, 12);
    }
    value.write(&[4.5])?;
    assert_eq!(value.read_scalar_pair(&flag)?, (4.5, 1));
    assert!(flag.read_scalar_pair(&d.upload(&[1_i32, 2])?).is_err());
    assert!(d.zeros::<i32>(0)?.read_scalar_pair(&flag).is_err());
    assert!(flag.read_scalar_pair(&Device::cpu().upload(&[1])?).is_err());
    Ok(())
}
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
    let passes = warm.dispatches - before.dispatches;
    // A calibrated final pass may fold the 33 partials in one launch.
    assert!(passes == 3 || (passes == 2 && d.target() != Target::Cpu));
    for _ in 0..9 {
        b.reduce_into(&mut acc, Reduce::Sum)?;
    }
    let repeated = d.stats();
    assert_eq!(repeated.allocations, warm.allocations);
    assert_eq!(repeated.dispatches - warm.dispatches, 9 * passes);
    assert_eq!(repeated.scratch_hits - warm.scratch_hits, 9 * (passes - 1));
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
    eprintln!("byte storage and arithmetic available {}", d.supports_u8());
    check_partition(d)?;
    validate_large_map(d)?;
    if d.supports_u8() {
        let mut selectors = d.upload(&[0u8, 2, 1, 2, 0, 1, 2])?;
        let before = d.stats().d2h_bytes;
        selectors.validate_lanes(d, 3)?;
        let cold = d.stats().d2h_bytes;
        if d.target() != Target::Cpu {
            assert_eq!(cold - before, 4);
        }
        assert!(selectors.validate_lanes(d, 2).is_err());
        assert_eq!(cold, d.stats().d2h_bytes);
        selectors.fill(255)?;
        assert!(selectors.validate_lanes(d, 255).is_err());
        selectors.validate_lanes(d, 256)?;
        d.empty::<u8>(0)?.validate_lanes(d, 0)?;
        let flags = [0u8, 1, 255, 3, 4, 129, 87];
        let input = d.upload(&flags)?;
        let mut destination = d.empty::<u8>(7)?;
        destination.fill(250)?;
        assert_eq!(destination.read()?, [250; 7]);
        code_mask(d, 7, &input, &mut destination)?;
        let mut copied = d.empty::<u8>(7)?;
        copied.copy_from(&destination, 0, 0, 7)?;
        assert_eq!(copied.read()?, [0xa5, 0xa4, 0x5a, 0xa6, 0xa1, 0x24, 0xf2]);
    } else {
        assert!(d.empty::<u8>(7).is_err());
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
    let keys = d.upload(&[2, -1, 0, 1, 3, 2, 2, 3, 1, -1, 1])?;
    let mut totals = d.upload(&[1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0])?;
    let mut ranks = d.zeros(11)?;
    reserve(d, 11, &keys, &mut totals, &mut ranks)?;
    assert_eq!(ranks.read()?, [2, 0, 1, 0, 0, 3, 4, 1, 1, 0, 2]);
    assert_eq!(&totals.read()?[..4], &[2, 3, 5, 2]);
    #[cfg(feature = "views")]
    check_views(d)?;
    strided_records(d)?;
    scalar_pair(d)?;
    d.synchronize()?;
    Ok(())
}

#[cfg(feature = "views")]
fn check_views(d: &Device) -> Result<()> {
    let initial = d.stats().allocated_bytes;
    let values = [
        0.0f64,
        -0.0,
        f64::INFINITY,
        f64::from_bits(0x7ff8_1234_0000_0000),
    ];
    let a = d.upload(&values)?;
    let before = d.stats();
    let mut bits = match a.reinterpret::<u32>() {
        Ok(v) => v,
        Err(e) => return Err(e.1),
    };
    assert_eq!(bits.len(), 8);
    let after = d.stats();
    assert_eq!(before.allocated_bytes, after.allocated_bytes);
    if d.target() != Target::Cpu {
        assert_eq!(before.allocations, after.allocations);
        assert_eq!(before.d2h_bytes, after.d2h_bytes);
        assert_eq!(before.h2d_bytes, after.h2d_bytes);
    }
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&bits.read()?),
        bytemuck::cast_slice::<_, u8>(&values)
    );
    bits.fill(0)?;
    let back = match bits.reinterpret::<f64>() {
        Ok(v) => v,
        Err(e) => return Err(e.1),
    };
    assert_eq!(back.read()?, [0.; 4]);
    drop(back);
    let uneven = d.upload(&[2u32, 3, 4])?;
    let Err(error) = uneven.reinterpret::<f64>() else {
        panic!("partial view");
    };
    let (original, _) = *error;
    assert_eq!(original.read()?, [2, 3, 4]);
    drop(original);
    assert_eq!(initial, d.stats().allocated_bytes);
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

#[test]
fn scratch_retains_a_timestep_and_obeys_both_caps() -> Result<()> {
    let d = Device::cpu();
    // Interleave differently sized workspaces. Keeping only the last few
    // leases would force every allocation to miss on the second pass.
    for _ in 0..2 {
        for n in (65..=172).chain(1..=64) {
            let _buffer = d.scratch_empty::<u32>(n)?;
        }
    }
    assert_eq!(d.stats().allocations, 172);
    assert_eq!(d.stats().scratch_hits, 172);
    d.configure_scratch(1024, 3)?;
    let policy = d.scratch_stats()?;
    assert_eq!(policy.cached_entries, 3);
    assert!(policy.cached_bytes <= 1024);
    d.configure_scratch(128, 3)?;
    assert_eq!(d.stats().allocated_bytes, 0);
    let large = d.scratch_empty::<u32>(100)?;
    drop(large);
    assert_eq!(d.stats().allocated_bytes, 0);
    Ok(())
}

#[test]
fn workspace_turnover_preserves_small_leases() -> Result<()> {
    let d = Device::cpu();
    d.configure_scratch(256, 8)?;
    for n in [1, 2, 48, 52] {
        drop(d.scratch_empty::<i32>(n)?);
    }
    assert_eq!(d.scratch_stats()?.cached_bytes, 220);
    let before = d.stats();
    let a = d.scratch(1, 9i32)?;
    let b = d.scratch(2, 5i32)?;
    assert_eq!(a.read()?, [9]);
    assert_eq!(b.read()?, [5, 5]);
    assert_eq!(d.stats().allocations, before.allocations);
    assert_eq!(d.stats().scratch_hits - before.scratch_hits, 2);
    Ok(())
}
