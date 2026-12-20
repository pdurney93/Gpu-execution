// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{Device, Result, Target};

fn exercise(d: &Device) -> Result<()> {
    let n = 100_003;
    let mut sizes = Vec::new();
    let mut expected = Vec::new();
    let mut kept = vec![-9, -9, -9];
    let mut end = 11i32;
    for i in 0..n {
        let size = (i % 5) as i32;
        sizes.push(size);
        expected.push(end);
        end += size;
        if size != 0 {
            kept.push(i as i32);
        }
    }
    let x = d.upload(&sizes)?;
    let mut prior = d.empty(n)?;
    let cold = d.stats();
    assert_eq!(x.exclusive_scan(&mut prior, 11)?, end);
    let warm = d.stats();
    if d.target() != Target::Cpu {
        assert_eq!(warm.d2h_bytes - cold.d2h_bytes, 4);
    }
    assert_eq!(prior.read()?, expected);
    assert_eq!(x.exclusive_scan(&mut prior, 11)?, end);
    assert_eq!(d.stats().allocations, warm.allocations);
    assert_eq!(prior.read()?, expected);

    let mut counter = d.upload(&[11])?;
    x.reserve_add(&mut counter, &mut prior, end)?;
    assert_eq!(counter.read()?, [end]);
    let mut intervals = Vec::new();
    for (&start, &width) in prior.read()?.iter().zip(&sizes) {
        assert!(start >= 11 && start <= end - width);
        if width != 0 {
            intervals.push((start, width));
        }
    }
    intervals.sort_unstable();
    let mut next = 11;
    for (start, width) in intervals {
        assert_eq!(start, next);
        next += width;
    }
    assert_eq!(next, end);

    let mut out = d.upload(&vec![-9; kept.len() + 1])?;
    assert_eq!(x.compact_indices(&mut out, 3)?, kept.len() as i32);
    kept.push(-9);
    assert_eq!(out.read()?, kept);
    assert!(x.compact_indices(&mut out, 5).is_err());
    assert_eq!(out.read()?, kept);

    for counts in [&[i32::MAX, 1][..], &[i32::MAX, 0], &[0, -1]] {
        let input = d.upload(counts)?;
        let mut unchanged = d.upload(&[91, 92])?;
        counter.write(&[1])?;
        assert!(input.exclusive_scan(&mut unchanged, 1).is_err());
        assert!(input
            .reserve_add(&mut counter, &mut unchanged, i32::MAX)
            .is_err());
        assert_eq!(counter.read()?, [1]);
        assert_eq!(unchanged.read()?, [91, 92]);
    }
    let mut payload = Vec::new();
    let mut packed = vec![-2.0, -2.0];
    for (i, flag) in sizes.iter().enumerate() {
        let record = [i as f64, -(i as f64)];
        payload.extend(record);
        if *flag != 0 {
            packed.extend(record);
        }
    }
    let items = d.upload(&payload)?;
    let mut list = d.upload(&vec![-2.0; packed.len()])?;
    let end = x.compact_records(&items, &mut list, 1, 2)?;
    assert_eq!(end as usize * 2, packed.len());
    assert_eq!(list.read()?, packed);
    assert!(x.compact_records(&items, &mut list, 2, 2).is_err());
    assert!(x.compact_records(&items, &mut list, 0, 3).is_err());
    assert_eq!(list.read()?, packed);
    let mut header = d.upload(&[7, 8, 9])?;
    assert_eq!(header.read_count()?, 7);
    header.write_count(11)?;
    assert_eq!(header.read()?, [11, 8, 9]);
    let mut short = d.upload(&[42])?;
    counter.write(&[9])?;
    let one = d.upload(&[1])?;
    assert!(one.reserve_add(&mut counter, &mut short, 9).is_err());
    assert_eq!(short.read()?, [42]);
    assert_eq!(counter.read()?, [9]);
    assert!(one.exclusive_scan(&mut Device::cpu().empty(1)?, 0).is_err());
    assert_eq!(d.upload(&[-5, 0])?.compact_indices(&mut short, 0)?, 1);
    assert_eq!(short.read()?, [0]);
    let empty = d.empty::<i32>(0)?;
    let mut zero = d.empty(0)?;
    empty.reserve_add(&mut counter, &mut zero, 9)?;
    assert_eq!(empty.exclusive_scan(&mut zero, 9)?, 9);
    assert_eq!(empty.compact_indices(&mut zero, 0)?, 0);
    assert_eq!(d.zeros(1031)?.compact_indices(&mut zero, 0)?, 0);
    assert_eq!(d.zeros(1031)?.compact_indices(&mut short, 1)?, 1);
    assert!(empty.exclusive_scan(&mut zero, -1).is_err());
    Ok(())
}

#[test]
fn checked_scan_and_reservations() -> Result<()> {
    exercise(&Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_scan_and_reservations() -> Result<()> {
    let t = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(t, Target::Cpu);
    exercise(&Device::open(t)?)
}
