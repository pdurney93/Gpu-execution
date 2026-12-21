// SPDX-License-Identifier: AGPL-3.0-only
use gpu_execution::{Device, Result, Target};
use std::sync::Arc;

fn exercise(d: &Device) -> Result<()> {
    const N: usize = 100003;
    let mut values = Vec::new();
    let mut reverse = Vec::new();
    for i in 0..N {
        let key = match i % 11 {
            0 => -1,
            1..=4 => 0,
            _ => (i % 1733) as i32,
        };
        values.push(key);
        reverse.push((N - 1 - i) as i32);
    }
    let mut keys = d.upload(&values)?;
    let mut select = d.upload(&reverse)?;
    let mut expected = vec![Vec::new(); 1741];
    for (i, &id) in reverse.iter().enumerate() {
        let key = values[id as usize];
        if key >= 0 {
            expected[key as usize].push(i as i32);
        }
    }
    assert!(keys.grouped_rows(Some(&select), N, 1741, false).is_err());
    assert!(keys.grouped_rows(Some(&select), N, 1732, true).is_err());
    let before = d.stats();
    let index = keys.grouped_rows(Some(&select), N, 1741, true)?;
    let built = d.stats();
    assert!(Arc::ptr_eq(
        &index,
        &keys.grouped_rows(Some(&select), N, 1741, true)?
    ));
    assert_eq!(built.dispatches, d.stats().dispatches);
    assert_eq!(built.d2h_bytes, d.stats().d2h_bytes);
    if d.target() != Target::Cpu {
        assert_eq!(built.d2h_bytes - before.d2h_bytes, 8);
    }
    let offsets = index.offsets().read()?;
    let ids = index.members().read()?;
    assert_eq!(index.widest(), expected[0].len());
    assert_eq!(index.active(), offsets[1741] as usize);
    for (row, group) in expected.iter().enumerate() {
        assert_eq!(
            &ids[offsets[row] as usize..offsets[row + 1] as usize],
            group
        );
    }
    select.fill(-2)?;
    assert!(keys.grouped_rows(Some(&select), N, 1741, true).is_err());
    select.fill(1)?;
    let repeated = keys.grouped_rows(Some(&select), 65, 1, false)?;
    assert_eq!(
        &repeated.members().read()?[..65],
        &(0..65).collect::<Vec<_>>()
    );
    keys.fill(1)?;
    assert!(keys.grouped_rows(Some(&select), 65, 1, false).is_err());
    let plain = d.upload(&[3, 2, 3, 1, 3, 0, 1, 2])?;
    let index = plain.grouped_rows(None, 8, 4, false)?;
    assert_eq!(index.offsets().read()?, [0, 1, 3, 5, 8]);
    assert_eq!(index.members().read()?, [5, 3, 6, 1, 7, 0, 2, 4]);
    assert!(plain.grouped_rows(None, 9, 4, false).is_err());
    // A changed map must get fresh contents while old readers keep their
    // original group. Once released, the same shapes need no allocation.
    let mut changing = d.upload(&[0, 1, 0, 2, 1])?;
    let first = changing.grouped_rows(None, 5, 3, true)?;
    changing.fill(-1)?;
    let empty = changing.grouped_rows(None, 5, 3, true)?;
    assert_eq!(empty.offsets().read()?, [0, 0, 0, 0]);
    assert_eq!(first.offsets().read()?, [0, 2, 4, 5]);
    assert_eq!(first.members().read()?, [0, 2, 1, 4, 3]);
    drop(first);
    drop(empty);
    changing.fill(-1)?;
    let before = d.stats();
    let recycled = changing.grouped_rows(None, 5, 3, true)?;
    assert_eq!(recycled.offsets().read()?, [0, 0, 0, 0]);
    assert_eq!(recycled.members().read()?, [0; 5]);
    assert_eq!(d.stats().allocations, before.allocations);
    assert!(d.stats().scratch_hits >= before.scratch_hits + 2);

    let none = d.upload(&[-3, -1])?.grouped_rows(None, 2, 1, true)?;
    assert_eq!(none.offsets().read()?, [0, 0]);
    assert_eq!(none.active(), 0);
    let none = plain.grouped_rows(None, 0, 0, false)?;
    assert_eq!(none.offsets().read()?, [0]);
    assert_eq!(none.active(), 0);
    Ok(())
}

#[test]
fn reverse_index() -> Result<()> {
    exercise(&Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_reverse_index() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(&Device::open(target)?)
}

#[gpu_execution::kernel]
fn accumulate(
    i: usize,
    ids: &[i32],
    input: &[f64],
    #[group_rows(ids, None, true, false)] out: &mut [f64],
) {
    if input[i] < 0.0f64 {
        return;
    }
    out[ids[i] as usize] += input[i];
}

fn check_returns(d: &Device) -> Result<()> {
    let input = d.upload(&[-1.0f64, 7.0, 1.0, -1.0, 4.0])?;
    let cases: &[(&[i32], &[f64])] = &[
        (&[0, 0], &[7.0]),
        (&[0, 0, 1, 1, 1], &[7.0, 5.0]),
        (&[-1, -1], &[0.0]),
    ];
    for &(keys, expected) in cases {
        let ids = d.upload(keys)?;
        let mut output = d.zeros(expected.len())?;
        // Exclude index construction so even a masked launch can be checked.
        let rows = ids.grouped_rows(None, keys.len(), expected.len(), true)?;
        let before = d.stats().dispatches;
        accumulate(d, keys.len(), &ids, &input, &mut output)?;
        if d.target() != Target::Cpu {
            assert_eq!(
                d.stats().dispatches - before,
                usize::from(rows.active() > 0)
            );
        }
        assert_eq!(output.read()?, expected, "keys={keys:?}");
    }
    Ok(())
}

#[test]
fn grouped_return_skips_only_current_member() -> Result<()> {
    check_returns(&Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn device_grouped_return_skips_only_current_member() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    check_returns(&Device::open(target)?)
}
