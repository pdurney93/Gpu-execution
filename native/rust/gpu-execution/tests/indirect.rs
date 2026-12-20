// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "vulkan")]
use cubecl::prelude::*;
use gpu_execution::{accelerator::RawBuffer, cubecl, Device, Result, Target};
fn device() -> Result<Device> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert!(matches!(
        target,
        Target::Vulkan | Target::VulkanIndex(_) | Target::VulkanSoftware | Target::Arc
    ));
    Device::open(target)
}
#[cube(launch)]
fn select_grid(flag: &[i32], grid: &mut [u32]) {
    let mut x = 0u32;
    if flag[0] != 0i32 {
        x = 3u32;
    }
    grid[0] = x;
    grid[1] = 1u32;
    grid[2] = 1u32;
}
#[cube(launch)]
fn increment(values: &mut [i32]) {
    let i = ABSOLUTE_POS;
    if i < values.len() {
        values[i] += 1i32;
    }
}
#[test]
#[ignore = "requires an explicit accelerator"]
fn indirect_counts() -> Result<()> {
    let d = device()?;
    let client = &d.accelerator().unwrap().client;
    let flag = RawBuffer::upload(client, &[1i32]);
    let grid = RawBuffer::<u32>::new(client, 3);
    let values = RawBuffer::upload(client, &[0i32; 131]);
    for i in [0, 0, 1, 0, 1] {
        flag.write(client, &[i]);
        enqueue(client, &flag, &grid, &values);
    }
    assert_eq!(values.read(client)?, vec![2; 131]);
    Ok(())
}

fn enqueue(client: &Client, flag: &RawBuffer<i32>, grid: &RawBuffer<u32>, values: &RawBuffer<i32>) {
    select_grid::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        flag.arg(),
        grid.arg(),
    );
    increment::launch(
        client,
        CubeCount::Dynamic(grid.handle().binding()),
        CubeDim::new_1d(64),
        values.arg(),
    );
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn retained_indirect_counts() -> Result<()> {
    let d = device()?;
    let client = &d.accelerator().unwrap().client;
    let flag = RawBuffer::upload(client, &[0i32]);
    let grid = RawBuffer::<u32>::new(client, 3);
    let values = RawBuffer::upload(client, &[0i32; 131]);
    client.graph_prepare().expect("prepare reusable dispatches");
    enqueue(client, &flag, &grid, &values);
    assert_eq!(values.read(client)?, vec![0; 131]);
    client.start_capture().expect("start graph");
    enqueue(client, &flag, &grid, &values);
    let graph = client.stop_capture().expect("retain graph");
    for i in [0, 1, 0, 0, 1, 1, 0] {
        flag.write(client, &[i]);
        // SAFETY: all three handles are retained until the final synchronous
        // read below. Writes, capture and replay use one client and stream.
        unsafe { graph.replay() }.expect("enqueue stored dispatches");
    }
    assert_eq!(values.read(client)?, vec![3; 131]);
    Ok(())
}

#[gpu_execution::kernel]
fn affine(i: usize, values: &mut [i32], delta: i32) {
    values[i] += delta;
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn predicate_snapshot() -> Result<()> {
    let d = device()?;
    let mut condition = d.upload(&[u32::MAX])?;
    let mut values = d.zeros(131)?;
    let foreign = Device::cpu().upload(&[1i32])?;
    assert!(d.indirect_branches(&foreign, &[131]).is_err());
    assert!(d.indirect_branches(&d.upload(&[2.0f32])?, &[131]).is_err());
    assert!(d.indirect_branches(&d.upload(&[2, 1])?, &[131]).is_err());
    let before = d.stats();
    let (take, skip) = d.indirect_branches(&condition, &[1, 131, 131])?;
    // An edit after grid preparation must not shrink the physical launch.
    d.set_strategy(Some(gpu_execution::tuning::Strategy::linear(32, 1)))?;
    condition.fill(0)?;
    affine(&take, 131, &mut values, 3)?;
    affine(&skip, 131, &mut values, 5)?;
    affine(&take, 1, &mut values, 7)?;
    assert!(affine(&take, 10, &mut values, 1).is_err());
    let after = d.stats();
    assert_eq!(after.predicate_dispatches - before.predicate_dispatches, 1);
    assert_eq!(after.indirect_submissions - before.indirect_submissions, 3);
    assert_eq!(after.d2h_bytes, before.d2h_bytes);
    let mut expected = vec![3; 131];
    expected[0] = 10;
    assert_eq!(values.read()?, expected);
    Ok(())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn reusable_grids_cover_partial_groups_and_changing_conditions() -> Result<()> {
    let d = device()?;
    for sizes in [&[][..], &[0], &[1, i32::MAX as usize + 1]] {
        assert!(d.indirect_plan(sizes).is_err());
    }
    let mut values = d.zeros(337)?;
    let mut condition = d.upload(&[1i32])?;
    let mut plan = d.indirect_plan(&[337, 3, 129, 3])?;
    assert!(plan.update(&Device::cpu().upload(&[1i32])?).is_err());
    assert!(plan.update(&d.upload(&[1i32, 0])?).is_err());
    let before = d.stats();
    for flag in [0, -1, 0, 1] {
        condition.fill(flag)?;
        let (yes, no) = plan.update(&condition)?;
        affine(yes, 3, &mut values, 10)?;
        affine(no, 337, &mut values, 1)?;
        affine(yes, 129, &mut values, 2)?;
    }
    let after = d.stats();
    assert_eq!(after.predicate_dispatches - before.predicate_dispatches, 4);
    assert_eq!(after.d2h_bytes, before.d2h_bytes);
    assert_eq!(after.scratch_hits, before.scratch_hits);
    assert_eq!(after.allocations, before.allocations);
    let mut expected = vec![2; 337];
    expected[..129].fill(6);
    expected[..3].fill(26);
    assert_eq!(values.read()?, expected);
    Ok(())
}
