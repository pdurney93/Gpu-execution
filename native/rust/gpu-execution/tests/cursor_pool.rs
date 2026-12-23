// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "spatial")]
use gpu_execution::{
    checked::{op::*, Binding, Program},
    resident::Resident,
    warp_spatial::Resource,
    Buffer, Device, Result, Target,
};

enum Grid {
    Cpu(Resource),
    Device(Resident),
}
impl Grid {
    fn id(&self) -> u64 {
        match self {
            Self::Cpu(grid) => grid.id(),
            Self::Device(grid) => grid.id(),
        }
    }
}

fn build_grid(d: &Device, dims: [i32; 3], points: &[f32], width: f32) -> Result<Grid> {
    if d.target() == Target::Cpu {
        return Ok(Grid::Cpu(Resource::grid(dims, points, width)?));
    }
    let points = d.upload(points)?;
    Ok(Grid::Device(Resident::grid(&points, dims, width)?))
}

fn drain_cursor(
    code: &mut Vec<[u32; 4]>,
    state: u32,
    result: u32,
    predicate: u32,
    sum: u32,
    count: u32,
    zero: u32,
    one: u32,
) {
    let head = code.len() as u32;
    code.extend([
        [HASH_GRID_QUERY_NEXT, result, state, 0],
        [GE, predicate, result, zero],
    ]);
    let exit = code.len();
    code.extend([
        [BRANCH_ZERO, 0, predicate, 0],
        [I_ADD, sum, sum, result],
        [I_ADD, count, count, one],
        [JUMP, head, 0, 0],
    ]);
    code[exit][1] = code.len() as u32;
}

fn one_site_code() -> Vec<u32> {
    let mut code = vec![
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LITERAL, 2, 1, 0],
        [LITERAL, 3, 1, 0],
        [LOAD, 4, 0, 1],
        [LOAD, 5, 1, 0],
        [LOAD, 6, 2, 0],
        [LOAD, 7, 3, 0],
        [LOAD, 8, 4, 0],
        [LOAD, 9, 5, 0],
        [LOAD, 10, 6, 0],
        [MOV, 12, 4, 0],
        [MOV, 13, 5, 0],
        [MOV, 14, 6, 0],
        [MOV, 15, 7, 0],
        [MOV, 16, 3, 0],
        [MOV, 17, 4, 0],
        [MOV, 18, 8, 0],
        [MOV, 19, 9, 0],
        [MOV, 20, 10, 0],
        [MOV, 21, 3, 0],
        [MOV, 35, 1, 0],
        [I_ADD, 36, 2, 2],
        [I_ADD, 36, 36, 2],
    ];
    let new = code.len();
    code.push([
        HASH_GRID_QUERY_NEW,
        30,
        execution_ir::lanes(12, 5).unwrap(),
        0,
    ]);
    code.push([EQ, 37, 35, 1]);
    let first_exit = code.len();
    code.push([BRANCH_ZERO, 0, 37, 0]);
    code.extend([
        [MOV, 31, 30, 0],
        [MOV, 12, 17, 0],
        [MOV, 13, 18, 0],
        [MOV, 14, 19, 0],
        [MOV, 15, 20, 0],
        [MOV, 16, 21, 0],
    ]);
    let jump_advance = code.len();
    code.push([JUMP, 0, 0, 0]);
    let second = code.len();
    code[first_exit][1] = second as u32;
    code.push([EQ, 37, 35, 2]);
    let second_exit = code.len();
    code.push([BRANCH_ZERO, 0, 37, 0]);
    code.extend([
        [MOV, 32, 30, 0],
        [MOV, 12, 4, 0],
        [MOV, 13, 5, 0],
        [MOV, 14, 6, 0],
        [MOV, 15, 7, 0],
        [MOV, 16, 3, 0],
    ]);
    let advance = code.len();
    code[jump_advance][1] = advance as u32;
    code[second_exit][1] = advance as u32;
    code.extend([[I_ADD, 35, 35, 2], [LT, 37, 35, 36]]);
    let done_exit = code.len();
    code.push([BRANCH_ZERO, 0, 37, 0]);
    code.push([JUMP, new as u32, 0, 0]);
    let done = code.len();
    code[done_exit][1] = done as u32;

    // The same construction site has produced A, B and A again. Earlier
    // generations remain alive in 31 and 32 after state 30 is replaced.
    for (state, sum, count) in [(31, 40, 41), (32, 42, 43), (30, 44, 45)] {
        drain_cursor(&mut code, state, 48, 49, sum, count, 1, 2);
    }
    for (reg, slot) in (40..46).zip(7..13) {
        code.push([STORE, reg, slot, 0]);
    }
    code.push([END, 0, 0, 0]);
    code.concat()
}

fn execute_pool(d: &Device, id: u64, code: &[u32], outputs: &mut [Buffer<i32>; 6]) -> Result<()> {
    let first = [[0f32, 0., 0.], [1., 0., 0.], [-1., 0., 0.]];
    let second = [[0.5f32, 0., 0.], [2., 0., 0.], [-2., 0., 0.]];
    let coordinates = |axis: usize, queries: &[[f32; 3]]| {
        queries.iter().map(|point| point[axis]).collect::<Vec<_>>()
    };
    let ax = d.upload(&coordinates(0, &first))?;
    let ay = d.upload(&coordinates(1, &first))?;
    let az = d.upload(&coordinates(2, &first))?;
    let bx = d.upload(&coordinates(0, &second))?;
    let by = d.upload(&coordinates(1, &second))?;
    let bz = d.upload(&coordinates(2, &second))?;
    let program = Program::new(50, code, &[0., 1.]).with_window_registers(67);
    let [first_sum, first_count, second_sum, second_count, third_sum, third_count] = outputs;
    program.execute(
        d,
        3,
        &mut [
            Binding::Resource(id),
            Binding::Input(&ax, 1, 1),
            Binding::Input(&ay, 1, 1),
            Binding::Input(&az, 1, 1),
            Binding::Input(&bx, 1, 1),
            Binding::Input(&by, 1, 1),
            Binding::Input(&bz, 1, 1),
            Binding::Update(first_sum, 1, 1),
            Binding::Update(first_count, 1, 1),
            Binding::Update(second_sum, 1, 1),
            Binding::Update(second_count, 1, 1),
            Binding::Update(third_sum, 1, 1),
            Binding::Update(third_count, 1, 1),
        ],
    )
}

fn oracle(dims: [i32; 3], points: &[f32], query: [f32; 3], radius: f32) -> (i32, i32) {
    // Warp returns every candidate in the overlapped wrapped cells. It does
    // not apply a Euclidean distance filter inside those cells.
    let mut visited = std::collections::BTreeSet::new();
    let mut lo = [0i32; 3];
    let mut hi = [0i32; 3];
    for axis in 0..3 {
        lo[axis] = ((query[axis] - radius) / radius).floor() as i32;
        hi[axis] = ((query[axis] + radius) / radius).floor() as i32;
    }
    for z in lo[2]..=hi[2].min(lo[2] + dims[2] - 1) {
        for y in lo[1]..=hi[1].min(lo[1] + dims[1] - 1) {
            for x in lo[0]..=hi[0].min(lo[0] + dims[0] - 1) {
                let cx = (x + 1_048_576) % dims[0];
                let cy = (y + 1_048_576) % dims[1];
                let cz = (z + 1_048_576) % dims[2];
                visited.insert((cz * dims[1] + cy) * dims[0] + cx);
            }
        }
    }
    let mut count = 0;
    let mut sum = 0;
    for (id, point) in points.chunks_exact(3).enumerate() {
        let cx = ((point[0] / radius).floor() as i32 + 1_048_576) % dims[0];
        let cy = ((point[1] / radius).floor() as i32 + 1_048_576) % dims[1];
        let cz = ((point[2] / radius).floor() as i32 + 1_048_576) % dims[2];
        if visited.contains(&((cz * dims[1] + cy) * dims[0] + cx)) {
            count += 1;
            sum += id as i32;
        }
    }
    (count, sum)
}

fn exercise(d: &Device) -> Result<()> {
    let points = [
        -0.75f32, 0.25, 0.5, 0., 0., 0., 0.5, 0., 0., 1., 0., 0., 1.5, 0., 0., 2., 0., 0., 0., 1.,
        0., 0., 0., 1., -1., 0., 0.,
    ];
    let dims = [2, 1, 2];
    let grid = build_grid(d, dims, &points, 1.)?;
    let code = one_site_code();
    assert_eq!(
        code.chunks_exact(4)
            .filter(|inst| inst[0] == HASH_GRID_QUERY_NEW)
            .count(),
        1
    );
    let mut outputs = [
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
    ];
    let first = [[0f32, 0., 0.], [1., 0., 0.], [-1., 0., 0.]];
    let second = [[0.5f32, 0., 0.], [2., 0., 0.], [-2., 0., 0.]];
    let mut expected_a = (vec![], vec![]);
    let mut expected_b = (vec![], vec![]);
    for (&a, &b) in first.iter().zip(&second) {
        let (ac, asum) = oracle(dims, &points, a, 1.);
        let (bc, bsum) = oracle(dims, &points, b, 1.);
        expected_a.0.push(asum);
        expected_a.1.push(ac);
        expected_b.0.push(bsum);
        expected_b.1.push(bc);
    }
    for _ in 0..2 {
        for output in &mut outputs {
            output.fill(-77)?;
        }
        execute_pool(d, grid.id(), &code, &mut outputs)?;
        for index in 0..3 {
            let values = [
                expected_a.0[index],
                expected_a.1[index],
                expected_b.0[index],
                expected_b.1[index],
                expected_a.0[index],
                expected_a.1[index],
            ];
            for (output, expected) in outputs.iter().zip(values) {
                assert_eq!(output.read()?[index], expected);
            }
        }
    }
    Ok(())
}

#[test]
fn one_construction_site_retains_three_live_cursors_cpu() -> Result<()> {
    exercise(&Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn one_construction_site_retains_three_live_cursors_device() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(&Device::open(target)?)
}
