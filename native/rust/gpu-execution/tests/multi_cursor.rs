// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(feature = "spatial")]
use gpu_execution::{
    checked::{execute, op::*, Binding},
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

struct Outputs {
    first_count: Buffer<i32>,
    second_count: Buffer<i32>,
    first_sum: Buffer<i32>,
    second_sum: Buffer<i32>,
    exhausted: Buffer<i32>,
}
impl Outputs {
    fn new(d: &Device, n: usize) -> Result<Self> {
        Ok(Self {
            first_count: d.upload(&vec![-77; n])?,
            second_count: d.upload(&vec![-77; n])?,
            first_sum: d.upload(&vec![-77; n])?,
            second_sum: d.upload(&vec![-77; n])?,
            exhausted: d.upload(&vec![-77; n])?,
        })
    }
    fn reset(&mut self) -> Result<()> {
        for output in [
            &mut self.first_count,
            &mut self.second_count,
            &mut self.first_sum,
            &mut self.second_sum,
            &mut self.exhausted,
        ] {
            output.fill(-77)?;
        }
        Ok(())
    }
    fn assert_unchanged(&self, n: usize) -> Result<()> {
        for output in [
            &self.first_count,
            &self.second_count,
            &self.first_sum,
            &self.second_sum,
            &self.exhausted,
        ] {
            assert_eq!(output.read()?, vec![-77; n]);
        }
        Ok(())
    }
}

fn query_code() -> Vec<u32> {
    let mut code = vec![
        [TID, 0, 0, 0],
        [LITERAL, 2, 0, 0],
        [LITERAL, 3, 1, 0],
        [LITERAL, 4, 2, 0],
        [LOAD, 1, 0, 2],
        [MOV, 10, 1, 0],
        [LOAD, 11, 1, 0],
        [LOAD, 12, 2, 0],
        [LOAD, 13, 3, 0],
        [MOV, 14, 4, 0],
        [MOV, 15, 1, 0],
        [LOAD, 16, 4, 0],
        [LOAD, 17, 5, 0],
        [LOAD, 18, 6, 0],
        [MOV, 19, 4, 0],
        [
            HASH_GRID_QUERY_NEW,
            20,
            execution_ir::lanes(10, 5).unwrap(),
            0,
        ],
        [
            HASH_GRID_QUERY_NEW,
            21,
            execution_ir::lanes(15, 5).unwrap(),
            0,
        ],
    ];
    let outer = code.len();
    code.extend([
        [HASH_GRID_QUERY_NEXT, 22, 20, 0],
        [GE, 28, 22, 2],
        [BRANCH_ZERO, 0, 28, 0],
        [I_ADD, 24, 24, 3],
        [I_ADD, 26, 26, 22],
    ]);
    let outer_exit = code.len() - 3;
    let inner = code.len();
    code.extend([
        [HASH_GRID_QUERY_NEXT, 23, 21, 0],
        [GE, 29, 23, 2],
        [BRANCH_ZERO, 0, 29, 0],
        [I_ADD, 25, 25, 3],
        [I_ADD, 27, 27, 23],
        [JUMP, inner as u32, 0, 0],
    ]);
    let inner_exit = code.len() - 4;
    code[inner_exit][1] = code.len() as u32;
    code.push([JUMP, outer as u32, 0, 0]);
    code[outer_exit][1] = code.len() as u32;

    // Reuse the first state register after its cursor is exhausted. The
    // second cursor remains live enough to prove repeated exhaustion.
    code.push([
        HASH_GRID_QUERY_NEW,
        20,
        execution_ir::lanes(10, 5).unwrap(),
        0,
    ]);
    let repeated = code.len();
    code.extend([
        [HASH_GRID_QUERY_NEXT, 22, 20, 0],
        [GE, 28, 22, 2],
        [BRANCH_ZERO, 0, 28, 0],
        [I_ADD, 24, 24, 3],
        [I_ADD, 26, 26, 22],
        [JUMP, repeated as u32, 0, 0],
    ]);
    let repeated_exit = code.len() - 4;
    code[repeated_exit][1] = code.len() as u32;
    code.extend([
        [HASH_GRID_QUERY_NEXT, 23, 21, 0],
        [GE, 29, 23, 2],
        [HASH_GRID_QUERY_NEXT, 22, 20, 0],
        [GE, 28, 22, 2],
        [I_ADD, 29, 29, 28],
        [STORE, 24, 7, 0],
        [STORE, 25, 8, 0],
        [STORE, 26, 9, 0],
        [STORE, 27, 10, 0],
        [STORE, 29, 11, 0],
        [END, 0, 0, 0],
    ]);
    code.concat()
}

fn execute_queries(
    d: &Device,
    id: u64,
    first: &[[f32; 3]],
    second: &[[f32; 3]],
    radius: f32,
    outputs: &mut Outputs,
) -> Result<()> {
    assert_eq!(first.len(), second.len());
    let coordinates = |axis: usize, queries: &[[f32; 3]]| {
        queries.iter().map(|point| point[axis]).collect::<Vec<_>>()
    };
    let ax = d.upload(&coordinates(0, first))?;
    let ay = d.upload(&coordinates(1, first))?;
    let az = d.upload(&coordinates(2, first))?;
    let bx = d.upload(&coordinates(0, second))?;
    let by = d.upload(&coordinates(1, second))?;
    let bz = d.upload(&coordinates(2, second))?;
    execute(
        d,
        first.len(),
        30,
        &query_code(),
        &[0., 1., radius as f64],
        &mut [
            Binding::Resource(id),
            Binding::Input(&ax, 1, 1),
            Binding::Input(&ay, 1, 1),
            Binding::Input(&az, 1, 1),
            Binding::Input(&bx, 1, 1),
            Binding::Input(&by, 1, 1),
            Binding::Input(&bz, 1, 1),
            Binding::Update(&mut outputs.first_count, 1, 1),
            Binding::Update(&mut outputs.second_count, 1, 1),
            Binding::Update(&mut outputs.first_sum, 1, 1),
            Binding::Update(&mut outputs.second_sum, 1, 1),
            Binding::Update(&mut outputs.exhausted, 1, 1),
        ],
    )
}

fn oracle(dims: [i32; 3], points: &[f32], query: [f32; 3], radius: f32) -> (i32, i32) {
    // Warp iterates every point in the wrapped cells touched by the query.
    // It does not apply a Euclidean distance filter inside those cells.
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

fn check_case(
    d: &Device,
    dims: [i32; 3],
    points: &[f32],
    first: &[[f32; 3]],
    second: &[[f32; 3]],
    radius: f32,
) -> Result<()> {
    let grid = build_grid(d, dims, points, radius)?;
    let mut outputs = Outputs::new(d, first.len())?;
    // Repeat the complete launch to catch state leaking between launches.
    for _ in 0..2 {
        outputs.reset()?;
        execute_queries(d, grid.id(), first, second, radius, &mut outputs)?;
        let mut expected_first_count = vec![];
        let mut expected_first_sum = vec![];
        let mut expected_second_count = vec![];
        let mut expected_second_sum = vec![];
        for (&a, &b) in first.iter().zip(second) {
            let (ac, asum) = oracle(dims, points, a, radius);
            let (bc, bsum) = oracle(dims, points, b, radius);
            expected_first_count.push(2 * ac);
            expected_first_sum.push(2 * asum);
            expected_second_count.push(bc);
            expected_second_sum.push(bsum);
        }
        assert_eq!(outputs.first_count.read()?, expected_first_count);
        assert_eq!(outputs.first_sum.read()?, expected_first_sum);
        assert_eq!(outputs.second_count.read()?, expected_second_count);
        assert_eq!(outputs.second_sum.read()?, expected_second_sum);
        assert_eq!(outputs.exhausted.read()?, vec![0; first.len()]);
    }
    Ok(())
}

fn exercise(d: &Device) -> Result<()> {
    let points = [
        -0.75, 0.25, 0.5, 0., 0., 0., 0.5, 0., 0., 1., 0., 0., 1.5, 0., 0., 2., 0., 0., 0., 1., 0.,
        0., 0., 1., -1., 0., 0.,
    ];
    let first = [
        [0., 0., 0.],
        [1., 0., 0.],
        [-1., 0., 0.],
        [0., 1., 0.],
        [4., 0., 0.],
        [0.25, 0.25, 0.25],
    ];
    let second = [
        [0.5, 0., 0.],
        [1., 0., 0.],
        [2., 0., 0.],
        [0., 0., 1.],
        [-4., 0., 0.],
        [0.75, -0.25, 0.5],
    ];
    check_case(d, [2, 1, 2], &points, &first, &second, 1.)?;
    check_case(
        d,
        [1, 1, 1],
        &[],
        &[[0., 0., 0.], [1., 1., 1.]],
        &[[0., 0., 0.], [-1., 0., 0.]],
        1.,
    )?;

    // A stale resource fails before publication, including after the new
    // multi-cursor scratch allocation has been sized.
    let grid = build_grid(d, [2, 1, 2], &points, 1.)?;
    let id = grid.id();
    let mut outputs = Outputs::new(d, first.len())?;
    drop(grid);
    let error = execute_queries(d, id, &first, &second, 1., &mut outputs).unwrap_err();
    assert!(error.contains("stale"), "{error}");
    outputs.assert_unchanged(first.len())
}

#[test]
fn nested_repeated_and_empty_cursors_match_brute_force_cpu() -> Result<()> {
    exercise(&Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn nested_repeated_and_empty_cursors_match_brute_force_device() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise(&Device::open(target)?)
}
