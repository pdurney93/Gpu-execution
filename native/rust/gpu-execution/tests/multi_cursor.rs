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

fn build_mesh(d: &Device, points: &[f32], indices: &[i32]) -> Result<Grid> {
    if d.target() == Target::Cpu {
        return Ok(Grid::Cpu(Resource::mesh(points, indices)?));
    }
    let points = d.upload(points)?;
    let indices = d.upload(indices)?;
    Ok(Grid::Device(Resident::mesh(&points, &indices)?))
}

// Registers 15..19 hold the grid query and 20..26 hold the mesh query.
// State register 27 is deliberately reused for both cursor kinds.
fn mixed_code(wrong_kind: bool) -> Vec<u32> {
    let mut code = vec![
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LITERAL, 2, 1, 0],
        [LOAD, 4, 0, 1],
        [LOAD, 5, 1, 1],
        [LOAD, 6, 2, 0],
        [LOAD, 7, 3, 0],
        [LOAD, 8, 4, 0],
        [LOAD, 9, 5, 0],
        [LOAD, 10, 6, 0],
        [LOAD, 11, 7, 0],
        [LOAD, 12, 8, 0],
        [LOAD, 13, 9, 0],
        [LOAD, 14, 10, 0],
        [MOV, 15, 4, 0],
        [MOV, 16, 6, 0],
        [MOV, 17, 7, 0],
        [MOV, 18, 8, 0],
        [MOV, 19, 2, 0],
        [MOV, 20, 5, 0],
        [MOV, 21, 9, 0],
        [MOV, 22, 10, 0],
        [MOV, 23, 11, 0],
        [MOV, 24, 12, 0],
        [MOV, 25, 13, 0],
        [MOV, 26, 14, 0],
        [
            HASH_GRID_QUERY_NEW,
            27,
            execution_ir::lanes(15, 5).unwrap(),
            0,
        ],
        [
            MESH_AABB_QUERY_NEW,
            28,
            execution_ir::lanes(20, 7).unwrap(),
            0,
        ],
    ];
    if wrong_kind {
        code.extend([
            [HASH_GRID_QUERY_NEXT, 29, 28, 0],
            [STORE, 29, 11, 0],
            [END, 0, 0, 0],
        ]);
        return code.concat();
    }
    code.extend([
        [MOV, 29, 1, 0],
        [MOV, 30, 1, 0],
        [MOV, 31, 1, 0],
        [MOV, 32, 1, 0],
    ]);
    let outer = code.len();
    code.extend([
        [HASH_GRID_QUERY_NEXT, 33, 27, 0],
        [GE, 34, 33, 1],
        [BRANCH_ZERO, 0, 34, 0],
        [I_ADD, 29, 29, 33],
    ]);
    let outer_exit = code.len() - 2;
    let inner = code.len();
    code.extend([
        [MESH_AABB_QUERY_NEXT, 35, 28, 0],
        [GE, 36, 35, 1],
        [BRANCH_ZERO, 0, 36, 0],
        [I_ADD, 30, 30, 35],
        [JUMP, inner as u32, 0, 0],
    ]);
    let inner_exit = code.len() - 3;
    code[inner_exit][1] = code.len() as u32;
    code.push([JUMP, outer as u32, 0, 0]);
    code[outer_exit][1] = code.len() as u32;

    // Replace the exhausted grid state with a mesh cursor on the same
    // register. The original mesh cursor remains independent in slot 28.
    code.push([
        MESH_AABB_QUERY_NEW,
        27,
        execution_ir::lanes(20, 7).unwrap(),
        0,
    ]);
    let repeated = code.len();
    code.extend([
        [MESH_AABB_QUERY_NEXT, 33, 27, 0],
        [GE, 34, 33, 1],
        [BRANCH_ZERO, 0, 34, 0],
        [I_ADD, 32, 32, 33],
        [JUMP, repeated as u32, 0, 0],
    ]);
    let repeated_exit = code.len() - 3;
    code[repeated_exit][1] = code.len() as u32;
    code.extend([
        [MESH_AABB_QUERY_NEXT, 33, 27, 0],
        [GE, 34, 33, 1],
        [MESH_AABB_QUERY_NEXT, 35, 28, 0],
        [GE, 36, 35, 1],
        [I_ADD, 31, 31, 34],
        [I_ADD, 31, 31, 36],
        [STORE, 29, 11, 0],
        [STORE, 30, 12, 0],
        [STORE, 32, 13, 0],
        [STORE, 31, 14, 0],
        [END, 0, 0, 0],
    ]);
    code.concat()
}

fn execute_mixed(
    d: &Device,
    grid: u64,
    mesh: u64,
    code: &[u32],
    outputs: &mut [Buffer<i32>; 4],
) -> Result<()> {
    let qx = d.upload(&[0f32, 2.])?;
    let qy = d.upload(&[0f32, 0.])?;
    let qz = d.upload(&[0f32, 0.])?;
    let lx = d.upload(&[-0.25f32, 1.75])?;
    let ly = d.upload(&[-0.25f32, -0.25])?;
    let lz = d.upload(&[-0.25f32, -0.25])?;
    let ux = d.upload(&[0.25f32, 2.25])?;
    let uy = d.upload(&[0.25f32, 0.25])?;
    let uz = d.upload(&[0.25f32, 0.25])?;
    let [grid_sum, mesh_sum, repeated_sum, exhausted] = outputs;
    execute(
        d,
        2,
        37,
        code,
        &[0., 1.],
        &mut [
            Binding::Resource(grid),
            Binding::Resource(mesh),
            Binding::Input(&qx, 1, 1),
            Binding::Input(&qy, 1, 1),
            Binding::Input(&qz, 1, 1),
            Binding::Input(&lx, 1, 1),
            Binding::Input(&ly, 1, 1),
            Binding::Input(&lz, 1, 1),
            Binding::Input(&ux, 1, 1),
            Binding::Input(&uy, 1, 1),
            Binding::Input(&uz, 1, 1),
            Binding::Update(grid_sum, 1, 1),
            Binding::Update(mesh_sum, 1, 1),
            Binding::Update(repeated_sum, 1, 1),
            Binding::Update(exhausted, 1, 1),
        ],
    )
}

fn mesh_sum(points: &[f32], indices: &[i32], lower: [f32; 3], upper: [f32; 3]) -> i32 {
    let mut sum = 0;
    for (face, triangle) in indices.chunks_exact(3).enumerate() {
        let mut overlaps = true;
        for axis in 0..3 {
            let a = points[triangle[0] as usize * 3 + axis];
            let b = points[triangle[1] as usize * 3 + axis];
            let c = points[triangle[2] as usize * 3 + axis];
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            overlaps &= hi >= lower[axis] && lo <= upper[axis];
        }
        if overlaps {
            sum += face as i32;
        }
    }
    sum
}

fn exercise_mixed(d: &Device) -> Result<()> {
    let grid_points = [0f32, 0., 0., 1., 0., 0., 2., 0., 0.];
    let mesh_points = [
        0f32, 0., 0., 1., 0., 0., 0., 1., 0., 2., 0., 0., 3., 0., 0., 2., 1., 0., 0., 0., 0., 0.,
        0., 0., 0., 0., 0.,
    ];
    // Face two collapses to a point at the origin and remains an AABB candidate.
    let indices = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    // Empty construction is rejected consistently before any query is launched.
    assert!(build_mesh(d, &[], &[]).is_err());
    assert!(build_mesh(d, &mesh_points, &[]).is_err());
    let grid = build_grid(d, [4, 1, 1], &grid_points, 1.)?;
    let mesh = build_mesh(d, &mesh_points, &indices)?;
    let mut outputs = [
        d.upload(&[-77i32; 2])?,
        d.upload(&[-77i32; 2])?,
        d.upload(&[-77i32; 2])?,
        d.upload(&[-77i32; 2])?,
    ];
    let expected_grid = [
        oracle([4, 1, 1], &grid_points, [0., 0., 0.], 1.).1,
        oracle([4, 1, 1], &grid_points, [2., 0., 0.], 1.).1,
    ];
    let expected_mesh = [
        mesh_sum(
            &mesh_points,
            &indices,
            [-0.25, -0.25, -0.25],
            [0.25, 0.25, 0.25],
        ),
        mesh_sum(
            &mesh_points,
            &indices,
            [1.75, -0.25, -0.25],
            [2.25, 0.25, 0.25],
        ),
    ];
    for _ in 0..2 {
        for output in &mut outputs {
            output.fill(-77)?;
        }
        execute_mixed(d, grid.id(), mesh.id(), &mixed_code(false), &mut outputs)?;
        assert_eq!(outputs[0].read()?, expected_grid);
        assert_eq!(outputs[1].read()?, expected_mesh);
        assert_eq!(outputs[2].read()?, expected_mesh);
        assert_eq!(outputs[3].read()?, [0, 0]);
    }

    // A mesh state register cannot be advanced through the grid opcode.
    // Both implementations must reject it before publishing any output.
    for output in &mut outputs {
        output.fill(-77)?;
    }
    let error =
        execute_mixed(d, grid.id(), mesh.id(), &mixed_code(true), &mut outputs).unwrap_err();
    assert!(error.contains("cursor"), "{error}");
    for output in &outputs {
        assert_eq!(output.read()?, [-77, -77]);
    }
    Ok(())
}

#[test]
fn mixed_cursor_kinds_and_cross_kind_rollback_cpu() -> Result<()> {
    exercise_mixed(&Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn mixed_cursor_kinds_and_cross_kind_rollback_device() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise_mixed(&Device::open(target)?)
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

fn identity_code() -> Vec<u32> {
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
        [
            HASH_GRID_QUERY_NEW,
            30,
            execution_ir::lanes(12, 5).unwrap(),
            0,
        ],
        [MOV, 31, 30, 0],
        [
            HASH_GRID_QUERY_NEW,
            32,
            execution_ir::lanes(17, 5).unwrap(),
            0,
        ],
    ];
    for (state, sum, count) in [(31, 40, 41), (30, 40, 41), (32, 42, 43)] {
        drain_cursor(&mut code, state, 48, 49, sum, count, 1, 2);
    }
    code.extend([
        [
            HASH_GRID_QUERY_NEW,
            33,
            execution_ir::lanes(12, 5).unwrap(),
            0,
        ],
        [MOV, 34, 33, 0],
        [
            HASH_GRID_QUERY_NEW,
            33,
            execution_ir::lanes(17, 5).unwrap(),
            0,
        ],
    ]);
    for (state, sum, count) in [(34, 44, 45), (33, 46, 47)] {
        drain_cursor(&mut code, state, 48, 49, sum, count, 1, 2);
    }
    for (reg, slot) in (40..48).zip(7..15) {
        code.push([STORE, reg, slot, 0]);
    }
    code.push([END, 0, 0, 0]);
    code.concat()
}

fn stale_handle_code() -> Vec<u32> {
    [
        [TID, 0, 0, 0],
        [LITERAL, 1, 0, 0],
        [LITERAL, 2, 1, 0],
        [LITERAL, 3, 1, 0],
        [LOAD, 4, 0, 1],
        [LOAD, 5, 1, 0],
        [LOAD, 6, 2, 0],
        [LOAD, 7, 3, 0],
        [MOV, 12, 4, 0],
        [MOV, 13, 5, 0],
        [MOV, 14, 6, 0],
        [MOV, 15, 7, 0],
        [MOV, 16, 3, 0],
        [
            HASH_GRID_QUERY_NEW,
            30,
            execution_ir::lanes(12, 5).unwrap(),
            0,
        ],
        // Replace the cursor token with the resource handle itself.
        [LOAD, 30, 0, 1],
        [HASH_GRID_QUERY_NEXT, 48, 30, 0],
        [STORE, 48, 7, 0],
        [END, 0, 0, 0],
    ]
    .concat()
}

fn execute_identity(
    d: &Device,
    id: u64,
    code: &[u32],
    outputs: &mut [Buffer<i32>; 8],
) -> Result<()> {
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
    let [first_sum, first_count, second_sum, second_count, alias_sum, alias_count, replacement_sum, replacement_count] =
        outputs;
    execute(
        d,
        3,
        50,
        code,
        &[0., 1.],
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
            Binding::Update(alias_sum, 1, 1),
            Binding::Update(alias_count, 1, 1),
            Binding::Update(replacement_sum, 1, 1),
            Binding::Update(replacement_count, 1, 1),
        ],
    )
}

fn exercise_identity(d: &Device) -> Result<()> {
    let points = [
        -0.75f32, 0.25, 0.5, 0., 0., 0., 0.5, 0., 0., 1., 0., 0., 1.5, 0., 0., 2., 0., 0., 0., 1.,
        0., 0., 0., 1., -1., 0., 0.,
    ];
    let dims = [2, 1, 2];
    let grid = build_grid(d, dims, &points, 1.)?;
    let mut outputs = [
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
        d.upload(&[-77i32; 3])?,
    ];
    let first_queries = [[0f32, 0., 0.], [1., 0., 0.], [-1., 0., 0.]];
    let second_queries = [[0.5f32, 0., 0.], [2., 0., 0.], [-2., 0., 0.]];
    let mut expected_a = (vec![], vec![]);
    let mut expected_b = (vec![], vec![]);
    for (&a, &b) in first_queries.iter().zip(&second_queries) {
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
        execute_identity(d, grid.id(), &identity_code(), &mut outputs)?;
        for index in 0..3 {
            let values = [
                expected_a.0[index],
                expected_a.1[index],
                expected_b.0[index],
                expected_b.1[index],
                expected_a.0[index],
                expected_a.1[index],
                expected_b.0[index],
                expected_b.1[index],
            ];
            for (output, expected) in outputs.iter().zip(values) {
                assert_eq!(output.read()?[index], expected);
            }
        }
    }

    for output in &mut outputs {
        output.fill(-77)?;
    }
    let error = execute_identity(d, grid.id(), &stale_handle_code(), &mut outputs).unwrap_err();
    assert!(error.contains("cursor"), "{error}");
    for output in &outputs {
        assert_eq!(output.read()?, vec![-77; 3]);
    }
    Ok(())
}

#[test]
fn cursor_alias_lifetime_and_register_overwrite_cpu() -> Result<()> {
    exercise_identity(&Device::cpu())
}

#[test]
#[ignore = "requires an explicit accelerator"]
fn cursor_alias_lifetime_and_register_overwrite_device() -> Result<()> {
    let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
    assert_ne!(target, Target::Cpu);
    exercise_identity(&Device::open(target)?)
}
