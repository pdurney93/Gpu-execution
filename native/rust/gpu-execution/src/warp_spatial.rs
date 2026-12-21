// SPDX-License-Identifier: AGPL-3.0-only
//! CPU calls into the Apache licensed Warp native spatial routines.

unsafe extern "C" {
    fn warp_mesh_eval_position(id: u64, face: i32, u: f32, v: f32, out: *mut f32);
    fn warp_hash_grid_point_id(id: u64, sorted_index: i32) -> i32;
    fn warp_hash_grid_query_new(id: u64, point: *const f32, radius: f32) -> usize;
    fn warp_hash_grid_query_next(handle: usize) -> i32;
    fn warp_hash_grid_query_free(handle: usize);
    fn warp_mesh_query_point(id: u64, point: *const f32, max_dist: f32, out: *mut f32);
    fn warp_mesh_query_ray(
        id: u64,
        origin: *const f32,
        direction: *const f32,
        max_t: f32,
        out: *mut f32,
    );
    fn warp_volume_world_to_index(id: u64, point: *const f32, out: *mut f32);
    fn warp_volume_sample_grad_f(id: u64, point: *const f32, mode: i32, grad: *mut f32) -> f32;
    fn warp_intersect_tri_tri(a: *const f32, b: *const f32) -> i32;
    fn warp_mesh_query_aabb_new(id: u64, lower: *const f32, upper: *const f32) -> usize;
    fn warp_mesh_query_aabb_next(handle: usize) -> i32;
    fn warp_mesh_query_aabb_free(handle: usize);
}

/// Evaluate one triangle position from a Warp CPU mesh handle.
///
/// # Safety boundary
/// Warp mesh IDs are process-local pointers. Callers must pass a live ID from
/// the matching Warp runtime, as Warp's native CPU builtins require.
pub fn mesh_eval_position(id: u64, face: i32, u: f32, v: f32) -> [f32; 3] {
    let mut out = [0.0; 3];
    // The handle follows Warp's native mesh ID contract and is read-only here.
    unsafe { warp_mesh_eval_position(id, face, u, v, out.as_mut_ptr()) };
    out
}

/// Map a sorted hash-grid position to its original point index.
pub fn hash_grid_point_id(id: u64, sorted_index: i32) -> i32 {
    // The handle follows Warp's native hash-grid ID contract.
    unsafe { warp_hash_grid_point_id(id, sorted_index) }
}

/// Begin a CPU hash-grid neighbor query and return its owned cursor handle.
pub fn hash_grid_query_new(id: u64, point: [f32; 3], radius: f32) -> usize {
    // The grid handle follows Warp's native hash-grid ID contract.
    unsafe { warp_hash_grid_query_new(id, point.as_ptr(), radius) }
}

/// Advance a CPU hash-grid query. `-1` signals that the cursor is exhausted.
pub fn hash_grid_query_next(handle: usize) -> i32 {
    unsafe { warp_hash_grid_query_next(handle) }
}

/// Release a CPU hash-grid query cursor.
pub fn hash_grid_query_free(handle: usize) {
    unsafe { warp_hash_grid_query_free(handle) }
}

/// Query the nearest signed mesh point and return result, sign, face, u, v.
pub fn mesh_query_point(id: u64, point: [f32; 3], max_dist: f32) -> [f32; 5] {
    let mut out = [0.0; 5];
    unsafe { warp_mesh_query_point(id, point.as_ptr(), max_dist, out.as_mut_ptr()) };
    out
}

/// Query the nearest mesh ray hit and return result, sign, face, t, u, v, normal.
pub fn mesh_query_ray(id: u64, origin: [f32; 3], direction: [f32; 3], max_t: f32) -> [f32; 9] {
    let mut out = [0.0; 9];
    unsafe {
        warp_mesh_query_ray(
            id,
            origin.as_ptr(),
            direction.as_ptr(),
            max_t,
            out.as_mut_ptr(),
        )
    };
    out
}

/// Transform a world position into NanoVDB index coordinates.
pub fn volume_world_to_index(id: u64, point: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0; 3];
    unsafe { warp_volume_world_to_index(id, point.as_ptr(), out.as_mut_ptr()) };
    out
}

/// Sample a NanoVDB float volume and its gradient.
pub fn volume_sample_grad_f(id: u64, point: [f32; 3], mode: i32) -> [f32; 4] {
    let mut out = [0.0; 4];
    let value =
        unsafe { warp_volume_sample_grad_f(id, point.as_ptr(), mode, out[1..].as_mut_ptr()) };
    out[0] = value;
    out
}

/// Intersect two triangles using Warp's native predicate.
pub fn intersect_tri_tri(a: [f32; 9], b: [f32; 9]) -> i32 {
    unsafe { warp_intersect_tri_tri(a.as_ptr(), b.as_ptr()) }
}

/// Begin a Warp mesh AABB face query.
pub fn mesh_query_aabb_new(id: u64, lower: [f32; 3], upper: [f32; 3]) -> usize {
    unsafe { warp_mesh_query_aabb_new(id, lower.as_ptr(), upper.as_ptr()) }
}

/// Advance a Warp mesh AABB face query. `-1` means exhausted.
pub fn mesh_query_aabb_next(handle: usize) -> i32 {
    unsafe { warp_mesh_query_aabb_next(handle) }
}

/// Release a Warp mesh AABB query cursor.
pub fn mesh_query_aabb_free(handle: usize) {
    unsafe { warp_mesh_query_aabb_free(handle) }
}
