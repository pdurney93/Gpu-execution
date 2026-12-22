// SPDX-License-Identifier: AGPL-3.0-only
//! Checked CPU geometry. Native addresses never enter the instruction stream.
#[cfg(feature = "spatial")]
use execution_ir::op;

#[cfg(feature = "spatial")]
mod native {
    use std::{marker::PhantomData, rc::Rc};

    unsafe extern "C" {
        fn gx_grid(dims: *const i32, points: *const f32, n: i32, width: f32) -> u64;
        fn gx_mesh(points: *const f32, n: i32, indices: *const i32, faces: i32) -> u64;
        fn gx_volume(data: *const u8, length: usize) -> u64;
        fn gx_release(id: u64);
        fn gx_enter() -> bool;
        fn gx_leave();
        fn gx_query(op: i32, id: u64, p: *const f32, out: *mut f64) -> i32;
    }

    /// Owns the registry entry on the creating thread. IDs cannot be reused.
    pub struct Resource(u64, PhantomData<Rc<()>>);
    impl Resource {
        fn owned(id: u64) -> crate::Result<Self> {
            if id == 0 {
                return Err("invalid geometry, grid dimensions or allocation failure".into());
            }
            Ok(Self(id, PhantomData))
        }
        pub fn id(&self) -> u64 { self.0 }

        pub fn grid(dims: [i32; 3], points: &[f32], width: f32) -> crate::Result<Self> {
            crate::Device::check_target(crate::Target::Cpu)?;
            let n = triples(points.len())?;
            // Both inputs are copied synchronously. Each position has three components.
            Self::owned(unsafe { gx_grid(dims.as_ptr(), points.as_ptr(), n, width) })
        }
        pub fn volume(bytes: &[u8]) -> crate::Result<Self> {
            crate::Device::check_target(crate::Target::Cpu)?;
            // The registry copies exactly length bytes before returning.
            Self::owned(unsafe { gx_volume(bytes.as_ptr(), bytes.len()) })
        }
        pub fn mesh(points: &[f32], indices: &[i32]) -> crate::Result<Self> {
            crate::Device::check_target(crate::Target::Cpu)?;
            let n = triples(points.len())?;
            let faces = triples(indices.len())?;
            Self::owned(unsafe { gx_mesh(points.as_ptr(), n, indices.as_ptr(), faces) })
        }
    }
    fn triples(len: usize) -> crate::Result<i32> {
        if !len.is_multiple_of(3) {
            return Err("expected triples".into());
        }
        i32::try_from(len / 3).map_err(|_| "too many triples".into())
    }
    impl Drop for Resource {
        fn drop(&mut self) { unsafe { gx_release(self.0) } }
    }

    pub(crate) struct Worker(PhantomData<Rc<()>>);
    impl Worker {
        pub(crate) fn enter() -> crate::Result<Self> {
            if !unsafe { gx_enter() } { return Err("cannot allocate query scope".into()); }
            Ok(Self(PhantomData))
        }
    }
    impl Drop for Worker {
        fn drop(&mut self) { unsafe { gx_leave() } }
    }
    pub(super) fn query(op: i32, id: u64, input: &[f32; 18], output: &mut [f64; 9]) -> i32 {
        // The ABI reads at most two triangles and writes at most nine components.
        unsafe { gx_query(op, id, input.as_ptr(), output.as_mut_ptr()) }
    }
}
#[cfg(feature = "spatial")]
pub use native::Resource;
#[cfg(feature = "spatial")]
pub(crate) use native::Worker;

#[cfg(not(feature = "spatial"))]
pub(crate) fn spatial(_: u32, _: usize, _: usize, _: &mut [f64], _: usize) -> i32 { 7 }

#[cfg(feature = "spatial")]
pub(crate) fn spatial(inst: u32, a: usize, b: usize, regs: &mut [f64], target: usize) -> i32 {
    // CPU stride is one. Slot zero holds the resumable program counter.
    let first = 1 + (a >> 8);
    let (kind, token, start, count, width) = match inst {
        op::MESH_EVAL_POSITION => (0, regs[first], first + 1, 1, 3),
        op::HASH_GRID_POINT_ID => (1, regs[a + 1], b + 1, 1, 1),
        op::HASH_GRID_QUERY_NEW => (2, regs[first], first + 1, 4, 1),
        op::HASH_GRID_QUERY_NEXT => (3, regs[a + 1], 0, 0, 1),
        op::MESH_QUERY_POINT => (4, regs[first], first + 1, 4, 5),
        op::MESH_QUERY_RAY => (5, regs[first], first + 1, 7, 9),
        op::MESH_AABB_QUERY_NEW => (6, regs[first], first + 1, 6, 1),
        op::MESH_AABB_QUERY_NEXT => (7, regs[a + 1], 0, 0, 1),
        op::VOLUME_WORLD_TO_INDEX => (9, regs[first], first + 1, 3, 3),
        op::VOLUME_SAMPLE_GRAD_F => (10, regs[first], first + 1, 4, 4),
        op::INTERSECT_TRI_TRI => (8, 0.0, first, 18, 1),
        _ => return 7,
    };
    if !(0.0..=9007199254740991.0).contains(&token) || token.fract() != 0.0 {
        return 8;
    }
    let mut input = [0.0f32; 18];
    for i in 0..count { input[i] = regs[start + i] as f32; }
    if (kind == 0 || kind == 1) && (input[0] as f64 != regs[start] || regs[start].fract() != 0.0) {
        return 8;
    }
    if kind == 0 {
        input[1] = regs[target] as f32;
        input[2] = regs[target + 1] as f32;
    }
    let mut output = [0.0; 9];
    let status = native::query(kind, token as u64, &input, &mut output);
    if status == 0 { regs[target..target + width].copy_from_slice(&output[..width]); }
    status
}
