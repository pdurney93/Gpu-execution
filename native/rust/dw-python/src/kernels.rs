// SPDX-License-Identifier: AGPL-3.0-only
//! A synchronous Rayon executor for generated CPU kernels. Only a C function
//! pointer and an opaque cookie cross the independently compiled library ABI.
//! Workers never call Python. All borrowing ends at the broadcast barrier.
use dw_core::{worker_pool, ThreadPool};
use pyo3::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[pyclass(frozen)]
pub(crate) struct KernelPool {
    // A stable address even when Python moves its owning handle.
    workers: Box<Workers>,
}

struct Workers {
    pool: ThreadPool,
    batches: [AtomicU64; 3],
    lanes: AtomicU64,
}

type Task = unsafe extern "C" fn(usize, usize) -> bool;

// SAFETY: the Python owner keeps Workers alive through this synchronous call.
// The generated callback partitions the work, proves output independence and
// catches panics in its own library. No Rust trait object crosses this ABI.
unsafe extern "C" fn broadcast(
    workers: usize,
    task: Task,
    cookie: usize,
    lanes: usize,
    mode: usize,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let workers = unsafe { &*(workers as *const Workers) };
        let results = workers
            .pool
            .broadcast(|ctx| unsafe { task(cookie, ctx.index()) });
        if results.iter().all(|ok| *ok) {
            workers.batches[mode].fetch_add(1, Relaxed);
            workers.lanes.fetch_add(lanes as u64, Relaxed);
            true
        } else {
            false
        }
    }))
    .unwrap_or(false)
}

impl KernelPool {
    pub(super) fn workers(&self) -> &ThreadPool {
        &self.workers.pool
    }
}

#[pymethods]
impl KernelPool {
    #[new]
    fn new(threads: usize) -> PyResult<Self> {
        let pool = worker_pool(threads).map_err(super::runtime)?;
        Ok(Self {
            workers: Box::new(Workers {
                pool,
                batches: Default::default(),
                lanes: AtomicU64::new(0),
            }),
        })
    }

    // Private runtime interface. A Team owns this object while the
    // generated code can reference either address.
    fn _abi_v1(&self) -> (usize, usize, usize) {
        (
            self.workers.pool.current_num_threads(),
            std::ptr::from_ref(&*self.workers) as usize,
            broadcast as *const () as usize,
        )
    }

    fn counters(&self) -> (u64, u64, u64, u64) {
        let b = &self.workers.batches;
        (
            b[0].load(Relaxed),
            b[1].load(Relaxed),
            b[2].load(Relaxed),
            self.workers.lanes.load(Relaxed),
        )
    }
}
