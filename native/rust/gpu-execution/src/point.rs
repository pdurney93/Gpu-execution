// SPDX-License-Identifier: AGPL-3.0-only
//! CPU execution for imported kernels whose only mutable argument is
//! accessed at the current worker index. Every task borrows a disjoint
//! element. No raw pointer, reduction reassociation or copy is needed.
use std::ops::{Index, IndexMut};

pub struct Point<'a, T> {
    index: usize,
    value: &'a mut T,
}

impl<T> Index<usize> for Point<'_, T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, index: usize) -> &T {
        assert_eq!(self.index, index);
        self.value
    }
}

impl<T> IndexMut<usize> for Point<'_, T> {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut T {
        assert_eq!(self.index, index);
        self.value
    }
}

#[cfg(feature = "parallel")]
fn pool() -> Option<&'static rayon::ThreadPool> {
    use std::sync::OnceLock;
    static POOL: OnceLock<(u32, Option<rayon::ThreadPool>)> = OnceLock::new();
    fn create() -> Option<rayon::ThreadPool> {
        let requested = std::env::var("GPU_EXECUTION_CPU_THREADS")
            .ok()?
            .parse::<usize>()
            .ok()?;
        let threads = requested.min(std::thread::available_parallelism().ok()?.get());
        if threads <= 1 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .ok()
    }
    fn initialize() -> (u32, Option<rayon::ThreadPool>) {
        (std::process::id(), create())
    }
    let (owner, workers) = POOL.get_or_init(initialize);
    // Workers are not inherited by a forked Python process.
    if *owner != std::process::id() {
        return None;
    }
    workers.as_ref()
}

#[inline]
pub fn execute<T: Send, F: Fn(usize, Point<'_, T>) + Sync>(output: &mut [T], element: F) {
    #[cfg(feature = "parallel")]
    if output.len() >= 32768 {
        if let Some(workers) = pool() {
            use rayon::prelude::*;
            let task = |(index, value)| element(index, Point { index, value });
            workers.install(|| {
                output
                    .par_iter_mut()
                    .with_min_len(8192)
                    .enumerate()
                    .for_each(task)
            });
            return;
        }
    }
    for (index, value) in output.iter_mut().enumerate() {
        element(index, Point { index, value });
    }
}
