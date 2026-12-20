// SPDX-License-Identifier: AGPL-3.0-only
//! Double precision structured flow and its discrete adjoint.
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]
pub type Result<T> = std::result::Result<T, String>;
macro_rules! ensure {
    ($cond:expr,$msg:expr) => {
        if !($cond) {
            return Err($msg.into());
        }
    };
}
mod derivatives;
mod flow;
mod history;
pub use history::HistoryResult;
pub mod kcycle;
pub mod land;
mod linear;
pub mod projection;
pub mod richards;
pub mod routing;
pub mod sequence;
pub mod setup;
pub mod sparse;
pub mod surface;
pub mod terrain;
pub mod warp_setup;
pub use derivatives::*;
pub use flow::*;
pub use linear::Solution;
pub use rayon::{ThreadPool, ThreadPoolBuilder};

/// Build a bounded team for a layered model or a dev kernel executor.
pub fn worker_pool(threads: usize) -> Result<ThreadPool> {
    ensure!(threads > 0 && threads <= 1024, "invalid thread count");
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())
}
