// SPDX-License-Identifier: AGPL-3.0-only
//! Independent CPU equations for qualification only.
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
mod linear;
pub mod richards;
pub mod sparse;
pub mod surface;
pub mod transport;
fn field(values: &[f64], len: usize, name: &str, minimum: f64) -> Result<()> {
    if values.len() != len || values.iter().any(|&x| !x.is_finite() || x < minimum) {
        return Err(format!(
            "invalid {name}, expected {len} finite values >= {minimum}"
        ));
    }
    Ok(())
}
