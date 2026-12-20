// SPDX-License-Identifier: AGPL-3.0-only
use std::{env, ffi::OsString, path::Path};

/// Share the measurement code with the standalone acceptance drivers.
pub fn python_path<P: AsRef<Path>>(paths: Vec<P>) -> OsString {
    let support = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    env::join_paths(std::iter::once(support.as_path()).chain(paths.iter().map(P::as_ref)))
        .expect("invalid model search path")
}
