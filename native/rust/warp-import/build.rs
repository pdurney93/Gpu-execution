// SPDX-License-Identifier: AGPL-3.0-only
mod revision;
use std::{env, path::PathBuf};
fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let mut commit = "unversioned".to_string();
    if let Some(id) = revision::head(&root) {
        let mut tree = root.as_path();
        if let Some(parent) = root.parent() {
            if parent.join("gpu-execution").is_dir() {
                tree = parent;
            }
        }
        println!("cargo:rerun-if-changed={}", tree.display());
        if revision::source(tree) == Some(id.clone()) {
            commit = id;
        } else {
            commit = format!("{id}-dirty");
        }
        watch_git(&root, "HEAD");
        if let Some(branch) = revision::git(&root, &["symbolic-ref", "-q", "HEAD"]) {
            watch_git(&root, &branch);
        }
    }
    for path in ["build.rs", "revision.rs", "Cargo.toml", "src"] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rustc-env=WARP_ENGINE_REVISION={commit}");
}
fn watch_git(root: &std::path::Path, key: &str) {
    if let Some(path) = revision::git(root, &["rev-parse", "--git-path", key]) {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }
}
