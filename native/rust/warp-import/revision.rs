// SPDX-License-Identifier: AGPL-3.0-only
//! Read provenance without refreshing the repository index. A missing
//! checkout is allowed for compilation but cannot certify run evidence.
use std::{path::Path, process::Command};

pub fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let result = Command::new("git")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .current_dir(dir)
        .args(args)
        .output()
        .ok()?;
    if !result.status.success() {
        return None;
    }
    Some(String::from_utf8(result.stdout).ok()?.trim().to_string())
}
pub fn head(dir: &Path) -> Option<String> {
    git(dir, &["rev-parse", "--verify", "HEAD"])
}
pub fn source(path: &Path) -> Option<String> {
    let dir = if path.is_file() { path.parent()? } else { path };
    let name = if path.is_file() {
        path.file_name()?.to_str()?
    } else {
        "."
    };
    let tracked = git(
        dir,
        &[
            "--literal-pathspecs",
            "ls-files",
            "--error-unmatch",
            "--",
            name,
        ],
    )?;
    if tracked.is_empty() {
        return None;
    }
    let changes = git(
        dir,
        &[
            "--literal-pathspecs",
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--",
            name,
        ],
    )?;
    if !changes.is_empty() {
        return None;
    }
    head(dir)
}
