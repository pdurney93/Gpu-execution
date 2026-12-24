// SPDX-License-Identifier: AGPL-3.0-only
//! Checked dynamic-index i32 atomic_min and atomic_cas translate and type.
use std::fs;
use warp_import::{audit_with_sum_order, SumOrder};

#[test]
fn dynamic_atomic_min_and_cas_translate_checked() {
    let src = r#"
import warp as wp

@wp.func
def root(cell: int, parent: wp.array(dtype=wp.int32)) -> int:
    previous = wp.atomic_min(parent, cell, cell)
    while previous != cell:
        wp.atomic_min(parent, cell, previous)
        previous = previous
    return cell

@wp.kernel
def k(parent: wp.array(dtype=wp.int32), links: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    idx = links[i]
    if idx != i:
        prev = wp.atomic_cas(parent, idx, idx, i)
        old = wp.atomic_min(parent, i, prev)
        out[i] = old + prev + root(i, parent)
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("atom.py");
    fs::write(&file, src).unwrap();
    let res = audit_with_sum_order(&file, src, Some("f64"), None, Some("0"), Some("1"), SumOrder::Tree).unwrap();
    let t = res.findings.into_iter().find(|f| f.name == "k").unwrap().result.expect("dynamic atomic_min and atomic_cas should translate");
    assert!(t.checked, "kernel with while loop and atomics should use checked_parallel");
}
