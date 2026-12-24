// SPDX-License-Identifier: AGPL-3.0-only
//! Sibling length-guarded read-only rank-1 arrays accept None bindings.
use std::fs;
use warp_import::{audit_modes, Layout};

fn layout_of(src: &str, kernel: &str, arg: &str) -> Layout {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("sib.py");
    fs::write(&file, src).unwrap();
    let res = audit_modes(&file, src, Some("f64"), None, Some("0"), Some("0")).unwrap();
    let t = res
        .findings
        .into_iter()
        .find(|f| f.name == kernel)
        .unwrap()
        .result
        .expect("kernel translates");
    t.arguments
        .iter()
        .find(|a| a.name == arg && a.field.is_none())
        .unwrap()
        .layout
        .clone()
}

#[test]
fn direct_sibling_guard_marks_vals_optional() {
    let src = r#"
import warp as wp

@wp.kernel
def k(g: wp.array(dtype=wp.int32), vals: wp.array(dtype=wp.float64), entry: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if g.shape[0] > 0:
        idx = entry[i]
        out[i] = vals[idx] + wp.float64(g[0])
"#;
    assert_eq!(layout_of(src, "k", "g"), Layout::Optional);
    assert_eq!(layout_of(src, "k", "vals"), Layout::Optional);
}

#[test]
fn unguarded_vals_read_stays_shaped() {
    let src = r#"
import warp as wp

@wp.kernel
def k(g: wp.array(dtype=wp.int32), vals: wp.array(dtype=wp.float64), entry: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if g.shape[0] > 0:
        out[i] = wp.float64(g[0])
    idx = entry[i]
    out[i] = out[i] + vals[idx]
"#;
    assert_eq!(layout_of(src, "k", "vals"), Layout::Shaped { rank: 1 });
}

#[test]
fn helper_sibling_guard_marks_vals_optional() {
    let src = r#"
import warp as wp

@wp.func
def merit(g: wp.array(dtype=wp.int32), vals: wp.array(dtype=wp.float64), entry: wp.array(dtype=wp.int32), i: int) -> wp.float64:
    s = wp.float64(0.0)
    if g.shape[0] > 0:
        idx = entry[i]
        s = vals[idx] + wp.float64(g[0])
    return s

@wp.kernel
def k(g: wp.array(dtype=wp.int32), vals: wp.array(dtype=wp.float64), entry: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = merit(g, vals, entry, i)
"#;
    assert_eq!(layout_of(src, "k", "g"), Layout::Optional);
    assert_eq!(layout_of(src, "k", "vals"), Layout::Optional);
}
