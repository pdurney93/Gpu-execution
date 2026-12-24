// SPDX-License-Identifier: AGPL-3.0-only
//! Arrays read only for shape[0] must not require covering launch dimensions,
//! while element-indexed arrays retain their covering extent checks.
use std::fs;
use warp_import::{audit, Layout};

#[test]
fn shape_only_array_is_independent_not_covering() {
    let source = r#"
import warp as wp

@wp.kernel
def shape_only_query(n: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    out[i] = n.shape[0]

@wp.kernel
def indexed_read(n: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    out[i] = n[i]

@wp.kernel
def shape_and_index_read(n: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if i < n.shape[0]:
        out[i] = n[i]
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("shapes.py");
    fs::write(&file, source).unwrap();
    let findings = audit(source).unwrap();
    let query = findings.iter().find(|f| f.name == "shape_only_query").unwrap().result.as_ref().unwrap();
    let n_arg = query.arguments.iter().find(|a| a.name == "n").unwrap();
    assert_eq!(n_arg.layout, Layout::Shaped { rank: 1 });
    assert!(query.rust.contains("#[independent(1)]"));

    for name in ["indexed_read", "shape_and_index_read"] {
        let t = findings.iter().find(|f| f.name == name).unwrap().result.as_ref().unwrap();
        let n_arg = t.arguments.iter().find(|a| a.name == "n").unwrap();
        assert_eq!(n_arg.layout, Layout::Direct, "{name} must keep covering layout");
    }
}
