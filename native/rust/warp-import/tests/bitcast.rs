// SPDX-License-Identifier: AGPL-3.0-only
//! wp.cast reinterprets scalar bits for equal-width scalar types.
use std::fs;
use warp_import::audit_modes;

#[test]
fn f64_u64_bitcast_translates_standard() {
    let src = r#"
import warp as wp

@wp.kernel
def k(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    bits = wp.cast(x[i], wp.uint64)
    out[i] = wp.cast(bits + wp.uint64(1), wp.float64)
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("bits.py");
    fs::write(&file, src).unwrap();
    let res = audit_modes(&file, src, Some("f64"), None, Some("0"), Some("0")).unwrap();
    let t = res.findings.into_iter().find(|f| f.name == "k").unwrap().result.expect("bitcast translates");
    assert!(!t.checked);
    assert!(t.rust.contains("to_bits"), "missing to_bits in {}", t.rust);
    assert!(t.rust.contains("from_bits"), "missing from_bits in {}", t.rust);
}

#[test]
fn mismatched_width_bitcast_rejected() {
    let src = r#"
import warp as wp

@wp.kernel
def k(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    out[i] = wp.cast(x[i], wp.int32)
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("bad_bits.py");
    fs::write(&file, src).unwrap();
    let res = audit_modes(&file, src, Some("f64"), None, Some("0"), Some("0")).unwrap();
    let f = res.findings.into_iter().find(|f| f.name == "k").unwrap();
    assert!(f.result.is_err(), "width-mismatched bitcast must fail");
}

#[test]
fn checked_resource_and_full_width_seed_have_separate_bindings() {
    let src = r#"
import warp as wp
@wp.kernel
def sample(grid: wp.uint64, seed: wp.uint64, out: wp.array(dtype=wp.uint64)):
    i = wp.tid()
    j = wp.hash_grid_point_id(grid, i)
    out[i] = seed ^ wp.uint64(j)
"#;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sample.py");
    fs::write(&path, src).unwrap();
    let result = audit_modes(&path, src, Some("f64"), None, Some("0"), Some("1")).unwrap();
    let t = result.findings[0].result.as_ref().unwrap();
    assert!(t.checked);
    assert!(t.rust.contains("Resource(v_grid"));
    assert!(t.rust.contains("Scalar(f64::from_bits(v_seed"));
}
