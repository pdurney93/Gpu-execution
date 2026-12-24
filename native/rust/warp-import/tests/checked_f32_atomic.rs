// SPDX-License-Identifier: AGPL-3.0-only
//! Generic untyped arrays with float atomics specialize for both f32 and f64.
use std::fs;
use warp_import::audit_modes;

#[test]
fn generic_f32_atomic_add_produces_fp32_specialization() {
    let src = r#"
import warp as wp

@wp.kernel
def add_vertical_link_residual(upper: wp.array(dtype=wp.int32), lower: wp.array(dtype=wp.int32),
                               conductance: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
                               fixed: wp.array(dtype=wp.int32), x: wp.array(ndim=1),
                               residual: wp.array(ndim=1)):
    edge = wp.tid()
    a, b = upper[edge], lower[edge]
    g = type(x[0])(conductance[edge])
    if active[a] != 0 and fixed[a] == 0:
        wp.atomic_add(residual, a, g * x[b])
    if active[b] != 0 and fixed[b] == 0:
        wp.atomic_add(residual, b, g * x[a])
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("f32_atomic.py");
    fs::write(&file, src).unwrap();
    let res = audit_modes(&file, src, Some("f64"), None, Some("0"), Some("1")).unwrap();
    let t = res
        .findings
        .into_iter()
        .find(|f| f.name == "add_vertical_link_residual")
        .unwrap()
        .result
        .expect("generic f32 atomic_add translates in checked mode");
    assert!(t.checked, "expected checked_parallel for dual scatter atomic kernel");
    assert_eq!(t.generic, Some(5));
    let f32t = t.float32.expect("fp32 variant emitted for generic checked kernel");
    assert!(f32t.checked);
    for name in ["x", "residual"] {
        assert_eq!(f32t.arguments.iter().find(|a| a.name == name).unwrap().ty, "f32");
    }
}
