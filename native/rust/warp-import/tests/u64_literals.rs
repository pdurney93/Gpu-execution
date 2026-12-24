// SPDX-License-Identifier: AGPL-3.0-only
//! 64-bit integer constructor literals above i32::MAX compile in target type.
use std::fs;
use warp_import::{audit_with_sum_order, SumOrder};

const SRC: &str = r#"
import warp as wp

@wp.func
def splitmix_uniform(seed: wp.uint64, pid: wp.int64) -> wp.float64:
    key = seed ^ (wp.uint64(pid + wp.int64(1)) * wp.uint64(0x9E3779B97F4A7C15))
    z = key + wp.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
    z = z ^ (z >> wp.uint64(31))
    return wp.float64(z >> wp.uint64(12)) * wp.float64(2.220446049250313e-16)

@wp.kernel
def hash_out(seed: wp.array(dtype=wp.uint64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = splitmix_uniform(seed[i], wp.int64(i))
"#;

#[test]
fn uint64_constants_compile_in_target_type() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("rng.py");
    fs::write(&file, SRC).unwrap();
    let audit = audit_with_sum_order(&file, SRC, Some("f64"), None, Some("0"), Some("1"), SumOrder::Tree)
        .unwrap();
    let finding = audit.findings.iter().find(|f| f.name == "hash_out").unwrap();
    let t = finding.result.as_ref().expect("u64 hash kernel should translate");
    assert!(t.rust.contains("u64"), "expected u64 literals in generated code");
}
