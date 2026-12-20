// SPDX-License-Identifier: AGPL-3.0-only
use std::{fs, process::Command};
use warp_import::{audit, audit_with, translate};

const SOURCE: &str = r#"
# This file is parsed as data, never imported during conversion.
raise RuntimeError("host code must not run")
import warp as wp
_TILE = 8

@wp.kernel
def tiles(a: wp.array(dtype=wp.float64), count: int, out: wp.array(dtype=wp.float64)):
    block = wp.tid()
    start = block * _TILE
    end = wp.min(start + _TILE, count)
    total = wp.float64(0.0)
    for j in range(start, end):
        total += a[j]
    out[block] = total

@wp.kernel
def scatter(a: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32)):
    i = wp.tid()
    a[slots[i]] = i

@wp.kernel(enable_backward=False)
def adjust(buf: wp.array(dtype=wp.float64)):
    buf[wp.tid()] += wp.float64(1.0000000000009095)
"#;

#[test]
fn scan_is_independent_and_never_evaluates_host_code() {
    let report = audit(SOURCE).unwrap();
    assert_eq!(report.len(), 3);
    let tiled = report[0].result.as_ref().unwrap();
    assert!(tiled.rust.contains("#[span(v_count)]"));
    assert!(tiled.rust.contains("8i32"));
    assert!(report[1]
        .result
        .as_ref()
        .unwrap_err()
        .contains("scatter writes"));
    assert!(report[1].result.as_ref().unwrap_err().starts_with("line "));
    let adjusted = report[2].result.as_ref().unwrap();
    assert!(adjusted.rust.contains("1.0000000000009095f64"));
    assert!(!adjusted.rust.contains("RuntimeError"));
    assert!(translate(SOURCE, "missing").is_err());
    assert!(translate(&SOURCE.repeat(2), "adjust").is_err());
}

#[test]
fn reject_types_races_mutable_controls_and_unsupported_atomics() {
    for body in [
        "a[i] = a[i + 1]",
        "a[0] = a[0] + wp.float64(1.0)",
        "wp.atomic_add(a, i, wp.float64(1.0))",
        "a[i] = arbitrary(a[i])",
        "a[i] = a[i] + 1",
        "a[i] = a[i] + wp.float32(1.0)",
    ] {
        let source = format!(
            "@wp.kernel\ndef f(a: wp.array(dtype=wp.float64)):\n    i = wp.tid()\n    {body}\n"
        );
        assert!(translate(&source, "f").is_err(), "{body}");
    }
}

#[test]
fn aliases_require_explicit_precision_and_constants_are_part_of_identity() {
    let alias = SOURCE.replace("wp.float64", "WP_FLOAT");
    assert!(translate(&alias, "tiles").is_err());
    let t = audit_with(&alias, Some("f64")).unwrap();
    assert!(t[0].result.is_ok());
    let a = translate(SOURCE, "tiles").unwrap();
    let b = translate(&SOURCE.replace("_TILE = 8", "_TILE = 4"), "tiles").unwrap();
    assert_ne!(a.rust, b.rust);
}

#[test]
fn project_conversion_emits_a_report_and_protects_previous_output() {
    let root = std::env::temp_dir().join(format!("conversion-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    fs::write(root.join("model.py"), SOURCE).unwrap();
    let output = root.join("generated");
    let tool = || Command::new(env!("CARGO_BIN_EXE_warp-import"));
    let strict = tool()
        .arg("audit")
        .arg(&root)
        .arg("--strict")
        .output()
        .unwrap();
    assert!(!strict.status.success());
    let run = || {
        tool()
            .arg("convert")
            .arg(&root)
            .arg(&output)
            .output()
            .unwrap()
    };
    assert!(run().status.success());
    let mapping = fs::read_to_string(output.join("conversion.tsv")).unwrap();
    assert_eq!(mapping.lines().count(), 4);
    assert!(mapping.contains("kernel_0001::adjust"));
    assert!(mapping.contains("unsupported"));
    assert!(!run().status.success());
    assert_eq!(fs::read_to_string(root.join("model.py")).unwrap(), SOURCE);
    fs::remove_dir_all(root).unwrap();
}
