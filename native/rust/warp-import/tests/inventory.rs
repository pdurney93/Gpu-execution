// SPDX-License-Identifier: AGPL-3.0-only
use serde_json::Value;
use std::{fs, process::Command};

#[test]
fn imported_decorator_discovery_is_independent_of_comments() {
    let scratch = tempfile::tempdir().unwrap();
    let package = scratch.path().join("registration");
    fs::create_dir(&package).unwrap();
    fs::write(package.join("__init__.py"), "").unwrap();
    fs::write(
        package.join("ops.py"),
        r#"import warp as wp

def register(fn):
    return wp.kernel(fn)

@wp.kernel
def direct(arr: wp.array(dtype=int)):
    i = wp.tid()
    arr[i] = i
"#,
    )
    .unwrap();
    for (index, note) in ["", "# kernel", "# @wp.kernel"].iter().enumerate() {
        fs::write(
            package.join("more.py"),
            format!(
                r#"import warp as wp
from .ops import register

@register
def custom(arr: wp.array(dtype=int)):
    i = wp.tid()
    arr[i] = i + 1
{note}
"#
            ),
        )
        .unwrap();
        let list = Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg("inputs")
            .arg(package.join("more.py"))
            .output()
            .unwrap();
        assert!(list.status.success());
        let inputs: Value = serde_json::from_slice(&list.stdout).unwrap();
        assert_eq!(inputs["has_kernels"], true);
        let package = package.canonicalize().unwrap();
        assert_eq!(
            inputs["sources"],
            serde_json::json!([package.join("more.py"), package.join("ops.py")])
        );
        let audit = Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg("audit")
            .arg(&package)
            .arg("--strict")
            .output()
            .unwrap();
        let stdout = String::from_utf8(audit.stdout).unwrap();
        assert!(audit.status.success(), "{stdout}");
        assert!(stdout.contains("Translated 2 of 2"), "{stdout}");
        let output = scratch.path().join(format!("inventory-{index}.json"));
        assert!(Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg("inventory")
            .arg(&package)
            .arg(&output)
            .status()
            .unwrap()
            .success());
        let inv: Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
        assert_eq!(inv["summary"]["counts"]["discovered"], 2);
        assert_eq!(inv["summary"]["counts"]["translated"], 2);
    }
}

#[test]
fn overloads_and_generic_entries_are_children_of_the_source_definition() {
    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("overloads.py");
    fs::write(
        &source,
        r#"import warp as wp
from typing import Any

@wp.struct
class Selection:
    offset: int
    indices: wp.array(dtype=int)

def register(fn, *, indirect=False):
    base = wp.kernel(fn)
    primary = wp.overload(base, {"source": wp.array(dtype=int)})
    if indirect:
        primary.mapped = wp.overload(base, {"source": Selection})
    return primary

def mapped_kernel(fn):
    return register(fn, indirect=True)

@wp.func
def resolve(i: int, source: wp.array(dtype=int)):
    return source[i]

@wp.func
def resolve(i: int, source: Selection):
    return source.offset + source.indices[i]

@mapped_kernel
def visit(source: Any, out: wp.array(dtype=int)):
    i = wp.tid()
    out[i] = resolve(i, source)

@wp.kernel
def double(x: wp.array(dtype=Any)):
    i = wp.tid()
    x[i] = x[i] + x[i]
"#,
    )
    .unwrap();
    let output = scratch.path().join("inventory.json");
    assert!(Command::new(env!("CARGO_BIN_EXE_warp-import"))
        .arg("inventory")
        .arg(&source)
        .arg(&output)
        .status()
        .unwrap()
        .success());
    let inv: Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
    assert_eq!(inv["summary"]["counts"]["discovered"], 2);
    assert_eq!(inv["summary"]["counts"]["translated"], 2, "{inv}");
    assert_eq!(
        inv["summary"]["record_overload_counts"]["translated"], 1,
        "{inv}"
    );
    let primary = &inv["definitions"][3];
    assert_eq!(primary["name"], "visit");
    let mapped = &primary["record_overloads"][0];
    assert_eq!(mapped["parameter"], "source");
    assert_eq!(mapped["class"], "Selection");
    assert!(mapped["translation_id"].is_string());
    assert_ne!(mapped["translation_id"], primary["translation_id"]);
    assert!(mapped["status"]["executed"].is_null());
    let variants = &inv["definitions"][4]["specializations"];
    for label in ["fp32", "fp64"] {
        assert_eq!(variants[label]["precision"], label);
        assert_eq!(variants[label]["status"]["translated"], true);
        assert!(variants[label]["status"]["executed"].is_null());
    }
}

#[test]
fn directory_inputs_skip_and_hash_unparsed_modules_without_hiding_entry_errors() {
    let scratch = tempfile::tempdir().unwrap();
    let package = scratch.path().join("model");
    fs::create_dir(&package).unwrap();
    fs::write(package.join("__init__.py"), "").unwrap();
    fs::write(
        package.join("kernels.py"),
        "@wp.kernel\ndef step(x: wp.array(dtype=wp.float64)):\n    x[wp.tid()] = 1.0\n",
    )
    .unwrap();
    fs::write(package.join("optional_syntax.py"), "def broken(:\n").unwrap();

    let scan = |target: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg("inputs")
            .arg(target)
            .output()
            .unwrap()
    };
    let dir_scan = scan(&package);
    assert!(
        dir_scan.status.success(),
        "{}",
        String::from_utf8_lossy(&dir_scan.stderr)
    );
    let report: Value = serde_json::from_slice(&dir_scan.stdout).unwrap();
    assert_eq!(report["has_kernels"], true);
    let canonical = package.canonicalize().unwrap();
    assert_eq!(
        report["sources"],
        serde_json::json!([
            canonical.join("__init__.py"),
            canonical.join("kernels.py"),
            canonical.join("optional_syntax.py")
        ])
    );

    let single_bad = scan(&package.join("optional_syntax.py"));
    assert!(!single_bad.status.success());
}
