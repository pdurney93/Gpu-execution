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
