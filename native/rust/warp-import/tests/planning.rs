// SPDX-License-Identifier: AGPL-3.0-only
use std::{fs, process::Command};

#[test]
fn host_syntax_has_the_same_status_in_inputs_plan_and_conversion() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let source = root.join("src");
    fs::create_dir(&source).unwrap();
    let host = source.join("host.py");
    let text = "try:\n    fail()\nexcept IOError, ValueError:\n    pass\n";
    fs::write(&host, text).unwrap();
    let kernel = source.join("kernel.py");
    fs::write(
        &kernel,
        "import warp as wp\n@wp.kernel\ndef add(x: wp.array(dtype=wp.float32)):\n    x[wp.tid()] += 1.0\n",
    )
    .unwrap();
    for action in ["inputs", "plan", "convert"] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_warp-import"));
        cmd.arg(action).arg(&source).env_remove("WARP_IMPORT_ROOTS");
        if action == "convert" {
            cmd.arg(root.join("out")).arg("--strict");
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{action}: {out:?}");
        assert!(out.stderr.is_empty(), "{}", String::from_utf8_lossy(&out.stderr));
        if action == "plan" {
            let plan: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(plan["errors"], serde_json::json!([]));
            assert_eq!(plan["kernels"][0]["kernel"], "add");
        }
    }
    assert_eq!(fs::read_to_string(host).unwrap(), text);
}

#[test]
fn syntax_retry_never_rewrites_decorated_source() {
    let src = "@wp.kernel\ndef k():\n    try:\n        fail()\n    except IOError, ValueError:\n        pass\n";
    assert!(warp_import::exception_names(src).is_none());
}
