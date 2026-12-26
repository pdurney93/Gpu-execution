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

#[test]
fn overlapping_roots_keep_unique_ordered_results_and_diagnostics() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    for name in ["z", "a"] {
        let kernel = format!(
            "import warp as wp\n@wp.kernel\ndef {name}(x: wp.array(dtype=wp.float32)):\n    x[wp.tid()] += 1.0\n"
        );
        fs::write(root.join(format!("{name}.py")), kernel).unwrap();
    }
    for name in ["bad1.py", "bad2.py"] {
        fs::write(root.join(name), "def :\n").unwrap();
    }
    let scan = |action: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg(action)
            .arg(root.join("z.py"))
            .arg(&root)
            .arg(root.join("bad1.py"))
            .env_remove("WARP_IMPORT_ROOTS")
            .output()
            .unwrap();
        assert!(out.status.success(), "{action}: {out:?}");
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        (report, String::from_utf8(out.stderr).unwrap())
    };
    let (plan, _) = scan("plan");
    let kernels = plan["kernels"].as_array().unwrap();
    assert_eq!(kernels.len(), 2);
    assert_eq!(kernels[0]["kernel"], "a");
    assert_eq!(kernels[1]["kernel"], "z");
    let errors = plan["errors"].as_array().unwrap();
    assert_eq!(errors.len(), 2);
    assert_eq!(errors[0]["file"], serde_json::json!(root.join("bad1.py")));
    assert_eq!(errors[1]["file"], serde_json::json!(root.join("bad2.py")));
    let (inputs, warnings) = scan("inputs");
    assert_eq!(inputs["has_kernels"], true);
    assert_eq!(inputs["sources"].as_array().unwrap().len(), 4);
    assert_eq!(warnings.matches("bad1.py").count(), 1);
    assert!(warnings.find("bad1.py").unwrap() < warnings.find("bad2.py").unwrap());
}
