// SPDX-License-Identifier: AGPL-3.0-only
use std::{fs, path::Path, process::Command};
use warp_import::{audit_path, link::Module};

const SOURCE: &str = r#"
import warp as wp
from .helpers import offset
@wp.kernel
def step(x: wp.array(dtype=int)):
    i = wp.tid()
    x[i] = offset(i)
"#;

const HELPER: &str = r#"
import warp as wp
@wp.func
def offset(i: int):
    return i + 1
"#;

fn project(root: &Path) {
    fs::write(root.join("__init__.py"), "").unwrap();
    fs::write(root.join("step.py"), SOURCE).unwrap();
    fs::write(root.join("helpers.py"), HELPER).unwrap();
}

#[test]
fn snapshot_requires_the_same_module_helpers_and_import_precedence() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    project(root);
    let audit = audit_path(&root.join("step.py"), SOURCE, None).unwrap();
    let linked = Module::link(audit, true, |_| true, |_| Some(0));
    let bytes = linked.snapshot(SOURCE).encode(&[42]).unwrap();
    let restore = || Module::restore(&bytes, SOURCE, None);
    let loaded = restore().unwrap();
    assert_eq!(loaded.bindings.registry["step"], Ok(42));
    assert_eq!(loaded.dependencies.len(), 1);
    assert!(Module::restore(&bytes, &SOURCE.replace("offset(i)", "offset(0)"), None).is_none());
    assert!(Module::restore(&bytes, SOURCE, Some("invalid")).is_none());
    fs::write(root.join("helpers.py"), HELPER.replace("+ 1", "+ 2")).unwrap();
    assert!(restore().is_none());
    fs::write(root.join("helpers.py"), HELPER).unwrap();
    assert!(restore().is_some());
    fs::create_dir(root.join("helpers")).unwrap();
    fs::write(root.join("helpers/offset.py"), "").unwrap();
    assert!(!loaded.resolution.current(None));
    assert!(restore().is_none());
}

#[test]
fn input_index_is_reusable_and_disposable() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    project(root);
    let cache = root.join("cache");
    fs::create_dir(&cache).unwrap();
    let scan = |path: &Path| {
        let result = Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg("inputs")
            .arg(path)
            .env("GPU_EXECUTION_INPUT_CACHE", &cache)
            .env_remove("WARP_IMPORT_ROOTS")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap()
    };
    let path = root.join("step.py");
    let first = scan(&path);
    assert_eq!(first["has_kernels"], true);
    assert_eq!(first["sources"].as_array().unwrap().len(), 2);
    let file = fs::read_dir(&cache)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let stamp = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
    fs::File::open(&file).unwrap().set_modified(stamp).unwrap();
    assert_eq!(scan(&path), first);
    assert_eq!(file.metadata().unwrap().modified().unwrap(), stamp);
    fs::write(&file, b"incomplete index").unwrap();
    assert_eq!(scan(&path), first);
    assert!(file.metadata().unwrap().len() > 32);
    fs::write(
        root.join("helpers.py"),
        format!("from . import leaf\n{HELPER}").replace("i + 1", "leaf.add(i)"),
    )
    .unwrap();
    fs::write(root.join("leaf.py"), HELPER.replace("offset", "add")).unwrap();
    assert_eq!(scan(&path)["sources"].as_array().unwrap().len(), 3);
    fs::write(&path, "import warp as wp\n").unwrap();
    assert_eq!(scan(&path)["has_kernels"], false);
    assert_eq!(scan(root)["has_kernels"], false);
    fs::write(root.join("added.py"), SOURCE).unwrap();
    assert_eq!(scan(root)["has_kernels"], true);
}

#[test]
fn preflight_rechecks_helpers_and_filtering_keeps_selected_code_identical() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    project(root);
    let file = root.join("step.py");
    let code = format!("{SOURCE}\n{}", SOURCE.replace("step(", "other("));
    fs::write(&file, &code).unwrap();
    let all = audit_path(&file, &code, None).unwrap();
    let selected = warp_import::audit_selected(
        &file,
        &code,
        None,
        None,
        None,
        None,
        warp_import::SumOrder::Tree,
        Some(&["step".to_string()].into_iter().collect()),
    )
    .unwrap();
    assert_eq!(
        all.findings[0].result.as_ref().unwrap().binding_key(),
        selected.findings[0].result.as_ref().unwrap().binding_key()
    );
    assert!(selected.findings[1]
        .result
        .as_ref()
        .unwrap_err()
        .contains("not selected"));
    let plan = || {
        let result = Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg("plan")
            .arg(&file)
            .env("GPU_EXECUTION_INPUT_CACHE", root)
            .env_remove("WARP_IMPORT_ROOTS")
            .output()
            .unwrap();
        assert!(result.status.success());
        serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap()
    };
    let initial = plan();
    assert_eq!(initial["kernels"][0]["reason"], serde_json::Value::Null);
    assert_eq!(plan(), initial);
    fs::write(root.join("helpers.py"), "import warp as wp\n").unwrap();
    let edited = plan();
    assert!(edited["kernels"][0]["reason"].is_string());
}

#[test]
fn cached_plans_follow_precision_configuration() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    project(root);
    fs::write(
        root.join("helpers.py"),
        r#"
import os
import warp as wp
key = os.environ.get("WP_TEST_MODE", "wide")
names = {"wide": "double", "mixed": "single"}
try:
    mode = names[key.lower()]
except KeyError:
    raise ValueError()
def __getattr__(name):
    if name == "State":
        return wp.float32 if mode == "single" else wp.float64
    raise AttributeError(name)
"#,
    )
    .unwrap();
    let step = root.join("step.py");
    fs::write(
        &step,
        r#"
import warp as wp
from .helpers import State
@wp.kernel
def step(x: wp.array(dtype=State)):
    i = wp.tid()
    x[i] = wp.log(x[i])
"#,
    )
    .unwrap();
    let scan = |cmd: &str, mode: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg(cmd)
            .arg(&step)
            .env("GPU_EXECUTION_INPUT_CACHE", root)
            .env("WP_TEST_MODE", mode)
            .env("WARP_CHECKED", "1")
            .env_remove("WARP_IMPORT_ROOTS")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()
    };
    for _ in 0..2 {
        assert_eq!(
            scan("inputs", "mixed")["environment"],
            serde_json::json!(["WP_TEST_MODE"])
        );
    }
    let plan = |mode| scan("plan", mode)["kernels"][0]["reason"].clone();
    assert!(plan("mixed").is_null());
    assert!(plan("unrecognized").is_string());
    assert!(plan("wide").is_null());
}
