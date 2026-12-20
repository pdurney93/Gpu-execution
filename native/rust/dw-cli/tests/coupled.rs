// SPDX-License-Identifier: AGPL-3.0-only
use serde_json::{json, Value};
use std::{fs, process::Command};

#[test]
fn restart_matches_continuous_trajectory_and_failure_preserves_checkpoint() {
    let dir = std::env::temp_dir().join(format!("dw-catchment-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_dw"))
            .current_dir(&dir)
            .env_clear()
            .args(args)
            .output()
            .unwrap()
    };
    let check = |args: &[&str]| {
        let result = run(args);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    check(&["catchment", "--write-input", "input.json"]);
    check(&[
        "catchment",
        "--input",
        "input.json",
        "--steps",
        "2",
        "--output",
        "checkpoint.json",
    ]);
    check(&[
        "catchment",
        "--input",
        "checkpoint.json",
        "--steps",
        "3",
        "--output",
        "restarted.json",
    ]);
    check(&[
        "catchment",
        "--steps",
        "5",
        "--output",
        "continuous.json",
        "--compare-cpu",
        "--report",
        "run.json",
    ]);
    let expected = fs::read(dir.join("continuous.json")).unwrap();
    assert_eq!(fs::read(dir.join("restarted.json")).unwrap(), expected);
    let report: Value = serde_json::from_slice(&fs::read(dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(report["agrees_with_cpu"], true);
    assert_eq!(
        report["max_abs_difference_from_cpu"]
            .as_object()
            .unwrap()
            .len(),
        8
    );
    let mut invalid: Value = serde_json::from_slice(&expected).unwrap();
    invalid["state"]["richards_concentration"][0] = json!(-1.);
    fs::write(dir.join("bad.json"), invalid.to_string()).unwrap();
    assert!(!run(&[
        "catchment",
        "--input",
        "bad.json",
        "--output",
        "continuous.json"
    ])
    .status
    .success());
    assert_eq!(fs::read(dir.join("continuous.json")).unwrap(), expected);
    let packet = json!({"start_m3":[1.,1.],"end_m3":[0.5,1.5],"concentration":[1.,0.],
        "transfers":[{"from":0,"to":1,"volume_m3":0.5}]});
    fs::write(dir.join("transfer.json"), packet.to_string()).unwrap();
    let output = run(&["transport", "--input", "transfer.json"]);
    assert!(output.status.success());
    let solved: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!((solved["concentration"][1].as_f64().unwrap() - 1. / 3.).abs() < 1e-12);
    fs::remove_dir_all(dir).unwrap();
}
