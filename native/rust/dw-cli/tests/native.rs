// SPDX-License-Identifier: AGPL-3.0-only
use npyz::{NpyFile, WriteOptions, WriterBuilder};
use serde_json::Value;
use std::{fs::File, path::Path, process::Command};
use zip::{write::SimpleFileOptions, ZipWriter};

fn dw() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_dw"));
    command.env_clear();
    command
}

fn run(command: &mut Command) -> Value {
    let out = command.output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn reads_existing_mf6_case_in_both_cycles() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/unconfined_2d/truth_50x50.npz.lzma");
    for kind in ["v-fcg", "k-fcg", "v", "k", "v-input"] {
        let result = run(dw()
            .arg(&path)
            .args(["--threads", "2", "--cycle", kind, "--check"]));
        assert_eq!(result["profile"], kind);
        assert!(result["max_head_error"].as_f64().unwrap() < 1e-3);
        assert!(result["max_head_residual"].as_f64().unwrap() <= 1e-6);
    }
    assert!(!dw()
        .arg(path)
        .args(["--threads", "0"])
        .output()
        .unwrap()
        .status
        .success());
}

#[test]
fn two_period_native_input_without_reference_heads() {
    // A raw NPZ generated entirely in Rust. Both boundary heads are five.
    let dir = std::env::temp_dir().join(format!("dw-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input.npz");
    let output = dir.join("heads.npy");
    let mut z = ZipWriter::new(File::create_new(&input).unwrap());
    let opts = SimpleFileOptions::default();
    macro_rules! field {
        ($name:literal,$shape:expr,$values:expr) => {{
            z.start_file(concat!($name, ".npy"), opts).unwrap();
            let mut block = WriteOptions::new()
                .default_dtype()
                .shape($shape)
                .writer(&mut z)
                .begin_nd()
                .unwrap();
            block.extend($values).unwrap();
            block.finish().unwrap();
        }};
    }
    field!("nx", &[], [3_i32]);
    field!("ny", &[], [1_i32]);
    field!("n_periods", &[], [2_i32]);
    field!("dx", &[], [1_f64]);
    field!("dt_days", &[], [1_f64]);
    field!("sy", &[], [0.2_f64]);
    field!("ss", &[], [0.01_f64]);
    field!("recharge_rates", &[2], [0.01_f64, 0.]);
    field!("initial_head", &[1, 3], [5_f64; 3]);
    field!("active", &[1, 3], [1_i32; 3]);
    field!("bc_mask", &[1, 3], [1_i32, 0, 1]);
    field!("bc_values", &[1, 3], [5_f64; 3]);
    field!("bottom", &[1, 3], [0_f64; 3]);
    field!("top", &[1, 3], [5_f64; 3]);
    field!("k_field", &[1, 3], [1_f64; 3]);
    z.start_file("formulation.npy", opts).unwrap();
    let dtype = npyz::DType::new_scalar("<U10".parse().unwrap());
    let mut array = WriteOptions::<String>::new()
        .dtype(dtype)
        .shape(&[])
        .writer(&mut z)
        .begin_nd()
        .unwrap();
    array.push(&"unconfined".to_owned()).unwrap();
    array.finish().unwrap();
    z.finish().unwrap();
    let result = run(dw()
        .arg(&input)
        .args(["--hclose", "1e-6"])
        .arg("--output")
        .arg(&output));
    assert_eq!(result["hclose"], 1e-6);
    assert!(result["max_head_error"].is_null());
    assert_eq!(result["periods"].as_array().unwrap().len(), 2);
    let file = NpyFile::new(File::open(&output).unwrap()).unwrap();
    assert_eq!(file.shape(), &[2, 1, 3]);
    let h = file.into_vec::<f64>().unwrap();
    // Fully saturated exact solution with two conductances of 5 and Ss*b = 0.05.
    let delta = 0.01 / 10.05;
    assert!((h[1] - 5. - delta).abs() < 1e-8);
    assert!((h[4] - 5. - 0.05 * delta / 10.05).abs() < 1e-8);
    assert!(!dw()
        .arg(&input)
        .arg("--check")
        .output()
        .unwrap()
        .status
        .success());
    assert!(!dw()
        .arg(&input)
        .arg("--output")
        .arg(&input)
        .output()
        .unwrap()
        .status
        .success());
    std::fs::remove_file(output).unwrap();
    std::fs::remove_file(input).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

fn case(name: &str) -> Command {
    let mut c = dw();
    c.arg(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmark_results/rust_cpu/review")
            .join(format!("{name}.npz")),
    );
    c.args(["--threads", "4"]);
    c
}

#[test]
fn audit_general_heads_and_invalid_markers_without_a_reference() {
    for kind in ["v", "k", "v-fcg", "k-fcg"] {
        let out = case("active_marker")
            .args(["--cycle", kind])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("invalid active"));
        for name in ["gh_mask", "ghb_mask"] {
            let j = run(case(name).args(["--cycle", kind]));
            assert!(j["mean_ghb_rate"].as_f64().unwrap() > 0.);
            assert!(
                (j["mean_inflow"].as_f64().unwrap() - j["mean_outflow"].as_f64().unwrap()).abs()
                    < 1e-4
            );
            let checked = run(case(name).args(["--cycle", kind, "--check", "--hclose", "1e-8"]));
            assert!(checked["max_head_error"].as_f64().unwrap() < 1e-7);
        }
    }
}

#[test]
fn audit_strip_and_closed_storage_contacts() {
    for kind in ["v", "k", "v-fcg", "k-fcg"] {
        for name in ["strip", "drain_from_top", "fill_from_bottom"] {
            let j = run(case(name).args(["--cycle", kind, "--check"]));
            assert!(j["max_head_error"].as_f64().unwrap() < 1e-8);
            for field in ["max_cell_ratio", "max_component_ratio", "max_budget_ratio"] {
                assert!(j[field].as_f64().unwrap() <= 1.);
            }
            if name == "strip" {
                assert!((j["mean_inflow"].as_f64().unwrap() - 2.997).abs() < 1e-12);
                assert!((j["mean_outflow"].as_f64().unwrap() - 2.997).abs() < 1e-6);
                assert_eq!(j["band_solves"], 2);
            }
        }
    }
}
