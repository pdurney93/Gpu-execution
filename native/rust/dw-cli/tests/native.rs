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

// Repeat a three-column strip with one free cell between prescribed
// heads. Every strip has the same analytic storage response at every row.
fn two_period_input(input: &Path, strips: i32, rows: i32) {
    let cols = 3 * strips;
    let shape = &[rows as u64, cols as u64];
    let n = (rows * cols) as usize;
    let mut z = ZipWriter::new(File::create_new(input).unwrap());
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
    field!("nx", &[], [cols]);
    field!("ny", &[], [rows]);
    field!("n_periods", &[], [2_i32]);
    field!("dx", &[], [1_f64]);
    field!("dt_days", &[], [1_f64]);
    field!("sy", &[], [0.2_f64]);
    field!("ss", &[], [0.01_f64]);
    field!("recharge_rates", &[2], [0.01_f64, 0.]);
    field!("initial_head", shape, vec![5_f64; n]);
    field!("active", shape, vec![1_i32; n]);
    field!("bc_mask", shape, (0..n).map(|i| i32::from(i % 3 != 1)));
    field!("bc_values", shape, vec![5_f64; n]);
    field!("bottom", shape, vec![0_f64; n]);
    field!("top", shape, vec![5_f64; n]);
    field!("k_field", shape, vec![1_f64; n]);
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
}

#[test]
fn two_period_native_input_without_reference_heads() {
    // A raw NPZ generated entirely in Rust. Both boundary heads are five.
    let dir = std::env::temp_dir().join(format!("dw-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input.npz");
    let output = dir.join("heads.npy");
    two_period_input(&input, 1, 1);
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

#[test]
fn device_selection_is_explicit() {
    let j = run(case("strip").args(["--device", "cpu", "--check"]));
    assert_eq!(j["device"], "cpu");
    assert!(j["gpu"].is_null());
    let out = case("strip")
        .args(["--device", "unrecognised"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown device"));
    for (name, feature, built) in [
        ("arc", "vulkan", cfg!(feature = "vulkan")),
        ("vulkan", "vulkan", cfg!(feature = "vulkan")),
        ("vulkan-software", "vulkan", cfg!(feature = "vulkan")),
        ("cuda", "cuda", cfg!(feature = "cuda")),
        ("rocm", "rocm", cfg!(feature = "rocm")),
    ] {
        if !built {
            let out = case("strip").args(["--device", name]).output().unwrap();
            assert!(!out.status.success());
            assert!(String::from_utf8_lossy(&out.stderr).contains(&format!("--features {feature}")));
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "requires an FP64 compute device"]
fn gpu_profiles_match_mf6_fixture() {
    let device = std::env::var("DW_TEST_DEVICE").unwrap_or_else(|_| "vulkan".to_owned());
    let probe = run(Command::new(env!("CARGO_BIN_EXE_dw")).args(["--probe", &device]));
    assert_eq!(probe["device"], device);
    assert_eq!(probe["fp64_probe"], true);
    assert_eq!(probe["gpu"]["systems"], 0);
    assert_eq!(probe["gpu"]["batches"], 0);
    if matches!(device.as_str(), "arc" | "vulkan" | "vulkan-software") {
        let list = run(Command::new(env!("CARGO_BIN_EXE_dw")).arg("--list-vulkan"));
        let adapters = list.as_array().unwrap();
        assert!(
            adapters.iter().any(|a| {
                a["name"] == probe["gpu"]["adapter"]
                    && a["shader_float64"] == true
                    && (a["kind"] == "Cpu") == (device == "vulkan-software")
                    && (device != "arc" || a["intel_arc"] == true && a["vendor_id"] == "0x8086")
            }),
            "selected adapter missing from {list}"
        );
        if !adapters
            .iter()
            .any(|a| a["intel_arc"] == true && a["shader_float64"] == true)
        {
            let out = Command::new(env!("CARGO_BIN_EXE_dw"))
                .args(["--probe", "arc"])
                .output()
                .unwrap();
            assert!(!out.status.success());
            let reason = String::from_utf8_lossy(&out.stderr);
            assert!(
                reason.contains("no Intel Arc") || reason.contains("shaderFloat64"),
                "{reason}"
            );
        }
    }
    let dir = std::env::temp_dir().join(format!("dw-gpu-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let output = dir.join("heads.npy");
    let mut cases = vec![
        (50, "v-fcg"),
        (50, "k-fcg"),
        (50, "v"),
        (50, "k"),
        (50, "v-input"),
    ];
    if std::env::var("DW_TEST_FULL").as_deref() == Ok("1") {
        cases.push((1000, "v-fcg"));
    }
    if std::env::var("DW_TEST_LARGE").as_deref() == Ok("1") {
        // 9 million cells exceed 65,535 workgroups at 128 lanes each.
        cases.push((3000, "v-fcg"));
    }
    for (size, profile) in cases {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../tests/fixtures/unconfined_2d/truth_{size}x{size}.npz.lzma"
        ));
        let solve = |target: &str| {
            // The runtime loader and adapter selection use the child environment.
            let j = run(Command::new(env!("CARGO_BIN_EXE_dw"))
                .arg(&path)
                .args([
                    "--device",
                    target,
                    "--threads",
                    "4",
                    "--cycle",
                    profile,
                    "--check",
                    "--output",
                ])
                .arg(&output));
            let array = NpyFile::new(File::open(&output).unwrap()).unwrap();
            assert_eq!(array.shape(), &[size, size]);
            let heads = array.into_vec::<f64>().unwrap();
            std::fs::remove_file(&output).unwrap();
            (j, heads)
        };
        let (_, cpu) = solve("cpu");
        let (j, gpu) = solve(&device);
        let mut max_diff = 0_f64;
        for (i, (x, y)) in cpu.iter().zip(gpu).enumerate() {
            let delta = (x - y).abs();
            assert!(
                delta < 1e-7,
                "{size} {profile} cell {i}: CPU {x}, device {y}"
            );
            max_diff = max_diff.max(delta);
        }
        eprintln!("{size} {profile} max CPU difference {max_diff:e} m, device result {j}");
        assert_eq!(j["device"], device);
        assert_eq!(j["gpu"]["precision"], "fp64");
        assert_eq!(j["gpu"]["adapter"], probe["gpu"]["adapter"]);
        assert!(j["gpu"]["batches"].as_u64().unwrap() > 0);
        assert_eq!(
            j["gpu"]["systems"].as_u64().unwrap(),
            1 + j["outer_iterations"].as_u64().unwrap()
        );
        assert!(j["max_head_error"].as_f64().unwrap() < 1e-3);
        assert!(j["max_head_residual"].as_f64().unwrap() <= 1e-6);
        for field in ["max_cell_ratio", "max_component_ratio", "max_budget_ratio"] {
            assert!(j[field].as_f64().unwrap() <= 1.);
        }
    }
    std::fs::remove_dir(dir).unwrap();
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "requires an FP64 compute device"]
fn gpu_transient_history_matches_analytic_storage() {
    let device = std::env::var("DW_TEST_DEVICE").unwrap_or_else(|_| "vulkan".to_owned());
    let dir = std::env::temp_dir().join(format!("dw-periods-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input.npz");
    let output = dir.join("heads.npy");
    two_period_input(&input, 8, 25);
    let result = run(Command::new(env!("CARGO_BIN_EXE_dw"))
        .arg(&input)
        .args([
            "--device",
            &device,
            "--threads",
            "4",
            "--hclose",
            "1e-6",
            "--output",
        ])
        .arg(&output));
    assert_eq!(result["band_solves"], 0);
    assert!(result["gpu"]["systems"].as_u64().unwrap() >= 2);
    assert!(result["gpu"]["batches"].as_u64().unwrap() >= 2);
    let periods = result["periods"].as_array().unwrap();
    assert_eq!(periods.len(), 2);
    let array = NpyFile::new(File::open(&output).unwrap()).unwrap();
    assert_eq!(array.shape(), &[2, 25, 24]);
    let heads = array.into_vec::<f64>().unwrap();
    let mut change = 0.;
    for (step, rate) in [0.01, 0.].into_iter().enumerate() {
        change = (rate + 0.05 * change) / 10.05;
        for field in ["max_cell_ratio", "max_component_ratio", "budget_ratio"] {
            assert!(periods[step][field].as_f64().unwrap() <= 1.);
        }
        for i in 0..600 {
            let head = heads[600 * step + i];
            if i % 3 == 1 {
                assert!(
                    (head - 5. - change).abs() < 1e-8,
                    "period {step}, cell {i}, head {head}"
                );
            } else {
                assert_eq!(head, 5.);
            }
        }
    }
    std::fs::remove_file(output).unwrap();
    std::fs::remove_file(input).unwrap();
    std::fs::remove_dir(dir).unwrap();
}
