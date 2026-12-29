#![cfg(feature = "hydrology")]
// SPDX-License-Identifier: AGPL-3.0-only
//! Three chains on an aquifer restrained through its lower confined layer.
//! Active flow, supply-limited loss and a dry reach share one dispatch.
use std::process::{Command, Output};

fn append(data: &mut Vec<u8>, values: &[f64]) {
    for value in values {
        data.extend(value.to_le_bytes());
    }
}

fn fixture(grounded: bool, duplicate: bool) -> Vec<u8> {
    let mut data = b"DWVK0007".to_vec();
    for dim in [4u32, 1, 2] {
        data.extend(dim.to_le_bytes());
    }
    data.extend([1; 8]);
    append(&mut data, &[2.1; 8]);
    let source = [0., 0., -0.02, 0., 0., 0., 0., 0.];
    append(&mut data, &source);
    append(&mut data, &[2., 3., 3., 2., 2., 3., 3., 2.]);
    append(&mut data, &[1., 1., 1., 0., 1., 1., 1., 0.]);
    append(&mut data, &[0.; 8]);
    append(&mut data, &[1., 1., 1., 1., 0., 0., 0., 0.]);
    data.extend(1u32.to_le_bytes());
    data.extend(4u32.to_le_bytes());
    append(&mut data, &[0.; 4]);
    append(&mut data, &[-10.; 4]);
    append(&mut data, &[10.; 4]);
    append(&mut data, &[-10.; 4]);
    data.extend([0; 8]);
    append(&mut data, &source);
    append(&mut data, &source.map(f64::abs));
    append(&mut data, &[0.; 12]);
    append(&mut data, &[if grounded { 1. } else { 0. }; 4]);
    append(&mut data, &[2.; 8]);
    append(&mut data, &[0.; 17]);
    // With h=2 the first two reaches have unit depth and zero exchange.
    // A loss of 0.02 consumes the third reach's entire supply and offsets
    // a withdrawal of 0.02. The fourth reach remains dry.
    for [row, start, top, q] in [
        [0., 1., 1., 1.],
        [if duplicate { 0. } else { 1. }, 0., 1., 0.],
        [2., 1., 4., 0.02],
        [3., 1., 3., 0.],
    ] {
        append(&mut data, &[row, start, top, 1., 1., 1., q, 0., 1e-7, 100.]);
    }
    data
}

fn run(grounded: bool, duplicate: bool, lines: bool) -> (Output, Vec<f64>) {
    let path = std::env::temp_dir().join(format!(
        "dwvk-sfr-{}-{grounded}-{duplicate}-{lines}",
        std::process::id()
    ));
    let heads = path.with_extension("heads");
    std::fs::write(&path, fixture(grounded, duplicate)).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
        .env("DW_VK_LINES", if lines { "1" } else { "0" })
        .arg(&path)
        .arg(&heads)
        .args(["8", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let mut values = Vec::new();
    if heads.exists() {
        let bytes = std::fs::read(&heads).unwrap();
        std::fs::remove_file(heads).unwrap();
        for &word in bytes.as_chunks::<8>().0 {
            values.push(f64::from_le_bytes(word));
        }
    }
    (result, values)
}

#[test]
fn rejected_before_upload() {
    for (grounded, duplicate, reason) in [(false, false, "grounding"), (true, true, "duplicate")] {
        let (result, values) = run(grounded, duplicate, false);
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success() && error.contains(reason),
            "{error}"
        );
        assert!(values.is_empty());
    }
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn replay_wet_limited_and_dry_chains() {
    for lines in [false, true] {
        let (result, values) = run(true, false, lines);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(values.len(), 28);
        assert!(
            values[..8].iter().all(|&h| (h - 2.).abs() < 1e-9),
            "{values:?}"
        );
        for r in values[8..18].as_chunks::<5>().0 {
            for (v, expected) in r.iter().zip([1., 1., 0., 1.]) {
                assert!((v - expected).abs() < 1e-9, "{r:?}");
            }
            assert!((r[4] - 10. / 13.).abs() < 1e-4);
        }
        assert_eq!(values[18], 0.02);
        assert_eq!(&values[20..23], &[-0.02, 0., 0.]);
        assert_eq!(&values[23..], &[0.; 5]);
    }
}
