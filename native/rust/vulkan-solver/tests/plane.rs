#![cfg(feature = "hydrology")]
// SPDX-License-Identifier: AGPL-3.0-only
//! A shifted correction must never ground a disconnected aquifer.
use std::process::Command;

fn doubles(bytes: &mut Vec<u8>, values: &[f64]) {
    for value in values {
        bytes.extend(value.to_le_bytes());
    }
}

fn plane(floating: bool) -> Vec<u8> {
    // Two isolated pairs. Drain at the initial DEM on the first
    // cell, GHB on the second and optionally the last.
    let mut bytes = b"DWVK0006".to_vec();
    for v in [5u32, 1, 1] {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend([1, 1, 0, 1, 1]);
    doubles(&mut bytes, &[10.; 5]);
    doubles(&mut bytes, &[0.75, 0., 0., 0., 0.]);
    doubles(&mut bytes, &[1., 1., 0., 1., 1.]);
    doubles(&mut bytes, &[1., 0., 0., 1., 0.]);
    doubles(&mut bytes, &[0.; 10]);
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[0.; 4]);
    doubles(&mut bytes, &[10.; 4]);
    doubles(&mut bytes, &[0.08, 1., 50.]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[0.75, 0., 0., 0., 0.75, 0., 0., 0.]);
    doubles(&mut bytes, &[0.; 4]);
    doubles(&mut bytes, &[0., 1., 0., if floating { 0. } else { 1. }]);
    doubles(&mut bytes, &[10.; 4]);
    doubles(&mut bytes, &[0., 1., 1., 1., 1.]);
    doubles(&mut bytes, &[1., 10., 0., 0.]);
    doubles(&mut bytes, &[0.; 4]);
    bytes
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn shifted_drain_is_grounded_before_correction_and_at_endpoint() {
    for floating in [true, false] {
        let input =
            std::env::temp_dir().join(format!("dwvk-drain-{}-{floating}", std::process::id()));
        let heads = input.with_extension("head");
        std::fs::write(&input, plane(floating)).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
            .arg(&input)
            .arg(&heads)
            .args(["4", "1"])
            .output()
            .unwrap();
        std::fs::remove_file(input).unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        if floating {
            assert!(
                !result.status.success() && error.contains("solver guard [10."),
                "{error}"
            );
            assert!(!heads.exists());
            continue;
        }
        assert!(result.status.success(), "{error}");
        let log = String::from_utf8(result.stdout).unwrap();
        assert_eq!(log.matches("\"shift\":0.08,").count(), 2);
        let data = std::fs::read(&heads).unwrap();
        std::fs::remove_file(heads).unwrap();
        assert_eq!(data.len(), 32);
        for (&value, expected) in data.as_chunks::<8>().0.iter().zip([10.5, 10.25, 10., 10.]) {
            assert!((f64::from_le_bytes(value) - expected).abs() < 1e-10);
        }
    }
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn isolated_recharge_opens_the_drain_without_a_face_diagonal() {
    let mut bytes = b"DWVK0006".to_vec();
    for _ in 0..3 {
        bytes.extend(1u32.to_le_bytes());
    }
    bytes.push(1);
    doubles(&mut bytes, &[10., 1., 0., 0., 0., 0.]);
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[0., 10., 0.08, 1., 50.]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    doubles(
        &mut bytes,
        &[1., 1., 0., 0., 0., 0., 1., 1., 10., 0., 0., 0.],
    );
    let path = std::env::temp_dir().join(format!("dwvk-isolated-{}", std::process::id()));
    let heads = path.with_extension("heads");
    std::fs::write(&path, bytes).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
        .arg(&path)
        .arg(&heads)
        .args(["4", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let data = std::fs::read(&heads).unwrap();
    std::fs::remove_file(heads).unwrap();
    assert_eq!(f64::from_le_bytes(data.try_into().unwrap()), 11.);
}

/// Several irregular levels including a nonterminal level with both
/// colours fitting in one group. Check both a replay and the unfused path.
#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn asymmetric_colour_counts_and_coarse_pairs() {
    const NX: usize = 47;
    const NY: usize = 35;
    const CELLS: usize = NX * NY;
    let mut bytes = b"DWVK0006".to_vec();
    for v in [NX as u32, NY as u32, 1] {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend([1; CELLS]);
    let mut degree = [0.0; CELLS];
    let mut right = [0.0; CELLS];
    let mut down = [0.0; CELLS];
    for i in 0..CELLS {
        if i % NX < NX - 1 {
            right[i] = 1.0;
            degree[i] += 1.0;
            degree[i + 1] += 1.0;
        }
        if i + NX < CELLS {
            down[i] = 1.0;
            degree[i] += 1.0;
            degree[i + NX] += 1.0;
        }
    }
    let mut rates = [0.0; CELLS];
    rates[0] = 0.75;
    let mut anchors = [0.0; CELLS];
    anchors[CELLS - 1] = 1.0;
    for field in [&[10.; CELLS], &rates, &degree, &right, &down, &[0.; CELLS]] {
        doubles(&mut bytes, field);
    }
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[0.; CELLS]);
    doubles(&mut bytes, &[10.; CELLS]);
    doubles(&mut bytes, &[0.08, 4., 50.]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    for field in [&rates, &rates, &[0.; CELLS], &anchors, &[10.; CELLS]] {
        doubles(&mut bytes, field);
    }
    doubles(&mut bytes, &[0.]);
    doubles(&mut bytes, &[1.; CELLS]);
    doubles(&mut bytes, &[1., 10., 0., 0.]);
    doubles(&mut bytes, &[0.; CELLS]);
    let path = std::env::temp_dir().join(format!("dwvk-pairs-{}", std::process::id()));
    let heads = path.with_extension("heads");
    std::fs::write(&path, bytes).unwrap();
    let mut reference = Vec::new();
    for coarse in ["0", "1"] {
        let result = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
            .arg(&path)
            .arg(&heads)
            .args(["24", "1"])
            .env("DW_VK_COARSE", coarse)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let data = std::fs::read(&heads).unwrap();
        let x: Vec<_> = data
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect();
        assert_eq!(x.len(), CELLS);
        // The two boundary flows must equal the only source.
        assert!((x[0] + x[CELLS - 1] - 20.75).abs() < 1e-9);
        assert!(x.iter().all(|&h| (10.0..=10.75).contains(&h)));
        for (h, r) in x.iter().zip(&reference) {
            let delta: f64 = h - r;
            assert!(delta.abs() < 1e-10);
        }
        reference = x;
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(heads).unwrap();
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn prescribed_faces_in_both_directions() {
    // The only restraint for each pair is a prescribed neighbour.
    // The left free cell drops below the drain and remains the donor.
    // The right free cell equilibrates with its prescribed donor.
    for shape in [[5u32, 1, 1], [1, 5, 1]] {
        let mut bytes = b"DWVK0006".to_vec();
        for v in shape {
            bytes.extend(v.to_le_bytes());
        }
        bytes.extend([2, 1, 0, 1, 2]);
        doubles(&mut bytes, &[1., 5., 0., 5., 9.]);
        doubles(&mut bytes, &[0., 1., 0., 0., 0.]);
        doubles(&mut bytes, &[1., 1., 0., 1., 1.]);
        for n in shape {
            if n == 5 {
                doubles(&mut bytes, &[1., 0., 0., 1., 0.]);
            } else {
                doubles(&mut bytes, &[0.; 5]);
            }
        }
        bytes.extend(1u32.to_le_bytes());
        doubles(&mut bytes, &[0.; 4]);
        doubles(&mut bytes, &[10.; 4]);
        doubles(&mut bytes, &[0.08, 1., 50.]);
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        doubles(&mut bytes, &[1., 0., 1., 0., 0., 0., 0., 0., 0., 0.]);
        doubles(&mut bytes, &[0., 1., 1., 1., 5., 0., 0.]);
        doubles(&mut bytes, &[0., 0., 1., 9.]);
        let path = std::env::temp_dir().join(format!("dwvk-prescribed-{}", std::process::id()));
        let heads = path.with_extension("heads");
        std::fs::write(&path, bytes).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
            .arg(&path)
            .arg(&heads)
            .args(["4", "1"])
            .output()
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let data = std::fs::read(&heads).unwrap();
        std::fs::remove_file(heads).unwrap();
        let h = f64::from_le_bytes(data[..8].try_into().unwrap());
        let saturation = (0.1 * h - 0.5e-6) / (1. - 1e-6);
        assert!(h > 1. && h < 5. && ((h - 1.) * saturation - 1.).abs() < 1e-10);
        assert!((f64::from_le_bytes(data[8..].try_into().unwrap()) - 9.).abs() < 1e-10);
    }
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn a_chd_component_cannot_average_away_a_weak_cell() {
    // Same control as dw-core's polish_weak_chd_row_even_after_global_convergence.
    let mut bytes = b"DWVK0006".to_vec();
    for n in [3u32, 1, 1] {
        bytes.extend(n.to_le_bytes());
    }
    bytes.extend([2, 1, 1]);
    doubles(
        &mut bytes,
        &[1., 1., 1., 0., 1., 5e-11, 1., 2., 1., 1., 1., 0.],
    );
    doubles(&mut bytes, &[0.; 6]);
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[0., 0., 0., 1., 1., 1., 0.08, 1.5, 5.]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[1., 5e-11, 1., 5e-11, 0., 0., 1., 0., 0., 0.]);
    doubles(&mut bytes, &[0., 1., 1., 1., 1., 0., 0., 0., 0., 1.]);
    let path = std::env::temp_dir().join(format!("dwvk-chd-check-{}", std::process::id()));
    let heads = path.with_extension("heads");
    std::fs::write(&path, bytes).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
        .arg(&path)
        .arg(&heads)
        .args(["4", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let data = std::fs::read(&heads).unwrap();
    std::fs::remove_file(heads).unwrap();
    let first = f64::from_le_bytes(data[..8].try_into().unwrap());
    let last = f64::from_le_bytes(data[8..].try_into().unwrap());
    assert!((last - first - 5e-11).abs() <= 1e-12);
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn perched_cell_retains_a_sub_ulp_depth_on_replay() {
    // The rounded head cannot represent this row's water balance. A
    // one-column restart exercises the two-vector line search backup.
    let mut bytes = b"DWVK0006".to_vec();
    for n in [2u32, 1, 1] {
        bytes.extend(n.to_le_bytes());
    }
    bytes.extend([2, 1]);
    doubles(
        &mut bytes,
        &[0., 840., 0., 0.125, 1000., 1000., 1000., 0., 0., 0., 0., 0.],
    );
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[740., -1., 100., 1., 80., 1000., 500.]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    doubles(
        &mut bytes,
        &[0.125, 0.125, 0., 0., 0., 0., 1., 1., 840., 0., 0., 0., 0.],
    );
    let path = std::env::temp_dir().join(format!("dwvk-depth-{}", std::process::id()));
    let heads = path.with_extension("heads");
    std::fs::write(&path, bytes).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
        .arg(&path)
        .arg(&heads)
        .args(["1", "1"])
        .env("DW_VK_HEAD_PAIR", "1")
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let data = std::fs::read(&heads).unwrap();
    std::fs::remove_file(heads).unwrap();
    let high = f64::from_le_bytes(data[..8].try_into().unwrap());
    let low = f64::from_le_bytes(data[8..].try_into().unwrap());
    let depth = high - 740.;
    let factor = 1000. * high / (2. * 1e-6 * 0.999999 * 10000.);
    assert!((0.0..1e-4).contains(&depth));
    assert!((factor * depth * depth - 0.125).abs() > 1e-10);
    assert!(low.abs() <= 0.5 * (high.next_up() - high));
    assert!((factor * (depth + low).powi(2) - 0.125).abs() < 1e-13);
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn paired_dry_trial_tests_grounding_and_rewetting() {
    let path = std::env::temp_dir().join(format!("dwvk-perched-{}", std::process::id()));
    let heads = path.with_extension("heads");
    // The fourth trial starts in the quadratic saturation cap. The
    // fifth has a higher wet donor and must retain the active equation.
    for (initial, fixed, ghb, expected) in [
        (4., 1., 0., 2.),
        (4., 1., 0.01, 2.5),
        (4., 3., 0., 3.),
        (2. + 1e-8, 1., 0., 2.),
        (2. + 1e-8, 2.1, 0., 2.1),
    ] {
        let mut bytes = b"DWVK0006".to_vec();
        for n in [4u32, 1, 1] {
            bytes.extend(n.to_le_bytes());
        }
        // The only horizontal face joins a CHD to a perched free cell.
        // An isolated recharging drain is present in every solve.
        bytes.extend([2, 1, 0, 1]);
        doubles(&mut bytes, &[fixed, initial, 0., 4., 0., 0., 0., 0.25]);
        let face = 8. / 3.;
        doubles(&mut bytes, &[face, face, 0., 0., face, 0., 0., 0.]);
        doubles(&mut bytes, &[0.; 8]);
        bytes.extend(1u32.to_le_bytes());
        doubles(&mut bytes, &[2., 0., 0., 2., 4., 4., 0.24, face, 15.]);
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        doubles(&mut bytes, &[0., 0.25, 0., 0.25, 0., 0., ghb, 0., 2.5, 0.]);
        doubles(&mut bytes, &[0., 0., 1., 1., 4., 0., 0., 0., 0., fixed]);
        std::fs::write(&path, bytes).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
            .arg(&path)
            .arg(&heads)
            .args(["4", "1"])
            .env("DW_VK_HEAD_PAIR", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let data = std::fs::read(&heads).unwrap();
        assert_eq!(data.len(), 32);
        let h = f64::from_le_bytes(data[..8].try_into().unwrap());
        if ghb > 0. {
            assert!(h > 2. && h < expected);
        } else {
            assert!((h - expected).abs() < 1e-9);
        }
        let dry = usize::from(expected == 2.);
        let report = String::from_utf8(result.stdout).unwrap();
        assert_eq!(
            report.matches(&format!("\"dry_zero_rows\":{dry},")).count(),
            2
        );
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(heads).unwrap();
}
