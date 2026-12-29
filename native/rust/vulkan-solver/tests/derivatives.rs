#![cfg(feature = "hydrology")]
// SPDX-License-Identifier: AGPL-3.0-only
//! One free cell has h=10+4/2=12. Equal half resistances of 1/4 give
//! dc/d(log K_free)=1. The second pair has zero forcing in both directions.
use std::process::Command;

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn harmonic_boundary_and_zero_repeat() {
    let path = std::env::temp_dir().join(format!("dw-derive-{}", std::process::id()));
    let heads = path.with_extension("heads");
    let mut data = b"DWVK0004".to_vec();
    for v in [2u32, 1, 1] {
        data.extend(v.to_le_bytes());
    }
    data.extend([1, 2]);
    for v in [10.0f64, 10., 4., 0., 2., 2., 2., 0., 0., 0., 0., 0.] {
        data.extend(v.to_le_bytes());
    }
    data.extend(2u32.to_le_bytes());
    for v in [0.25f64, 0.25, 0.25, 1., 0.5, 11., 2., 0., 0., 0., 0.] {
        data.extend(v.to_le_bytes());
    }
    std::fs::write(&path, data).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
        .arg(&path)
        .arg(&heads)
        .args(["4", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&heads).unwrap();
    std::fs::remove_file(&heads).unwrap();
    let values: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_le_bytes)
        .collect();
    assert_eq!(values, [12., -0.75, 2., -4., 0., 0., 0.]);
    let log = String::from_utf8(output.stdout).unwrap();
    assert_eq!(log.matches("\"loss\":2,").count(), 2);
    assert_eq!(log.matches("\"iterations\":0,").count(), 4);
}

// The middle step carries an elastic rate of two. The final steady
// system must neither see the earlier tangent nor affect its adjoint.
fn timeline(slots: u32, shared: bool, gradient_only: bool) -> std::process::Output {
    let path = std::env::temp_dir().join(format!(
        "dw-time-{}-{slots}-{gradient_only}",
        std::process::id()
    ));
    let heads = path.with_extension("heads");
    let mut data = if shared { b"DWVK0009" } else { b"DWVK0008" }.to_vec();
    for v in [2u32, 1, 1] {
        data.extend(v.to_le_bytes());
    }
    data.extend([1, 2]);
    for v in [10.0f64, 10., 4., 0., 2., 2., 2., 0., 0., 0., 0., 0.] {
        data.extend(v.to_le_bytes());
    }
    data.extend(slots.to_le_bytes());
    for v in [0.25f64, 0.25, 0.25] {
        data.extend(v.to_le_bytes());
    }
    let parameters = [[1.0f64, 0.5, 11., 2.], [0., 0., 8., 1.], [0., 2., 4., 1.]];
    for i in 0..slots as usize {
        let start = usize::from(shared && i > 0);
        for v in &parameters.get(i).copied().unwrap_or_default()[start..] {
            data.extend(v.to_le_bytes());
        }
    }
    data.extend(3u32.to_le_bytes());
    for (q, rate, fixed) in [(4.0f64, 0., 10.), (0., 2., 8.), (2., 0., 5.)] {
        data.extend(u32::from(rate != 0.).to_le_bytes());
        data.extend(0u32.to_le_bytes());
        for v in [q, q, rate, 0., 0., 0., 0., fixed] {
            data.extend(v.to_le_bytes());
        }
    }
    std::fs::write(&path, data).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
        .env("DW_VK_GRADIENT_ONLY", if gradient_only { "1" } else { "0" })
        .arg(&path)
        .arg(&heads)
        .args(["4", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    if output.status.success() {
        let bytes = std::fs::read(&heads).unwrap();
        std::fs::remove_file(heads).unwrap();
        let actual: Vec<_> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect();
        if gradient_only {
            assert_eq!(actual, [12., 10., 6., -7.]);
            assert!(!String::from_utf8_lossy(&output.stdout).contains("jvp"));
        } else if shared {
            // Common log-K perturbation acts on every face. The last
            // output accumulates -1, -1 and -5, once per replay.
            assert_eq!(
                actual,
                [12., 10., 6., -0.75, 2.5, -0.875, 0.5, 0.5, 1., -7.]
            );
        } else {
            assert_eq!(
                &actual[..12],
                &[12., 10., 6., -0.75, 2.5, -5., -0.375, 0.5, -1., 1., 1., -1.]
            );
            assert_eq!(&actual[12..], &[0.; 9]);
        }
    }
    output
}

#[test]
fn incomplete_derivative_series_rejected_before_vulkan() {
    let out = timeline(4, false, false);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("scheduled endpoint"));
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn stored_tangent_and_reverse_storage_reset_between_steady_steps() {
    let out = timeline(6, false, false);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn shared_permeability_overwrites_on_replay() {
    let out = timeline(3, true, false);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// Two partially saturated free cells discharge to a prescribed head.
// J = [[a,-b],[-a,b+c]] is nonsymmetric. Equal half-resistances
// contribute half the flux to each endpoint's log-K derivative.
#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn convertible_donor_transpose_and_undefined_switch() {
    let path = std::env::temp_dir().join(format!("dw-wet-gradient-{}", std::process::id()));
    let heads = path.with_extension("heads");
    let slope = 0.5f64 / (1. - 1.0e-6);
    let b = (1.5 - 1.0e-6) / (1. - 1.0e-6);
    let a = b + slope;
    let c = 1. + slope;
    for tie in [false, true] {
        let fixed: f64 = if tie { 2. } else { 1. };
        let q = 2. - fixed - b;
        let mut data = b"DWVK000B".to_vec();
        for n in [3u32, 1, 1] {
            data.extend(n.to_le_bytes());
        }
        data.extend([1, 1, 2]);
        for field in [
            [3., 2., fixed],
            [b, q, 0.],
            [2., 4., 2.],
            [2., 2., 0.],
            [0.; 3],
            [0.; 3],
        ] {
            for value in field {
                data.extend(value.to_le_bytes());
            }
        }
        data.extend(1u32.to_le_bytes());
        for v in [0.25f64; 6]
            .into_iter()
            .chain([0., 0., 1., 0., 2., 2., 1., 1.])
        {
            data.extend(v.to_le_bytes());
        }
        data.extend(1u32.to_le_bytes());
        for v in [0.0f64, 0., 0., 4., 4., if tie { 8. } else { 4. }] {
            data.extend(v.to_le_bytes());
        }
        data.extend([0; 8]); // steady with no DRN or RIV entries
        for v in [
            b,
            q,
            b,
            q.abs(),
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            fixed,
        ] {
            data.extend(v.to_le_bytes());
        }
        std::fs::write(&path, data).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
            .arg(&path)
            .arg(&heads)
            .args(["4", "1"])
            .output()
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        if tie {
            assert!(!out.status.success());
            assert!(String::from_utf8_lossy(&out.stdout).contains("\"solve_s\""));
            continue;
        }
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = std::fs::read(&heads).unwrap();
        std::fs::remove_file(&heads).unwrap();
        let u1 = 1. / c;
        let u0 = (1. + b * u1) / a;
        let l1 = b / (a * c);
        let l0 = 1. / a + l1;
        let g0 = -0.5 * b * (l0 - l1);
        let expected = [3., 2., u0, u1, l0, l1, g0, g0 - 0.5 * l1];
        assert_eq!(bytes.len(), 8 * expected.len());
        for (&chunk, want) in bytes.as_chunks::<8>().0.iter().zip(expected) {
            let got = f64::from_le_bytes(chunk);
            assert!((got - want).abs() < 1.0e-10, "got {got} expected {want}");
        }
    }
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn rolling_adjoint_matches_static_field_after_replay() {
    let out = timeline(3, true, true);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).matches("vjp").count(),
        6
    );
}

#[test]
fn rolling_adjoint_requires_one_shared_field() {
    let out = timeline(3, false, true);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("static log-K"));
}
