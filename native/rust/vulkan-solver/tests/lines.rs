// SPDX-License-Identifier: AGPL-3.0-only
//! Manufactured solution with a hole, an internal CHD, singleton
//! segments, seven layers and partial aggregates on both axes.
use std::{path::Path, process::Command};

fn fixture(path: &Path, layers: usize) -> Vec<f64> {
    let shape = [11, 5, layers];
    let n: usize = shape.iter().product();
    let mut data = b"DWVK0001".to_vec();
    for size in shape {
        data.extend((size as u32).to_le_bytes());
    }
    let state: Vec<u8> = (0..n)
        .map(|i| match (i % 11, (i / 11) % 5, i / 55) {
            (0, _, _) => 2,
            (5, 1, _) if layers == 3 => 0,
            _ if layers == 3 => 1,
            (5, 1, 1) | (6, 3, 5) => 2,
            (3, 2, 3) | (6, 3, 1) | (9, 1, 0) => 0,
            _ => 1,
        })
        .collect();
    data.extend(&state);
    let exact: Vec<_> = (0..n).map(|i| 10. + ((i * 13) % 31) as f64 / 16.).collect();
    let mut diag = vec![0.; n];
    let mut source = vec![0.; n];
    let mut faces = vec![vec![0.; n]; 3];
    for (k, stride) in [1, 11, 55].into_iter().enumerate() {
        for i in 0..n {
            if (i / stride) % shape[k] == shape[k] - 1 {
                continue;
            }
            let j = i + stride;
            if state[i] == 0 || state[j] == 0 {
                continue;
            }
            let c = if k == 2 {
                13. + (i % 8) as f64
            } else {
                1. + (i % 4) as f64
            };
            faces[k][i] = c;
            diag[i] += c;
            diag[j] += c;
            let flux = c * (exact[i] - exact[j]);
            source[i] += flux;
            source[j] -= flux;
        }
    }
    let initial: Vec<_> = (0..n)
        .map(|i| if state[i] == 2 { exact[i] } else { 10. })
        .collect();
    for field in [&initial, &source, &diag, &faces[0], &faces[1], &faces[2]] {
        for value in field {
            data.extend(value.to_le_bytes());
        }
    }
    let free: Vec<_> = (0..n).filter(|&i| state[i] == 1).collect();
    let mut expected = Vec::new();
    if layers == 7 {
        // Shift every head and the prescribed values by the same
        // amount. Face fluxes are unchanged. Only elastic storage
        // changes the required source in the first transient step.
        data[..8].copy_from_slice(b"DWVK0003");
        data.extend(3u32.to_le_bytes());
        let mut previous = 0.;
        for (kind, shift, storage) in [(0u32, 0.0f64, 0.0f64), (1, 0.25, 2.), (1, -0.125, 0.)] {
            data.extend(kind.to_le_bytes());
            data.extend(0u32.to_le_bytes());
            let rates: Vec<_> = free
                .iter()
                .map(|&i| source[i] + storage * (shift - previous))
                .collect();
            for &rate in &rates {
                data.extend(rate.to_le_bytes());
            }
            for &rate in &rates {
                data.extend(rate.abs().to_le_bytes());
            }
            for _ in &free {
                data.extend(storage.to_le_bytes());
            }
            data.resize(data.len() + 8 * (3 * free.len() + 1), 0);
            for i in 0..n {
                if state[i] == 2 {
                    data.extend((exact[i] + shift).to_le_bytes());
                }
            }
            expected.extend(free.iter().map(|&i| exact[i] + shift));
            previous = shift;
        }
    } else {
        expected.extend(free.iter().map(|&i| exact[i]));
    }
    std::fs::write(path, data).unwrap();
    expected
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn segmented_lines_with_interior_ground_and_replay() {
    let input = std::env::temp_dir().join(format!("dw-lines-{}", std::process::id()));
    let heads = input.with_extension("out");
    for layers in [3, 7] {
        let exact = fixture(&input, layers);
        for width in ["64", "32"] {
            let mut reference = None;
            for coarse in if layers == 3 {
                &["0", "1"][..]
            } else {
                &["0"][..]
            } {
                let result = Command::new(env!("CARGO_BIN_EXE_finite-volume"))
                    .env("DW_VK_LINES", "1")
                    .env("DW_VK_PLANES", "1")
                    .env("DW_VK_COARSE", coarse)
                    .env("DW_VK_Z_BITS", width)
                    .arg(&input)
                    .arg(&heads)
                    .args(["12", "1"])
                    .output()
                    .unwrap();
                assert!(
                    result.status.success(),
                    "{}",
                    String::from_utf8_lossy(&result.stderr)
                );
                assert!(String::from_utf8_lossy(&result.stdout)
                    .contains(&format!("\"planes\":{}", layers == 3)));
                let values = std::fs::read(&heads).unwrap();
                assert_eq!(values.len(), exact.len() * 8);
                for (&bytes, &expected) in values.as_chunks::<8>().0.iter().zip(&exact) {
                    assert!((f64::from_le_bytes(bytes) - expected).abs() < 1e-10);
                }
                if let Some(bytes) = reference.as_ref() {
                    assert_eq!(&values, bytes);
                }
                reference = Some(values);
            }
        }
    }
    std::fs::remove_file(input).unwrap();
    std::fs::remove_file(heads).unwrap();
}
