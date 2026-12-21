#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Compile and execute a consumer of converted Warp source without Python.
set -euo pipefail
cd "$(dirname "$0")/.."
unset WARP_IMPORT_ROOTS WARP_FLOAT WARP_ORDERED WARP_CHECKED WARP_SOURCES
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo run --locked -p gpu-execution --example affine -- cpu
mkdir -p outputs
work=$(mktemp -d outputs/consumer.XXXXXXXX)
cargo run --locked -p warp-import -- convert platform/affine.py "$work/kernels" --strict

# The generated crate name includes a content ID. Reference its declared
# package as a path dependency and leave every generated file intact.
package=$(sed -n 's/^name = "\(converted-kernels-[a-f0-9]*\)"$/\1/p' "$work/kernels/Cargo.toml")
[[ "$package" =~ ^converted-kernels-[a-f0-9]+$ ]]
cat > "$work/Cargo.toml" <<TOML
[workspace]
exclude = ["kernels"]

[package]
name = "affine-consumer"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
converted = { package = "$package", path = "kernels" }
gpu-execution = { path = "../../native/rust/gpu-execution" }
TOML
cp Cargo.lock "$work/Cargo.lock"
mkdir "$work/src"
cat > "$work/src/main.rs" <<'RS'
// SPDX-License-Identifier: AGPL-3.0-only
use converted::kernel_0000::affine;
use gpu_execution::{Device, Result};

fn main() -> Result<()> {
    let device = Device::cpu();
    let x = device.upload(&[0.0, 1.0, 2.0, 3.0])?;
    let mut y = device.zeros(4)?;
    affine(&device, 4, &x, &mut y)?;
    let actual = y.read()?;
    assert_eq!(actual, [1.0, 4.0, 7.0, 10.0]);
    println!("Converted affine on CPU / {actual:?}");
    Ok(())
}
RS
cargo run --manifest-path "$work/Cargo.toml"
echo "Inspect the standalone consumer at $work"
