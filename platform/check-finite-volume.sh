#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run from a source checkout or standalone export. Both configurations
# validate every compiled shader with spirv-val during the build.
set -euo pipefail
cd "$(dirname "$0")/../native/rust/vulkan-solver"
case "${1:-host}" in
    host) test_args=() ;;
    device) test_args=(--include-ignored --test-threads=1) ;;
    *) echo "usage: bash platform/check-finite-volume.sh [host|device]" >&2; exit 2 ;;
esac
cargo test --release --locked -- "${test_args[@]}"
cargo test --release --locked --features hydrology -- "${test_args[@]}"
if [[ "${1:-host}" == device ]]; then
    cargo build --release --locked --features hydrology
    target=$(cargo metadata --locked --no-deps --format-version=1 |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
    FINITE_VOLUME_BIN="$target/release/finite-volume" python3 -B ../../../platform/test_finite_volume.py
    FINITE_VOLUME_BIN="$target/release/finite-volume" python3 -B ../../../platform/test_surface.py
fi
