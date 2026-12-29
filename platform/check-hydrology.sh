#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Repository hydrology integration checks; not part of the standalone export.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f native/rust/dw-cli/Cargo.toml ]]; then
    echo 'Hydrology checks require the full repository, not the standalone export' >&2
    exit 1
fi
command -v cargo >/dev/null || { echo 'Cargo is required' >&2; exit 1; }

if [[ ${1:-} != --catchment-only ]]; then
    cargo test --locked -p dw-coupling -p dw-cli -p dw-core --no-fail-fast
fi
cargo run --locked -p dw-cli --features vulkan -- \
    catchment --steps 100 --device vulkan-software --compare-cpu
