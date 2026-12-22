#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Locked CPU and Mesa software Vulkan checks; no physical adapter required.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo test --locked --workspace --features warp,views

DW_TEST_DEVICE=vulkan-software cargo test --locked -p gpu-execution \
    --features vulkan,spatial \
    --test checked --test grouping --test resident_geometry -- --ignored --nocapture

cargo run --locked -p dw-cli --features vulkan -- \
    catchment --steps 100 --device vulkan-software --compare-cpu
