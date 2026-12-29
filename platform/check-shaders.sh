#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
cd "$(dirname "$0")/.."
export DW_TEST_DEVICE=${1:?Select vulkan-software or a physical vulkan:N device}
export RUST_MIN_STACK=33554432
suite=(cargo test --locked -p gpu-execution --features vulkan,warp,views --lib)
"${suite[@]}"
options=(--ignored --test-threads=1)
if [[ "$DW_TEST_DEVICE" == vulkan-software ]]; then
    # Lavapipe crashes in vkCreateComputePipelines for these two workgroup
    # shaders. Physical qualification includes both rollback checks.
    options+=(--skip ordered_terms_tail_retry_and_rollback --skip tile_order_retry_and_rollback)
fi
GPU_EXECUTION_COMPILER=flow GPU_EXECUTION_GROUP_TRANSFERS=on \
    GPU_EXECUTION_TYPED_REPLAY=on GPU_EXECUTION_CONTRACT=affine \
    "${suite[@]}" checked::shader:: -- "${options[@]}"
