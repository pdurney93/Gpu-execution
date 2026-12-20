#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Exercise FP64 kernels and all CLI profiles on an explicit compute device.
set -eu
cd "$(dirname "$0")"
export DW_TEST_DEVICE=${1:-vulkan}
case "$DW_TEST_DEVICE" in
    arc|vulkan|vulkan-software) feature=vulkan ;;
    cuda|rocm) feature="$DW_TEST_DEVICE" ;;
    *) echo "Usage: $0 [arc|vulkan|vulkan-software|cuda|rocm]" >&2; exit 2 ;;
esac
packages=(-p dw-gpu -p dw-cli --features "$feature" --locked)
cargo test "${packages[@]}"
cargo test "${packages[@]}" --test compute --test native -- --ignored --test-threads=1 --nocapture
