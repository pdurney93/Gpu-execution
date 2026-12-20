#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Exercise the native FP64 kernels and all five CLI profiles on a real
# Vulkan driver. Use "vulkan-software" to explicitly select Mesa lavapipe.
set -eu
cd "$(dirname "$0")"
export DW_TEST_DEVICE=${1:-vulkan}
case "$DW_TEST_DEVICE" in
    vulkan|vulkan-software) ;;
    *) echo "Usage: $0 [vulkan|vulkan-software]" >&2; exit 2 ;;
esac
packages=(-p dw-gpu -p dw-cli --features vulkan --locked)
cargo test "${packages[@]}"
cargo test "${packages[@]}" --test vulkan --test native -- --ignored --test-threads=1 --nocapture
