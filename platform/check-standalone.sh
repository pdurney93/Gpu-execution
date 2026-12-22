#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Validate only the five standalone GPU Execution crates and their tooling.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cargo >/dev/null || { echo 'Cargo is required' >&2; exit 1; }
command -v python3 >/dev/null || { echo 'Python 3 is required' >&2; exit 1; }
python3 -c 'import numpy, mpmath' || {
    echo 'Install NumPy and mpmath for numerical regression tests' >&2
    exit 1
}

cargo test --locked \
    -p execution-ir -p gpu-execution -p gpu-execution-macros \
    -p warp-import -p warp-compat --features warp,views

DW_TEST_DEVICE=vulkan-software cargo test --locked -p gpu-execution \
    --features vulkan,spatial \
    --test checked --test grouping --test resident_geometry -- --ignored --nocapture

for suite in test_accept.py test_execution_evidence.py test_gpu_only.py test_loader.py test_native_grid.py; do
    echo "Running platform/$suite"
    env -u DW_TEST_DEVICE python3 "platform/$suite"
done

bash platform/check-rust.sh
