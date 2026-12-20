#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Use a Python environment with the extension built for this device.
set -eu
cd "$(dirname "$0")/.."
export DW_TEST_DEVICE=${1:-cpu}
python -c 'from darcywarp_rust import NativeCompute, Engine; assert hasattr(Engine, "enable_sparse")'
python -m examples.native_coupling --device "$DW_TEST_DEVICE"
python -m pytest -q tests/test_native_rust_2d.py tests/test_native_hydraulic_coupling.py
python -m pytest -q rust/tests/test_backend.py -k rust-native
