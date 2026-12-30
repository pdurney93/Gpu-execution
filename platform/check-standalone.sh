#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Validate only the five standalone GPU Execution crates and their tooling.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cargo >/dev/null || { echo 'Cargo is required' >&2; exit 1; }
command -v python3 >/dev/null || { echo 'Python 3.10+ with venv and pip is required' >&2; exit 1; }

cargo test --locked \
    -p execution-ir -p gpu-execution -p gpu-execution-macros \
    -p warp-import -p warp-compat --features warp,views

# The Rust sine test invokes python3 for its high-precision reference.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 -m venv "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip install --disable-pip-version-check --no-deps -r platform/requirements-validation.txt
# Each case opens its own Mesa device. Isolate pipeline compilation and
# give LLVM the same thread stack as check-shaders.sh.
PATH="$work/venv/bin:$PATH" DW_TEST_DEVICE=vulkan-software RUST_MIN_STACK=33554432 cargo test --locked -p gpu-execution \
    --features vulkan,spatial \
    --test checked --test grouping --test resident_geometry --test multi_cursor --test cursor_pool -- --ignored --nocapture --test-threads=1
bash platform/check-shaders.sh vulkan-software

cargo build --locked -p warp-import
target_dir=$(cargo metadata --locked --no-deps --format-version=1 |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
importer="$target_dir/debug/warp-import"
[[ -x "$importer" ]] || { echo "Missing warp-import at $importer" >&2; exit 1; }

"$python" -m pip install --disable-pip-version-check --no-deps --no-build-isolation .
"$python" - <<'PYTHON'
from importlib import metadata
from pathlib import Path
from setuptools.config.pyprojecttoml import read_configuration

project = read_configuration("pyproject.toml", expand=False)["project"]
expected = {project["name"]: project["version"]}
for line in Path("platform/requirements-validation.txt").read_text().splitlines():
    pin = line.partition("#")[0].strip()
    if pin:
        name, version = pin.split("==")
        expected[name] = version

for name, version in expected.items():
    actual = metadata.version(name)
    if actual != version:
        raise SystemExit(f"Expected {name} {version}, installed {actual}")
if any((d.metadata["Name"] or "").lower() == "warp-lang" for d in metadata.distributions()):
    raise SystemExit("The standalone validation environment contains warp-lang")
PYTHON

export GPU_EXECUTION_IMPORTER="$importer"
export GPU_EXECUTION_CACHE="$work/loader-cache"
mkdir -m 700 "$GPU_EXECUTION_CACHE"
unset PYTHONPATH GPU_EXECUTION_SOURCES WARP_IMPORT_ROOTS WARP_FLOAT
unset DW_TEST_DEVICE GPU_ONLY_EXTENSION GPU_EXECUTION_GPU_ONLY

for suite in test_accept.py test_execution_evidence.py; do
    echo "Running platform/$suite in the isolated candidate environment"
    "$python" -B "platform/$suite" -v
done
"$python" -B platform/test_gpu_only.py -v GPUOnly.test_loader GPUOnly.test_backend_selection

# These are substantive installed-bridge runs, not optional device skips.
GPU_EXECUTION_DEVICE=cpu DW_TEST_DEVICE=cpu \
    "$python" -B platform/test_loader.py
GPU_EXECUTION_DEVICE=cpu DW_TEST_DEVICE=cpu \
    "$python" -B platform/test_native_grid.py -v
GPU_EXECUTION_DEVICE=vulkan-software DW_TEST_DEVICE=vulkan-software \
    "$python" -B platform/test_native_grid.py -v

for device in cpu vulkan-software; do
    WARP_CHECKED=1 WARP_ORDERED=0 WARP_FLOAT=f64 GPU_EXECUTION_DEVICE="$device" \
        "$python" -B platform/test_numerics.py
    for precision in f32 f64; do
        WARP_CHECKED=1 WARP_ORDERED=0 WARP_FLOAT="$precision" GPU_EXECUTION_DEVICE="$device" \
            "$python" -B platform/test_translation.py
    done
    GPU_EXECUTION_DEVICE="$device" "$python" -B platform/test_repo_run.py
    GPU_EXECUTION_DEVICE="$device" "$python" -B platform/test_linear.py
    WARP_CHECKED=1 WARP_ORDERED=0 WARP_FLOAT=f64 GPU_EXECUTION_DEVICE="$device" \
        "$python" -B platform/test_views.py
    WARP_CHECKED=1 WARP_ORDERED=0 WARP_FLOAT=f64 GPU_EXECUTION_DEVICE="$device" \
        "$python" -B platform/test_adjoint.py
done
"$python" -B platform/test_dual_precision.py

# Provision the compiled binding used by the GPU-only policy test. This test
# rejects CPU/software selections and does not dispatch a physical GPU kernel.
"$importer" build platform/affine.py "$work/gpu-only" vulkan --strict
GPU_ONLY_EXTENSION="$work/gpu-only" \
    "$python" -B platform/test_gpu_only.py -v

# Use the portable extension here. The source wheel above exercises the
# project-specific compiler and cannot replay portable command sequences.
unset GPU_EXECUTION_IMPORTER
GPU_EXECUTION_NATIVE_WHEEL=debug "$python" -m pip install --disable-pip-version-check \
    --no-deps --no-build-isolation --target "$work/portable" .
PYTHONPATH="$work/portable" GPU_EXECUTION_RUNTIME=portable GPU_EXECUTION_DEVICE=vulkan-software \
    GPU_EXECUTION_SOURCES="$PWD/platform/test_graph_staging.py" \
    GPU_EXECUTION_SWEEPS=on GPU_EXECUTION_POINTWISE=on WARP_CHECKED=1 WARP_ORDERED=0 WARP_FLOAT=f64 \
    "$python" -B platform/test_graph_staging.py -v

bash platform/check-rust.sh
