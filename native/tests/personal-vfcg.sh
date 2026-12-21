#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Use the personal fork for both its production Warp driver and its own native CLI.
set -euo pipefail
umask 077
device=${1:-cpu}
[[ $# -le 1 && $device =~ ^(cpu|vulkan-software|vulkan:[0-9]+)$ ]] || {
    echo "Usage: $0 [cpu|vulkan:N|vulkan-software]" >&2
    exit 2
}
: "${WARP_REFERENCE_PYTHON:?set the Warp CPU interpreter}"
: "${WARP_TEST_PYTHON:?set the converted host interpreter}"
root=$(cd "${DARCYWARP_PERSONAL_ROOT:?set the personal DarcyWarp dev checkout}" && pwd -P)
[[ -f "$root/rust/bench_cpu.py" && -f "$root/rust/Cargo.lock" ]] || {
    echo "The personal DarcyWarp dev fork with rust/bench_cpu.py is required" >&2
    exit 2
}
base=${WARP_RESULTS:-${TMPDIR:-/tmp}}
mkdir -p -- "$base"
out=$(mktemp -d "$(cd "$base" && pwd -P)/personal-vfcg.XXXXXXXX")
echo "Results in $out"
cd "$(dirname "$0")/../.."
tests=$PWD/native/tests
git rev-parse HEAD > "$out/engine.txt"
git -C "$root" rev-parse HEAD > "$out/upstream.txt"
rustc -Vv > "$out/rustc.txt"
export WARP_FLOAT=f64 WARP_CHECKED=1 WARP_ORDERED=0 DARCY_FLOAT=float64
export WARP_IMPORT_ROOTS=$root/DARCY_WARP_PACKAGE DARCYWARP_CPU_BACKEND=warp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
features=()
if [[ $device != cpu ]]; then features=(--features dw-cli/vulkan); fi
{ time cargo build --manifest-path "$root/rust/Cargo.toml" --target-dir "$out/native" \
    --release --locked -p dw-cli; } 2>&1 | tee "$out/fork-build.log"
{ time cargo build --release --locked -p warp-import -p dw-cli "${features[@]}"; } 2>&1 | tee "$out/build.log"
bin=$(cargo metadata --format-version 1 --no-deps --locked | jq -er .target_directory)/release
{ time "$bin/warp-import" build "$WARP_IMPORT_ROOTS/solvers/warp_v_fcg.py" \
    "$out/extension" cpu --release; } 2>&1 | tee "$out/extension.log"
cd "$out"
paths=$root:$root/rust:$tests${DW_BENCHMARK_PYTHONPATH:+:$DW_BENCHMARK_PYTHONPATH}
export GPU_EXECUTION_DEVICE=cpu
run_case() {
    local method=$1 host=$WARP_REFERENCE_PYTHON modules=$paths
    shift
    if [[ $method == converted ]]; then
        host=$WARP_TEST_PYTHON
        modules=$out/extension:$paths
    fi
    PYTHONPATH=$modules "$host" -B "$tests/personal_vfcg.py" "$out" "$method" "$@"
}
run_case reference
run_case fork --binary "$out/native/release/dw"
run_case workspace --binary "$bin/dw"
run_case converted
if [[ $device != cpu ]]; then
    run_case accelerated --binary "$bin/dw" --device "$device"
fi
