#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run from a trusted engine checkout. The optional model checks import
# and execute the original checkouts in two isolated Python environments.
set -euo pipefail
umask 077
usage() {
    echo "Usage: $0 vulkan:N|vulkan-software [--models] [--large] [--debug]" >&2
    exit 2
}
[[ $# -gt 0 ]] || usage
device=$1
shift
[[ $device =~ ^vulkan:[0-9]+$ || $device == vulkan-software ]] || usage
models=false
large=false
profile=release
flags=(--release)
for option in "$@"; do
    case $option in
        --models) models=true ;;
        --large) large=true ;;
        --debug) profile=debug; flags=() ;;
        *) usage ;;
    esac
done
command -v jq >/dev/null || { echo "Install jq to verify Vulkan identity." >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$root"
base=${WARP_RESULTS:-${TMPDIR:-/tmp}}
mkdir -p -- "$base"
out=$(mktemp -d "$(cd "$base" && pwd -P)/vulkan-accept.XXXXXXXX")
echo "Results in $out"
git rev-parse HEAD > "$out/engine.txt"
rustc -Vv > "$out/rustc.txt"
cargo --version > "$out/cargo.txt"
printf '%s\n' "$profile" "$device" > "$out/selection.txt"
export DW_TEST_DEVICE="$device"
unset PYTHONOPTIMIZE
target_dir=$(cargo metadata --format-version 1 --no-deps --locked | jq -er .target_directory)
bin="$target_dir/$profile"
cargo build --locked "${flags[@]}" -p dw-cli --features vulkan
"$bin/dw" --list-vulkan > "$out/adapters.json"
# A virtual or unknown adapter needs separate validation. Never use
# software as an implicit fallback for a missing physical selector.
jq -e --arg id "$device" '
    [.[] | select(.selector == $id)] | select(length == 1) | .[0] |
    select(if $id == "vulkan-software" then .software
           else (.software == false and (.kind | test("^(DiscreteGpu|IntegratedGpu)"))
                 and (.vendor == "AMD" or .vendor == "NVIDIA" or .vendor == "Intel")) end)
' "$out/adapters.json" > "$out/selected.json" || {
    echo "No unique matching adapter. See $out/adapters.json" >&2
    exit 1
}
cat "$out/selected.json"
cargo build --locked "${flags[@]}" -p gpu-execution --features vulkan --example benchmark --example registers
run_case() {
    local target=$1 precision=$2 rows=$3
    local file="$out/${target//:/-}-$precision-$rows.json"
    "$bin/examples/benchmark" "$target" "$precision" "$rows" 2 > "$file"
    if [[ $target != cpu ]]; then
        jq -e --slurpfile card "$out/selected.json" '
          .device == $card[0].selector and .adapter == $card[0].name and
          .software_vulkan == $card[0].software and .measurements.affine_max_abs == 0
        ' "$file" >/dev/null || { echo "Adapter or output mismatch in $file" >&2; exit 1; }
    fi
}
# Check FP32 before asking the driver for FP64. Opening the FP64
# buffers runs the arithmetic and readback probe in the Rust engine.
run_case "$device" f32 100003
jq -e .shader_float64 "$out/selected.json" >/dev/null || {
    echo "FP32 passed. Driver did not advertise shaderFloat64." >&2
    exit 1
}
for precision in f64 mixed f32; do
    for rows in 100003 1000003; do
        run_case cpu "$precision" "$rows"
        if [[ $precision != f32 || $rows != 100003 ]]; then
            run_case "$device" "$precision" "$rows"
        fi
    done
done
if $large; then
    for precision in f32 mixed f64; do
        run_case cpu "$precision" 20000000
        bytes=160000000
        if [[ $precision == f32 ]]; then bytes=80000000; fi
        if jq -e --argjson size "$bytes" '.max_buffer_bytes >= $size and .max_storage_binding_bytes >= $size' "$out/selected.json" >/dev/null; then
            run_case "$device" "$precision" 20000000
        else
            echo "Skipped 20M $precision on $device due to binding size" | tee -a "$out/skipped.txt"
        fi
    done
fi
"$bin/examples/registers" "$device" compact > "$out/checked.json"
cargo test --locked "${flags[@]}" -p gpu-execution --features vulkan,warp,views --tests \
    -- --include-ignored --test-threads=1 2>&1 | tee "$out/native.log"
if $models; then
    : "${WARP_REFERENCE_PYTHON:?Set the Warp CPU interpreter}" "${WARP_TEST_PYTHON:?Set the bridge interpreter}"
    for var in DARCYWARP_ROOT RICHARDSWARP_ROOT FLOODWARP_ROOT SHANZ_ROOT; do
        [[ ${!var:-} = /* ]] || { echo "Set an absolute path for $var" >&2; exit 2; }
        git -C "${!var}" rev-parse HEAD > "$out/$var.txt"
    done
    mkdir "$out/models"
    export WARP_RESULTS="$out/models" WARP_ORDERED=0 WARP_CHECKED=1 WARP_FLOAT=f64
    export WARP_IMPORT_ROOTS="$RICHARDSWARP_ROOT/richardswarp:$FLOODWARP_ROOT/src/floodwarp:$SHANZ_ROOT/shanz"
    export WARP_COUPLED_WARMUP=1
    cargo test --locked "${flags[@]}" -p warp-import --test flood --test production --test fgmres \
        --test history --test transport --test newton --test coupled \
        -- --ignored --nocapture --test-threads=1 2>&1 | tee "$out/models.log"
    # Keep reference paths separate from the compiled extension. Execute both
    # candidates even if just one comparison fails, retaining the failed report.
    verify_model() {
        local script=$1 extension=$2 package=$3
        shift 3
        local failed=0
        PYTHONPATH="$package" "$WARP_REFERENCE_PYTHON" -B "$root/native/tests/$script" reference "$@" "$WARP_RESULTS"
        for selection in cpu "$device"; do
            GPU_EXECUTION_DEVICE="$selection" PYTHONPATH="$WARP_RESULTS/$extension:$package" \
                "$WARP_TEST_PYTHON" -B "$root/native/tests/$script" "$selection" "$@" "$WARP_RESULTS" || failed=1
        done
        return "$failed"
    }
    cd "$WARP_RESULTS"
    verify_model steady_columns.py newton-extension "$RICHARDSWARP_ROOT"
    verify_model groundwater_scale.py extension "$DARCYWARP_ROOT" 400 250
    if $large; then
        verify_model groundwater_scale.py extension "$DARCYWARP_ROOT" 1000 1000
    fi
fi
echo "Selected checks passed on $device. See $out"
