#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run from a trusted engine checkout. The optional model checks import
# and execute the original checkouts in two isolated Python environments.
set -euo pipefail
umask 077
usage() {
    echo "Usage: $0 vulkan:N|vulkan-software [--calibrate] [--production] [--models] [--canterbury] [--large] [--debug]" >&2
    exit 2
}
[[ $# -gt 0 ]] || usage
device=$1
shift
[[ $device =~ ^vulkan:[0-9]+$ || $device == vulkan-software ]] || usage
production=false
models=false
calibrate=false
canterbury=false
large=false
profile=release
flags=(--release)
for option in "$@"; do
    case $option in
        --production) production=true ;;
        --models) models=true ;;
        --calibrate) calibrate=true ;;
        --canterbury) canterbury=true; models=true ;;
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
if $calibrate; then
    cargo build --locked "${flags[@]}" -p gpu-execution --features vulkan --bin gpu-execution
    tuner="$bin/gpu-execution"
    "$tuner" devices > "$out/probes.json"
    "$tuner" tune --device "$device" --seconds "${GPU_EXECUTION_TUNE_SECONDS:-60}" > "$out/calibration.json"
    "$tuner" profile --device "$device" > "$out/profile.json"
    "$tuner" benchmark --device "$device" > "$out/benchmark.json"
    jq -e --arg id "$device" '.hardware.selector == $id and
      (.result.comparisons | length > 0) and all(.result.comparisons[]; .max_abs_error == 0)' \
        "$out/benchmark.json" >/dev/null
    jq -r -f native/tests/benchmark-table.jq "$out/benchmark.json" > "$out/kernel-times.tsv"
    jq '.result | {elapsed_s, budget_exhausted, reused, skipped_memory, rejected,
        extended_confirmations, reverted, calibrated:(.trials|length)}' \
        "$out/calibration.json"
fi
cargo build --locked "${flags[@]}" -p gpu-execution --features vulkan --example benchmark --example registers
run_case() {
    local target=$1 precision=$2 rows=$3
    local file="$out/${target//:/-}-$precision-$rows.json"
    "$bin/examples/benchmark" "$target" "$precision" "$rows" 2 > "$file"
    jq -e '(.device == "cpu" or .software_vulkan) as $host |
        .measurements | [.first_timing,.steady_timing] | all(.[];
          .wall_s > 0 and (.process_cpu_s == null or .process_cpu_s >= 0) and
          (if .estimated_uncontended_s == null then .estimated_lost_s == null
           else $host and .estimated_lost_s >= 0 and .estimated_uncontended_s >= 0 and
             .estimated_uncontended_s <= .wall_s end))
      ' "$file" >/dev/null || { echo "Invalid batch timing in $file" >&2; exit 1; }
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
production_failed=0
if $production; then
    : "${WARP_REFERENCE_PYTHON:?Set the Warp CPU interpreter}" "${WARP_TEST_PYTHON:?Set the bridge interpreter}"
    for var in DARCYWARP_PERSONAL_ROOT RICHARDSWARP_ROOT FLOODWARP_ROOT; do
        [[ ${!var:-} = /* ]] || { echo "Set an absolute path for $var" >&2; exit 2; }
    done
    # Production controls use release builds and independent result
    # directories. Retain each failure while continuing other families.
    mkdir "$out/production"
    richards=(flat slope seasonal pumping)
    if $large; then richards+=(million); fi
    # Only opt into experimental dispatch profiles for explicitly calibrated release runs.
    # Production extensions always use the release compiler fingerprint.
    queue_width=${GPU_EXECUTION_QUEUE_WIDTH:-1}
    structured_shader=${GPU_EXECUTION_STRUCTURED_SHADER:-0}
    if $calibrate && [[ $profile == release ]]; then
        if [[ -z ${GPU_EXECUTION_QUEUE_WIDTH+x} ]]; then queue_width=auto; fi
        if [[ -z ${GPU_EXECUTION_STRUCTURED_SHADER+x} ]]; then structured_shader=auto; fi
    fi
    printf '%s\n' "$queue_width" > "$out/production/queue-width.txt"
    printf '%s\n' "$structured_shader" > "$out/production/structured-shader.txt"
    production_case() {
        local suite=$1
        shift
        WARP_RESULTS="$out/production" WARP_HANCOCK_MANNING=fp64 WARP_HANCOCK_WARMUP="${WARP_HANCOCK_WARMUP:-1}" \
            GPU_EXECUTION_QUEUE_WIDTH="$queue_width" GPU_EXECUTION_STRUCTURED_SHADER="$structured_shader" \
            WARP_RICHARDS_WARMUP="${WARP_RICHARDS_WARMUP:-1}" \
            "$root/native/tests/$suite.sh" "$device" "$@" 2>&1 \
            | tee "$out/production/$suite.log" || production_failed=1
    }
    production_case personal-vfcg
    production_case richards-packed "${richards[@]}"
    regimes=(localized broad_patch channel rain floodplain pulse front opening basin_rain channels)
    if [[ -n ${WARP_ORTON_DIRECTORY:-} ]]; then regimes+=(orton); fi
    production_case hancock-regimes "${regimes[@]}"
    production_case hancock-leaf base/explicit minor/subcycled crest/packed crest/diagonal switch/auto
fi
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
        --test history --test packed --test flow --test transport --test newton --test coupled \
        -- --ignored --nocapture --test-threads=1 2>&1 | tee "$out/models.log"
    # Keep reference paths separate from the compiled extension. Execute both
    # candidates even if just one comparison fails, retaining the failed report.
    verify_model() {
        local script=$1 extension=$2 package=$3
        shift 3
        local failed=0
        PYTHONPATH="$package" "$WARP_REFERENCE_PYTHON" -B "$root/native/tests/$script" reference "$@" "$WARP_RESULTS" || return 1
        for selection in cpu "$device"; do
            GPU_EXECUTION_DEVICE="$selection" PYTHONPATH="$WARP_RESULTS/$extension:$package" \
                "$WARP_TEST_PYTHON" -B "$root/native/tests/$script" "$selection" "$@" "$WARP_RESULTS" || failed=1
        done
        return "$failed"
    }
    cd "$WARP_RESULTS"
    # Keep every independent control and timing report, even after a
    # failed field comparison. Failure is sticky across all workflows.
    failed=0
    verify_model steady_columns.py newton-extension "$RICHARDSWARP_ROOT" || failed=1
    verify_model temporal_columns.py coupled-extension "$RICHARDSWARP_ROOT" || failed=1
    verify_model root_columns.py coupled-extension "$RICHARDSWARP_ROOT" || failed=1
    verify_model multilevel.py newton-extension "$RICHARDSWARP_ROOT" || failed=1
    verify_model multilevel.py newton-extension "$RICHARDSWARP_ROOT" --faces || failed=1
    verify_model groundwater_scale.py extension "$DARCYWARP_ROOT" 400 250 || failed=1
    if $canterbury; then
        for selection in reference cpu "$device"; do
            python="$WARP_TEST_PYTHON"
            module="$WARP_RESULTS/extension:$DARCYWARP_ROOT"
            if [[ $selection == reference ]]; then
                python="$WARP_REFERENCE_PYTHON"
                module="$DARCYWARP_ROOT"
            fi
            GPU_EXECUTION_DEVICE="$selection" PYTHONPATH="$module" "$python" -B \
                "$root/native/tests/canterbury.py" "$selection" "$WARP_RESULTS" sea_precedence || failed=1
        done
    fi
    if $large; then
        verify_model groundwater_scale.py extension "$DARCYWARP_ROOT" 1000 1000 || failed=1
    fi
    "$WARP_TEST_PYTHON" -B "$root/native/tests/host_timing.py" "$WARP_RESULTS" > "$out/solve-times.json"
    jq -e --arg id "$device" '
        [.[] | select(.case | startswith("hancock-channel-"))] |
        (map(.method) | sort) == (["Warp CPU","Rust CPU",$id] | sort) and
        all(.[]; .validated and .interval == "solve" and .iterations > 0 and
                .wall_s > 0 and .process_cpu_s >= 0 and .construction_and_upload_s >= 0)
    ' "$out/solve-times.json" >/dev/null || { echo "Incomplete Hancock channel timings" >&2; exit 1; }
    jq -r -f "$root/native/tests/matched-methods.jq" "$out/solve-times.json" > "$out/matched-methods.csv"
    jq -r -f "$root/native/tests/solve-times.jq" "$out/solve-times.json" \
        | tee "$out/solve-times.tsv"
    if $calibrate; then
        jq -e --arg id "$device" --slurpfile profile "$out/profile.json" '
            [.[] | select(.method == $id and (.case | test("^(confined-pcg-|canterbury-|nmpfa-steady-|hancock-channel-)")))] | length > 0 and all(.[];
                .tuning.enabled and .tuning.cache == "loaded" and
                .tuning.runtime == $profile[0].profile.hardware.runtime and
                .tuning.choices == ($profile[0].profile.choices | length))
        ' "$out/solve-times.json" >/dev/null || { echo "Model did not load the calibrated profile" >&2; exit 1; }
    fi
    (( failed == 0 )) || exit 1
fi
(( production_failed == 0 )) || { echo "Production checks failed. See $out/production" >&2; exit 1; }
echo "Selected checks passed on $device. See $out"
