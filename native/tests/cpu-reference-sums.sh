#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Reuse the original CPU arrays in one trusted --models directory. Keep
# the diagnostic out of both the production timings and the evidence join.
set -euo pipefail
umask 077
if [[ $# != 1 ]]; then
    echo "Usage: $0 PATH_TO_MODEL_REPORTS" >&2
    exit 2
fi
input=$(cd -- "$1" && pwd -P)
cd "$(dirname "$0")/../.."
root=$PWD
: "${DARCYWARP_ROOT:?Set the absolute DarcyWarp path}" "${WARP_TEST_PYTHON:?Set the bridge interpreter}"
if [[ $DARCYWARP_ROOT != /* || $WARP_TEST_PYTHON != /* ]]; then
    echo "Expected absolute paths for DarcyWarp and Python" >&2
    exit 2
fi
if [[ ! -r "$input/../DARCYWARP_ROOT.txt" || ! -r "$input/confined-pcg-400x250.npz" ]]; then
    echo "Expected a --models directory containing the original 400 x 250 Warp CPU reference" >&2
    exit 1
fi
revision=$(git -C "$DARCYWARP_ROOT" rev-parse HEAD)
if [[ $revision != "$(< "$input/../DARCYWARP_ROOT.txt")" ||
      -n $(git -C "$DARCYWARP_ROOT" status --porcelain -- DARCY_WARP_PACKAGE) ]]; then
    echo "Use the same clean DarcyWarp sources as the original run" >&2
    exit 1
fi
out=$(mktemp -d "$input/../cpu-sums.XXXXXXXX")
echo "CPU input-order control in $out"
git rev-parse HEAD > "$out/engine.txt"
printf '%s\n' "$revision" > "$out/DARCYWARP_ROOT.txt"
export WARP_FLOAT=f64 WARP_CHECKED=1 WARP_ORDERED=0 GPU_EXECUTION_DEVICE=cpu
unset PYTHONOPTIMIZE WARP_IMPORT_ROOTS
bin=$(cargo metadata --no-deps --locked --format-version 1 | jq -er .target_directory)
cargo build --release --locked -p warp-import
"$bin/release/warp-import" build "$DARCYWARP_ROOT/DARCY_WARP_PACKAGE/warped_darcy.py" \
    "$out/module" cpu --release --cpu-reference-sums
export PYTHONPATH="$out/module:$DARCYWARP_ROOT"
cd "$out"
run_control() {
    local name=$1 script=$2
    shift 2
    [[ -f "$input/$name.npz" ]] || return 0
    cp -- "$input/$name.npz" "$out/" || return 1
    "$WARP_TEST_PYTHON" -B "$root/native/tests/$script" cpu "$@" || return 1
    jq -e '.validated and .device=="cpu" and (.trace|length>0) and
        all(.trace[]; .cpu_reference_sums and .execution_mode!="ordered")' "$name-cpu.json" >/dev/null
}
failed=0
run_control confined-pcg-400x250 groundwater_scale.py 400 250 "$out" || failed=1
run_control canterbury-100m-sea_precedence canterbury.py "$out" sea_precedence || failed=1
run_control confined-pcg-1000x1000 groundwater_scale.py 1000 1000 "$out" || failed=1
"$WARP_TEST_PYTHON" -B "$root/native/tests/host_timing.py" "$out" > "$out/control-times.json"
exit "$failed"
