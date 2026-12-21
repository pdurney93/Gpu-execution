#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Same-method checkpoints for the upstream 304,552-cell quadtree.
set -euo pipefail
umask 077
device=${1:-cpu}
case "$device" in
    cpu) backend=cpu ;;
    vulkan-software) backend=vulkan ;;
    *) [[ $device =~ ^vulkan:[0-9]+$ ]] || { echo "Choose cpu, vulkan:N or vulkan-software" >&2; exit 2; }
       backend=vulkan ;;
esac
if (( $# )); then shift; fi
if (( !$# )); then
    set -- base/explicit crest/packed crest/diagonal switch/auto
fi
declare -A selected=()
for spec in "$@"; do
    if [[ ! $spec =~ ^(base|minor|crest|switch)/(explicit|subcycled|packed|diagonal|single-packed|wide-packed|auto)$ ]]; then
        echo "Expected phase/method such as crest/packed, got $spec" >&2
        exit 2
    fi
    [[ ! -v selected[$spec] ]] || { echo "Repeated case $spec" >&2; exit 2; }
    selected[$spec]=1
done
: "${WARP_REFERENCE_PYTHON:?set the Warp CPU interpreter}"
: "${WARP_TEST_PYTHON:?set the converted host interpreter}"
root=$(cd "${FLOODWARP_ROOT:?set the floodwarp checkout}" && pwd -P)
bench=$(cd "${FLOODWARP_BENCHMARK_ROOT:-$root}" && pwd -P)
for input in benchmarks/floodplain_crest.py benchmarks/floodplain_switching.py \
    examples/six_week_flood/{grid.npz,case.json,forcing.csv}; do
    [[ -f $bench/$input ]] || { echo "Missing upstream input $bench/$input" >&2; exit 2; }
done
base=${WARP_RESULTS:-${TMPDIR:-/tmp}}
mkdir -p -- "$base"
out=$(mktemp -d "$(cd "$base" && pwd -P)/hancock-leaf.XXXXXXXX")
echo "Results in $out"
cd "$(dirname "$0")/../.."
tests=$PWD/native/tests
git rev-parse HEAD > "$out/engine.txt"
git -C "$root" rev-parse HEAD > "$out/upstream.txt"
rustc -Vv > "$out/rustc.txt"
export WARP_FLOAT=f64 WARP_CHECKED=1 WARP_ORDERED=0
export WARP_IMPORT_ROOTS=$root/src/floodwarp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
pkg=$WARP_IMPORT_ROOTS
extra=()
for name in local_fv1 local_pressure local_active local_subcycling _swe_readback \
    _surface_pressure _leaf_pressure _transport_core/backend/warp_vector \
    _transport_core/transport/warp_multigrid; do
    extra+=(--also "$pkg/$name.py")
done
cargo build --release --locked -p warp-import
bin=$(cargo metadata --format-version 1 --no-deps --locked | jq -er .target_directory)
{ time "$bin/release/warp-import" build "$pkg/local_fv2.py" "$out/extension" "$backend" \
       --release "${extra[@]}"; } 2>&1 | tee "$out/build.log"
cd "$out"
paths=$root/src:$bench:$root:$tests
profile=()
if [[ ${WARP_HANCOCK_PROFILE:-0} == 1 ]]; then profile+=(--profile); fi
failed=0
for spec in "$@"; do
    echo "Running $spec"
    phase=${spec%/*}
    method=${spec#*/}
    PYTHONPATH=$paths GPU_EXECUTION_DEVICE=cpu \
        "$WARP_REFERENCE_PYTHON" -B "$tests/hancock_leaf.py" "$out" reference "$phase" "$method" || { failed=1; continue; }
    PYTHONPATH=$out/extension:$paths GPU_EXECUTION_DEVICE=$device \
        "$WARP_TEST_PYTHON" -B "$tests/hancock_leaf.py" "$out" "$device" "$phase" "$method" "${profile[@]}" || failed=1
done
exit "$failed"
