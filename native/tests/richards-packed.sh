#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run trusted upstream code in distinct reference and converted processes.
set -euo pipefail
umask 077
device=${1:-cpu}
if (( $# )); then shift; fi
case "$device" in
    cpu) backend=cpu ;;
    vulkan-software) backend=vulkan ;;
    *) [[ $device =~ ^vulkan:[0-9]+$ ]] || { echo "Choose cpu, vulkan:N or vulkan-software" >&2; exit 2; }
       backend=vulkan ;;
esac
if (( !$# )); then set -- flat slope seasonal pumping; fi
for scenario in "$@"; do
    case "$scenario" in
        flat|slope|seasonal|pumping|million) ;;
        *) echo "Unknown RichardsWarp case $scenario" >&2; exit 2 ;;
    esac
done
: "${WARP_REFERENCE_PYTHON:?set the Warp CPU interpreter}"
: "${WARP_TEST_PYTHON:?set the converted host interpreter}"
root=$(cd "${RICHARDSWARP_ROOT:?set the RichardsWarp checkout}" && pwd -P)
base=${WARP_RESULTS:-${TMPDIR:-/tmp}}
mkdir -p -- "$base"
out=$(mktemp -d "$(cd "$base" && pwd -P)/richards-packed.XXXXXXXX")
echo "Results in $out"
cd "$(dirname "$0")/../.."
tests=$PWD/native/tests
git rev-parse HEAD > "$out/engine.txt"
git -C "$root" rev-parse HEAD > "$out/upstream.txt"
rustc -Vv > "$out/rustc.txt"
export WARP_FLOAT=f64 WARP_CHECKED=1 WARP_ORDERED=0
export WARP_IMPORT_ROOTS=$root/richardswarp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
pkg=$WARP_IMPORT_ROOTS
extra=()
for name in flat_donor donor_search donor_geometry donor_tangent donor_cached_actions newton krylov \
            convergence packed preconditioner session temporal; do
    extra+=(--also "$pkg/fv3d/nmpfa_$name.py")
done
for name in norms convergence_gpu; do extra+=(--also "$pkg/fv/$name.py"); done
cargo build --release --locked -p warp-import
bin=$(cargo metadata --format-version 1 --no-deps --locked | jq -er .target_directory)
{ time "$bin/release/warp-import" build "$pkg/fv3d/nmpfa_kernels.py" "$out/extension" "$backend" \
       --release "${extra[@]}"; } 2>&1 | tee "$out/build.log"
cd "$out"
paths=$root:$root/validation/nmpfa_reuse:$tests
options=()
if [[ ${WARP_PROFILE:-0} == 1 ]]; then options+=(--profile); fi
if [[ ${WARP_RICHARDS_WARMUP:-0} == 1 ]]; then options+=(--warmup); fi
failed=0
for scenario in "$@"; do
    ref="$out/warp-$scenario"
    PYTHONPATH=$paths GPU_EXECUTION_DEVICE=cpu "$WARP_REFERENCE_PYTHON" -B -u \
        "$tests/richards_packed.py" "$scenario" reference "$ref" | tee "$scenario-reference.log" || { failed=1; continue; }
    PYTHONPATH=$out/extension:$paths GPU_EXECUTION_DEVICE=$device "$WARP_TEST_PYTHON" -B -u \
        "$tests/richards_packed.py" "$scenario" "$device" "$out/$scenario" --reference "$ref" \
        "${options[@]}" | tee "$scenario.log" || { failed=1; continue; }
    jq '{status,method,active_cells,coarse_operator,smoother,hierarchy_columns,max_errors,
        warmed,warmup_s,setup_wall,matched_iterations,full_run_s,
        wait_s:([.intervals[].solve_timing.scheduler_wait_s]|add),
        wall_s:([.intervals[].solve_timing.wall_s]|add),
        cpu_s:([.intervals[].solve_timing.process_cpu_s]|add)}' "$out/$scenario/result.json"
done
exit "$failed"
