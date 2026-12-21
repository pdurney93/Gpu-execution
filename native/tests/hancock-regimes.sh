#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run unmodified upstream FP64 controls in separate reference and converted hosts.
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
if (( !$# )); then set -- localized broad_patch channel rain floodplain pulse front opening basin_rain; fi
orton=false
channels=false
raster=()
connected=()
for name in "$@"; do
    case "$name" in
        channels) channels=true ;;
        orton) orton=true ;;
        localized|broad_patch|channel|rain|floodplain) raster+=("$name") ;;
        pulse|front|opening|basin_rain) connected+=("$name") ;;
        *) echo "Unknown Hancock control $name" >&2; exit 2 ;;
    esac
done
: "${WARP_REFERENCE_PYTHON:?set the Warp CPU interpreter}"
: "${WARP_TEST_PYTHON:?set the converted host interpreter}"
if $orton; then
    release=$(cd "${WARP_ORTON_DIRECTORY:?set the extracted Orton Bradley v0.1.0 directory}" && pwd -P)
    [[ -f $release/inputs/manifest.json && -f $release/outputs/orton_bradley_dem_5m.tif ]] || {
        echo "Incomplete public Orton Bradley release" >&2
        exit 2
    }
fi
root=$(cd "${FLOODWARP_ROOT:?set the floodwarp checkout}" && pwd -P)
base=${WARP_RESULTS:-${TMPDIR:-/tmp}}
mkdir -p -- "$base"
out=$(mktemp -d "$(cd "$base" && pwd -P)/hancock-regimes.XXXXXXXX")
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
modules=(fv1_plus_kernels full_swe_kernels fv1_cfl fv2_diagnostics hancock_structures
         _swe_readback hancock_tiles hancock_hybrid)
if (( ${#connected[@]} )); then
    modules+=(hancock_pressure hancock_local _surface_pressure _transport_core/backend/warp_vector
              _transport_core/transport/warp_multigrid)
fi
extra=()
for name in "${modules[@]}"; do extra+=(--also "$pkg/$name.py"); done
cargo build --release --locked -p warp-import
bin=$(cargo metadata --format-version 1 --no-deps --locked | jq -er .target_directory)
{ time "$bin/release/warp-import" build "$pkg/fv2_kernels.py" "$out/extension" "$backend" \
       --release "${extra[@]}"; } 2>&1 | tee "$out/build.log"
cd "$out"
paths=$root/src:$root:$tests
failed=0
run_schedule() {
    PYTHONPATH=$paths GPU_EXECUTION_DEVICE=cpu \
        "$WARP_REFERENCE_PYTHON" -B "$tests/hancock_regimes.py" "$out" reference "$@" || return 1
    PYTHONPATH=$out/extension:$paths GPU_EXECUTION_DEVICE=$device \
        "$WARP_TEST_PYTHON" -B "$tests/hancock_regimes.py" "$out" "$device" "$@"
}
if (( ${#raster[@]} )); then
    for schedule in default tiles; do run_schedule "$schedule" "${raster[@]}" || failed=1; done
fi
if (( ${#connected[@]} )); then
    for schedule in default global local; do run_schedule "$schedule" "${connected[@]}" || failed=1; done
fi
if $channels; then
    # Exercise the original three-second release from the reservoir.
    # WARP_HANCOCK_STORMS=1 selects the separate 480-second sequence.
    export WARP_HANCOCK_MANNING=fp64
    for grid in 400x250 1250x800; do
        export WARP_HANCOCK_GRID=$grid
        for layout in dense sparse dynamic tiles hybrid; do
            export WARP_HANCOCK_LAYOUT=$layout
            PYTHONPATH=$paths GPU_EXECUTION_DEVICE=cpu \
                "$WARP_REFERENCE_PYTHON" -B "$tests/hancock_channel.py" cpu reference || { failed=1; continue; }
            PYTHONPATH=$out/extension:$paths GPU_EXECUTION_DEVICE=$device \
                "$WARP_TEST_PYTHON" -B "$tests/hancock_channel.py" "$device" "$device" || failed=1
        done
    done
fi
if $orton; then
    mkdir "$out/orton"
    # Upstream final_catchment_qualification selects FP32 Manning
    # depth power with FP64 state, predictor and flux for this method.
    options=(--source "$out/orton/inputs.npz" --layout "${WARP_ORTON_LAYOUT:-dense}"
        --start "${WARP_ORTON_START:-0}" --seconds "${WARP_ORTON_SECONDS:-600}")
    if PYTHONPATH=$paths GPU_EXECUTION_DEVICE=cpu \
        "$WARP_REFERENCE_PYTHON" -B -u "$tests/orton_hancock.py" "$out/orton" reference \
        --directory "$release" "${options[@]}"; then
        PYTHONPATH=$out/extension:$paths GPU_EXECUTION_DEVICE=$device \
            "$WARP_TEST_PYTHON" -B -u "$tests/orton_hancock.py" "$out/orton" "$device" \
            "${options[@]}" || failed=1
    else
        failed=1
    fi
fi
exit "$failed"
