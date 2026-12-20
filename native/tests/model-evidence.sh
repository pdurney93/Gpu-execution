#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Join a trusted hardware acceptance run to clean, revision-matched inventories.
set -euo pipefail
umask 077
if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 MODEL_REPORT_DIRECTORY [PREBUILT_INVENTORY_DIRECTORY]" >&2
    exit 2
fi
models=$(cd -- "$1" && pwd -P)
if (( $# == 2 )); then
    inventory=$(cd -- "$2" && pwd -P)
fi
cd "$(dirname "$0")/../.."
work=$(mktemp -d "$models/evidence.XXXXXXXX")
echo "Evidence in $work"
export CARGO_TARGET_DIR
CARGO_TARGET_DIR=$(cargo metadata --locked --no-deps --format-version 1 | jq -er .target_directory)
cargo build --locked --release -p warp-import
tool="$CARGO_TARGET_DIR/release/warp-import"
if (( $# == 1 )); then
    inventory="$work/inventory"
    mkdir "$inventory"
    export WARP_CHECKED=1 WARP_ORDERED=0 WARP_FLOAT=f64
    export WARP_IMPORT_ROOTS="${RICHARDSWARP_ROOT:?}/richardswarp:${FLOODWARP_ROOT:?}/src/floodwarp:${SHANZ_ROOT:?}/shanz"
    for source in "${DARCYWARP_ROOT:?}/DARCY_WARP_PACKAGE" "$RICHARDSWARP_ROOT/richardswarp" \
                  "$FLOODWARP_ROOT/src/floodwarp" "$SHANZ_ROOT/shanz"; do
        "$tool" inventory "$source" "$inventory/${source##*/}.json" --build both
    done
fi
# A trace records a completed dispatch. Exclude host-only observations,
# generated quadrature fixtures and deliberate cross-method controls.
reports=()
for path in "$models"/*.json; do
    kind=$(jq -r '
      if type != "object" or ((.trace // []) | length == 0) then "untraced"
      elif .scenario | endswith("-vs-pcg") then "control"
      elif all(.trace[]; .module == "__main__") then "fixture"
      elif any(.trace[]; .execution_mode != "standard" and .execution_mode != "checked_parallel")
         then error("unexpected execution mode")
      else "included" end' "$path")
    printf '%s\t%s\n' "$kind" "${path##*/}" >> "$work/reports.tsv"
    if [[ $kind == included ]]; then reports+=("$path"); fi
done
for name in DARCY_WARP_PACKAGE richardswarp floodwarp shanz; do
    input="$inventory/$name.json"
    jq -e --arg name "$name" '
      .package == $name and .allow_checked and (.allow_ordered == false) and
      .precision_alias == "f64" and (.summary | .file_or_build_errors == 0 and
      .cpu_compiled == .counts.translated and .vulkan_type_checked == .counts.translated)
    ' "$input" >/dev/null || { echo "Incomplete production inventory for $name" >&2; exit 1; }
    "$tool" evidence "$input" "$work/$name.json" "${reports[@]}" >/dev/null
    jq -c '{package,engine_commit,source_commit,summary}' "$work/$name.json" >> "$work/summary.jsonl"
    jq -c -f native/tests/device-evidence.jq "$work/$name.json" >> "$work/devices.jsonl"
done
jq -sr '["package","device","adapter","driver","software","dispatched","shader","parallel",
        "single","checked","ordered","isolated","sequence","model","failed","model_cases_passed",
        "model_cases_failed","source_commit","engine_commit"] as $fields |
    ($fields, (.[] | .model_cases_passed = ([.scenarios[] | select(.passed)] | length) |
        .model_cases_failed = ((.scenarios | length) - .model_cases_passed) |
        . as $row | $fields | map($row[.]))) | @tsv' "$work/devices.jsonl" > "$work/devices.tsv"
jq -sr '(["package","found","parsed","translated","parallel","single","checked","cpu","vulkan_check","shader","dispatched","isolated","sequence","model","failed"],
  (.[] | [.package, (.summary | (.counts | .discovered,.parsed,.translated,.standard_parallel,
  (.single_invocation // 0),.checked_parallel), .cpu_compiled,.vulkan_type_checked,.shader_created,
  .dispatched,.validated,.sequence_validated,.model_validated,.comparison_failed)])) | @tsv' \
    "$work/summary.jsonl" | tee "$work/summary.tsv"
