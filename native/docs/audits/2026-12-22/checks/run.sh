#!/usr/bin/env bash
# Use an existing checkout and two Python interpreters. All outputs go to a new working directory.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash run.sh ENGINE_CHECKOUT WARP_REFERENCE_PYTHON BRIDGE_PYTHON" >&2
    exit 2
fi
cases=$(cd "$(dirname "$0")" && pwd -P)
engine=$(cd "$1" && pwd -P)
reference=$(command -v "$2")
candidate=$(command -v "$3")
work=$(mktemp -d "${TMPDIR:-/tmp}/gpu-audit.XXXXXXXX")
echo "Output in $work"
cd "$engine"
cargo build --locked -p warp-import -p dw-cli --features dw-cli/vulkan
bin=$(cargo metadata --no-deps --locked --format-version 1 | "$candidate" -c 'import json,sys; print(json.load(sys.stdin)["target_directory"] + "/debug")')
export WARP_CHECKED=1 WARP_ORDERED=0 WARP_FLOAT=f64
unset GPU_EXECUTION_DEVICE WARP_IMPORT_ROOTS
"$bin/warp-import" build "$cases/bridge/src" "$work/extension" vulkan --strict
cd "$work"
echo "Warp CPU reference"
"$reference" -B "$cases/bridge/verify.py" cpu
"$reference" -B "$cases/bridge/manning_check.py" cpu "$work/control.npy"
"$reference" -B "$cases/bridge/host.py" cpu
for target in cpu vulkan-software; do
    echo "Converted $target"
    for script in verify host; do
        PYTHONPATH="$work/extension" GPU_EXECUTION_DEVICE="$target" "$candidate" -B "$cases/bridge/$script.py" "$target"
    done
    PYTHONPATH="$work/extension" GPU_EXECUTION_DEVICE="$target" "$candidate" -B "$cases/bridge/manning_check.py" "$target" "$work/control.npy"
    "$candidate" -B "$cases/hydrology.py" "$bin/dw" "$target"
done
PYTHONPATH="$work/extension" "$candidate" -B "$cases/bridge/trace_counts.py"
mkdir -p "$work/grouped/src"
cp "$cases/grouped/src/main.rs" "$work/grouped/src/"
cp "$engine/Cargo.lock" "$work/grouped/"
"$candidate" - "$engine" <<'PY'
from pathlib import Path
import json
import sys
package = Path(sys.argv[1]) / 'native/rust/gpu-execution'
with Path("grouped/Cargo.toml").open("x") as output:
    output.write('[package]\nname = "grouped-probe"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\n')
    output.write('gpu-execution = { path = ' + json.dumps(str(package)) + ', features = ["vulkan", "warp", "views"] }\n')
PY
cargo run --manifest-path "$work/grouped/Cargo.toml"
