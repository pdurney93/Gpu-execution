#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Combined repository, standalone export, and Mesa software Vulkan checks.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cargo >/dev/null || { echo 'Cargo is required' >&2; exit 1; }
cargo test --locked --workspace --features warp,views
# validate-export runs the complete standalone suite on the exported tree.
bash platform/check-hydrology.sh --catchment-only
bash platform/validate-export.sh
