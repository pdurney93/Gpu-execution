#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Combined repository, standalone export, and Mesa software Vulkan checks.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cargo >/dev/null || { echo 'Cargo is required' >&2; exit 1; }
bash platform/check-finite-volume.sh host
cargo test --locked --manifest-path native/reference/Cargo.toml
bash platform/validate-export.sh
