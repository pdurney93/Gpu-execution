#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Export from a Git checkout, then validate without hydrology sources.
set -euo pipefail
cd "$(dirname "$0")/.."

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bash platform/export.sh "$work/export"
bash "$work/export/platform/check-standalone.sh"
