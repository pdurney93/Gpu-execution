#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Assemble the committed, source-only distribution in a fresh directory.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "usage: bash platform/export.sh NEW_DIRECTORY" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
revision=$(git -C "$root" rev-parse --verify HEAD)
mkdir -- "$1"
cd -- "$1"
git -C "$root" archive "$revision" -- \
    Cargo.toml Cargo.lock pyproject.toml setup.py MANIFEST.in README.md docs LICENSE native/LICENSE native/THIRD_PARTY_NOTICES.md \
    native/third_party_licenses platform ':(exclude)platform/export.sh' \
    native/rust/{execution-ir,gpu-execution,gpu-execution-macros,warp-compat,warp-import,vulkan-solver} \
    ':(exclude)native/rust/warp-import/tests/common' \
    ':(exclude)native/rust/warp-import/tests/'{coupled,fgmres,flood,flow,history,newton,packed,production,projects,transport}.rs |
    tar -xf -
printf '%s\n' "$revision" > SOURCE_REVISION

# Keep the workspace metadata and release settings identical. Cargo prunes
# unused lock entries using the pinned resolution from the source checkout.
sed -e '/^members = /d' -e 's/^default-members = /members = /' Cargo.toml > Cargo.toml.new
mv Cargo.toml.new Cargo.toml
cargo tree --workspace --depth 0 > /dev/null
if grep -q '^name = "dw-' Cargo.lock; then
    echo 'Unexpected application dependency in platform lockfile' >&2
    exit 1
fi
cargo tree --workspace --locked --depth 0 --prefix none |
    awk 'NF {print $1}' | sort > members.txt
diff -u <(printf '%s\n' execution-ir gpu-execution gpu-execution-macros warp-compat warp-import) members.txt
echo "Exported $revision to $PWD"
