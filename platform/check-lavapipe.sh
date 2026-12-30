#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Test the installed release worker. Never select a physical adapter in CI.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
icd=$(find /usr/share/vulkan/icd.d -name 'lvp_icd*.json' ! -name '*i686*' -print -quit)
test -n "$icd"
export VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd" DW_VK_PCI=lavapipe
export CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=2
unset FINITE_VOLUME_BIN PYTHONPATH
python -I "$here/check_floodwarp.py"
