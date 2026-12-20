# SPDX-License-Identifier: AGPL-3.0-or-later
"""Use the same physical precision as the main solver parity suite."""

import os

# Warp binds the field types when the first solver module is imported.
os.environ.setdefault("DARCY_FLOAT", "float64")
