# SPDX-License-Identifier: AGPL-3.0-only
"""Compatibility import for scripts using the platform directory directly."""
from python.gpu_execution.finite_volume import Session, write_input

__all__ = ["Session", "write_input"]
