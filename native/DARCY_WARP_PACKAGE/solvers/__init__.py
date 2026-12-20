# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explicit 2D DarcyWarp solver backends and their selection registry."""

from .context import (
    ConvergenceControls,
    MultigridHierarchy,
    SolverContext,
    SolverWorkspace,
)
from .resources import SolverResourceOwner
from .capabilities import CAPABILITIES, SolverCapabilities
from .regression import assert_diagnostic_schema_and_values, compare_heads, normalize_diagnostics

def __getattr__(name):
    # Only the legacy registry needs the Warp runtime. Native Rust flow
    # and consumers of accepted receipts can use the host contracts alone.
    if name in {"available_backends", "canonical_solver_name", "select_backend", "solve_selected"}:
        from . import registry
        return getattr(registry, name)
    raise AttributeError(name)


__all__ = [
    "SolverContext",
    "ConvergenceControls",
    "MultigridHierarchy",
    "SolverResourceOwner",
    "SolverWorkspace",
    "SolverCapabilities",
    "CAPABILITIES",
    "assert_diagnostic_schema_and_values",
    "compare_heads",
    "normalize_diagnostics",
    "available_backends",
    "canonical_solver_name",
    "select_backend",
    "solve_selected",
]
