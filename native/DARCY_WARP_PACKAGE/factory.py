# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Factory for creating structured 2D and 3D Darcy solvers.

This module provides a single switch point so callers do not need to know
which concrete solver class to instantiate.
"""

from __future__ import annotations

from typing import Any, Sequence


def create_solver(
    *,
    dim: int,
    solver: str = "kcycle",
    nx: int,
    ny: int,
    dx: float | Sequence[float],
    dy: float | Sequence[float] | None = None,
    device: str = "cuda:0",
    backend: str = "warp",
    threads: int | None = None,
    **kwargs: Any,
):
    """
    Create a structured Darcy solver.

    Parameters
    ----------
    dim
        Spatial dimension, either ``2`` or ``3``.
    solver
        Solver preference. Accepts canonical backend names
        ``'confined_pcg'``, ``'confined_kcycle'``, and
        ``'unconfined_picard_kcycle'``. The experimental
        ``'unconfined_semismooth_newton_kcycle'`` and ``'unconfined_fas'``
        backends are explicit-only. Legacy aliases ``'pcg'``, ``'kcycle'``,
        ``'multigrid'``, and ``'mg'`` remain available. An explicitly
        requested unconfined backend is preserved and becomes the default
        backend for later ``solve()`` calls; formulation is still selected
        at ``solve`` time. For 3D use ``'kcycle'`` or ``'chebyshev'``.
    nx, ny
        Number of columns and rows.
    dx
        Cell size in the x direction. Layered NPF also accepts nx column widths.
    dy
        Cell size in the y direction. The current 2D solver uses square
        cells, so omit this argument or pass the same value as ``dx``. In 3D
        this defaults to scalar ``dx``. Layered NPF accepts ny row widths.
    device
        Warp device string, e.g. ``'cuda:0'``, or a native device
        (``cpu``, ``arc``, ``vulkan``, ``vulkan-software``, ``cuda``, ``rocm``).
    backend
        Use ``'rust-native'`` with an explicit device for 2D multigrid or
        the layered 3D NPF sparse solver without Warp. ``'rust'`` also selects this route for
        native GPU device names and retains its existing CPU behaviour.
        Use ``'rust'`` for the standalone layered FP64 solver or a 2D or
        legacy CPU solve. Use ``'rust-dev'`` to retain the full dev API
        and execute its numerical kernels with Rust, including layered NPF.
    threads
        Rust CPU workers. Explicit settings, rust_cpu scopes and
        DARCYWARP_CPU_THREADS take precedence. Large models with the
        current Rust extension use up to four available workers.
    **kwargs
        Extra arguments forwarded to the solver constructor. For 3D, supply
        ``nz`` and ``dz`` here.

    Returns
    -------
    WarpDarcySolver, WarpDarcySolver3D, RustDarcySolver3D or NativeDarcySolver2D
        A solver instance exposing ``build_*`` and ``solve`` methods.
    """
    if backend == "rust-native" or (
        backend == "rust" and str(device) in {"arc", "vulkan", "vulkan-software", "cuda", "rocm"}
    ):
        if dim == 3:
            from .solvers.rust_cpu import RustDarcySolver3D

            return RustDarcySolver3D(nx=nx, ny=ny, dx=dx, dy=dy, device=device, solver=solver,
                                     threads=threads, sparse=True, **kwargs)
        if dim != 2:
            raise ValueError("dim must be 2 or 3")
        if dy is not None and float(dy) != float(dx):
            raise ValueError("the native 2D solver requires square cells")
        from .solvers.native_2d import NativeDarcySolver2D
        return NativeDarcySolver2D(nx=nx, ny=ny, dx=dx, device=device, solver_type=solver,
                                   threads=threads, **kwargs)
    if backend not in ("warp", "rust", "rust-dev"):
        raise ValueError("Unknown solver backend")
    if backend != "warp" and str(device) != "cpu":
        raise ValueError("Rust requires device='cpu'")
    if backend == "warp" and threads is not None:
        raise ValueError("threads is only available for a Rust CPU backend")
    if (backend == "rust" and dim == 3 and solver == "kcycle"
            and kwargs.get("formulation", "mf6_6_6_2_npf") == "mf6_6_6_2_npf"
            and kwargs.get("implementation", "fast") == "fast"):
        from .solvers.rust_cpu import RustDarcySolver3D
        return RustDarcySolver3D(nx=nx, ny=ny, dx=dx, dy=dy, device=device, solver=solver, threads=threads, **kwargs)
    from ._rust.dispatch import cpu_class
    from ._rust.executor import model_width

    if dim == 3:
        solver_norm = str(solver).strip().lower()
        if solver_norm not in {"kcycle", "chebyshev"}:
            raise ValueError("3D solver must be 'kcycle' or 'chebyshev'")
        for argument in ("nz", "dz"):
            if kwargs.get(argument) is None:
                raise ValueError(f"{argument} is required for the 3D solver")

        from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

        cls = WarpDarcySolver3D if backend == "warp" else cpu_class(
            WarpDarcySolver3D, model_width(threads, nx * ny * kwargs["nz"])
        )
        return cls(
            nx=nx, ny=ny, dx=dx, dy=dy, device=device, solver=solver_norm, **kwargs
        )
    if dim != 2:
        raise ValueError("dim must be 2 or 3")
    if "nz" in kwargs or "dz" in kwargs:
        raise ValueError("nz/dz are 3D-only arguments.")
    if dy is not None and float(dy) != float(dx):
        raise ValueError(
            "DarcyWarp's 2D solver currently requires square cells: "
            "omit dy or pass dy equal to dx."
        )

    # Validate the backend name before importing any solver module, so
    # callers get clear ValueError messages even if warp is not installed.
    from DARCY_WARP_PACKAGE.solver_capabilities import ALIASES, CAPABILITIES

    solver_norm = str(solver).strip().lower()
    solver_norm = ALIASES.get(solver_norm, solver_norm)
    if solver_norm not in CAPABILITIES:
        raise ValueError(
            "2D solver must be a supported backend: " + ", ".join(CAPABILITIES)
        )

    from DARCY_WARP_PACKAGE.model import WarpDarcySolver

    # Preserve explicitly requested unconfined backends (Picard, semismooth
    # Newton, FAS) as the solve-time default. Legacy aliases and the confined
    # default keep the generic 'pcg'/'kcycle' constructor options, so a
    # 'kcycle' solver can still solve unconfined problems through the
    # formulation-aware default in canonical_solver_name.
    if solver_norm.startswith("unconfined_"):
        solver_type = solver_norm
    elif solver_norm == "confined_pcg":
        solver_type = "pcg"
    else:
        solver_type = "kcycle"

    cls = WarpDarcySolver if backend == "warp" else cpu_class(
        WarpDarcySolver, model_width(threads, nx * ny)
    )
    return cls(
        nx=nx,
        ny=ny,
        dx=dx,
        device=device,
        solver_type=solver_type,
        **kwargs,
    )
