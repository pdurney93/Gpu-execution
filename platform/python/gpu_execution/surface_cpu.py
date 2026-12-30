# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only, resident Rust Hancock execution using the shared Surface contract."""
import json
import operator
import os
from pathlib import Path

from .surface import Surface


def executable():
    configured = os.environ.get("SURFACE_CPU_BIN")
    if configured:
        return Path(configured).resolve(strict=True)
    root = Path(__file__).resolve().parent
    name = "surface-cpu.exe" if os.name == "nt" else "surface-cpu"
    if (root / "_native" / name).is_file():
        from .toolchain import native
        return native("surface-cpu")
    binary = root.parents[2] / "native/rust/surface-cpu/target/release" / name
    if not binary.is_file():
        raise RuntimeError("Install the GPU Execution CPU wheel or set SURFACE_CPU_BIN to a release worker")
    return binary


class CpuSurface(Surface):
    """Run FP64 hydraulics with one persistent native worker and a fixed CPU pool."""

    _full_header = True

    def __init__(self, *, threads=4, execution_mode="auto", pressure_layout="auto",
                 pressure_solver="pcg", cache_rows=0, **options):
        self.cache_rows = operator.index(cache_rows)
        if not 0 <= self.cache_rows <= 8_000_000:
            raise ValueError("Invalid cache row count")
        if pressure_layout not in ("dense", "packed", "auto"):
            raise ValueError("expected dense, packed or auto pressure layout")
        if pressure_solver not in ("pcg", "chebyshev"):
            raise ValueError("expected pcg or chebyshev pressure solver")
        self.pressure_layout = pressure_layout
        self.pressure_solver = pressure_solver
        self.threads = operator.index(threads)
        if isinstance(threads, bool) or not 1 <= self.threads <= 256:
            raise ValueError("threads must be between 1 and 256")
        if execution_mode not in ("dense", "tiles", "compact", "sparse", "auto"):
            raise ValueError("expected dense, compact or auto execution")
        self.mode = "compact" if execution_mode in ("tiles", "sparse") else execution_mode
        super().__init__(execution_mode="dense", **options)

    def _binary(self):
        return executable()

    def _open(self, args, env=None):
        window = [f"--cache-rows={self.cache_rows}"] if self.cache_rows else []
        super()._open([args[0], str(self.threads), self.mode, *window, args[1],
                       self.pressure_layout, self.pressure_solver])

    @classmethod
    def from_floodwarp(cls, state, *, execution_mode="auto", threads=4, **controls):
        return super().from_floodwarp(state, execution_mode=execution_mode, threads=threads, **controls)

    def metrics(self):
        """Return work counts including rejected trials in the most recent interval."""
        return json.loads(self._call("metrics"))
