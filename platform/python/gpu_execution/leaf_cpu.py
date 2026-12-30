# SPDX-License-Identifier: AGPL-3.0-only
"""Resident CPU worker for signed FloodWarp leaf graphs."""
import operator

from .leaf import _Leaf
from .surface_cpu import executable


class LeafSurface(_Leaf):
    """CPU-only executable using the common signed leaf protocol."""

    _report_size = 8
    _rollback = False

    def _start(self, payload, *, threads=4):
        self.threads = operator.index(threads)
        if isinstance(threads, bool) or not 1 <= self.threads <= 256:
            raise ValueError("Expected 1 to 256 threads")
        self._open([executable(), str(self.threads), "leaf"])
        self._send(b"", payload)

    def _details(self, reply):
        return dict(backend="rust_cpu", threads=self.threads)
