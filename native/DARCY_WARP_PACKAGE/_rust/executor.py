# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retain a bounded Rayon pool per requested size across all compiled modules."""

import ctypes
import operator
import os
from contextvars import ContextVar
from functools import cache


def validate(threads):
    if isinstance(threads, bool):
        raise ValueError("threads must be an integer from 1 to 1024")  # noqa: TRY004
    try:
        value = operator.index(threads)
    except TypeError as exc:
        raise ValueError("threads must be an integer from 1 to 1024") from exc
    if not 1 <= value <= 1024:
        raise ValueError("threads must be an integer from 1 to 1024")
    return value


_width = ContextVar("darcywarp_threads", default=None)


def width(threads=None):
    if threads is not None:
        return validate(threads)
    current = _width.get()
    if current is not None:
        return current
    try:
        return validate(int(os.environ.get("DARCYWARP_CPU_THREADS", "1")))
    except ValueError as exc:
        raise ValueError(
            "DARCYWARP_CPU_THREADS must be an integer from 1 to 1024"
        ) from exc


def model_width(threads, cells):
    """Choose a bounded pool for large solves, preserving explicit policies."""
    if (
        threads is not None
        or _width.get() is not None
        or "DARCYWARP_CPU_THREADS" in os.environ
        or cells < 62_500
    ):
        return width(threads)
    try:
        from darcywarp_rust import DEFAULT_WORKERS
    except ImportError:
        return 1
    return validate(DEFAULT_WORKERS)


class Team(ctypes.Structure):
    _fields_ = [
        ("threads", ctypes.c_size_t),
        ("minimum", ctypes.c_size_t),
        ("workers", ctypes.c_void_p),
        ("broadcast", ctypes.c_void_p),
    ]

    def __init__(self, threads):
        try:
            from darcywarp_rust import KernelPool
        except ImportError as exc:
            raise RuntimeError(
                "Multithreaded CPU execution needs the current Rayon extension. "
                "Run python -m pip install ./rust/dw-python from the repository."
            ) from exc
        self.pool = KernelPool(threads)
        actual, workers, broadcast = self.pool._abi_v1()
        super().__init__(actual, 2048 * actual, workers, broadcast)
        if self.threads != threads:
            raise RuntimeError("Unexpected Rayon worker count")


@cache
def _team(pid, threads):
    # Never dispatch to workers inherited across fork.
    return Team(threads)


def team(threads):
    return _team(os.getpid(), threads) if threads > 1 else None


def counters(threads):
    if threads == 1:
        return (0, 0, 0, 0)
    return team(threads).pool.counters()
