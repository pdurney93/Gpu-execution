# SPDX-License-Identifier: AGPL-3.0-or-later
"""Select numerical kernels per context without modifying Warp's global state."""

import inspect
import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, wraps

from . import executor

_scope = ContextVar("darcywarp_cpu", default=None)
_default = os.environ.get("DARCYWARP_CPU_BACKEND", "warp")


class LaunchReport(Counter):
    """Kernel submission counts and completed Rayon work during a CPU scope."""


@contextmanager
def rust_cpu(*, threads=None):
    """Run dev CPU kernels using the requested worker count, defaulting to one."""
    n = executor.width(threads)
    counts = LaunchReport()
    counts.threads = n
    counts.native_cycles = 0
    before = executor.counters(n)
    token = _scope.set(counts)
    width_token = executor._width.set(n)
    try:
        yield counts
    finally:
        executor._width.reset(width_token)
        _scope.reset(token)
        after = executor.counters(n)
        counts.parallel = dict(
            zip(
                ("direct_batches", "ordered_batches", "transpose_batches", "lanes"),
                (y - x for x, y in zip(before, after, strict=True)),
                strict=True,
            )
        )


def launch(kernel, dim, inputs=(), outputs=(), *, device=None, **options):
    import warp as wp

    counts = _scope.get()
    if _default not in ("warp", "rust"):
        raise ValueError("DARCYWARP_CPU_BACKEND must be 'warp' or 'rust'")
    if (counts is None and _default == "warp") or not wp.get_device(device).is_cpu:
        return wp.launch(
            kernel, dim=dim, inputs=inputs, outputs=outputs, device=device, **options
        )
    if not kernel.func.__module__.startswith("DARCY_WARP_PACKAGE."):
        # Third-party solvers own their internal kernels.
        return wp.launch(
            kernel, dim=dim, inputs=inputs, outputs=outputs, device=device, **options
        )
    if wp._src.context.runtime.tape is not None:
        raise NotImplementedError(
            "Rust kernels support DarcyWarp's explicit adjoints, not Warp Tape"
        )
    from .runtime import Command

    adjoints = None
    if options.get("adjoint"):
        adjoints = (*options.get("adj_inputs", ()), *options.get("adj_outputs", ()))
    cmd = Command(kernel, dim, (*inputs, *outputs), adjoints)
    if counts is not None:
        counts[f"{kernel.func.__module__}.{kernel.func.__name__}"] += 1
    if options.get("record_cmd"):
        return cmd
    cmd.launch()


def _bind(method, threads):
    @wraps(method)
    def call(*args, **kwargs):
        if _scope.get() is None:
            with rust_cpu(threads=threads):
                return method(*args, **kwargs)
        if threads == executor._width.get():
            return method(*args, **kwargs)
        token = executor._width.set(threads)
        try:
            return method(*args, **kwargs)
        finally:
            executor._width.reset(token)

    return call


def cpu_class(base, threads=None):
    return _cpu_class(base, executor.width(threads))


@cache
def _cpu_class(base, threads):
    """Bind public calls on one CPU model, without changing other instances.

    Keep the actual solver type in the MRO, including its descriptors, accepted
    state and context manager. Downstream objects can use the enclosing
    rust_cpu() scope for a workflow spanning multiple models.
    """
    methods = {
        "kernel_backend": "rust",
        "threads": threads,
        "__module__": base.__module__,
    }
    if getattr(base, "name", None) == "warp":
        methods["name"] = "rust"
    for name in dir(base):
        if name.startswith("_") and name not in ("__init__", "__enter__", "__exit__"):
            continue
        method = inspect.getattr_static(base, name)
        if inspect.isfunction(method):
            methods[name] = _bind(method, threads)
    return type("Rust" + base.__name__.removeprefix("Warp"), (base,), methods)


def transport_threads(backend, threads):
    if backend == "rust":
        return executor.width(threads)
    if threads is not None:
        raise ValueError("threads is only available for the Rust CPU backend")
    return None


def transport_class(base, backend, device, threads=None):
    if backend != "rust":
        return base
    if str(device) != "cpu":
        raise ValueError("Rust requires device='cpu'")
    return cpu_class(base, threads)


def capture_launch(graph):
    """Propagate errors across Warp's void-returning CPU replay ABI."""
    import warp as wp

    # Warp CPU graphs replay native function pointers without returning
    # to Python between nodes. Scope each library to the recording's pool.
    bindings = {}
    for entry in getattr(graph, "module_execs", ()):
        if hasattr(entry, "rust_failed"):
            lib = entry.library
            if lib in bindings and bindings[lib] != entry.threads:
                # One command stream can contain multiple model scopes.
                # Keep their common work bound to the smaller thread budget.
                bindings[lib] = min(bindings[lib], entry.threads)
            else:
                bindings[lib] = entry.threads
    previous = []
    try:
        for lib, threads in bindings.items():
            if threads > 1:
                old = lib.dw_graph_team(executor.team(threads))
                previous.append((lib, old))
        wp.capture_launch(graph)
    finally:
        for lib, old in reversed(previous):
            lib.dw_graph_team(old)
    failed = [lib for lib in bindings if lib.dw_failed()]
    if failed:
        raise RuntimeError("Rust kernel failed during graph replay")


def preload(*, module, device, **options):
    """Prepare an in-memory replay without compiling a second CPU implementation."""
    import warp as wp

    if (_scope.get() is None and _default == "warp") or not wp.get_device(
        device
    ).is_cpu:
        return wp.load_module(module=module, device=device, **options)
    from .runtime import compile_group

    compile_group(module, None)
