# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build Rust CPU modules once per source, toolchain and target."""

import copy
import ctypes
import functools
import hashlib
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import warp as wp
from warp._src import context as ctx
from warp._src.codegen import Struct
from warp._src.context import pack_arg

from .executor import Team, team, width
from .lower import Module


@functools.cache
def toolchain():
    rustc = shutil.which("rustc")
    if rustc is None:
        raise RuntimeError(
            "The Rust CPU kernel backend requires rustc on PATH (Rust 1.77 or newer)"
        )
    version = subprocess.check_output([rustc, "-vV"])
    return rustc, version


def library(source):
    compiler, version = toolchain()
    flags = [
        "-Cstrip=debuginfo",
        "--edition=2021",
        "--crate-name=dw_cpu",
        "--crate-type=cdylib",
        "-Copt-level=3",
        "-Coverflow-checks=no",
        "-Cpanic=unwind",
    ]
    root = Path(wp.config.kernel_cache_dir) / "dw-rust"
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    digest = hashlib.sha256(
        source.encode() + version + repr(flags).encode()
    ).hexdigest()
    ext = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    binary = root / (digest + ext)
    if not binary.is_file():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            src = Path(tmp) / "kernels.rs"
            src.write_text(source, encoding="utf8")
            output = Path(tmp) / ("kernels" + ext)
            built = subprocess.run(
                [compiler, *flags, str(src), "-o", str(output)],
                check=False,
                capture_output=True,
                text=True,
            )
            if built.returncode:
                raise RuntimeError(
                    f"Rust CPU kernel compilation failed:\n{built.stderr[:4000]}"
                )
            # A reader never observes a partial binary, even across processes.
            if not binary.exists():
                os.replace(src, root / (digest + ".rs"))
                os.replace(output, binary)
    # Keep the GIL for synchronous access to potentially aliased Warp memory.
    lib = ctypes.PyDLL(str(binary))
    lib.dw_graph_team.argtypes = (ctypes.POINTER(Team),)
    lib.dw_graph_team.restype = ctypes.POINTER(Team)
    return lib


def kernels_in(namespace):
    # Include closure specializations (the two SFR2 routers and short line sweeps).
    items = list(vars(namespace).values())
    items.extend(getattr(namespace, "SHORT_SWEEPS", {}).values())
    return dict.fromkeys(
        k
        for k in items
        if isinstance(k, wp.Kernel) and k.func.__module__ == namespace.__name__
    )


@functools.cache
def compile_group(module, overload, reverse=False):
    namespace = importlib.import_module(module)
    kernels = (
        [overload]
        if overload
        else [k for k in kernels_in(namespace) if not k.is_generic]
    )
    code = Module(reverse)
    names = {k: code.kernel(k, [a.type for a in k.adj.args]) for k in kernels}
    lib = library(code.source())
    entries = {}
    for k, name in names.items():
        func = getattr(lib, name)
        func.argtypes = (
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_void_p,
            ctypes.POINTER(Team),
        )
        func.restype = ctypes.c_int32
        if reverse:
            func.argtypes = (*func.argtypes[:-1], ctypes.c_void_p, ctypes.POINTER(Team))
            entries[k] = func
        else:
            entries[k] = EntryPoint(lib, func, name, code.ranks[k])
    return entries


def check_cpu(t, value):
    if isinstance(t, Struct):
        if not isinstance(value, t.instance_type):
            raise TypeError(f"Expected Warp structure {t.key}")
        for key, field in t.vars.items():
            if isinstance(field.type, (Struct, wp.array)):
                check_cpu(field.type, getattr(value, key))
    elif isinstance(t, wp.array) and value is not None:
        if type(value) is not wp.array or not value.device.is_cpu:
            raise TypeError("Rust kernels require CPU Warp arrays")
        if value.dtype != t.dtype or value.ndim != t.ndim:
            raise TypeError(f"Rust array type mismatch, expected {t}")


class EntryPoint:
    """Per-specialization identity and lifetime for Warp CPU graph capture."""

    block_dim = 1

    def __init__(self, lib, func, name, rank):
        self.rank = rank
        self.library = lib
        self.forward = func
        self.module_hash = hashlib.sha256((lib._name + name).encode()).digest()
        self.hooks = ctx.KernelHooks(getattr(lib, name + "_graph"), None)
        self.rust_failed = lib.dw_failed
        self.rust_failed.restype = ctypes.c_bool
        self._replays = {}

    def for_replay(self, threads):
        if threads not in self._replays:
            entry = copy.copy(self)
            entry.threads = threads
            self._replays[threads] = entry
        return self._replays[threads]

    def get_kernel_hooks(self, kernel):
        return self.hooks


class Command:
    def __init__(self, kernel, dim, values, adjoints=None):
        self.threads = width()
        self.adjoints = adjoints
        self.values = values
        if len(values) != len(kernel.adj.args):
            raise ValueError(f"Wrong argument count for {kernel.key}")
        if kernel.is_generic:
            kernel = kernel.add_overload(kernel.infer_argument_types(values))
        self.kernel = kernel
        self.dim = dim

    def launch(self):
        shape = self.dim
        if not isinstance(shape, (list, tuple)):
            shape = (shape,)
        if not 1 <= len(shape) <= 4 or any(i < 0 or i > 2**31 - 1 for i in shape):
            raise ValueError(f"Invalid Rust CPU launch dimensions {shape}")
        if not all(shape):
            return
        kernel = self.kernel
        args = []
        for a, x in zip(kernel.adj.args, self.values, strict=True):
            check_cpu(a.type, x)
            args.append(pack_arg(kernel, a.type, a.label, x, "cpu"))
        sizes = (ctypes.c_int32 * 4)(*shape, *([1] * (4 - len(shape))))
        if self.adjoints is not None:
            if ctx._get_apic_capture_for_device(wp.get_device("cpu")):
                raise NotImplementedError("Transpose products use eager CPU launches")
            rev = []
            for a, x in zip(kernel.adj.args, self.adjoints, strict=True):
                check_cpu(a.type, x)
                rev.append(pack_arg(kernel, a.type, a.label, x, "cpu", True))
            func = compile_group(kernel.func.__module__, kernel, True)[kernel]
            block, adj = ctx._build_cpu_args_structs(
                kernel, None, [sizes, *args, *rev], True
            )
            if func(sizes, ctypes.byref(block), ctypes.byref(adj), team(self.threads)):
                raise RuntimeError(f"Rust transpose failed in {kernel.key}")
            return
        group = compile_group(
            kernel.func.__module__, kernel if kernel.generic_parent else None
        )
        entry = group[kernel]
        device = wp.get_device("cpu")
        if ctx._get_apic_capture_for_device(device) is not None:
            # Recording needs rank and a binary identity. Keep that metadata
            # on a private descriptor so a reusable command can still run
            # eagerly and the original kernel can still be used by Warp.
            captured = copy.copy(self)
            captured.bounds = ctx._build_launch_bounds_from_tuple(
                tuple(shape), entry.rank
            )
            captured.kernel = copy.copy(kernel)
            captured.kernel._hash = entry.module_hash
            captured.kernel._mangled_name = None
            captured.kernel.adj = copy.copy(kernel.adj)
            captured.kernel.adj.kernel_dim = entry.rank
            captured.params = [captured.bounds, *args]
            captured.module_exec = entry.for_replay(self.threads)
            captured.hooks = entry.hooks
            captured.adjoint = False
            captured.fwd_args = list(captured.values)
            ctx.Launch._apic_record_cpu(captured)
            return
        block, _ = ctx._build_cpu_args_structs(
            kernel, entry.hooks, [sizes, *args], False
        )
        if entry.forward(sizes, ctypes.byref(block), team(self.threads)):
            raise RuntimeError(
                f"Rust kernel failed in {kernel.func.__module__}.{kernel.key}"
            )
