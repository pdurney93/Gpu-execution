# SPDX-License-Identifier: AGPL-3.0-only
"""First-import compiler for an explicitly installed GPU Execution environment."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile


def _roots():
    configured = os.environ.get("GPU_EXECUTION_SOURCES")
    if configured is None:
        configured = getattr(sys.modules["__main__"], "__file__", None)
        if not configured or configured == "<stdin>":
            return []
    if any(not item for item in configured.split(os.pathsep)):
        raise ImportError("Set GPU_EXECUTION_SOURCES to your kernel file or package directory")
    return [str(Path(name).resolve(strict=True)) for name in configured.split(os.pathsep)]


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _key(importer, paths, options):
    # Resolve static helpers with the same compiler used by the bridge.
    report = subprocess.check_output([importer, "inputs", *paths])
    inputs = json.loads(report)
    if inputs.get("schema") != 1 or "has_kernels" not in inputs:
        raise ImportError("Rebuild warp-import with version 1 compiler input support")
    if paths and not inputs["sources"]:
        raise ImportError("No Warp source files found in GPU_EXECUTION_SOURCES")
    workspace = Path(inputs["workspace"])
    files = {importer, workspace / "Cargo.lock", workspace / "Cargo.toml"}
    files.update(map(Path, inputs["sources"]))
    for crate in ("execution-ir", "gpu-execution", "gpu-execution-macros", "warp-import", "warp-compat"):
        root = workspace / "native" / "rust" / crate
        files.add(root / "Cargo.toml")
        files.update(root.glob("*.rs"))
        files.update((root / "src").rglob("*.rs"))
    runtime = workspace / "native" / "rust" / "gpu-execution"
    files.update(runtime.glob("*.cpp"))
    files.update(path for path in (runtime / "warp-native").rglob("*") if path.is_file())
    for config in ("config", "config.toml"):
        path = workspace / ".cargo" / config
        if path.is_file():
            files.add(path)
    flags = {}
    for name, value in os.environ.items():
        if name.startswith(("CARGO_PROFILE_", "CARGO_TARGET_", "CARGO_BUILD_", "CARGO_FEATURE_", "PYO3_", "CXX_", "CXXFLAGS_", "CC_", "CFLAGS_")) or name in (
            "CC", "CXX", "CFLAGS", "CXXFLAGS", "AR", "ARFLAGS", "CARGO", "RUSTC_WRAPPER",
            "WARP_GLOBALS", "WARP_FLOAT", "WARP_ORDERED", "WARP_CHECKED", "WARP_IMPORT_ROOTS", "WARP_ONLY_KERNELS",
            "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTUP_TOOLCHAIN", "RUSTC",
        ):
            flags[name] = value
    metadata = {
        "version": 2,
        "abi": sysconfig.get_config_var("SOABI"),
        "engine": inputs["engine"],
        "python": sys.implementation.cache_tag,
        "platform": sysconfig.get_platform(),
        "options": options,
        "flags": flags,
        "roots": paths,
        "files": [(str(path), _digest(path)) for path in sorted(files)],
    }
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    return key, inputs["has_kernels"]


def _private_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ImportError(f"Expected a cache directory, refusing links at {path}")
    if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o022):
        raise ImportError(f"Use a private, user-owned GPU_EXECUTION_CACHE directory instead of {path}")


def _compile():
    mode = os.environ.get("GPU_EXECUTION_GPU_ONLY", "0")
    if mode not in ("0", "1"):
        raise ImportError("GPU_EXECUTION_GPU_ONLY must be 0 or 1")
    device = os.environ.get("GPU_EXECUTION_DEVICE", "cpu")
    if mode == "1" and device in ("cpu", "vulkan-software"):
        raise ImportError("GPU-only mode requires a physical GPU_EXECUTION_DEVICE (cuda, rocm, vulkan:N or arc)")
    if device == "cpu":
        options = ["cpu"]
    elif device in ("cuda", "cuda:0"):
        options = ["cuda"]
    elif device == "rocm":
        options = ["rocm"]
    elif device in ("arc", "vulkan-software") or (
        device.startswith("vulkan:") and device[7:].isascii() and device[7:].isdigit()
    ):
        options = ["vulkan"]
    else:
        raise ImportError(f"Unsupported GPU_EXECUTION_DEVICE {device!r}, expected cpu, cuda, cuda:0, rocm, vulkan:N, arc or vulkan-software")
    binary = shutil.which(os.environ.get("GPU_EXECUTION_IMPORTER", "warp-import"))
    if not binary:
        raise ImportError("Build warp-import and set GPU_EXECUTION_IMPORTER to its executable")
    importer = Path(binary).resolve(strict=True)
    paths = _roots()
    profile = os.environ.get("GPU_EXECUTION_PROFILE", "debug")
    if profile == "release":
        options.append("--release")
    elif profile != "debug":
        raise ImportError("GPU_EXECUTION_PROFILE must be debug or release")

    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache = Path(os.environ.get("GPU_EXECUTION_CACHE", base / "gpu-execution-warp"))
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private_directory(cache)
    key, has_kernels = _key(importer, paths, options)
    entry = cache / key
    library = "warp.pyd" if os.name == "nt" else "warp.so"
    if not entry.exists():
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            output = Path(scratch) / "extension"
            if has_kernels:
                command = [importer, "build", paths[0], output, *options]
                for path in paths[1:]:
                    command.extend(["--also", path])
            else:
                command = [importer, "host", output, *options]
            env = dict(os.environ, GPU_EXECUTION_BUILD_KEY=key)
            subprocess.run(command, check=True, env=env, stdout=sys.stderr)
            if _key(importer, paths, options) != (key, has_kernels):
                raise ImportError("Compiler inputs changed during the build. Retry with stable sources")
            (output / "sha256").write_text(_digest(output / library), encoding="ascii")
            try:
                output.rename(entry)
            except OSError:
                # Another process may have atomically published the same key.
                if not entry.is_dir():
                    raise
    _private_directory(entry)
    artifact = entry / library
    if not stat.S_ISREG(artifact.lstat().st_mode) or _digest(artifact) != (entry / "sha256").read_text(encoding="ascii"):
        raise ImportError(f"Corrupt cached extension. Remove {entry} and retry")
    return artifact


def _load():
    try:
        artifact = _compile()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise ImportError(f"GPU Execution could not prepare the Warp extension: {error}") from error
    spec = importlib.util.spec_from_file_location(__name__, artifact)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the compiled Warp extension from {artifact}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[__name__] = module
    spec.loader.exec_module(module)


_load()
