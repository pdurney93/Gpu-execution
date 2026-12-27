# SPDX-License-Identifier: AGPL-3.0-only
"""First-import compiler for an explicitly installed GPU Execution environment."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import sysconfig
import tempfile

from gpu_execution.discovery import script_sources
from gpu_execution.toolchain import (
    cache_root, compiler_environment, file_digest, importer as resolve_importer,
    native, portable, private_directory, scan_environment,
)


def _roots(env):
    configured = os.environ.get("GPU_EXECUTION_SOURCES")
    if configured is None:
        configured = getattr(sys.modules["__main__"], "__file__", None)
        if not configured or configured == "<stdin>":
            return []
        entry = Path(configured).resolve(strict=True)
        if entry.suffix != ".py" or entry.is_relative_to(Path(sys.prefix)):
            return [str(entry)]
        files, packages, precision = script_sources(entry)
        if any(os.pathsep in str(path) for path in files):
            raise ImportError("source paths cannot contain the platform path separator")
        if packages:
            env.setdefault("WARP_IMPORT_ROOTS", os.pathsep.join(map(str, packages)))
        env.setdefault("WARP_FLOAT", precision)
        env.setdefault("WARP_CHECKED", "1")
        env.setdefault("WARP_ORDERED", "0")
        return list(map(str, files))
    if any(not item for item in configured.split(os.pathsep)):
        raise ImportError("Set GPU_EXECUTION_SOURCES to your kernel file or package directory")
    paths = [Path(name).resolve(strict=True) for name in configured.split(os.pathsep)]
    packages = [str(path) for path in paths if path.is_dir() and (path / "__init__.py").is_file()]
    if packages:
        env.setdefault("WARP_IMPORT_ROOTS", os.pathsep.join(packages))
        env.setdefault("WARP_FLOAT", "f64")
        env.setdefault("WARP_CHECKED", "1")
        env.setdefault("WARP_ORDERED", "0")
    return list(map(str, paths))


def _key(importer, paths, options, env=None):
    # Resolve static helpers with the same compiler used by the bridge.
    scan_env = scan_environment(importer, env)
    compiler = scan_env["GPU_EXECUTION_INPUT_COMPILER"]
    report = subprocess.check_output([importer, "inputs", *paths], env=scan_env)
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
        files.update((root / "src").rglob("*.py"))
    runtime = workspace / "native" / "rust" / "gpu-execution"
    files.update(runtime.glob("*.cpp"))
    files.update(path for path in (runtime / "warp-native").rglob("*") if path.is_file())
    for config in ("config", "config.toml"):
        path = workspace / ".cargo" / config
        if path.is_file():
            files.add(path)
    environment = os.environ if env is None else env
    flags = {name: environment.get(name) for name in inputs.get("environment", ())}
    for name, value in environment.items():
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
        "files": [(str(path), compiler if path == importer else file_digest(path)) for path in sorted(files)],
    }
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    return key, inputs["has_kernels"]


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
    if portable():
        if options[0] not in ("cpu", "vulkan"):
            raise ImportError("select GPU_EXECUTION_RUNTIME=aot for this accelerator")
        return native("warp")
    importer = resolve_importer()
    env = compiler_environment(importer)
    paths = _roots(env)
    profile = os.environ.get("GPU_EXECUTION_PROFILE", "debug")
    if profile == "release":
        options.append("--release")
    elif profile != "debug":
        raise ImportError("GPU_EXECUTION_PROFILE must be debug or release")

    cache = cache_root()
    key, has_kernels = _key(importer, paths, options, env)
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
            env["GPU_EXECUTION_BUILD_KEY"] = key
            subprocess.run(command, check=True, env=env, stdout=sys.stderr)
            if _key(importer, paths, options, env) != (key, has_kernels):
                raise ImportError("Compiler inputs changed during the build. Retry with stable sources")
            (output / "sha256").write_text(file_digest(output / library), encoding="ascii")
            try:
                output.rename(entry)
            except OSError:
                # Another process may have atomically published the same key.
                if not entry.is_dir():
                    raise
    private_directory(entry)
    artifact = entry / library
    if not stat.S_ISREG(artifact.lstat().st_mode) or file_digest(artifact) != (entry / "sha256").read_text(encoding="ascii"):
        raise ImportError(f"Corrupt cached extension. Remove {entry} and retry")
    return artifact


def _load():
    try:
        artifact = _compile()
    except (OSError, SyntaxError, ValueError, subprocess.CalledProcessError) as error:
        raise ImportError(f"GPU Execution could not prepare the Warp extension: {error}") from error
    spec = importlib.util.spec_from_file_location(__name__, artifact)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the compiled Warp extension from {artifact}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[__name__] = module
    spec.loader.exec_module(module)


_load()
