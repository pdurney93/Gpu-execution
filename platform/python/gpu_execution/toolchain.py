# SPDX-License-Identifier: AGPL-3.0-only
"""Resolve the installed engine without building in the model directory."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys


def private_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ImportError(f"Expected a cache directory, refusing links at {path}")
    if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o022):
        raise ImportError(f"Use a private, user-owned GPU_EXECUTION_CACHE directory instead of {path}")


def cache_root():
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = Path(os.environ.get("GPU_EXECUTION_CACHE", base / "gpu-execution-warp")).absolute()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    private_directory(path)
    return path


def workspace():
    package = Path(__file__).resolve().parent
    bundled = package / "_engine"
    root = bundled if bundled.is_dir() else package.parents[2]
    if not (root / "native/rust/warp-import/Cargo.toml").is_file():
        raise ImportError("Missing GPU Execution engine sources. Reinstall gpu-execution-warp.")
    return root


def _target(root):
    # Cargo embeds the manifest directory. Two installations sharing a cache
    # must never execute a binary pointing at the other installation.
    location = hashlib.sha256(os.fsencode(root)).hexdigest()[:24]
    return cache_root() / ("cargo-" + location)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def scan_environment(binary, env=None):
    scan = dict(os.environ if env is None else env)
    scan["GPU_EXECUTION_INPUT_CACHE"] = str(cache_root())
    scan["GPU_EXECUTION_INPUT_COMPILER"] = file_digest(binary)
    return scan


def compiler_environment(binary):
    env = os.environ.copy()
    env.setdefault("PYO3_PYTHON", sys.executable)
    target = binary.parent.parent
    if target.name.startswith("cargo-") and target == _target(workspace()):
        env["CARGO_TARGET_DIR"] = str(target)
    return env


def portable():
    mode = os.environ.get("GPU_EXECUTION_RUNTIME", "auto")
    if mode not in ("auto", "aot", "portable"):
        raise ImportError("GPU_EXECUTION_RUNTIME must be auto, aot or portable")
    installed = (Path(__file__).parent / "_native").is_dir()
    if mode == "portable" and not installed:
        raise ImportError("portable execution requires a native GPU Execution wheel")
    return installed and mode != "aot"


def native(name):
    folder = Path(__file__).parent / "_native"
    if name == "warp":
        name += ".pyd" if os.name == "nt" else ".so"
    elif os.name == "nt":
        name += ".exe"
    path = folder / name
    hashes = json.loads((folder / "sha256.json").read_text(encoding="ascii"))
    if not stat.S_ISREG(path.lstat().st_mode) or file_digest(path) != hashes.get(name):
        raise ImportError(f"corrupt native binary {name}, reinstall the wheel")
    return path


def build(name):
    root = workspace()
    target = _target(root)
    target.mkdir(mode=0o700, exist_ok=True)
    private_directory(target)
    cargo = shutil.which("cargo")
    if not cargo:
        raise ImportError("Cargo was not found. Install stable Rust and add cargo to PATH.")
    args = [cargo, "build", "--quiet", "--locked", "-p", name, "--bin", name]
    if name == "gpu-execution":
        args.extend(["--features", "vulkan"])
    binary = target / "debug" / (name + (".exe" if os.name == "nt" else ""))
    subprocess.run(args, cwd=root, check=True, env=compiler_environment(binary))
    if not binary.is_file():
        raise ImportError(f"Expected {binary}. Cross-compilation is unsupported.")
    return binary


def importer(*, planning=False):
    if planning and portable():
        return native("warp-import")
    configured = os.environ.get("GPU_EXECUTION_IMPORTER")
    if configured is None:
        return build("warp-import")
    path = shutil.which(configured)
    if not path:
        raise ImportError("Build warp-import and set GPU_EXECUTION_IMPORTER to its executable")
    return Path(path).resolve(strict=True)
