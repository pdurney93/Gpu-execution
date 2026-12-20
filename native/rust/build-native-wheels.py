# SPDX-License-Identifier: AGPL-3.0-only
"""Build local DarcyWarp Python and Rust wheels without a Warp dependency.

Use Python 3.11+ to build. Install both wheels together in a dedicated
environment, separate from the ordinary DarcyWarp distribution.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "DARCY_WARP_PACKAGE"


def stage_python(staging):
    """Stage the tracked Python package and its licenses, excluding example data."""
    rust = tomllib.loads((ROOT / "rust/Cargo.toml").read_text(encoding="utf-8"))
    python = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = [dep for dep in python["project"]["dependencies"] if not dep.startswith("warp-lang")]
    dependencies.append("darcywarp-rust==" + rust["workspace"]["package"]["version"])
    package_data = python["tool"]["setuptools"]["package-data"]
    metadata = f"""
[build-system]
requires = ["setuptools>=77", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "DarcyWarp-native"
dynamic = ["version"]
description = "Experimental native DarcyWarp Python API for the local Rust extension"
requires-python = {json.dumps(python["project"]["requires-python"])}
license = "AGPL-3.0-only"
license-files = ["LICENSE", "THIRD_PARTY_NOTICES.md", "third_party_licenses/*"]
classifiers = ["Private :: Do Not Upload"]
dependencies = {json.dumps(dependencies)}

[tool.setuptools.dynamic]
version = {{attr = "DARCY_WARP_PACKAGE.__version__"}}

[tool.setuptools.packages.find]
include = ["DARCY_WARP_PACKAGE", "DARCY_WARP_PACKAGE.*"]

[tool.setuptools.package-data]
"""
    for package, files in package_data.items():
        metadata += f"{json.dumps(package)} = {json.dumps(files)}\n"
    (staging / "pyproject.toml").write_text(metadata, encoding="utf-8")
    tracked = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                PACKAGE,
                "LICENSE",
                "THIRD_PARTY_NOTICES.md",
                "third_party_licenses",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\x00")
    )
    for name in filter(None, tracked):
        relative = Path(name)
        if relative.parts[0] == PACKAGE:
            if relative.parts[1] in ("profiles", "data", "canterbury_case_study"):
                continue
            if relative.suffix not in (".py", ".rs", ".txt") and relative.name not in (
                "LICENSE",
                "PROVENANCE.md",
            ):
                continue
        dst = staging / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dst)


def build(out, features, release):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        staging = Path(temp)
        stage_python(staging)
        wheels = staging / "wheels"
        args = [
            "maturin",
            "build",
            "--locked",
            "--manifest-path",
            "rust/dw-python/Cargo.toml",
            "--interpreter",
            sys.executable,
            "--out",
            str(wheels),
        ]
        if features != "cpu":
            args.extend(["--features", features])
        if release:
            args.append("--release")
        subprocess.run(args, cwd=ROOT, check=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(wheels), "."],
            cwd=staging,
            check=True,
        )
        files = sorted(wheels.glob("*.whl"))
        if len(files) != 2:
            raise RuntimeError("expected a pair of local wheels")
        with ZipFile(next(wheels.glob("darcywarp_native-*.whl"))) as archive:
            for name in (
                "solvers/native_2d.py",
                "hydraulic_coupling.py",
                "integrated/session.py",
                "solvers/native_surface.py",
                "solvers/native_richards.py",
                "solvers/native_session.py",
                "_transport_core/PROVENANCE.md",
            ):
                archive.getinfo(f"{PACKAGE}/{name}")
            metadata = next(k for k in archive.namelist() if k.endswith(".dist-info/METADATA"))
            if b"Requires-Dist: warp-lang" in archive.read(metadata):
                raise RuntimeError("unexpected Warp requirement")
        for wheel in files:
            shutil.copyfile(wheel, out / wheel.name)
            print(out / wheel.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rust/target/native-wheels")
    parser.add_argument(
        "--features", default="vulkan", help="cpu or a comma-separated list of vulkan,cuda,rocm"
    )
    parser.add_argument("--release", action="store_true")
    options = parser.parse_args()
    if options.features != "cpu" and not set(options.features.split(",")) <= {"vulkan", "cuda", "rocm"}:
        parser.error("choose cpu, vulkan, cuda or rocm")
    build(**vars(options))
