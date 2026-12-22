#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run native spatial and integer suites from this checkout. CPU reference is opt-in."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def revision(root):
    # An export may itself be unpacked inside another Git checkout.
    if (root / ".git").exists():
        value = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"],
                                        cwd=root, text=True).strip()
    else:
        value = (root / "SOURCE_REVISION").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("invalid source revision")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", help="cuda, cuda:0, rocm, arc or vulkan:N")
    parser.add_argument("--reference", action="store_true", help="also run separate CPU tests")
    parser.add_argument("--benchmark", action="store_true", help="time 50 synchronized-batch searches")
    args = parser.parse_args()
    if not re.fullmatch(r"cuda(?::0)?|rocm|arc|vulkan:[0-9]+", args.device):
        parser.error("select an explicit physical accelerator")
    backend = args.device.split(":")[0]
    if backend == "arc":
        backend = "vulkan"
    env = dict(os.environ, GPU_EXECUTION_GPU_ONLY="1", GPU_EXECUTION_DEVICE=args.device,
               DW_TEST_DEVICE=args.device, GPU_EXECUTION_PROFILE="release")
    manifest = ROOT / "Cargo.toml"
    if not manifest.is_file():
        parser.error("run from a complete repository checkout")
    sha = revision(ROOT)
    print(f"revision={sha} device={args.device}", flush=True)
    if args.reference:
        cpu = dict(env, GPU_EXECUTION_GPU_ONLY="0", GPU_EXECUTION_DEVICE="cpu", DW_TEST_DEVICE="cpu")
        subprocess.run(["cargo", "test", "--locked", "-p", "warp-import", "--test", "annotations"],
                       env=cpu, cwd=ROOT, check=True)
        subprocess.run(["cargo", "test", "--locked", "-p", "gpu-execution", "--features", "spatial",
                        "--test", "portable_native", "--test", "checked"], env=cpu, cwd=ROOT, check=True)

    # Run each group independently so a driver without uint64 support
    # cannot hide the result of the spatial suite or vice versa.
    failures = []
    cargo = ["cargo", "test", "--locked", "--release", "-p", "gpu-execution", "--features", backend,
             "--test", "portable_native", "--", "--ignored", "--exact", "--nocapture"]
    tests = ["physical_spatial", "physical_integers"]
    if args.benchmark:
        tests.append("benchmark_grid")
    for name in tests:
        result = subprocess.run([*cargo, name], env=env, cwd=ROOT, text=True,
                                stdout=subprocess.PIPE)
        print(result.stdout, flush=True)
        if result.returncode or "test result: ok. 1 passed" not in result.stdout:
            failures.append(name)

    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "warp-import"],
                   env=env, cwd=ROOT, check=True)
    metadata = subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps",
                                        "--format-version", "1"], env=env, cwd=ROOT)
    binary = "warp-import.exe" if sys.platform == "win32" else "warp-import"
    env["GPU_EXECUTION_IMPORTER"] = str(Path(json.loads(metadata)["target_directory"]) / "release" / binary)
    env["PYTHONPATH"] = str(ROOT / "platform" / "python") + os.pathsep + env.get("PYTHONPATH", "")
    suite = ROOT / "platform" / "test_native_grid.py"
    env["GPU_EXECUTION_SOURCES"] = str(suite)
    result = subprocess.run([sys.executable, "-B", str(suite), "-v"], cwd=ROOT, env=env)
    if result.returncode:
        failures.append("Python extension")
    if failures:
        raise SystemExit("Failed validation for " + ", ".join(failures))


if __name__ == "__main__":
    main()
