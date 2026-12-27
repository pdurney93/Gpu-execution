# SPDX-License-Identifier: AGPL-3.0-only
"""Command line interface for installed GPU Execution environments."""
import argparse
import subprocess
import sys
from . import toolchain


def _invoke(resolve, args):
    try:
        command = resolve()
        return subprocess.call([command, *args], env=toolchain.compiler_environment(command))
    except (ImportError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc


def import_main():
    if sys.argv[1:2] and sys.argv[1] in ("plan", "inventory", "evidence", "audit", "emit", "inputs") and "--build" not in sys.argv:
        return _invoke(lambda: toolchain.importer(planning=True), sys.argv[1:])
    return _invoke(lambda: toolchain.build("warp-import"), sys.argv[1:])


def main():
    parser = argparse.ArgumentParser(prog="gpu-execution", description=__doc__)
    parser.add_argument("command", choices=("qualify", "run", "devices", "profile", "tune", "benchmark"))
    args = parser.parse_args(sys.argv[1:2])
    if args.command == "qualify":
        from .qualify import main as qualify
        return qualify(sys.argv[2:])
    if args.command == "run":
        from gpu_execution_run import main as run
        return run(sys.argv[2:])
    resolve = toolchain.native if toolchain.portable() else toolchain.build
    return _invoke(lambda: resolve("gpu-execution"), sys.argv[1:])
