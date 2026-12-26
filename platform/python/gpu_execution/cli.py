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
    return _invoke(lambda: toolchain.build("warp-import"), sys.argv[1:])


def main():
    parser = argparse.ArgumentParser(prog="gpu-execution", description=__doc__)
    parser.add_argument("command", choices=("run", "devices", "profile", "tune", "benchmark"))
    args = parser.parse_args(sys.argv[1:2])
    if args.command == "run":
        from gpu_execution_run import main as run
        return run(sys.argv[2:])
    return _invoke(lambda: toolchain.build("gpu-execution"), sys.argv[1:])
