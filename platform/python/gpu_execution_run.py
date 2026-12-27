# SPDX-License-Identifier: AGPL-3.0-only
"""Plan and launch a repository entry point using the installed Warp bridge."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

from gpu_execution.discovery import discover, local
from gpu_execution.toolchain import importer as resolve_importer, portable, scan_environment


def configure(args, root, entry, search):
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("expected a JSON object in the manifest")
        for key, target in (("sources", args.source), ("names", args.kernel)):
            items = manifest.get(key)
            if not isinstance(items, list) or not items or not all(isinstance(x, str) and x for x in items):
                raise ValueError(f"manifest requires a nonempty {key} list of strings")
            target.extend(items)
    if any(not part.isidentifier() for name in args.kernel for part in name.split(".")):
        raise ValueError("expected individual kernel names")
    files, packages, precision = discover(root, entry, search, args.source)
    args.precision = args.precision or precision
    env = os.environ
    env.pop("WARP_ONLY_KERNELS", None)
    env.pop("WARP_IMPORT_ROOTS", None)
    if any(os.pathsep in str(file) for file in files):
        raise ValueError("source paths cannot contain the platform path separator")
    if packages:
        env["WARP_IMPORT_ROOTS"] = os.pathsep.join(map(str, sorted(packages)))
    env.update(GPU_EXECUTION_DEVICE=args.device, WARP_CHECKED="1", WARP_ORDERED="0",
               WARP_FLOAT=args.precision)
    if args.gpu_only:
        env["GPU_EXECUTION_GPU_ONLY"] = "1"
    if env.get("GPU_EXECUTION_GPU_ONLY") == "1" and args.device in ("cpu", "vulkan-software"):
        raise ValueError("GPU-only mode requires physical hardware")
    bundled = portable()
    importer = resolve_importer(planning=True)
    if not bundled:
        env["GPU_EXECUTION_IMPORTER"] = str(importer)
    required = set(args.kernel)

    def inspect_plan(*options):
        command = [importer, "plan", *options, *files]
        result = json.loads(subprocess.check_output(command, env=scan_environment(importer)))
        selected = [k for k in result["kernels"] if not required or k["kernel"] in required]
        return result, selected

    if bundled:
        if env.get("GPU_EXECUTION_RUNTIME") == "portable" and args.device in ("cuda", "cuda:0", "rocm"):
            raise ValueError("the portable runtime supports CPU and Vulkan")
        plan, kernels = inspect_plan("--portable")
        if env.get("GPU_EXECUTION_RUNTIME", "auto") == "auto" and (
                any(k["reason"] for k in kernels) or args.device in ("cuda", "cuda:0", "rocm")):
            if not shutil.which("cargo"):
                raise ValueError("this selection requires an ahead-of-time Rust build. "
                                 "Install Cargo or select a portable kernel subset with --kernel")
            print(f"Selecting ahead-of-time Rust compilation for {args.device}", file=sys.stderr)
            env["GPU_EXECUTION_RUNTIME"] = "aot"
            plan, kernels = inspect_plan()
    else:
        plan, kernels = inspect_plan()
    errors = [f"{e['file']}: {e['reason']}" for e in plan["errors"]]
    errors.extend(f"missing kernel {name}" for name in sorted(required - {k["kernel"] for k in kernels}))
    modes = Counter(k["mode"] for k in kernels)
    for k in kernels:
        for width, lower in k.get("scalar_tile_minimum", {}).items():
            allowed = "1" if lower == 1 else "0 or 1"
            print(f"{k['kernel']} requires {width} = {allowed} for scalar tile execution", file=sys.stderr)
        if k["reason"]:
            errors.append(f"{k['file']}:{k['line']} {k['kernel']}: {k['reason']}")
    print(f"{len(files)} source files, {len(kernels)} selected definitions, "
          f"{len(plan['kernels']) - len(kernels)} excluded, {args.precision}, {args.device}",
          dict(modes), file=sys.stderr)
    if errors:
        raise ValueError("preflight failed\n" + "\n".join(errors))
    if not kernels:
        raise ValueError("no kernels found, include dynamic imports with --source")
    env["GPU_EXECUTION_SOURCES"] = os.pathsep.join(sorted({k["file"] for k in kernels}))
    if required:
        env["WARP_ONLY_KERNELS"] = ",".join(sorted(required))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-execution run", description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--entry", required=True, help="Python script relative to REPO")
    parser.add_argument("--device", default=os.getenv("GPU_EXECUTION_DEVICE", "vulkan:0"))
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--precision", choices=("f32", "f64"), default=os.getenv("WARP_FLOAT"))
    parser.add_argument("--preflight", action="store_true", help="static translation check only")
    parser.add_argument("--kernel", action="append", default=[], help="select a kernel name (repeatable)")
    parser.add_argument("--manifest", type=Path, help="read source paths and kernel names from JSON")
    parser.add_argument("--source", action="append", default=[], help="replace import discovery with files or package directories")
    parser.add_argument("--stats", type=Path, help="write device counters and entry runtime to a new file")
    parser.add_argument("--trace", type=Path, help="write synchronized per-kernel timing JSON to a new file")
    if argv is None:
        argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    try:
        root = args.repo.resolve(strict=True)
        entry = local(root, args.entry)
        search = list(dict.fromkeys([entry.parent, root, root / "src"]))
        configure(args, root, entry, search)
    except (ImportError, OSError, SyntaxError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if args.preflight:
        return

    # Import the installed bridge before adding the model tree to sys.path.
    import warp as wp
    if "Rust" not in getattr(wp, "__implementation__", ""):
        parser.error("install gpu-execution-warp in a separate environment from NVIDIA Warp")
    wp.init()
    device = wp.get_device(args.device)
    trace = args.trace.resolve() if args.trace else None
    stats = args.stats.resolve() if args.stats else None
    if trace and trace == stats:
        parser.error("use different files for --trace and --stats")
    for path in (trace, stats):
        if path and (path.exists() or not path.parent.is_dir()):
            parser.error(f"choose a new file in an existing directory: {path}")
    physical = os.getenv("GPU_EXECUTION_GPU_ONLY") == "1"
    if trace or physical:
        wp.start_kernel_trace(device, timing=bool(trace))
    os.chdir(root)
    sys.path[:0] = list(map(str, search))
    sys.argv = [str(entry), *argv[split + 1:]]
    start = time.perf_counter()
    try:
        try:
            runpy.run_path(str(entry), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
    finally:
        if trace or physical:
            rows = wp.stop_kernel_trace()
            if trace:
                with trace.open("x") as stream:
                    json.dump(rows, stream, indent=2)
    if stats:
        if not (trace or physical):
            wp.synchronize_device(device)
        report = dict(device=args.device, elapsed_s=time.perf_counter() - start,
                      timed_trace=bool(trace), counters=wp.device_stats(device))
        with stats.open("x") as stream:
            json.dump(report, stream, indent=2)
    if physical and (not rows or any(row["software"] or row["backend"] == "cpu"
                                     or not row["completed"] or row["skipped_launches"] for row in rows)):
        raise SystemExit("GPU-only execution did not produce complete physical GPU evidence")


if __name__ == "__main__":
    main()
