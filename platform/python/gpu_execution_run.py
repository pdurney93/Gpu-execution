# SPDX-License-Identifier: AGPL-3.0-only
"""Plan and launch a repository entry point using the installed Warp bridge."""
import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tokenize
import time


def local(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.suffix != ".py":
        raise ValueError(f"expected a Python file inside {root}, got {path}")
    return path


def modules(root, entry, search):
    """Follow ordinary imports, including package initializers, without executing them."""
    pending = [entry]
    seen = set()

    def resolve(bases, parts):
        for base in bases:
            files = []
            for part in parts:
                base = base / part
                init = base / "__init__.py"
                if init.is_file():
                    files.append(init)
                elif base.with_suffix(".py").is_file():
                    files.append(base.with_suffix(".py"))
                    break
                elif not base.is_dir():
                    break
            if files:
                pending.extend(local(root, path) for path in files)
                return

    while pending:
        file = pending.pop()
        if file in seen:
            continue
        seen.add(file)
        with tokenize.open(file) as source:
            tree = ast.parse(source.read(), filename=str(file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    resolve(search, alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                bases = search
                if node.level:
                    if node.level > len(file.relative_to(root).parts):
                        raise ValueError(f"relative import escapes repository in {file}")
                    bases = [file.parents[node.level - 1]]
                prefix = node.module.split(".") if node.module else []
                for alias in node.names:
                    resolve(bases, prefix + ([] if alias.name == "*" else [alias.name]))
    return sorted(seen)


def default_precision(files):
    # Prefer a single unambiguous module alias. Dynamic aliases are resolved
    # again by the bridge at registration, using its dual-precision build.
    observed = set()
    for file in files:
        with tokenize.open(file) as source:
            text = source.read()
        if "WP_FLOAT" not in text:
            continue
        for node in ast.parse(text, filename=str(file)).body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            name, value = node.targets[0], node.value
            if (isinstance(name, ast.Name) and name.id == "WP_FLOAT"
                    and isinstance(value, ast.Attribute) and value.attr in ("float32", "float64")
                    and isinstance(value.value, ast.Name) and value.value.id in ("wp", "warp")):
                observed.add(value.attr)
    return "f32" if observed == {"float32"} else "f64"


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
    if any(not name.isidentifier() for name in args.kernel):
        raise ValueError("expected individual kernel names")
    files = (sorted({local(root, name) for name in args.source}) if args.source
             else modules(root, entry, search))
    packages = set()
    for file in files:
        parent = file.parent
        while parent != root and (parent / "__init__.py").is_file():
            if parent.parent in search:
                packages.add(parent)
                break
            parent = parent.parent

    args.precision = args.precision or default_precision(files)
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
    importer = shutil.which(env.get("GPU_EXECUTION_IMPORTER", "warp-import"))
    if not importer:
        raise ValueError("build warp-import or set GPU_EXECUTION_IMPORTER")
    env["GPU_EXECUTION_IMPORTER"] = str(Path(importer).resolve())
    plan = json.loads(subprocess.check_output([importer, "plan", *files]))
    required = set(args.kernel)
    kernels = [k for k in plan["kernels"] if not required or k["kernel"] in required]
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


def main():
    parser = argparse.ArgumentParser(prog="gpu-execution run", description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--entry", required=True, help="Python script relative to REPO")
    parser.add_argument("--device", default=os.getenv("GPU_EXECUTION_DEVICE", "vulkan:0"))
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--precision", choices=("f32", "f64"), default=os.getenv("WARP_FLOAT"))
    parser.add_argument("--preflight", action="store_true", help="static translation check only")
    parser.add_argument("--kernel", action="append", default=[], help="select a kernel name (repeatable)")
    parser.add_argument("--manifest", type=Path, help="read source paths and kernel names from JSON")
    parser.add_argument("--source", action="append", default=[], help="replace import discovery with source files")
    parser.add_argument("--stats", type=Path, help="write device counters and entry runtime to a new file")
    parser.add_argument("--trace", type=Path, help="write synchronized per-kernel timing JSON to a new file")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    try:
        root = args.repo.resolve(strict=True)
        entry = local(root, args.entry)
        search = list(dict.fromkeys([entry.parent, root, root / "src"]))
        configure(args, root, entry, search)
    except (OSError, SyntaxError, ValueError, subprocess.CalledProcessError) as error:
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
