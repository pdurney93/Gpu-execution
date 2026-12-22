#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Audit the pinned upstream Warp core examples without importing or editing them."""

import argparse
import ast
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


SOURCE_COMMIT = "f4c57f26f1e3936a89afd283e39fcabf6d548dc7"
SOURCE_DIGEST = "a08cfc811c6af0bda403049cdcea0607b1dea17befd92db1dbd028a859e9ed55"


def reference(core):
    """Define the denominator independently of the importer."""
    digest = hashlib.sha256()
    definitions = []
    files = sorted(core.glob("example_*.py"))
    for path in files:
        source = path.read_bytes()
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(source).digest())
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call):
                    decorator = decorator.func
                if ast.unparse(decorator) == "wp.kernel":
                    definitions.append((path.name, node.lineno, node.name))
                    break
    if digest.hexdigest() != SOURCE_DIGEST or len(files) != 21 or len(definitions) != 50:
        raise ValueError(f"expected unchanged Warp v1.17.0 warp/examples/core at {SOURCE_COMMIT}")
    return [path.name for path in files], sorted(definitions)


def inventory(args, scratch):
    env = os.environ.copy()
    for key in ("WARP_FLOAT", "WARP_IMPORT_ROOTS"):
        env.pop(key, None)
    env.update(WARP_CHECKED="1", WARP_ORDERED="0")
    report = scratch / "inventory.json"
    command = [args.importer, "inventory", args.core, report]
    if args.build:
        command.extend(["--build", args.build])
    process = subprocess.run(command, env=env, check=False)
    if not report.exists():
        raise RuntimeError(f"inventory failed before producing a report (exit {process.returncode})")
    if args.evidence:
        measured = scratch / "measured.json"
        subprocess.run([args.importer, "evidence", report, measured, *args.evidence], env=env, check=True)
        report = measured
    return json.loads(report.read_text()), process.returncode


def translation_path(item):
    if not item["status"]["translated"]:
        return "unsupported"
    if item.get("single_invocation"):
        return "single_invocation"
    if item["execution_mode"] == "standard":
        return "standard_parallel"
    return item["execution_mode"]


def matrix(files, expected, inv):
    indexed = {}
    for item in inv["definitions"]:
        if "status" not in item or item["file"] not in files:
            continue
        key = item["file"], item["line"], item["name"]
        if key in indexed:
            raise ValueError(f"duplicate inventory entry {key}")
        indexed[key] = item
    issues = inv["issues"].copy()
    rows = []
    for file, line, name in expected:
        item = indexed.pop((file, line, name), None)
        if item is None:
            issues.append(f"missing inventory entry {file}:{line} {name}")
            item = {"status": {"discovered": False, "parsed": None, "translated": False}}
        status = item["status"]
        # Translation requires parameter resolution. Other failures may precede
        # or follow type resolution, so leave that stage unknown in those cases.
        resolved = True if status["translated"] else None
        if "use explicit wp.float64" in (status.get("diagnostic") or ""):
            resolved = False
        # Inventory uses cargo check for Vulkan. Only a successful Vulkan
        # launch can additionally establish compilation of a device shader.
        shader = status.get("shader_created")
        completed = [run for run in status.get("runs") or []
                     if run.get("completed") is True and run.get("launches", 0) > 0
                     and run.get("outcome") != "skipped"]
        vulkan = [run for run in completed if run.get("backend") == "vulkan"]
        rows.append({
            "file": file,
            "line": line,
            "name": name,
            "translation_path": translation_path(item),
            "translation_id": item.get("translation_id"),
            "type_resolution": resolved,
            "vulkan_compiled": True if shader else None,
            "host_api_compatible": None,
            "application_completed": None,
            "record_overloads": item.get("record_overloads", []),
            "specializations": item.get("specializations", {}),
            **status,
            "cpu_executed": any(run.get("backend") == "cpu" for run in completed) or None,
            "software_vulkan_executed": any(run.get("software") is True for run in vulkan) or None,
            "physical_vulkan_executed": any(run.get("software") is False for run in vulkan) or None,
        })
    for key in indexed:
        issues.append(f"unexpected inventory entry {key}")
    paths = collections.Counter(row["translation_path"] for row in rows)
    return {
        "warp": "1.17.0",
        "warp_commit": SOURCE_COMMIT,
        "engine_commit": inv["engine_commit"],
        "files": files,
        "allow_checked": inv["allow_checked"],
        "allow_ordered": inv["allow_ordered"],
        "denominator": len(rows),
        "translations": dict(paths),
        "issues": issues,
        "kernels": rows,
    }



def verify_launch(row, trace, engine, device, stats):
    """Require one isolated completed launch for the exact inventory entry."""
    if len(engine) != 40 or any(c not in "0123456789abcdef" for c in engine):
        raise ValueError("unversioned or dirty engine")
    software = device == 'vulkan-software'
    backend = 'vulkan' if software or device == 'arc' else device.split(':')[0]
    expected = dict(schema=3, engine_commit=engine, source_commit=SOURCE_COMMIT,
                    device=device, backend=backend, software=software, outcome='completed',
                    module='core.'+Path(row['file']).stem, name=row['name'],
                    translation_id=row['translation_id'], skipped_launches=0, launches=1,
                    specialization='fixed', precision=row['specializations']['fixed']['precision'],
                    execution_mode='checked_parallel' if row['translation_path']=='checked_parallel' else 'standard')
    if not row['translation_id'] or not trace.get('adapter') or trace.get('completed') is not True:
        raise ValueError("incomplete launch identity")
    for key, value in expected.items():
        if trace.get(key) != value or type(trace.get(key)) is not type(value):
            raise ValueError(f"unexpected {key}: {trace.get(key)!r}, expected {value!r}")
    if trace.get('cpu_reference_sums') or trace.get('retry_from'):
        raise ValueError("unexpected fallback")
    path = trace['execution_path']
    if backend == 'cpu':
        if path not in {'compiled_cpu', 'compiled_cpu_striped_dots', 'compiled_cpu_sparse',
                        'compiled_cpu_stencil', 'compiled_cpu_rows', 'compiled_cpu_range',
                        'checked_cpu_blocks', 'checked_cpu_interpreter'}:
            raise ValueError("expected CPU path")
    elif (path not in {'compiled_device', 'compiled_device_queue', 'compiled_device_structured',
                       'compiled_device_stencil', 'checked_device_queue_interpreter', 'checked_device_interpreter'} or
          stats.get('dispatches', 0) <= 0 or not trace.get('driver')):
        raise ValueError("missing device dispatch evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path, help="Warp 1.17.0 warp/examples/core directory")
    parser.add_argument("output", type=Path, help="new JSON path")
    parser.add_argument("--importer", type=Path, default=Path("target/debug/warp-import"))
    parser.add_argument("--build", choices=("cpu", "vulkan", "both"))
    parser.add_argument("--evidence", nargs="+", type=Path, help="schema 3 comparison reports")
    parser.add_argument("--strict", action="store_true", help="also fail for unsupported definitions")
    args = parser.parse_args()
    files, expected = reference(args.core)
    with tempfile.TemporaryDirectory() as scratch:
        inv, result = inventory(args, Path(scratch))
    report = matrix(files, expected, inv)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(report["translations"])
    if result or report["issues"] or (args.strict and "unsupported" in report["translations"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
