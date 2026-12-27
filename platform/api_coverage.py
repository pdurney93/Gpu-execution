# SPDX-License-Identifier: AGPL-3.0-only
"""Check Rust inventory host calls against two isolated Warp installations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


PROBE = """
import importlib, json, sys, warp as wp
try:
    importlib.import_module('warp.optim.linear')
except ImportError:
    pass
def resolves(name):
    value = wp
    for part in name.split('.'):
        if not hasattr(value, part):
            return False
        value = getattr(value, part)
    return callable(value)
print(json.dumps({"rust": "Rust" in getattr(wp, "__implementation__", ""),
                  "version": wp.__version__, "calls": {s: resolves(s) for s in json.load(sys.stdin)}}))
"""


def probe(command, names):
    output = subprocess.check_output([*command, "-B", "-c", PROBE],
                                     text=True, input=json.dumps(sorted(names)))
    return json.loads(output.splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inventories", type=Path, nargs="+")
    args = parser.parse_args()
    projects = {}
    names = set()
    for path in args.inventories:
        inventory = json.loads(path.read_text(encoding="utf-8"))
        calls = inventory["operations"].get("host_calls", {})
        names.update(calls)
        counts = inventory["summary"]["counts"]
        if path.stem in projects:
            parser.error(f"duplicate project label {path.stem}")
        projects[path.stem] = dict(host_calls=calls, translated=counts.get("translated", 0),
                                   discovered=counts.get("discovered", 0),
                                   file_errors=inventory["summary"]["file_or_build_errors"])
    candidate = probe([sys.executable], names)
    reference = probe([args.reference_python, "-I"], names)
    if not candidate["rust"] or reference["rust"] or reference["version"] != "1.17.0":
        parser.error("use the Rust bridge and a separate warp-lang 1.17.0 interpreter")
    for project in projects.values():
        calls = project["host_calls"]
        project["missing"] = sorted(n for n in calls if reference["calls"][n] and not candidate["calls"][n])
        project["unresolved_in_reference"] = sorted(n for n in calls if not reference["calls"][n])
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(dict(projects=projects, candidate=candidate, reference=reference), output, indent=2)


if __name__ == "__main__":
    main()
