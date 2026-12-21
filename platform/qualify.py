# SPDX-License-Identifier: AGPL-3.0-only
"""Calibrate a fresh profile, reload it, and check Vulkan against Rust CPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = {"group": [128, 1, 1], "items": 1, "batch": 8}


def build(debug):
    cmd = [
        "cargo", "build", "--locked", "-p", "gpu-execution", "--features", "vulkan",
        "--bin", "gpu-execution", "--message-format=json-render-diagnostics",
    ]
    if not debug:
        cmd.append("--release")
    result = subprocess.run(cmd, cwd=ROOT, check=True,
                            stdout=subprocess.PIPE, text=True)
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event.get("executable") and event["target"]["name"] == "gpu-execution":
            return event["executable"]
    raise RuntimeError("Cargo did not report a gpu-execution executable")


def run(executable, directory, command, *args):
    env = os.environ.copy()
    env["GPU_EXECUTION_TUNING_DIR"] = str(directory / "profile")
    # One process per stage forces the benchmark to load the saved profile.
    path = directory / (command + ".json")
    with path.open("xb") as output:
        subprocess.run([executable, command, *args], env=env, check=True, stdout=output)
    return json.loads(path.read_text(encoding="utf-8"))


def verify(hardware, calibration, profile, benchmark):
    if (profile["profile"]["hardware"] != hardware or calibration["hardware"] != hardware
            or benchmark["hardware"] != hardware):
        raise RuntimeError("adapter, driver or runtime changed between stages")
    if not profile["enabled"] or profile["fixed"] is not None or profile["cache"] != "loaded":
        raise RuntimeError("expected the saved calibration profile without overrides")
    for report in (calibration, benchmark):
        if report["result"]["budget_exhausted"] or report["result"]["skipped_memory"]:
            raise RuntimeError("incomplete qualification, inspect budgets and memory limits")
    if calibration["result"]["rejected"]:
        raise RuntimeError("calibration rejected a candidate, inspect tune.json")
    expected = {"integer", "f32"}
    if hardware["fp64"]:
        expected.update(("f64", "mixed"))
    rows = benchmark["result"]["comparisons"]
    if len(rows) != len(expected) or {r["workload"]["precision"] for r in rows} != expected:
        raise RuntimeError("incomplete precision coverage")
    for row in rows:
        key = row["workload"]
        if (key["family"] != "elementwise" or key["size"] != "medium"
                or row["max_abs_error"] != 0 or row["elements"] <= 0):
            raise RuntimeError(f"unexpected workload or numerical mismatch for {key}")
        choices = [c for c in profile["profile"]["choices"] if c["workload"] == key]
        trials = [c for c in calibration["result"]["trials"] if c["workload"] == key]
        if len(choices) != 1 or len(trials) != 1 or choices[0]["strategy"] != trials[0]["strategy"]:
            raise RuntimeError(f"missing or changed saved strategy for {key}")
        for mode in ("generic", "selected"):
            sample = row[mode]
            repeats = sample["repeats"]
            dispatches = sample["finished"]["dispatches"] - sample["initial"]["dispatches"]
            adjusted = mode == "selected" and choices[0]["strategy"] != DEFAULT
            if repeats <= 0 or dispatches != repeats:
                raise RuntimeError(f"missing or extra {mode} dispatches for {key}")
            if sample["adjusted_launches"] != (repeats if adjusted else 0):
                raise RuntimeError(f"profile selection disagrees with {mode} launches for {key}")
    return sorted(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", help="vulkan:N or vulkan-software")
    parser.add_argument("output", type=Path, help="new report directory")
    build_mode = parser.add_mutually_exclusive_group()
    build_mode.add_argument("--debug", action="store_true", help="use dev profile for testing")
    build_mode.add_argument("--executable", type=Path, help="use a prebuilt gpu-execution CLI")
    parser.add_argument("--seconds", type=int, default=60, help="budget per numerical stage")
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True)
    start = time.perf_counter()
    if args.executable:
        executable = args.executable.resolve(strict=True)
        build_seconds = None
        build_profile = "provided"
    else:
        executable = build(args.debug)
        build_seconds = time.perf_counter() - start
        build_profile = "debug" if args.debug else "release"
    devices = run(executable, directory, "devices")
    matches = [d for d in devices if d["selector"] == args.device]
    if len(matches) != 1 or matches[0]["error"]:
        raise RuntimeError("expected one usable adapter, inspect devices.json")
    adapter = matches[0]
    hardware = adapter["hardware"]
    if (hardware["selector"] != args.device or hardware["software"] != (args.device == "vulkan-software")
            or hardware["software"] != adapter["software"] or hardware["fp64"] != adapter["fp64_verified"]):
        raise RuntimeError("adapter selection or FP64 probe mismatch")
    target = ["--device", args.device]
    filters = [*target, "--family", "elementwise", "--size", "medium", "--seconds", str(args.seconds)]
    calibration = run(executable, directory, "tune", *filters)
    profile = run(executable, directory, "profile", *target)
    benchmark = run(executable, directory, "benchmark", *filters)
    precisions = verify(hardware, calibration, profile, benchmark)
    summary = {
        "selector": args.device, "name": hardware["name"], "software": hardware["software"],
        "build_profile": build_profile, "cargo_build_s": build_seconds,
        "family": "elementwise", "precisions_verified": precisions,
    }
    text = json.dumps(summary, indent=2)
    (directory / "passed.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
