# SPDX-License-Identifier: AGPL-3.0-only
"""Rank warm portable launches from the application benchmarks' --profile output."""
import argparse
from collections import Counter
import json
from operator import itemgetter
from pathlib import Path


def summarise(sample):
    """Account for measured work once. Never allocate a graph's time to its members."""
    counters = sample.get("solve_counters", sample.get("counters"))
    profile = sample["profile"]
    totals = Counter()
    rows = []
    for name, fields in profile.items():
        counts = Counter(fields)
        memory = name.startswith("@")
        if not memory:
            totals["logical"] += counts["calls"]
            totals["interpreted"] += counts["path_interpreted"]
            if counts["path_interpreted"] == counts["calls"]:
                totals["interpreted_launch_host_ns"] += counts["host_ns"]
            if not counts["path_interpreted"] and not counts["path_skipped"]:
                totals["fully_compiled_kernels"] += 1
            totals["kernel_grids"] += 1
            totals["skipped"] += counts["path_skipped"]
            totals["sequence"] += counts["path_sequence"]
            totals["direct"] += (counts["path_sequence"] + counts["replay_hits"]
                                 + counts["direct_ordered_partial"] + counts["direct_certified"]
                                 + counts["direct_static_map"])
            totals["predicated_slots"] += counts["sequence_gated"]
        for key in ("dispatches", "synchronizations", "d2h_count", "d2d_count", "host_ns",
                    "staging_dispatches", "publication_dispatches", "validation_init_dispatches",
                    "numerical_dispatches", "interpreter_dispatches", "interpreter_host_ns",
                    "reduction_dispatches", "completion_host_ns", "completion_readbacks",
                    "sequence_dispatches", "sequence_fused", "binding_dispatches", "deferred_report"):
            totals[key] += counts[key]
        rows.append(dict(kernel=name, per_launch=counts["dispatches"] / counts["calls"],
                         **{"dispatches": 0, **fields}))
    accounted = ("dispatches", "synchronizations", "d2h_count", "d2d_count")
    outside = {key: counters[key] - totals[key] for key in accounted if key in counters}
    if any(value < 0 for value in outside.values()):
        raise ValueError(f"double counted kernel work {outside}")
    effective = totals["logical"] - totals["skipped"]
    iterations = sample.get("steps") or sample.get("iterations")
    if "history" in sample:
        iterations = sum(step["iterations"] for step in sample["history"])
    ratios = dict(compiled_kernel_fraction=totals["fully_compiled_kernels"] / totals["kernel_grids"]
                  if totals["kernel_grids"] else None,
                  compiled_fraction=1 - totals["interpreted"] / effective if effective else None,
                  direct_fraction=totals["direct"] / effective if effective else None,
                  workflow_dispatches_per_launch=counters["dispatches"] / effective if effective else None,
                  d2h_per_iteration=counters["d2h_count"] / iterations if iterations else None)
    return dict(mode=sample["mode"], round=sample["round"], totals=totals, ratios=ratios,
                outside=outside, device=counters, kernels=sorted(rows, key=itemgetter("dispatches"), reverse=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--mode", help="select a Vulkan worker")
    parser.add_argument("--kind", help="select a Darcy model lifetime")
    parser.add_argument("--round", type=int, help="default to the last matching warm solve")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    trials = json.loads(args.report.read_text())["samples"]
    matches = [row for row in trials if row.get("profile")
               and (not args.mode or row["mode"] == args.mode)
               and (not args.kind or row.get("kind") == args.kind)
               and (args.round is None or row["round"] == args.round)]
    if not matches:
        parser.error("no matching sample, run the application benchmark with --profile")
    result = summarise(matches[-1])
    if args.out:
        with args.out.open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
    for key in ("totals", "outside", "ratios"):
        print(key, dict(result[key]))
    print("calls dispatches ratio  D2H   host_ms  kernel and barriers to compilation or replay")
    for row in result["kernels"]:
        reasons = [k for k, value in row.items() if value and k.startswith(("compiler_", "replay_", "contract_", "transaction_"))]
        print(f"{row['calls']:5} {row['dispatches']:10} {row['per_launch']:5.1f} "
              f"{row.get('d2h_count', 0):4} {row.get('host_ns', 0)/1.e6:9.3f} "
              f"{row['kernel']} {' '.join(reasons)}")


if __name__ == "__main__":
    main()
