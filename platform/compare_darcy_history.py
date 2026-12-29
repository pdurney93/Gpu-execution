# SPDX-License-Identifier: AGPL-3.0-only
"""Check two DarcyWarp head histories and summarize the application reports.

Run after the two sequential application calls. Summary clock intervals can
overlap. Compare elapsed wall clocks directly. Never add the listed fields.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def report(folder):

    path = folder / "darcywarp_report.json"
    data = json.loads(path.read_bytes())
    rows = data.pop("steps")
    if len(rows) != data["accepted_steps"] or not rows or data.get("recovered_step_count"):
        raise ValueError("expected a complete uninterrupted run")
    for row in rows:
        if not (row["converged"] and row["independent_audit_performed"] and row["physical_acceptance"]["accepted"]):
            raise ArithmeticError("missing independent acceptance")
    keys = ("numerical_setup_seconds", "solve_seconds", "solution_retrieval_seconds",
            "independent_acceptance_seconds", "production_acceptance_seconds", "outer_iterations",
            "krylov_iterations", "sparse_recovery_solves", "stalled_linear_solves",
            "saturated_preconditioner_retries", "diagonal_preconditioner_retries")
    totals = {k: sum(r.get(k) or 0 for r in rows) for k in keys}
    totals.update({k: data.get(k) for k in ("setup_id", "shape", "device", "backend", "precision_profile",
                   "model_construction_seconds", "import_seconds", "head_output_seconds",
                   "accepted_steps", "run_seconds", "resident_history", "head_output_interval")})
    totals["max_relative_imbalance"] = max(r["physical_acceptance"]["relative_cell_imbalance"] for r in rows)
    totals["max_head_rms"] = max(r["physical_acceptance"]["head_residual_rms"] for r in rows)
    totals["max_plan_bytes"] = max(r.get("peak_device_bytes", 0) for r in rows) or None
    thresholds = [r["physical_acceptance"]["final_acceptance_thresholds"] for r in rows]
    totals["thresholds"] = thresholds[0]
    flow = np.array([[r["physical_acceptance"].get(k, 0.) for k in
                     ("sfr_inflow", "sfr_outflow", "ghb_inflow", "ghb_outflow", "storage_accumulation_m3_day",
                      "drn_outflow", "riv_inflow", "riv_outflow")] for r in rows])
    return totals, thresholds, flow


def compare(cuda, vulkan):
    from DARCY_WARP_PACKAGE.mf6_checkpoint import HeadRecords
    a, ta, fa = report(cuda)
    b, tb, fb = report(vulkan)
    if a["device"] != "cuda:0" or b["backend"] != "direct_vulkan":
        raise ValueError("expected Warp CUDA and direct Vulkan reports")
    for key in ("shape", "setup_id", "accepted_steps", "head_output_interval"):
        if a[key] != b[key] or a[key] is None:
            raise ValueError(f"different {key}")
    if ta != tb:
        raise ValueError("different physical thresholds")
    with (cuda/"darcywarp.hds").open("rb") as left, (vulkan/"darcywarp.hds").open("rb") as right:
        x = HeadRecords(stream=left, shape=a["shape"])
        y = HeadRecords(stream=right, shape=a["shape"])
        if x.times != y.times or len(x.times) != a["accepted_steps"]:
            raise ValueError("expected identical output at every step")
        total = peak = count = 0
        for t in x.times:
            h, g = x.read(step=t), y.read(step=t)
            if not np.isfinite(h).all() or not np.isfinite(g).all():
                raise ArithmeticError("invalid saved head")
            valid = abs(h) < 1.e20
            if not np.array_equal(valid, abs(g) < 1.e20):
                raise ValueError("different inactive masks")
            delta = h[valid] - g[valid]
            peak = max(peak, float(np.max(np.abs(delta))))
            total += float(np.sum(delta**2))
            count += delta.size
    return dict(cuda=a, vulkan=b, max_head_difference_m=peak, rms_active_m=np.sqrt(total/count),
                max_package_difference=float(np.max(np.abs(fa-fb))),
                solve_ratio_cuda_over_vulkan=a["solve_seconds"]/b["solve_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuda", type=Path)
    parser.add_argument("vulkan", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.cuda, args.vulkan), indent=2))
