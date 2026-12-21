# SPDX-License-Identifier: AGPL-3.0-only
"""Time upstream FloodWarp controls without changing their stepping policies."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import time

import numpy as np
import warp as wp
from host_timing import Measurement, launch_policy

RASTERS = ("localized", "broad_patch", "channel", "rain", "floodplain")
CONNECTED = ("pulse", "front", "opening", "basin_rain")


class MeasuredModel:
    """Only surround the original loop. Leave control setup and validation upstream."""

    def __init__(self, model, device, result, start):
        self.model = model
        self.device = device
        self.result = result
        self.start = start

    def __getattr__(self, name):
        return getattr(self.model, name)

    def run_device_loop(self, **options):
        engine = hasattr(wp, "device_stats")
        model, device, result = self.model, self.device, self.result
        if "warmup_limit_s" in result:
            options["duration"] = min(options["duration"], result["warmup_limit_s"])
        assert model.method_name == "fv1_hancock", model.method_name
        precision = model.numerical_precision()
        assert precision["state_storage"] == "float64"
        assert precision["face_flux"] == precision["predictor"] == "fp64"
        if result["requested_manning"] != "upstream":
            assert model.manning_precision == result["requested_manning"]
        result.update(precision=precision, manning_precision=model.manning_precision,
                      adapter=wp.get_device(model.device).name,
                      layout=model.execution_mode, integration=model.integration,
                      duration_s=options["duration"], cells=model.nx*model.ny)
        wp.synchronize_device(device)
        result["setup_s"] = time.perf_counter()-self.start
        # The upstream driver also calls this before it starts loop_seconds.
        # Load modules before measuring process CPU and scheduler delays.
        warm = time.perf_counter()
        model._load_extra_step_modules()
        wp.synchronize_device(device)
        result["module_preload_s"] = time.perf_counter()-warm
        if engine:
            before = wp.device_stats(device)
            result["profiled"] = os.getenv("WARP_HANCOCK_PROFILE") == "1"
            wp.start_kernel_trace(device, timing=result["profiled"])
        timer = Measurement()
        try:
            report = model.run_device_loop(**options)
            wp.synchronize_device(device)
            result["solve_timing"] = timer.finish(device)
            result["end_to_end_s"] = time.perf_counter()-self.start
        finally:
            if engine:
                trace = wp.stop_kernel_trace()
                result["trace"] = trace
        if engine:
            after = wp.device_stats(device)
            result["counters"] = {k: after[k]-v for k, v in before.items()
                                  if k not in ("peak_bytes", "allocated_bytes")}
            result["peak_bytes"] = after["peak_bytes"]
            result["tuning"] = launch_policy(wp, device)
            assert trace and all(t["execution_mode"] in ("standard", "checked_parallel") and
                                 t["device"] == device and t["completed"] for t in trace)
        for key, value in report.items():
            if key in ("steps", "rejected_cfl_trials", "loop_seconds", "compilation_seconds",
                       "graph_capture_seconds", "cuda_graph") or key.startswith(("local_", "pressure_")):
                result[key] = value
        for key in ("dt_min_s", "dt_max_s", "dt_rms_s", "host_state_syncs"):
            if key in report:
                result[key] = report[key]
        budget = model.cumulative_accounting()
        result["budget"] = budget
        depth = model.get_water_depth()
        assert np.isfinite(depth).all() and depth.min() >= 0.
        assert all(np.isfinite(field).all() for field in model.get_momentum())
        assert np.isfinite(list(budget.values())).all()
        assert abs(budget["residual"]) <= 1.e-9*max(1., model.initial_volume)
        assert model.time == options["duration"]
        return report


def interval(args, case, result):
    device = "cpu" if args.device == "reference" else args.device
    if case in RASTERS:
        from validation import warp_efficiency as study

        factory = study.channel

        def channel(**options):
            if args.manning != "upstream":
                options["manning_precision"] = args.manning
            solver, river = factory(**options)
            return MeasuredModel(solver, device, result, start), river

        start = time.perf_counter()
        study.channel = channel
        try:
            _, metrics = study.hydraulic(case=case, schedule=args.mode, device=device)
        finally:
            study.channel = factory
        result["checkpoint"] = metrics["checkpoint"]
    else:
        from validation import warp_default, warp_local_switching as study

        factory = study.build
        original_solver = warp_default.create_overland_solver

        def create_solver(**options):
            if args.manning != "upstream":
                options["manning_precision"] = args.manning
            return original_solver(**options)

        def build(*values, **options):
            solver, duration = factory(*values, **options)
            if "warmup_limit_s" in result:
                duration = min(duration, result["warmup_limit_s"])
            return MeasuredModel(solver, device, result, start), duration

        start = time.perf_counter()
        study.build = build
        warp_default.create_overland_solver = create_solver
        try:
            fields, stats, _, _ = study.run("rain" if case == "basin_rain" else case, args.mode, device=device)
        finally:
            study.build = factory
            warp_default.create_overland_solver = original_solver
        if "exact_depth_rmse_m" in stats:
            result["exact_depth_rmse_m"] = stats["exact_depth_rmse_m"]
        return fields


def route(entry):
    return entry["translation_id"], entry["execution_path"]


def run(args):
    assert (args.device != "reference") == hasattr(wp, "device_stats")
    wp.init()
    for case in args.cases:
        tag = f"{case}-{args.mode}-{args.manning}"
        result = dict(case=case, mode=args.mode, device=args.device,
                      requested_manning=args.manning, validated=False)
        print(tag, flush=True)
        with (args.output/f"{tag}-{args.device}.json").open("x") as stream:
            try:
                if args.warmup > 0:
                    # Disposable model with the same physical setup and scheduling.
                    # Discard every array and rebuild from the upstream factory.
                    warmup = dict(requested_manning=args.manning, warmup_limit_s=args.warmup)
                    result["warmup"] = warmup
                    interval(args, case, warmup)
                fields = interval(args, case, result)
                if args.warmup > 0 and "trace" in result:
                    warmed = {route(t) for t in warmup["trace"]}
                    result["new_routes_after_warmup"] = [
                        t["name"] for t in result["trace"] if route(t) not in warmed]

                if args.device == "reference":
                    if fields is not None:
                        with (args.output/f"{tag}.npy").open("xb") as data:
                            np.save(data, fields, allow_pickle=False)
                else:
                    reference = json.loads((args.output/f"{tag}-reference.json").read_text())
                    assert reference["validated"]
                    for key in ("case", "mode", "cells", "layout", "integration", "duration_s",
                                "requested_manning", "manning_precision", "precision",
                                "steps", "rejected_cfl_trials"):
                        assert reference[key] == result[key], key
                    for key, expected in reference.items():
                        if key.startswith(("pressure_", "local_")) and isinstance(expected, int):
                            assert result[key] == expected, (key, expected, result[key])
                    if fields is None:
                        assert result["checkpoint"] == reference["checkpoint"]
                    else:
                        control = np.load(args.output/f"{tag}.npy", allow_pickle=False)
                        assert fields.dtype == control.dtype and fields.shape == control.shape
                        result["max_errors"] = np.max(np.abs(fields-control), axis=(0, 2, 3)).tolist()
                        np.testing.assert_allclose(fields, control, rtol=2.e-13, atol=2.e-14, equal_nan=False)
                result["validated"] = True
                print(result["layout"], result["steps"], result["solve_timing"]["wall_s"], flush=True)
            finally:
                result["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("device")
    parser.add_argument("mode", choices=("default", "tiles", "global", "local"))
    parser.add_argument("cases", choices=RASTERS+CONNECTED, nargs="+")
    parser.add_argument("--warmup", type=float, default=os.getenv("WARP_HANCOCK_WARMUP", "0"))
    options = parser.parse_args()
    if not np.isfinite(options.warmup) or options.warmup < 0:
        parser.error("warm-up duration must be finite and nonnegative")
    options.manning = os.getenv("WARP_HANCOCK_MANNING", "fp64")
    if options.manning not in ("fp64", "fp32_power", "upstream"):
        parser.error("WARP_HANCOCK_MANNING must be fp64, fp32_power or upstream")
    if not re.fullmatch(r"reference|cpu|vulkan-software|vulkan:[0-9]+", options.device):
        parser.error("choose reference, cpu, vulkan-software or vulkan:N")
    if not __debug__:
        parser.error("acceptance requires assertions")
    for name in options.cases:
        if name in RASTERS and options.mode in ("global", "local") or name in CONNECTED and options.mode == "tiles":
            parser.error(f"{name} does not support {options.mode}")
    options.output.mkdir(exist_ok=True)
    run(options)
