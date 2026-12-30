# SPDX-License-Identifier: AGPL-3.0-only
"""Run one matched hydraulic case. Place FloodWarp dev on PYTHONPATH."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from floodwarp import create_overland_solver


def corridor(device, north=False, **options):
    """A standing wave between high banks, with dry land on either side."""
    y, x = np.indices((256, 512))
    wet = abs(x-256) < 8 if north else abs(y-128) < 16
    fraction = (y+.5)/256 if north else (x+.5)/512
    model = create_overland_solver(
        nx=512, ny=256, dx=2., dy=2., bed_elevation=np.where(wet, 0., 3.),
        active_mask=np.ones_like(wet), manning_n=.03, explicit_maximum_dt=2.,
        device=device, **options,
    )
    model.set_water_depth(depth=np.where(wet, 1.2 + .015*np.cos(np.pi*fraction), 0.))
    return model, 40. if north else 20.


def prepare(case, mode, device, execution):
    if case in ("corridor", "north"):
        options = dict(implicit_gravity=mode != "explicit", local_switching=mode == "local")
        if execution:
            options["execution_mode"] = execution
        return corridor(device, north=case == "north", **options)
    if execution:
        raise ValueError("Execution overrides are available for the two channel cases")

    from validation.warp_default import setup

    return setup(case, device=device, implicit=mode != "explicit", local_switching=mode == "local")


def run(case, mode, device, output, execution=None):
    start = perf_counter()
    model, duration = prepare(case, mode, device, execution)
    constructed = perf_counter()
    direct = device == "vulkan:0"
    try:
        info = dict(case=case, mode=mode, device=device, duration=duration, construct=constructed-start)
        if direct:
            info["worker"] = model.prepare()
            info["setup_transfer"] = model.take_transfers()
        ready = perf_counter()
        stats = model.run_device_loop(duration=duration)
        done = perf_counter()
        if direct:
            if stats["backend"] != "direct_vulkan":
                raise RuntimeError("Expected the direct Vulkan worker")
            info["loop_transfer"] = model.take_transfers()
        info["budget"] = model.cumulative_accounting()
        q = model.get_conservative_state()
        peak = model.get_max_water_depth()
        faces = model.get_cumulative_face_volumes()
        end = perf_counter()
        if direct:
            info["extraction"] = model.take_transfers()
        info.update(prepare=ready-constructed, advance=done-ready, readback=end-done,
                    total=end-start, stats=stats, throughput=duration/stats["loop_seconds"])
        if q[..., 0].min() < 0 or not np.isfinite(q).all() or stats["time_s"] != duration:
            raise RuntimeError("Incomplete or invalid accepted trajectory")
        output.with_suffix(".json").write_text(json.dumps(info, indent=2, default=str) + "\n")
        np.savez(output.with_suffix(".npz"), q=q, peak=peak, x=faces["qx"], y=faces["qy"])
        print(json.dumps(info, default=str))
    finally:
        if direct:
            model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("corridor", "north", "basin", "large", "strong", "rain", "weak",
                                         "ritter", "stoker", "thacker", "outlet"))
    parser.add_argument("mode", choices=("local", "global", "explicit"))
    parser.add_argument("device", choices=("vulkan:0", "cuda:0", "cpu"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--execution", choices=("tiles", "dense", "hybrid", "auto"))
    args = parser.parse_args()
    run(args.case, args.mode, args.device, args.output, args.execution)
