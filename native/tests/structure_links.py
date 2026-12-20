# SPDX-License-Identifier: AGPL-3.0-only
"""Original dense Hancock shared-donor and checkpoint control."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import test_hancock_structures as suite
import warp as wp

from host_timing import Measurement


def snapshot(model, prefix, fields):
    state = model.solver.capture_state()["arrays"]
    for name, value in state.items():
        fields[prefix + name] = np.asarray(value).copy()
    budget = model.solver.cumulative_accounting()
    fields[prefix + "water"] = np.array([budget[key] for key in sorted(budget)])
    assert abs(budget["residual"]) < 1.e-12
    assert (model.solver.get_water_depth() >= 0.).all()
    assert all(np.isfinite(field).all() for field in fields.values())
    return budget


def measure(model, device, end, runs):
    wp.synchronize_device(device)
    before = int(model.solver.steps)
    duration = end - float(model.solver.time)
    timer = Measurement()
    stats = suite.advance(model=model, end_time=end)
    wp.synchronize_device(device)
    timing = timer.finish(device)
    runs.append(dict(layout="dense", duration_s=duration, end_s=end, solve_timing=timing,
                     rejected=int(stats["rejected_cfl_trials"]), steps=int(model.solver.steps)-before))
    return stats


def main(device, label):
    # Use the original project fixtures for the dense leg of
    # test_structure_retry_shared_donor_and_restart. Tile compaction
    # is an independent capability and is not exercised here.
    wp.init()
    converted = label != "reference"
    assert hasattr(wp, "device_stats") == converted
    scenario = "hancock-structures"
    case = scenario + "-" + label
    links = [
        suite.link(kind="box", inlet_invert_m=0.4, width_m=80.0, height_m=5.0),
        suite.link(kind="sharp_crested", end=159, crest_elevation_m=0.8, crest_length_m=80.0),
    ]
    options = dict(links=links, mode="dense", device=device, cap=3., rain=1.e-6)
    directory = Path(case)
    directory.mkdir()
    checkpoint = directory / "links.npz"
    if converted:
        wp.start_kernel_trace(device)
        before = wp.device_stats(device)
    start = time.perf_counter()
    model = suite.model(**options)
    wp.synchronize_device(device)
    ready = time.perf_counter()
    fields, runs = {}, []
    try:
        stats = measure(model, device, 3., runs)
        assert stats["rejected_cfl_trials"] > 0
        ledger = model.solver.get_structure_diagnostics()
        assert all(link["forward_volume_m3"] > 0. for link in ledger)
        assert ledger[0]["limited_steps"] > 0
        assert model.solver.get_water_depth()[0, 0] >= .4
        snapshot(model, "initial_", fields)
        suite.save_checkpoint(model=model, path=checkpoint)
        restarted = suite.model(**options)
        suite.load_checkpoint(model=restarted, path=checkpoint)
        measure(model, device, 4., runs)
        measure(restarted, device, 4., runs)
        budget = snapshot(model, "final_", fields)
        resumed = {}
        snapshot(restarted, "final_", resumed)
        for key, value in resumed.items():
            np.testing.assert_array_equal(value, fields[key], err_msg=key)
        # A partially full circular link also exercises acos and friction.
        pipe = suite.link(kind="circular", length_m=5., manning_n=.018)
        circular = suite.model(links=[pipe], mode="dense", device=device, a=.3, b=.05)
        measure(circular, device, .02, runs)
        snapshot(circular, "circular_", fields)
        assert circular.solver.get_structure_diagnostics()[0]["forward_volume_m3"] > 0.
    finally:
        trace = wp.stop_kernel_trace() if converted else []
    errors = {}
    report = dict(device=device, scenario=scenario, level="model", trace=trace,
                  scope="Dense Hancock retry, shared donor, link ledger, checkpoint and partially full pipe",
                  construction_and_upload_s=ready-start, end_to_end_s=time.perf_counter()-start,
                  runs=runs, water=budget, validated=False, max_errors=errors)
    try:
        oracle = Path(scenario + ".npz")
        if converted:
            after = wp.device_stats(device)
            report["counters"] = {k: after[k]-v for k, v in before.items()
                                  if k not in ("allocated_bytes", "peak_bytes")}
            assert trace and all(row["launches"] > 0 and row["execution_mode"] in
                                 ("standard", "checked_parallel") for row in trace)
            assert any(row["name"] == "request_links" for row in trace)
        fields["schedule"] = np.array([[item["steps"], item["rejected"]] for item in runs])
        if not converted:
            with oracle.open("xb") as stream:
                np.savez(stream, **fields)
        else:
            with np.load(oracle) as expected:
                assert set(expected.files) == set(fields)
                for key, value in fields.items():
                    ref = expected[key]
                    assert ref.shape == value.shape and ref.dtype == value.dtype
                    assert np.isfinite(ref).all()
                    if ref.dtype.kind in "biu":
                        np.testing.assert_array_equal(value, ref, err_msg=key)
                    else:
                        errors[key] = float(np.max(np.abs(value-ref), initial=0.))
                        np.testing.assert_allclose(value, ref, rtol=2.e-13, atol=2.e-14,
                                                   equal_nan=False, err_msg=key)
        report["validated"] = True
    finally:
        with Path(case+".json").open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
    print(case, len(fields), "arrays", max(errors.values(), default=0.), "residual", budget["residual"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
