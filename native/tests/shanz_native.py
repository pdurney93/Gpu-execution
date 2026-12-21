# SPDX-License-Identifier: AGPL-3.0-only
"""Run one fresh process of SHANZ's published two-storage exchange case."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import warp as wp

from host_timing import Measurement
from shanz import native_run


def fields(directory):
    with np.load(directory / "fields.npz", allow_pickle=False) as archive:
        result = {name: archive[name] for name in archive.files}
    assert all(np.isfinite(value).all() for value in result.values())
    assert np.all(result["surface_h_hu_hv"][..., 0] >= 0.)
    return result


def analytical(config, arrays):
    # Independent two-storage solution from test_native_workflow.py.
    physics = config["physics"]
    assert physics["counts"] == [3, 2, 1] and physics["bottom"] == "sealed"
    assert physics["initial_relative_head_m"] > 0. and not any(physics["rain_rates_m_s"])
    duration = physics["duration_s"]
    depth = physics["depth_m"]
    storage = physics["law"]["specific_storage"] * depth
    rate = 2. * physics["conductivities_m_day"][0] / (86400. * depth)
    stage0 = physics["initial_pond_m"]
    total = stage0 + storage * physics["initial_relative_head_m"]
    equilibrium = total / (1. + storage)
    stage = equilibrium + (stage0 - equilibrium) * np.exp(-rate * (1. + 1. / storage) * duration)
    pressure = (total - stage) / storage + .5 * depth
    surface = arrays["surface_h_hu_hv"]
    pressure_error = float(np.max(np.abs(arrays["pressure_m"] - pressure)))
    stage_error = float(np.max(np.abs(surface[..., 0] - stage)))
    assert pressure_error < 1.e-4 and stage_error < 1.e-5
    intervals = np.ceil(duration / config["coupling"]["synchronization_s"])
    limit = intervals * np.finfo(np.float64).eps * stage0 * np.sqrt(9.81 * stage0)
    np.testing.assert_allclose(surface[..., 1:], 0., rtol=0., atol=limit, equal_nan=False)
    return dict(pressure_m=pressure_error, stage_m=stage_error)


def compare(summary, arrays, directory, restart):
    control = json.loads((directory / "summary.json").read_text())
    for key in ("work", "next_interval_s", "accepted_be_steps", "accepted_bdf2_steps",
                "accepted_native_dts_s", "rejections", "native_coarse_operator",
                "resolved_surface_event_policy"):
        assert summary[key] == control[key], key
    if restart:
        for key in ("surface_accounting", "cumulative_coupled_water_defect_m3"):
            assert summary[key] == control[key], key
        assert summary["diagnostics"]["samples"] == control["diagnostics"]["samples"]
    else:
        np.testing.assert_allclose(summary["cumulative_coupled_water_defect_m3"],
                                   control["cumulative_coupled_water_defect_m3"],
                                   rtol=1.e-13, atol=1.e-14, equal_nan=False)
        account = control["surface_accounting"]
        assert account.keys() == summary["surface_accounting"].keys()
        for key, value in account.items():
            np.testing.assert_allclose(summary["surface_accounting"][key], value,
                                       rtol=1.e-13, atol=1.e-14, equal_nan=False, err_msg=key)
    reference = fields(directory)
    assert arrays.keys() == reference.keys()
    differences = {}
    for key, value in arrays.items():
        other = reference[key]
        assert value.shape == other.shape and value.dtype == other.dtype
        if restart:
            np.testing.assert_array_equal(value, other, err_msg=key)
        else:
            np.testing.assert_allclose(value, other, rtol=1.e-13, atol=1.e-14,
                                       equal_nan=False, err_msg=key)
        differences[key] = float(np.max(np.abs(value - other), initial=0.))
    return differences


def run(phase, source):
    assert phase in ("reference", "cpu", "stop", "resume")
    converted = phase != "reference"
    assert hasattr(wp, "device_stats") == converted
    case = source.read_bytes()
    config = json.loads(case)
    # SHANZ currently accepts cpu and cuda:0. Never relabel a CPU call.
    config["device"] = "cpu"
    folder = Path("split" if phase in ("stop", "resume") else phase)
    if converted:
        wp.start_kernel_trace("cpu")
    timer = Measurement()
    summary = native_run.run(configuration=config, output=folder, resume=phase == "resume",
                             stop_after_intervals=5 if phase == "stop" else None)
    timing = timer.finish("cpu")
    trace = wp.stop_kernel_trace() if converted else []
    if converted:
        assert trace and all(row["backend"] == "cpu" and row["launches"] > 0 and row["completed"]
                             and row["execution_mode"] in ("standard", "checked_parallel") for row in trace)
    assert summary["native_coarse_operator"] == "packed" and summary["failure"] is None
    assert summary["completed"] == (phase != "stop")
    independent = summary["diagnostics"]["maximum_independent_water_defect_m3"]
    defect = summary["cumulative_coupled_water_defect_m3"]
    assert np.isfinite([independent, defect]).all() and 0. <= independent < 1.e-12
    assert abs(defect) <= config["coupling"]["mass_tolerance_m3"]
    state = fields(folder)
    report = dict(case_sha256=hashlib.sha256(case).hexdigest(), phase=phase, device="cpu",
                  work=summary["work"], workflow_timing=timing, trace=trace,
                  scope="Native workflow including setup, numerical solve, audits and checkpoint I/O",
                  accepted_be_steps=summary["accepted_be_steps"], accepted_bdf2_steps=summary["accepted_bdf2_steps"],
                  coarse_operator=summary["native_coarse_operator"], independent_defect_m3=independent,
                  coupled_defect_m3=defect, surface_accounting=summary["surface_accounting"])
    if phase == "stop":
        assert summary["work"]["accepted_intervals"] == 5 and (folder / "checkpoint.npz").is_file()
    else:
        assert summary["accepted_time_s"] == config["physics"]["duration_s"]
        report["analytical_errors"] = analytical(config, state)
        if converted:
            report["warp_errors"] = compare(summary, state, Path("reference"), False)
        if phase == "resume":
            report["restart_errors"] = compare(summary, state, Path("cpu"), True)
    if converted:
        report["counters"] = wp.device_stats("cpu")
    report["validated"] = True
    with Path(f"{phase}.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
