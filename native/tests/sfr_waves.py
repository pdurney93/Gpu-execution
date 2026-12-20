# SPDX-License-Identifier: AGPL-3.0-only
"""Run DarcyWarp's original NWT receipts, rising water table and tabulated section."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import warp as wp
from DARCY_WARP_PACKAGE.physics import sfr2_eight_point as section

from host_timing import Measurement


def observe(device, suite):
    route = suite.route_wave_columns
    columns = section.route_wave_columns
    fields = {}
    steps = []

    def capture(**kwargs):
        state, budget = route(**kwargs)
        prefix = str(len(steps)) + "_"
        for name in ("counts", "waves", "flags", "storage"):
            fields[prefix + name] = np.array(getattr(state, name), copy=True)
        for name in ("infiltration", "storage", "storage_rate", "recharge", "residual"):
            fields[prefix + "budget_" + name] = np.array(getattr(budget, name), copy=True)
        steps.append(float(np.max(np.abs(budget.residual))))
        return state, budget

    suite.route_wave_columns = section.route_wave_columns = capture
    try:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as scratch:
            suite._check_native_sfr2_column_wave_interactions(solver_device=device, tmp_path=Path(scratch))
        suite._check_sfr2_rising_water_table_releases_stored_water(solver_device=device)
        suite._check_sfr2_tabulated_section_allocates_legacy_infiltration(solver_device=device)
        wp.synchronize_device(device)
    finally:
        suite.route_wave_columns = route
        section.route_wave_columns = columns
    return fields, steps


def main(device, label, name):
    reference = label == "reference"
    assert hasattr(wp, "device_stats") != reference
    wp.init()
    spec = importlib.util.spec_from_file_location("sfr_wave_suite", os.environ["SUITE"])
    suite = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(suite)
    if not reference:
        wp.start_kernel_trace(device)
    timer = Measurement()
    try:
        fields, residuals = observe(device, suite)
        elapsed = timer.finish(device)
    finally:
        trace = [] if reference else wp.stop_kernel_trace()
    assert fields and residuals and all(np.isfinite(a).all() for a in fields.values())
    report = dict(scenario=name, level="sequence", device=device, validated=False,
                  scope="SFR2 wave interactions, checkpoint, water table rise and eight-point section",
                  trace=trace, calls=len(residuals), fields=len(fields), end_to_end_timing=elapsed,
                  max_abs_budget_residual=max(residuals), max_error=0.)
    oracle = Path(name + ".npz")
    try:
        if reference:
            with oracle.open("xb") as stream:
                np.savez(stream, **fields)
        else:
            assert trace and all(row["launches"] > 0 and row["execution_mode"] in
                                 ("standard", "checked_parallel") for row in trace)
            with np.load(oracle) as expected:
                assert set(fields) == set(expected.files)
                for key, actual in fields.items():
                    ref = expected[key]
                    assert ref.shape == actual.shape and ref.dtype == actual.dtype and np.isfinite(ref).all()
                    if ref.dtype.kind in "iu":
                        np.testing.assert_array_equal(actual, ref, err_msg=key)
                    else:
                        error = float(np.max(np.abs(actual - ref)))
                        report["max_error"] = max(error, report["max_error"])
                        limit = 1.e-13 if key.endswith("_waves") else 1.e-14
                        np.testing.assert_allclose(actual, ref, rtol=0., atol=limit, equal_nan=False, err_msg=key)
        report["validated"] = True
    finally:
        with Path(f"{name}-{label}.json").open("x") as stream:
            json.dump(report, stream, allow_nan=False, sort_keys=True, indent=2)
    print(name, label, len(residuals), "calls", len(fields), "fields", report["max_error"])


if __name__ == "__main__":
    main(*sys.argv[1:])
