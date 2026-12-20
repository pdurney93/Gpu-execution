# SPDX-License-Identifier: AGPL-3.0-only
"""Execute the upstream RichardsWarp checkpoint, BDF2 and column accuracy tests."""
from pathlib import Path
import resource
import sys

import numpy as np
import warp as wp
from tests.fv3d import test_nmpfa_bdf2 as bdf
from tests.fv3d import test_nmpfa_session as be

from column_fields import verify_columns
from host_timing import Measurement


def observe(device, suite, test):
    system = suite.WarpNmpfaSystem
    make = suite.make_session
    sessions = []
    reports = []
    runs = []

    def select_device(**options):
        options["device"] = device
        return system(**options)

    def create(**options):
        session = make(**options)
        sessions.append(session)
        advance = session.advance

        def measured(**kwargs):
            wp.synchronize_device(device)
            timer = Measurement()
            result = advance(**kwargs)
            wp.synchronize_device(device)
            timing = timer.finish(device)
            reports.append(result)
            runs.append(dict(solve_timing=timing, duration_s=result["accepted_duration_s"],
                             steps=len(result["dts_days"]), be_steps=result["accepted_be_steps"],
                             bdf2_steps=result["accepted_bdf2_steps"],
                             balance_m3=result["independent_request_water_budget_m3"]))
            return result

        session.advance = measured
        return session

    suite.WarpNmpfaSystem = select_device
    suite.make_session = create
    try:
        if test is bdf.test_failure_after_internal_acceptance_restores_temporal_state_and_replays:
            test(device=device)
        else:
            test()
    finally:
        suite.make_session = make
        suite.WarpNmpfaSystem = system
    assert sessions
    if not reports:
        assert test is be.test_rejected_load_leaves_every_evaluated_array_and_flag_unchanged
    fields = {}
    for i, session in enumerate(sessions):
        for key, array in be.snapshot(session=session).items():
            fields[f"state.{i}.{key}"] = array
        if suite is bdf:
            arrays, previous = bdf.temporal_snapshot(session=session)
            fields[f"schedule.{i}.previous"] = np.asarray(previous)
            for key, value in arrays.items():
                fields[f"history.{i}.{key}"] = np.asarray(value)
    for i, result in enumerate(reports):
        for key, value in be.work_counts(report=result).items():
            fields[f"schedule.{i}.work.{key}"] = np.asarray(value)
        for key in ("accepted_duration_s", "dts_days", "accepted_bdf2_steps", "accepted_be_steps"):
            fields[f"schedule.{i}.{key}"] = np.asarray(result[key])
        for key in ("current", "history", "flux", "carry", "startup"):
            fields[f"schedule.{i}.weights.{key}"] = np.asarray(
                [row[key] for row in result["temporal_weights"]])
        for key in ("boundary_water_m3", "contact_water_m3", "source_water_m3",
                    "storage_change_m3", "independent_request_water_budget_m3"):
            fields[f"water.{i}.{key}"] = np.asarray(result[key])
    return fields, runs


def main(label, output):
    device = "cpu" if label == "reference" else label
    converted = label != "reference"
    assert hasattr(wp, "device_stats") == converted
    wp.init()
    for name, suite, test in (
        ("be-mixed", be, be.test_exact_endpoint_independent_storage_and_deterministic_replay),
        ("be-forcing", be, be.test_public_checkpoint_restores_mutable_forcing_and_compensated_exchange_ledgers),
        ("be-promotion", be, be.test_promoted_checkpoint_restores_effective_precision_policy_and_replays_work),
        ("be-surface", be, be.test_deferred_surface_replay_invalidates_jacobian_and_rolls_back_failure),
        ("be-rejected-load", be, be.test_rejected_load_leaves_every_evaluated_array_and_flag_unchanged),
        ("bdf2-contact", bdf, bdf.test_deferred_contact_replay_preserves_history_and_accepted_ledgers),
        ("bdf2-rollback", bdf, bdf.test_failure_after_internal_acceptance_restores_temporal_state_and_replays),
        ("bdf2-drainage", bdf, bdf.test_dirichlet_drainage_converges_second_order_without_fitted_phase),
        ("bdf2-storage", bdf, bdf.test_unsaturated_nonlinear_storage_matches_independent_inversion),
    ):
        if converted:
            wp.start_kernel_trace(device)
        timer = Measurement()
        try:
            fields, runs = observe(device, suite, test)
            wp.synchronize_device(device)
            workflow = timer.finish(device)
        finally:
            trace = wp.stop_kernel_trace() if converted else []
        report = dict(scenario="nmpfa-" + name, level="model" if runs else "sequence",
                      device=device, trace=trace,
                      scope=test.__name__, workflow_timing=workflow,
                      process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if runs:
            report["runs"] = runs
        verify_columns(output, label, fields, report)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
