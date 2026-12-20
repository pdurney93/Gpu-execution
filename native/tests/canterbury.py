# SPDX-License-Identifier: AGPL-3.0-only
"""Replay the original archived 100 m hydraulic solve without fitting or plotting."""
import json
from pathlib import Path
import resource
import sys
import time

from host_timing import Measurement, launch_policy


def main(label, output, boundary_policy):
    started = time.perf_counter()
    import numpy as np
    import warp as wp
    from DARCY_WARP_PACKAGE.canterbury_case_study import Canterbury_case_study as study
    from DARCY_WARP_PACKAGE.canterbury_case_study.canterbury_data_prep import (
        fitted_transmissivity_pilots, load_case_inputs,
    )

    converted = label != "reference"
    assert hasattr(wp, "device_stats") == converted
    device = label if converted else "cpu"
    wp.init()
    if converted:
        wp.start_kernel_trace(device)
    ready = time.perf_counter()
    # Match replay_archived_parameters.py and run_best_solution_and_save_outputs.
    # The numerical fit is also supplied as plain JSON in the original archive.
    archive = Path(study.__file__).parent / "results"
    best = json.loads((archive / "results_summary.json").read_text())["stage2"]
    case = load_case_inputs(grid_size=100, boundary_policy=boundary_policy)
    ny, nx = best["pilot_shape"]
    cache = study.precompute_rbf_cache(nx=case.nx, ny=case.ny, nx_p=nx, ny_p=ny,
                                       epsilon=best["rbf_epsilon"])
    field = study.get_T_field_from_pilots_cached(
        T_pilot_raw=fitted_transmissivity_pilots(best, 0.0), T_min=best["T_min"],
        T_max=best["T_max"], rbf_cache=cache)
    active = case.active == 1
    T = np.where(active, field, 0.).astype(np.float32)
    R = np.where(active, case.recharge_base * best["best_params"]["r_scale"], 0.).astype(np.float32)
    initial = case.model_top.copy()
    assert all(np.isfinite(a[active]).all() for a in (T, R, initial))
    settings = dict(max_cycles=200, nu_pre=2, nu_post=2, nu_coarse=2, omega=0.7,
                    rel_tol=5.e-6, abs_tol_min=5.e-6, max_levels=6, check_every_no=10)
    prepared = time.perf_counter()
    with study.WarpDarcySolver(nx=case.nx, ny=case.ny, dx=case.dx, device=device, use_ghb=True,
                               solver_type="pcg", aq_thickness=300.) as solver:
        wp.synchronize_device(device)
        constructed = time.perf_counter()
        solver.build_from_fields(T_field=T, R_field=R, active=case.active, bc_mask=case.bc_mask,
                                 bc_values=case.bc_values, gh_mask=case.gh_mask, gh_head=case.gh_head,
                                 gh_width=case.gh_width, gh_alpha=2.)
        solver.build_hierarchy(max_levels=settings["max_levels"], min_coarse_n=4)
        wp.synchronize_device(device)
        assembled = time.perf_counter()
        before = wp.device_stats(device) if converted else {}
        policy = launch_policy(wp, device)
        timer = Measurement()
        head, info = solver.solve_multigrid_kcycle(initial_head=initial.copy(), return_info=True, **settings)
        wp.synchronize_device(device)
        timing = timer.finish(device)
        if policy:
            adjusted = launch_policy(wp, device)["adjusted_launches"]
            policy["adjusted_launches"] = adjusted - policy["adjusted_launches"]
        after = wp.device_stats(device) if converted else {}
        trace = wp.stop_kernel_trace() if converted else []
        budget = study.compute_mass_balance_budget(
            T_field=T, R_field=R, head=head, active=case.active, bc_mask=case.bc_mask,
            bc_values=case.bc_values, dx=case.dx, gh_mask=solver.gh_mask_host,
            gh_head=solver.gh_head_host, ghb_factor=solver.ghb_factor_host,
        ).iloc[0].drop("case").astype(float)
    seconds = dict(imports=ready-started, inputs_and_interpolation=prepared-ready,
                   construction=constructed-prepared, assembly_and_upload=assembled-constructed,
                   solve_and_sync=timing["wall_s"], end_to_end=time.perf_counter()-started)
    scenario = "canterbury-100m-" + boundary_policy
    values = head[active]
    cycles = int(info["n_cycles_used"])
    residual = float(info["r_rms_end"])
    counts = {k: after[k]-v for k, v in before.items() if k not in ("peak_bytes", "allocated_bytes")}
    metrics = {"head_unit": "m", "max_head_error_m": 1.e-7}
    report = dict(scenario=scenario, level="model", validated=False, device=device,
                  scope="DarcyWarp archived Canterbury K-cycle, active heads and boundary budget",
                  active_cells=int(active.sum()), shape=list(active.shape), precision=str(head.dtype),
                  settings=settings, trace=trace, counters=counts, initial=before, final=after,
                  seconds=seconds, solve_timing=timing, tuning=policy, metrics=metrics, residual=residual,
                  iterations=cycles, budget=budget.to_dict(),
                  process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    oracle = output / (scenario + ".npz")
    try:
        assert info["converged"] and values.size and np.isfinite(values).all()
        assert np.isfinite(residual) and np.isfinite(budget.to_numpy()).all()
        if not converted:
            with oracle.open("xb") as stream:
                np.savez(stream, initial=initial, head=values, budget=budget.to_numpy(),
                         labels=np.array(budget.index, dtype=str), cycles=cycles, residual=residual)
        else:
            assert trace and all(row["launches"] > 0 and row["execution_mode"] in
                                 ("standard", "checked_parallel") for row in trace)
            with np.load(oracle) as expected:
                np.testing.assert_array_equal(initial, expected["initial"])
                np.testing.assert_array_equal(budget.index, expected["labels"])
                ref = expected["head"]
                assert ref.dtype == values.dtype and ref.shape == values.shape and np.isfinite(ref).all()
                metrics["head"] = float(np.max(np.abs(values-ref)))
                metrics["budget"] = float(np.max(np.abs(budget.to_numpy()-expected["budget"])))
                metrics["residual"] = float(abs(residual-expected["residual"]))
                assert metrics["head"] <= metrics["max_head_error_m"]
                assert cycles == int(expected["cycles"])
                np.testing.assert_allclose(residual, expected["residual"], rtol=1.e-12, atol=1.e-10, equal_nan=False)
                np.testing.assert_allclose(budget.to_numpy(), expected["budget"], rtol=1.e-12,
                                           atol=1.e-10, equal_nan=False)
        report["validated"] = True
    finally:
        with (output / f"{scenario}-{label}.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False, sort_keys=True)
    print(label, cycles, "cycles", metrics, "discrepancy (%)", budget["percent_discrepancy"])


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
