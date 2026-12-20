# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run with no Warp installation and a CPU or GPU build of darcywarp-rust."""

import os

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.solvers.surface_contact_2d import solve_surface_contact_2d
from DARCY_WARP_PACKAGE.solvers.transient_config import production_secant_sy_settings
from DARCY_WARP_PACKAGE.solvers.transient_interval import (
    solve_picard_transient_interval,
)

native = pytest.importorskip("darcywarp_rust")
if not hasattr(native, "Native2D"):
    pytest.skip("rebuild the native extension for 2D", allow_module_level=True)

DEVICE = os.environ.get("DW_TEST_DEVICE", "cpu")
SHAPE = (13, 17)


def model(*, shape=SHAPE, dx=1.0, **kwargs):
    return create_solver(
        dim=2, ny=shape[0], nx=shape[1], dx=dx, device=DEVICE, backend="rust-native", threads=2, **kwargs
    )


def fields(m, recharge=0.0, fixed=False, **kwargs):
    bc = np.zeros(m.shape, np.int32)
    if fixed:
        bc[:, 0] = bc[:, -1] = 1
    m.build_from_fields(10.0, recharge, np.ones(m.shape), bc, 5.0, **kwargs)
    m.enable_water_receipts()
    return m


def step(m, prev=2.0, **overrides):
    previous = np.full(m.shape, prev)
    args = {
        "formulation": "unconfined",
        "K_field": 2.0,
        "zbot_field": 0.0,
        "ztop_field": 5.0,
        "transient": True,
        "sy": 0.25,
        "dt": 1.0,
        "head_prev": previous,
        "initial_head": previous,
        "hclose": 1e-8,
    }
    args.update(overrides)
    return args


def test_native_receipt_rates_and_storage_replay():
    m = fields(model(), 0.001, True, wel_entries=[((2, 8), 0.02), ((2, 8), -0.02)])
    for args in [
        {"transient": True, "dt": 1.0, "initial_head": 5.0, "storage_coeff": np.full(SHAPE, 0.25)},
        step(m, prev=5.0, ss=0.01),
    ]:
        head, info = m.solve(**args)
        assert info["compute"]["device"] == DEVICE
        if DEVICE != "cpu":
            assert info["compute"]["batches"] > 0 and info["compute"]["systems"] > 0
        assert info["max_cell_ratio"] <= 1.0
        receipt = m.accepted_water_receipt(head=head, info=info)
        assert np.abs(receipt.cell_residual_rate).max() < 1.0e-8
        assert receipt.source_components["wel"].injection_rate[2, 8] == 0.02
        assert receipt.source_components["wel"].extraction_rate[2, 8] == 0.02
        m.update_R_in_place(0.0)
        m.solve(**args)
        m.update_R_in_place(R_truth=0.001)
        again, _ = m.solve(**args)
        np.testing.assert_array_equal(again, head)
        np.testing.assert_array_equal(m.accepted_wel_rates(head=head, info=info), [0.02, -0.02])
        with pytest.raises(ValueError):
            m.accepted_water_receipt(head=head + 0.1, info=info)


def test_public_transient_interval_uses_the_accepted_start():
    m = fields(model(), 0.001, True)
    settings = production_secant_sy_settings()
    args = step(m, prev=5.0, ss=0.01, **settings["solve_controls"])
    args.update(
        unconfined_storage_mode_2d=settings["unconfined_storage_mode"],
        storage_reference=settings["storage_reference"],
    )
    h, i = solve_picard_transient_interval(model=m, **args)
    assert i["converged"] and np.max(h) > 5.0
    args["initial_head"] = h
    with pytest.raises(ValueError, match="head_prev"):
        solve_picard_transient_interval(model=m, **args)


@pytest.mark.parametrize(
    "cap,expected_head,rate,limited",
    [
        (None, 3.0, -1.0, False),
        (0.4, 2.4, -0.4, True),
        (0.0, 2.0, 0.0, True),
    ],
)
def test_contact_storage_and_supply_limit(cap, expected_head, rate, limited):
    # Independent closed cells have area 4 m² and Sy=0.25.
    m = fields(model(dx=2.0))
    args = step(m, solver="unconfined_semismooth_newton_kcycle")
    mask = np.ones(SHAPE, bool)
    h, i = solve_surface_contact_2d(
        model=m,
        contact_mask=mask,
        surface_head=np.full(SHAPE, 3.0),
        ponded_mask=mask if cap != 0 else ~mask,
        solve_arguments=args,
        maximum_inflow_rate_m3_per_day=None if cap is None else np.full(SHAPE, cap),
    )
    np.testing.assert_allclose(h, expected_head, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(i["contact_discharge_rate_array"], rate, atol=1e-10)
    np.testing.assert_array_equal(i["contact_supply_limited_mask"], limited)
    np.testing.assert_array_equal(args["head_prev"], 2.0)
    assert not np.any(m.bc_mask_host)
    receipt = m.accepted_water_receipt(head=h, info=i)
    assert np.abs(receipt.cell_residual_rate).max() < 1.0e-8
    assert not np.any(receipt.prescribed)
    np.testing.assert_allclose(receipt.storage_uptake_rate, -rate, atol=1.0e-8)
    np.testing.assert_allclose(receipt.source_components["contact"].injection_rate, -rate)


def test_surface_return_flow_and_opposing_well_ownership():
    m = fields(model(dx=2.0), 0.1, wel_entries=[((2, 4), 1.0), ((2, 4), -0.6)])
    mask = np.ones(SHAPE, bool)
    h, i = solve_surface_contact_2d(
        model=m,
        contact_mask=mask,
        surface_head=np.full(SHAPE, 2.0),
        ponded_mask=~mask,
        solve_arguments=step(m, prev=3.0),
    )
    expected = np.full(SHAPE, 1.4)
    expected[2, 4] += 0.4
    np.testing.assert_allclose(i["contact_discharge_rate_array"], expected)
    assert np.abs(m.accepted_water_receipt(head=h, info=i).cell_residual_rate).max() < 1.0e-12
    assert m.wel_budget()["inflow"] == 1.0
    assert m.wel_budget()["outflow"] == 0.6


def test_linear_exchange_includes_drains_river_and_ghb():
    mask = np.ones(SHAPE)
    m = fields(
        model(use_riv=True, use_drn=True, use_ghb=True),
        riv_mask=mask,
        riv_stage=3.0,
        riv_rbot=1.0,
        riv_cond=2.0,
        drn_mask=mask,
        drn_elev=1.0,
        drn_cond=0.5,
        gh_mask=mask,
        gh_width=0.5,
        gh_head=2.0,
    )
    args = step(m, prev=0.8)
    head, info = m.solve(**args)
    # 0.25*(h-0.8) = 2*(3-h) - 0.5*(h-1) + h*(2-h)
    expected = np.roots([1, 0.75, -6.7]).max()
    np.testing.assert_allclose(head, expected, rtol=0.0, atol=1.0e-7)
    q = m.accepted_riv_discharge_2d(head=head, info=info)
    np.testing.assert_allclose(q, 2.0 * (head - 3.0))
    np.testing.assert_allclose(m.accepted_drn_discharge_2d(head=head, info=info), 0.5 * (head - 1.0))
    m.update_riv_boundary_2d(mask=mask, stage=5.0, bottom=1.0, conductance=2.0)
    new_head, _ = m.solve(**args)
    assert np.all(new_head > head)
    np.testing.assert_array_equal(m.accepted_riv_discharge_2d(head=head, info=info), q)
    info["riv_discharge_rate_array"][0, 0] = 0.0
    with pytest.raises(ValueError, match="changed"):
        m.accepted_riv_discharge_2d(head=head, info=info)


@pytest.mark.parametrize("state", [{}, {"head_prev": None}])
def test_transient_contact_checks_accepted_state_before_model_access(state):
    with pytest.raises(ValueError, match="explicit accepted previous head"):
        solve_surface_contact_2d(
            model=object(),
            contact_mask=np.ones((2, 2)),
            surface_head=np.zeros((2, 2)),
            ponded_mask=np.zeros((2, 2)),
            solve_arguments={"transient": True, **state},
        )


def test_contact_rejects_boundary_and_invalid_forcing():
    m = fields(model(), fixed=True)
    mask = np.ones(SHAPE)
    args = {
        "model": m,
        "contact_mask": mask,
        "surface_head": 5.0 * mask,
        "ponded_mask": mask,
        "solve_arguments": step(m),
    }
    with pytest.raises(ValueError, match="non-prescribed"):
        solve_surface_contact_2d(**args)
    mask[:, [0, -1]] = 0
    with pytest.raises(ValueError, match="supply"):
        solve_surface_contact_2d(**args, maximum_inflow_rate_m3_per_day=-np.ones(SHAPE))
    args["solve_arguments"].pop("head_prev")
    with pytest.raises(ValueError, match="head_prev"):
        solve_surface_contact_2d(**args)
    with pytest.raises(ValueError, match="unsupported native control"):
        m.solve(**step(m), mystery=42)
    with pytest.raises(ValueError, match="binary"):
        model().build_from_fields(1.0, 0.0, 0.5 * mask, mask, 5.0)


def test_newton_sparse_contact_and_storage_match_picard_without_fallback():
    shape = (7, 9)
    rr, cc = np.indices(shape)
    mask = np.zeros(shape, bool)
    mask[3, 4] = True
    with fields(model(shape=shape), 0.001 + 0.0002 * rr, fixed=True) as m:
        m.update_bc_in_place(2.0 + 0.1 * cc)
        options = step(m, prev=2.3, ss=0.001, K_field=0.08 + cc * 0.015, dt=0.25, hclose=1e-10)
        contact = {
            "model": m,
            "contact_mask": mask,
            "surface_head": np.full(shape, 2.6),
            "ponded_mask": mask,
            "maximum_inflow_rate_m3_per_day": np.full(shape, 0.004),
        }
        expected, old = solve_surface_contact_2d(**contact, solve_arguments=options)
        options.update(
            solver="unconfined_semismooth_newton_kcycle",
            newton_fallback_to_picard=False,
            newton_fgmres_relative_tolerance=1.0e-8,
            newton_fgmres_max_iterations=100,
            newton_residual_rms_tolerance=1e-10,
        )
        solved, info = solve_surface_contact_2d(**contact, solve_arguments=options)
        assert info["profile"] == "newton-gmres" and not info["newton_fallback_used"]
        assert info["newton_iterations"] > 0 and info["krylov_iterations"] > 0
        assert info["contact_supply_limited_mask"][3, 4]
        np.testing.assert_allclose(solved, expected, atol=2e-8, rtol=0.0)
        np.testing.assert_allclose(old["storage_total_array"], info["storage_total_array"], atol=2e-8)
        receipt = m.accepted_water_receipt(head=solved, info=info)
        assert np.abs(receipt.cell_residual_rate).max() < 1e-9
        assert info["contact_discharge_rate_array"][3, 4] == -0.004
        with pytest.raises(RuntimeError, match="iteration limit"):
            m.solve(**dict(options, newton_max_iterations=1))
        retry, report = m.solve(**dict(options, newton_max_iterations=1, newton_fallback_to_picard=True))
        assert report["newton_fallback_used"] and "iteration limit" in report["newton_failure_reason"]
        np.testing.assert_allclose(
            retry,
            m.solve(**step(m, prev=2.3, ss=0.001, K_field=0.08 + cc * 0.015, dt=0.25, hclose=1.0e-10))[
                0
            ],
        )
    with pytest.raises(RuntimeError, match="closed"):
        m.solve(**options)


def test_interval_retries_publish_only_accepted_history_and_period_volumes():
    shape = (7, 9)
    m = model(shape=shape)
    bc = np.zeros(shape, np.int32)
    bc[:, [0, -1]] = 1
    m.build_from_fields(5.0, 0.01, np.ones(shape), bc, 2.0, wel_entries=[((2, 3), 0.01)])
    m.enable_water_receipts()
    options = step(
        m,
        K_field=0.4,
        sy=0.2,
        ss=0.01,
        use_device_transient_fast_path=True,
        adaptive_dt_strict_max_outer=1,
        adaptive_dt_min_fraction=0.25,
    )
    with pytest.raises(RuntimeError, match="Picard did not converge"):
        m.solve(**options, max_outer_iterations=1)
    assert not m._accepted_water_receipts
    h, info = m.solve(**options)
    assert info["adaptive_dt_substep_dts"] == (0.25,) * 4
    assert info["adaptive_dt_rejected_trials"] == 2
    assert info["period_dt"] == info["accepted_source_dt"] == info["dt"] == 1.0
    assert info["accepted_steps"] == len(info["accepted_water_receipts"]) == 4
    with pytest.raises(RuntimeError, match="No accepted water receipt"):
        m.accepted_water_receipt(head=h, info=info)
    budget = info["budget"].iloc[0].to_dict()
    assert budget == info["budget_summary"]
    assert budget["wel_in"] == 0.01
    assert budget["rcha_in"] == pytest.approx(0.49)
    assert abs(budget["total_out"] - 0.5) < 1e-7
    np.testing.assert_array_equal(m.accepted_wel_rates(head=h, info=info), [0.01])
    storage = np.zeros(shape)
    qx = np.zeros_like(info["qx_rate"])
    start = options["head_prev"]
    for receipt in info["accepted_water_receipts"]:
        np.testing.assert_array_equal(receipt.head_start, start)
        assert receipt.dt == 0.25
        storage += receipt.dt * receipt.storage_uptake_rate
        qx += receipt.dt * receipt.qx_rate
        start = receipt.head_end
    np.testing.assert_array_equal(h, start)
    np.testing.assert_allclose(info["storage_total_array"], storage)
    np.testing.assert_allclose(info["qx_rate"], qx)
    np.testing.assert_array_equal(options["initial_head"], 2.0)
    with pytest.raises(ValueError, match="adaptive"):
        m.solve(**options, adaptive_dt_shrink_factor=1.0)
    # A failed rebuild must leave all previous physical inputs intact.
    with pytest.raises(ValueError, match="negative transmissivity"):
        m.build_from_fields(-1.0, -1.0, np.ones(shape), bc, 8.0)
    np.testing.assert_array_equal(m.bc_values_host, 2.0)
    assert m.wel_budget()["inflow"] == 0.01
    m.build_from_fields(5.0, 0.0, np.ones(shape), bc, 2.0)
    np.testing.assert_allclose(m.solve(**options, return_info=False), 2.0)
    np.testing.assert_array_equal(m.accepted_wel_rates(head=h, info=info), [0.01])


def test_previous_storage_and_dry_receipt_geometry():
    m = fields(model(dx=2.0), recharge=0.025)
    args = step(
        m,
        prev=5.0,
        ztop_field=10.0,
        ss=0.01,
        sy=0.2,
        unconfined_head_tol=1e-10,
        solver="unconfined_picard_kcycle",
        unconfined_relax=1.0,
        omega_max=1.0,
    )
    for reference in ("current_picard", "previous_period"):
        h, info = m.solve(**args, storage_reference=reference)
        receipt = m.accepted_water_receipt(head=h, info=info)
        np.testing.assert_allclose(receipt.storage_uptake_rate, 0.1, atol=1e-8)
        if reference == "previous_period":
            np.testing.assert_allclose(h, 5.1, atol=1e-8, rtol=0)
            np.testing.assert_allclose(info["storage_sy_array"], 0.08, atol=1e-8)
            np.testing.assert_allclose(info["storage_ss_array"], 0.02, atol=1e-8)
        else:
            assert (h < 5.1).all()
    mask = np.ones(m.shape, np.int32)
    m.build_from_fields(1.0, 0.0, mask, mask, -1.0)
    h, info = m.solve(
        formulation="unconfined",
        initial_head=-1.0,
        K_field=1.0,
        zbot_field=0.0,
        min_saturated_thickness=0.25,
        solver="newton-gmres",
    )
    dry = m.accepted_water_receipt(head=h, info=info)
    assert dry.cell_top is None
    np.testing.assert_array_equal(dry.saturated_thickness_end, 0.0)
    np.testing.assert_array_equal(dry.hydraulic_thickness_end, 0.25)


@pytest.mark.parametrize("newton", [False, True])
def test_native_history_preserves_scheduled_sources_and_accepted_clock(newton):
    m = model(shape=(7, 9), dx=2.0)
    m.enable_water_receipts()
    controls = (
        {"experimental_max_dt": 0.25, "newton_fallback_to_picard": False}
        if newton
        else {
            "use_device_transient_fast_path": True,
            "adaptive_dt_strict_max_outer": 1,
            "adaptive_dt_min_fraction": 0.25,
            "adaptive_dt_max_growth_steps": 0,
        }
    )
    controls.update(hclose=1e-10, flow_atol=1e-9, flow_rtol=1e-9)
    bc = np.zeros(m.shape, np.int32)
    bc[:, 0] = 1
    rates = [0.005, -0.003]
    times = [1.0, 0.5]
    fields = np.stack([np.full(m.shape, r) for r in rates])
    fixed = np.stack([np.full(m.shape, h) for h in (2.04, 2.05)])
    options = {
        "initial_head": 2.0,
        "recharge_rates": None,
        "source_fields_per_period": fields,
        "wel_rates": [[((2, 3), 0.007)], [((4, 6), -0.004)]],
        "k_field": 0.4,
        "zbot_field": 0.0,
        "ztop_field": 5.0,
        "bc_mask": bc,
        "bc_values_per_period": fixed,
        "sy": 0.20,
        "ss": 0.01,
        "dt": times,
        "solver": "unconfined_semismooth_newton_kcycle" if newton else "unconfined_picard_kcycle",
        "solve_controls": controls,
        "save_diagnostics": True,
    }
    heads, info = m.solve_transient_2d_unconfined(**options)
    np.testing.assert_array_equal(heads[:, :, 0], fixed[:, :, 0])
    assert info["accepted_periods"] == info["requested_periods"] == 2
    assert info["accepted_time"] == sum(times)
    assert len(info["water_receipt_steps"]) == (6 if newton else 8)
    m.update_wel_in_place(None)
    m.update_R_in_place(0.0)
    elapsed = 0.0
    previous = np.full(m.shape, 2.0)
    for i, period in enumerate(info["period_infos"]):
        np.testing.assert_array_equal(
            m.accepted_wel_rates(head=heads[i], info=period), [0.007 if i == 0 else -0.004]
        )
        for entry in period["water_receipt_steps"]:
            assert entry["start_time"] == elapsed
            receipt = m.accepted_water_receipt(head=entry["head"], info=entry)
            np.testing.assert_array_equal(receipt.head_start, previous)
            assert receipt.dt == entry["end_time"] - elapsed
            r = receipt.source_components["recharge"]
            np.testing.assert_allclose((r.injection_rate - r.extraction_rate)[:, 1:], 4 * rates[i])
            assert np.abs(receipt.cell_residual_rate).max() < 1e-8
            previous, elapsed = receipt.head_end, entry["end_time"]
        np.testing.assert_array_equal(heads[i], previous)
        np.testing.assert_allclose(
            info["storage_terms_per_period"][i] * 4, period["storage_total_array"]
        )
    assert elapsed == sum(times)
    bad = dict(options, wel_rates=[None, [((42, 0), 1.0)]])
    with pytest.raises(ValueError):
        m.solve_transient_2d_unconfined(**bad)
    np.testing.assert_array_equal(m.R_field_host, 0.0)


def test_history_failure_cannot_publish_a_partial_period():
    m = fields(model(shape=(4, 5)))
    opts = {
        "initial_head": 4.0,
        "recharge_rates": [0.0, 0.2],
        "k_field": 1.0,
        "zbot_field": 0.0,
        "ztop_field": 10.0,
        "sy": 0.2,
        "ss": 0.1,
        "dt": 2.0,
        "solve_controls": {
            "use_device_transient_fast_path": True,
            "unconfined_max_picard_iter": 1,
            "unconfined_head_tol": 1e-12,
            "allow_unaccepted_transient_period": True,
        },
    }
    heads, info = m.solve_transient_2d_unconfined(**opts)
    assert info["accepted_periods"] == 1 and info["accepted_time"] == 2.0
    assert len(info["water_receipt_steps"]) == 1
    assert not info["last_info"]["converged"] and "water_receipt_id" not in info["last_info"]
    np.testing.assert_array_equal(heads[-1], heads[0])
    np.testing.assert_array_equal(m.R_field_host, 0.0)
    with pytest.raises(RuntimeError, match="Picard did not converge"):
        m.solve_transient_2d_unconfined(**opts, return_info=False)
    np.testing.assert_array_equal(m.R_field_host, 0.0)


def test_public_spatial_session_replays_and_restores_forcing():
    from DARCY_WARP_PACKAGE.solvers.transient_unconfined import (
        TransientUnconfinedSession,
        solve_transient_unconfined_backend,
    )

    m = fields(model(), 0.0003, fixed=True)
    old = np.full(SHAPE, 4.0)
    old[:, [0, -1]] = 5.0
    rain = np.where(m.free, 0.001, 0.0)
    options = {
        "k_field": np.full(SHAPE, 2.0),
        "zbot_field": 0.0,
        "ztop_field": 6.0,
        "sy": 0.25,
        "ss": 0.001,
        "active": m.active_host,
        "bc_mask": m.bc_mask_host,
        "bc_values": m.bc_values_host,
        "solve_controls": production_secant_sy_settings()["solve_controls"],
    }
    session = TransientUnconfinedSession(model=m, reuse_model=True, save_diagnostics=True, **options)
    for bad in [rain[:-1], rain + np.nan, rain + 0.001]:
        with pytest.raises(ValueError):
            session.advance(head_prev=old, recharge_rate_m_per_day=bad, dt=1.0)
    assert session.setup_count == 0
    steps = []

    def record(*, head, duration_days):
        steps.append((head.copy(), duration_days))
        head.fill(-1.0)

    args = {"head_prev": old, "recharge_rate_m_per_day": rain, "dt": 1.0}
    h, i = session.advance(**args, accepted_substep_callback=record)
    assert sum(dt for _, dt in steps) == pytest.approx(1.0)
    np.testing.assert_array_equal(steps[-1][0], h)
    assert session.setup_count == 1 and session.period_count == 1
    assert not i["transient_workspace_reused"]
    np.testing.assert_array_equal(i["heads_old_per_period"][0], old)
    np.testing.assert_allclose(i["storage_terms_per_period"][0], i["storage_total_array"] / m.dx**2)
    np.testing.assert_array_equal(m.R_field_host, 0.0003)

    def reject(**kwargs):
        raise RuntimeError("rejected substep")

    with pytest.raises(RuntimeError, match="rejected substep"):
        session.advance(head_prev=h, recharge_rate_m_per_day=rain * 3, dt=0.5,
                        accepted_substep_callback=reject)
    assert session.period_count == 1
    np.testing.assert_array_equal(m.R_field_host, 0.0003)
    alternate = rain.copy()
    alternate[:, 1:3] *= 3
    trial, _ = session.advance(head_prev=h, recharge_rate_m_per_day=alternate, dt=0.5)
    assert not np.array_equal(trial, h)
    replay, info = session.advance(**args)
    assert info["transient_workspace_reused"] and session.setup_count == 1
    np.testing.assert_array_equal(h, replay)
    if "water_receipt_id" in i:
        assert np.abs(m.accepted_water_receipt(head=h, info=i).cell_residual_rate).max() < 1e-6
    heads, history = solve_transient_unconfined_backend(
        model=model(), initial_head=old, recharge_rates=[0.001], dt=1., **options
    )
    np.testing.assert_allclose(heads[0], h, rtol=0, atol=1e-10)
    assert info["adaptive_dt_substep_dts"] == history["last_info"]["adaptive_dt_substep_dts"]
    session.invalidate()
    again, info = session.advance(**args)
    assert not info["transient_workspace_reused"] and session.setup_count == 2
    np.testing.assert_array_equal(h, again)
    m.update_bc_in_place(5.1)
    with pytest.raises(ValueError, match="bc_values"):
        session.advance(**args)


def test_unbuilt_spatial_session_accepts_general_heads():
    from DARCY_WARP_PACKAGE.solvers.transient_unconfined import (
        TransientUnconfinedSession,
    )

    mask = np.zeros(SHAPE, dtype=np.int32)
    mask[2, 3] = 1
    m = model(use_ghb=True)
    session = TransientUnconfinedSession(
        model=m, k_field=1.0, zbot_field=0.0, ztop_field=5.0, sy=0.2, ss=0.0,
        gh_mask=mask, gh_width=2.0, gh_head=2.1,
    )
    old = np.full(SHAPE, 2.0)
    args = {"head_prev": old, "recharge_rate_m_per_day": np.zeros(SHAPE), "dt": 1.0}
    h, info = session.advance(**args)
    assert info["ghb_rate"] > 0 and h[2, 3] > old[2, 3]
    m.build_from_fields(1.0, 0.0, np.ones(SHAPE), mask, 0.0)
    with pytest.raises(ValueError, match="grid changed"):
        session.advance(**args)
