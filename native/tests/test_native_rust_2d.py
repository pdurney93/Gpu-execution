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
