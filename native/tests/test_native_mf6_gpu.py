# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional live MODFLOW 6.6.2 reference for the Warp-free solver."""

import os

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver

native = pytest.importorskip("darcywarp_rust")
if not hasattr(native, "NativeCompute"):
    pytest.skip("build the native Rust extension", allow_module_level=True)

SHAPE = (9, 13)
DX = 20.0
DT = (0.75, 1.25)
WELLS = [((3, 4), -2.0), ((3, 4), 0.25), ((4, 9), 0.4)]
R, C = np.indices(SHAPE)
FIXED = (C == 0) | (C == SHAPE[1] - 1)
RAIN = np.where(FIXED, 0.0, 0.0003 + 0.00005 * R)
HEAD = np.full(SHAPE, 4.0)


@pytest.fixture(scope="module")
def reference(pinned_mf6, tmp_path_factory):
    import flopy

    folder = tmp_path_factory.mktemp("native_mf6")
    sim = flopy.mf6.MFSimulation(
        sim_name="native", sim_ws=folder, exe_name=str(pinned_mf6), verbosity_level=0
    )
    sim.simulation_data.float_precision = 17
    sim.simulation_data.float_characters = 25
    flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=2, perioddata=[(dt, 1, 1.0) for dt in DT])
    flopy.mf6.ModflowIms(
        sim,
        complexity="COMPLEX",
        linear_acceleration="BICGSTAB",
        outer_maximum=200,
        inner_maximum=200,
        outer_dvclose=1e-12,
        inner_dvclose=1e-12,
        rcloserecord=[1e-12, "STRICT"],
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="native", save_flows=True)
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=1, nrow=SHAPE[0], ncol=SHAPE[1], delr=DX, delc=DX, top=10.0, botm=0.0
    )
    flopy.mf6.ModflowGwfic(gwf, strt=4.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=5.0)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=1, ss=0.0, sy=0.2, transient={0: True}, save_flows=True)
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[((0, *p), 4.0) for p in zip(*np.where(FIXED), strict=True)]
    )
    flopy.mf6.ModflowGwfrch(
        gwf,
        stress_period_data={
            i: [((0, *p), (i + 1) * RAIN[p]) for p in zip(*np.where(~FIXED), strict=True)]
            for i in range(len(DT))
        },
    )
    flopy.mf6.ModflowGwfwel(
        gwf,
        stress_period_data={
            i: [((0, *p), (-1) ** i * rate) for p, rate in WELLS] for i in range(len(DT))
        },
    )
    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord="native.hds",
        budget_filerecord="native.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    sim.write_simulation(silent=True)
    ok, log = sim.run_simulation(silent=True, report=True)
    assert ok and any("Normal termination" in x for x in log), log[-15:]
    with flopy.utils.HeadFile(folder / "native.hds", precision="double") as heads:
        np.testing.assert_allclose(heads.get_times(), np.cumsum(DT))
        expected = heads.get_alldata()[:, 0]
    with flopy.utils.CellBudgetFile(folder / "native.cbc", precision="double") as budget:
        np.testing.assert_allclose(budget.get_times(), np.cumsum(DT))
        rates = {key: budget.get_data(text=key) for key in ("CHD", "WEL", "RCH", "STO-SY")}
    return expected, rates


@pytest.mark.parametrize("solver", ["unconfined_picard_kcycle", "unconfined_semismooth_newton_kcycle"])
def test_two_period_native_balance_against_mf6(reference, solver):
    """Exercise actual device work and verify head, storage and boundary exchange at both endpoints."""
    expected, rates = reference
    device = os.getenv("DW_TEST_DEVICE", "cpu")
    with create_solver(
        dim=2, nx=SHAPE[1], ny=SHAPE[0], dx=DX, device=device, backend="rust-native"
    ) as model:
        model.build_from_fields(5.0 * HEAD, RAIN, np.ones(SHAPE), FIXED, HEAD, wel_entries=WELLS)
        model.enable_water_receipts()
        previous = HEAD.copy()
        for i, dt in enumerate(DT):
            model.update_R_in_place((i + 1) * RAIN)
            model.update_wel_in_place([(cell, (-1) ** i * q) for cell, q in WELLS])
            options = {"newton_fallback_to_picard": False} if "newton" in solver else {}
            head, info = model.solve(
                formulation="unconfined",
                solver=solver,
                K_field=5.0,
                zbot_field=0.0,
                ztop_field=10.0,
                initial_head=previous,
                head_prev=previous,
                sy=0.2,
                ss=0.0,
                dt=dt,
                transient=True,
                hclose=1e-10,
                **options,
            )
            assert info["converged"] and info["compute"]["device"] == device
            if device != "cpu":
                assert info["compute"]["batches"] > 0
            receipt = model.accepted_water_receipt(head=head, info=info)
            np.testing.assert_allclose(head, expected[i], rtol=0, atol=1e-8)
            np.testing.assert_allclose(
                receipt.storage_uptake_rate, -rates["STO-SY"][i][0], rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                info["chd_rate_array"][FIXED], rates["CHD"][i]["q"], rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                model.accepted_wel_rates(head=head, info=info), rates["WEL"][i]["q"], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                info["budget_summary"]["rcha_in"], rates["RCH"][i]["q"].sum(), rtol=0, atol=1e-12
            )
            previous = head
