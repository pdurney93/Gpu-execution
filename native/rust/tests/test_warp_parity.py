# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional independent comparison against the legacy DarcyWarp CPU engine."""

import os

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver

pytest.importorskip("warp")
native = pytest.importorskip("darcywarp_rust")
if not hasattr(native, "NativeCompute"):
    pytest.skip("native compute extension required", allow_module_level=True)


def run(backend, device, reference):
    shape = (7, 9)
    row, column = np.indices(shape)
    initial = 4.75 + 0.07 * column + 0.02 * row
    conductivity = 0.5 + 0.03 * row + 0.01 * column
    river = (column == 4).astype(np.int32)
    boundary = ((column == 0) | (column == 8)).astype(np.int32)
    solver = (
        "unconfined_picard_kcycle"
        if reference == "previous_period"
        else "unconfined_semismooth_newton_kcycle"
    )
    boundaries = (
        {
            "riv_mask": river,
            "riv_stage": np.full(shape, 5.5),
            "riv_rbot": np.full(shape, 4.5),
            "riv_cond": np.full(shape, 0.4),
        }
        if reference == "current_picard"
        else {}
    )
    with create_solver(
        nx=shape[1],
        ny=shape[0],
        dx=2.0,
        device=device,
        backend=backend,
        dim=2,
        use_riv=bool(boundaries),
    ) as model:
        model.build_from_fields(
            T_field=conductivity * initial,
            R_field=0.003 + 0.001 * row,
            active=np.ones(shape, dtype=np.int32),
            bc_mask=boundary,
            bc_values=initial,
            **boundaries,
        )
        model.enable_water_receipts()
        options = (
            {"newton_fallback_to_picard": False, "newton_residual_rms_tolerance": 1.0e-10}
            if reference == "current_picard"
            else {"unconfined_head_tol": 1.0e-10, "unconfined_relax": 1.0, "omega_max": 1.0}
        )
        head, info = model.solve(
            formulation="unconfined",
            solver=solver,
            initial_head=initial,
            head_prev=initial,
            transient=True,
            dt=0.5,
            sy=0.2,
            ss=0.01,
            K_field=conductivity,
            zbot_field=np.zeros(shape),
            ztop_field=np.full(shape, 10.0),
            storage_reference=reference,
            unconfined_storage_mode_2d="mf6_convertible_secant_sy",
            **options,
        )
        assert info["converged"] and not info.get("newton_fallback_used")
        return model.accepted_water_receipt(head=head, info=info)


@pytest.mark.parametrize("reference", ["current_picard", "previous_period"])
def test_native_against_warp_cpu(reference):
    expected = run("warp", "cpu", reference)
    actual = run("rust-native", os.environ.get("DW_TEST_DEVICE", "cpu"), reference)
    for name in (
        "head_end",
        "storage_uptake_rate",
        "qx_rate",
        "qy_rate",
        "injection_rate",
        "extraction_rate",
    ):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), atol=2e-7, rtol=0, err_msg=name
        )
