# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional multi-step verification with public FloodWarp 0.3 in one interpreter."""

import os

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.floodwarp_coupling import advance_floodwarp
from DARCY_WARP_PACKAGE.hydraulic_coupling import HydraulicSession
from DARCY_WARP_PACKAGE.transport import CoupledTransportSolver, StructuredGrid3D

fw = pytest.importorskip("floodwarp")
native = pytest.importorskip("darcywarp_rust")
if not hasattr(native, "NativeCompute"):
    pytest.skip("native compute extension required", allow_module_level=True)


@pytest.mark.parametrize("method", ["li", "fv1", "fv1_hancock", "fv2"])
def test_live_surface_replay(method):
    ny, nx, dx = 9, 13, 1.0
    device = os.environ.get("DW_TEST_DEVICE", "cpu")
    active = np.ones((ny, nx), dtype=np.int32)
    bed = np.full((ny, nx), 2.0)
    options = {}
    if method == "li":
        options.update(track_cumulative_face_volumes=True, track_absolute_face_volumes=True)
    surface = fw.create_overland_solver(
        solver_method=method,
        ny=ny,
        nx=nx,
        dx=dx,
        dy=dx,
        bed_elevation=bed,
        manning_n=np.full_like(bed, 0.035),
        active_mask=active,
        device="cpu",
        **options,
    )
    initial = np.full((ny, nx), 0.3)
    initial[ny // 2, nx // 2] += 0.015
    surface.set_water_depth(depth=initial)
    grid = StructuredGrid3D(
        nx, ny, 1, active=active[None], x_faces=dx * np.arange(nx + 1), y_faces=dx * np.arange(ny + 1)
    )
    model = create_solver(dim=2, ny=ny, nx=nx, dx=dx, backend="rust-native", device=device)
    model.build_from_fields(10.0, 0.0, active, np.zeros_like(active), 0.0)
    heads = np.where(np.indices(initial.shape)[1] < nx // 2, 2.29, 2.31)
    water = HydraulicSession(model, initial_head=heads)

    def inventory(head):
        return head[None] * 0.25 * dx**2

    transport = CoupledTransportSolver(
        {"flood": grid, "groundwater": water.groundwater_grid}, backend="rust-native", device=device
    )
    transport.reset(
        {"flood": 1.0, "groundwater": 0.0},
        start_time=0.0,
        water_volumes={"groundwater": inventory(water.head), "flood": initial[None] * dx**2},
    )
    arguments = {
        "session": water,
        "surface": surface,
        "grid": grid,
        "surface_bed": bed,
        "remaining_time": 0.05,
        "transport": transport,
        "solve_arguments": {
            "K_field": 1.0,
            "zbot_field": 0.0,
            "ztop_field": 5.0,
            "sy": 0.25,
            "hclose": 1e-9,
        },
    }
    mass = np.sum(initial) * dx**2 + np.sum(inventory(water.head))
    with pytest.raises(RuntimeError, match="failed to agree"):
        advance_floodwarp(**arguments, groundwater_inventory=inventory, maximum_iterations=1)
    assert water.current_time == 0.0
    np.testing.assert_array_equal(surface.get_water_depth(), initial)
    with pytest.raises(ValueError, match="mobile inventory"):
        advance_floodwarp(**arguments, groundwater_inventory=lambda h: h[None])
    np.testing.assert_array_equal(surface.get_water_depth(), initial)
    np.testing.assert_array_equal(water.head, heads)
    for index in range(3):
        accepted = advance_floodwarp(**arguments, groundwater_inventory=inventory)
        assert accepted.iterations >= 2
        if index == 0:
            links = accepted.trial.exchanges[-1].volumes
            assert np.any(links > 0.0) and np.any(links < 0.0)
        assert water.current_time == pytest.approx((index + 1) * 0.05)
        assert abs(accepted.transport_report.budget.relative_mass_error) < 1e-10
        surface_water = surface.get_water_depth() * dx**2
        np.testing.assert_allclose(
            surface_water, accepted.trial.surface_volume_end_m3, atol=1e-12, rtol=0
        )
        assert abs(surface_water.sum() + inventory(water.head).sum() - mass) < 1e-10
        assert water.current_time == pytest.approx(transport.current_time)
    assert np.any(transport.snapshot()["groundwater"]["concentration"] > 0.0)


def test_native_local_inertia_matches_floodwarp_on_rough_bed():
    from DARCY_WARP_PACKAGE.solvers.native_surface import LocalInertialSurface

    ny, nx = 11, 17
    rows, cols = np.indices((ny, nx))
    active = np.ones((ny, nx), dtype=np.int32)
    active[4:7, 3] = 0
    bed = 2 + 0.02 * np.sin(rows * 0.4) - 0.007 * cols
    fields = {
        "ny": ny,
        "nx": nx,
        "dx": 0.8,
        "dy": 1.3,
        "bed_elevation": bed,
        "manning_n": 0.025 + 0.002 * rows + 0.003 * (cols % 5),
        "active_mask": active,
    }
    reference = fw.create_overland_solver(
        solver_method="li",
        device="cpu",
        track_cumulative_face_volumes=True,
        track_absolute_face_volumes=True,
        **fields,
    )
    native_li = LocalInertialSurface(
        device=os.environ.get("DW_TEST_DEVICE", "cpu"), floodwarp_exponent=True, **fields
    )
    for s in (reference, native_li):
        s.set_water_depth(depth=0.15 + 0.02 * np.sin(cols - 0.3 * rows))
        s.set_source_rates(rain=1.0e-5 * (rows % 3), infil=1e-6 * (cols % 4))
    for _ in range(25):
        reference.step(fixed_dt=0.05)
        native_li.step(fixed_dt=0.05)
        np.testing.assert_allclose(
            native_li.get_water_depth(), reference.get_water_depth(), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(native_li.get_qx(), reference.get_qx(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(native_li.get_qy(), reference.get_qy(), rtol=0, atol=1e-12)
    expected = reference.get_cumulative_face_volumes()
    for key, array in native_li.get_cumulative_face_volumes().items():
        np.testing.assert_allclose(array, expected[key], rtol=0, atol=1e-12)
