# SPDX-License-Identifier: AGPL-3.0-or-later
"""Interchange tests using only native DarcyWarp and public producer schemas."""

import json
import os

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.hydraulic_coupling import HydraulicSession
from DARCY_WARP_PACKAGE.transport import (
    CoupledTransportSolver,
    StructuredGrid3D,
    floodwarp_interval,
    richardswarp_interval,
)

native = pytest.importorskip("darcywarp_rust")
if not hasattr(native, "Native2D"):
    pytest.skip("rebuild the native extension for 2D", allow_module_level=True)

NY, NX = 7, 9
SHAPE = NY, NX
DAY = 86400.0
ARGS = {
    "formulation": "unconfined",
    "K_field": 1.0,
    "zbot_field": 0.0,
    "ztop_field": 5.0,
    "sy": 0.25,
    "hclose": 1.0e-9,
}


def session(recharge=0.0, wells=None):
    m = create_solver(
        dim=2,
        ny=NY,
        nx=NX,
        dx=1.0,
        device=os.environ.get("DW_TEST_DEVICE", "cpu"),
        backend="rust-native",
        threads=2,
    )
    m.build_from_fields(10.0, recharge, np.ones(SHAPE), np.zeros(SHAPE), 0.0, wel_entries=wells)
    return HydraulicSession(m, initial_head=2.0)


def grid(factor=1, layers=1, offset=0.0):
    return StructuredGrid3D(
        NX * factor,
        NY,
        layers,
        x_faces=offset + np.arange(NX * factor + 1) / factor,
        y_faces=np.arange(NY + 1),
        z_faces=np.arange(layers + 1),
    )


def surface(depth=0.3, *, start=0.0, end=DAY, injection=0.0):
    g = grid()
    return g, floodwarp_interval(
        g,
        start_time=start,
        end_time=end,
        water_depth_start=depth,
        water_depth_end=depth + injection,
        injection_depth=injection,
        qx_volume=np.zeros((NY, NX + 1)),
        qy_volume=np.zeros((NY + 1, NX)),
    )


def soil(amount=0.01, *, start=0.0, end=DAY, offset=0.0):
    g = grid(factor=2, layers=2, offset=offset)
    theta = np.full(g.shape, 0.4)
    qz = np.zeros((3, NY, 2 * NX))
    qz[-1] = amount
    theta[-1] -= qz[-1] / 0.5
    return g, richardswarp_interval(
        g,
        start_time=start,
        end_time=end,
        theta_start=0.4,
        theta_end=theta,
        qx_volume=0.0,
        qy_volume=0.0,
        qz_volume=qz,
        inflow_concentrations={"zmin": 0.0},
        absolute_face_volumes=(0.0, 0.0, np.abs(qz)),
    )


def test_foreign_producer_payloads_conserve_water_and_solute():
    s = session()
    rg, rp = soil()
    fg, fp = surface()
    t = s.trial(
        end_time=DAY,
        solve_arguments=ARGS,
        surface_bed=2.0,
        richards=(rg.transport_payload(), rp.transport_payload()),
        flood=(fg.transport_payload(), fp.transport_payload()),
    )
    # Soil supplies .02 m3 per parent. Surface and groundwater share .32 m3
    # with combined storage coefficient 1 + 0.25.
    np.testing.assert_allclose(t.head, 2.256, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(t.surface_volume_end_m3, 0.256, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(t.receipt.storage_uptake_rate, 0.064)
    np.testing.assert_allclose(t.exchanges[0].volumes, 0.01)
    np.testing.assert_allclose(t.exchanges[1].volumes, -0.044)
    assert t.exchanges[0].volumes.size == 2 * NX * NY
    assert t.exchanges[1].volumes.size == NX * NY
    assert np.all(s.model.R_field_host == 0.0)
    initial = np.full((1, *SHAPE), 0.5)
    inventories = {"groundwater_water_start": initial, "groundwater_water_end": initial + 0.064}
    packets = t.transport_intervals(**inventories)
    assert not np.any(packets["richards"].qz_volume[0])
    assert not np.any(packets["groundwater"].injection_volume)
    tr = CoupledTransportSolver({"groundwater": s.groundwater_grid, "richards": rg, "flood": fg})
    tr.reset(
        dict.fromkeys(packets, 1.0), water_volumes={k: i.water_volume_start for k, i in packets.items()}
    )
    report = tr.advance(packets, t.exchanges, record_exchange=True)
    assert abs(report.budget.mass_error) < 1e-9
    for link, mass in zip(t.exchanges, report.exchange_masses, strict=True):
        np.testing.assert_allclose(mass, link.volumes, rtol=1e-8)
    s.accept(t)
    assert s.current_time == tr.current_time == DAY


@pytest.mark.parametrize(
    "depth,bed,h,end",
    [(0.01, 3.0, 2.04, 0.0), (0.0, 1.0, 1.2, 0.2), (0.3, 2.0, 2.24, 0.24), (0.3, 2.1, 2.32, 0.22)],
)
def test_reservoir_wet_dry_transition_and_units(depth, bed, h, end):
    s = session()
    t = s.trial(end_time=3600.0, solve_arguments=ARGS, surface_bed=bed, flood=surface(depth, end=3600.0))
    np.testing.assert_allclose(t.head, h, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(t.surface_volume_end_m3, end, atol=1e-9)
    np.testing.assert_allclose(t.exchanges[0].volumes, end - depth, atol=1e-9)
    np.testing.assert_allclose(t.receipt.storage_uptake_rate, (depth - end) * 24)
    assert t.receipt.dt == 1.0 / 24.0


def test_replay_checkpoint_continuity_and_partial_mask():
    s = session(wells=[((1, 3), 0.02), ((1, 3), -0.02)])
    mask = np.zeros(SHAPE, bool)
    mask[:, 3:7] = True
    options = {
        "end_time": DAY,
        "solve_arguments": ARGS,
        "surface_bed": 2.0,
        "flood": surface(),
        "contact_mask": mask,
    }
    start = s.checkpoint()
    t = s.trial(**options)
    np.testing.assert_array_equal(t.surface_volume_end_m3[~mask], 0.3)
    assert t.receipt.source_components["wel"].extraction_rate[1, 3] == 0.02
    with pytest.raises(ValueError):
        t.head.flags.writeable = True
    with pytest.raises(RuntimeError, match="outstanding"):
        s.trial(**options)
    s.reject(t)
    np.testing.assert_array_equal(s.head, 2.0)
    t2 = s.trial(**options)
    np.testing.assert_array_equal(t2.head, t.head)
    with pytest.raises(ValueError, match="stale"):
        s.accept(t)
    s.accept(t2)
    with pytest.raises(ValueError, match="inventory"):
        s.trial(**dict(options, end_time=2 * DAY, flood=surface(start=DAY, end=2 * DAY)))
    t3 = s.trial(
        **dict(
            options,
            end_time=2 * DAY,
            flood=surface(t2.surface_volume_end_m3, start=DAY, end=2 * DAY, injection=0.01),
        )
    )
    s.restore(start)
    assert s.current_time == 0.0
    with pytest.raises(ValueError, match="stale"):
        s.accept(t3)
    with pytest.raises(ValueError, match="different"):
        s.restore(session().checkpoint())


def test_opposing_fine_soil_fluxes_do_not_cancel_in_exchange_ledger():
    s = session(recharge=0.02)
    opposed = np.tile([0.01, -0.01], (NY, NX))
    options = {"end_time": DAY, "solve_arguments": ARGS, "richards": soil(opposed)}
    with pytest.raises(ValueError, match="recharge_mode"):
        s.trial(**options)
    for mode, h in (("add", 2.08), ("replace", 2.0)):
        t = s.trial(**options, recharge_mode=mode)
        np.testing.assert_allclose(t.head, h)
        (link,) = t.exchanges
        np.testing.assert_array_equal(link.volumes, opposed.ravel())
        np.testing.assert_array_equal(link.second_cells, np.arange(NX * NY).repeat(2))
        np.testing.assert_array_equal(link.absolute_volumes, 0.01)
        s.reject(t)
        np.testing.assert_array_equal(s.model.R_field_host, 0.02)


def test_session_refuses_mismatched_time_grid_and_storage():
    s = session()
    options = {"end_time": DAY, "solve_arguments": ARGS}
    with pytest.raises(ValueError, match="clock"):
        s.trial(**options, richards=soil(end=3600.0))
    with pytest.raises(ValueError, match="align"):
        s.trial(**options, richards=soil(offset=0.25))
    with pytest.raises(ValueError, match="owns"):
        s.trial(end_time=DAY, solve_arguments=dict(ARGS, dt=1.0), richards=soil())
    t = s.trial(**options, richards=soil())
    water = np.ones((1, *SHAPE))
    with pytest.raises(ValueError, match="storage"):
        t.transport_intervals(groundwater_water_start=water, groundwater_water_end=water)
    assert s.current_time == 0.0


def test_synchronized_soil_surface_exchange_and_atomic_retry():
    s = session()
    rg = grid(factor=2, layers=2)
    qz = np.zeros((3, NY, NX * 2))
    qz[0, :, ::2] = 0.025
    qz[0, :, 1::2] = -0.01
    qz[-1] = 0.005
    theta = np.full(rg.shape, 0.4)
    theta[0] += qz[0] / 0.5
    theta[-1] -= qz[-1] / 0.5
    rp = richardswarp_interval(
        rg,
        start_time=0.0,
        end_time=DAY,
        theta_start=0.4,
        theta_end=theta,
        qx_volume=0.0,
        qy_volume=0.0,
        qz_volume=qz,
        inflow_concentrations={"zmax": 0.0},
    )
    options = {"end_time": DAY, "solve_arguments": ARGS, "richards": (rg, rp), "link_soil_surface": True}
    with pytest.raises(ValueError, match="gross"):
        s.trial(**options, flood=surface())
    fg = grid()
    fp = floodwarp_interval(
        fg,
        start_time=0.0,
        end_time=DAY,
        water_depth_start=0.3,
        water_depth_end=0.285,
        extraction_depth=0.025,
        injection_depth=0.01,
        qx_volume=0.0,
        qy_volume=0.0,
    )
    t = s.trial(**options, flood=(fg, fp))
    np.testing.assert_allclose(t.head, 2.04)
    np.testing.assert_allclose(t.surface_volume_end_m3, 0.285)
    soil_to_aquifer, top, direct = t.exchanges
    np.testing.assert_array_equal(top.volumes, qz[0].ravel())
    assert not len(direct.volumes)
    assert top.second_cells.min() == NX * NY * 2
    assert soil_to_aquifer.first_cells.min() == 0
    tr = CoupledTransportSolver({"groundwater": s.groundwater_grid, "richards": rg, "flood": fg})
    initial = np.full((1, *SHAPE), 0.5)
    tr.reset(
        {"groundwater": 0.0, "richards": 1.0, "flood": 2.0},
        water_volumes={
            "groundwater": initial,
            "richards": rp.water_volume_start,
            "flood": fp.water_volume_start,
        },
    )
    with pytest.raises(ValueError, match="water|inventory|volume"):
        s.accept_with_transport(
            t, transport=tr, groundwater_water_start=initial + 0.1, groundwater_water_end=initial + 0.11
        )
    assert s.current_time == tr.current_time == 0.0
    report = s.accept_with_transport(
        t,
        transport=tr,
        groundwater_water_start=initial,
        groundwater_water_end=initial + 0.01,
        record_exchange=True,
    )
    assert abs(report.budget.mass_error) < 1e-8
    assert report.exchange_reverse > 0.0 and report.exchange_forward > 0.0
    assert s.current_time == tr.current_time == DAY
    with pytest.raises(ValueError, match="stale"):
        s.accept(t)


def test_native_sparse_solute_matches_reference_with_restarts_and_rollback():
    rg, rp = soil()
    fg, fp = surface()
    s = session()
    t = s.trial(end_time=DAY, solve_arguments=ARGS, surface_bed=2.0, richards=(rg, rp), flood=(fg, fp))
    start = np.full((1, *SHAPE), 0.5)
    packets = t.transport_intervals(
        groundwater_water_start=start, groundwater_water_end=start + 0.064, dispersion=0.02 / DAY
    )
    grids = {"richards": rg, "groundwater": s.groundwater_grid, "flood": fg}
    device = os.environ.get("DW_TEST_DEVICE", "cpu")
    rng = np.random.default_rng(45)
    concentrations = {k: rng.uniform(0.2, 2.0, g.shape) for k, g in grids.items()}

    def new_solver(backend, limit=100):
        tr = CoupledTransportSolver(
            grids,
            backend=backend,
            device=device if backend == "rust-native" else "cpu",
            linear_preconditioner="diagonal",
            linear_maximum_iterations=limit,
            linear_restart=2,
            maximum_time_step=DAY / 3.0,
            linear_relative_tolerance=1.0e-11,
        )
        tr.reset(concentrations, water_volumes={k: i.water_volume_start for k, i in packets.items()})
        return tr

    failed = new_solver("rust-native", 1)
    with pytest.raises(RuntimeError, match="GMRES"):
        failed.advance(packets, t.exchanges)
    assert failed.current_time == failed.accepted_steps == 0.0
    for key, data in failed.snapshot().items():
        np.testing.assert_array_equal(data["concentration"], concentrations[key])
    tr = new_solver("rust-native")
    reference = new_solver("numpy")
    checkpoint = tr.checkpoint()
    expected = reference.advance(packets, t.exchanges, record_exchange=True)
    result = tr.advance(packets, t.exchanges, record_exchange=True)
    assert result.linear_iterations > 0 and result.accepted_steps == 3
    stats = tr.backend.engine.report()
    assert stats["device"] == device
    if device != "cpu":
        assert stats["batches"] == 3
    for key, data in tr.snapshot().items():
        for field, values in data.items():
            np.testing.assert_allclose(
                values, reference.snapshot()[key][field], rtol=1.0e-9, atol=1.0e-11
            )
    for actual, exact in zip(result.exchange_masses, expected.exchange_masses, strict=True):
        np.testing.assert_allclose(actual, exact, rtol=1e-9)
    tr.restore(checkpoint)
    repeat = tr.advance(packets, t.exchanges, record_exchange=True)
    for a, b in zip(result.exchange_masses, repeat.exchange_masses, strict=True):
        np.testing.assert_array_equal(a, b)


def test_rebuilding_model_invalidates_pending_hydraulic_commit():
    s = session()
    args = {"end_time": DAY, "solve_arguments": ARGS, "richards": soil()}
    trial = s.trial(**args)
    s.model.build_from_fields(1.0, 0.0, np.ones(SHAPE), np.zeros(SHAPE), 0.0)
    with pytest.raises(RuntimeError, match="rebuilt"):
        s.accept(trial)
    s.reject(trial)
    assert s.current_time == 0.0
    np.testing.assert_array_equal(s.head, 2.0)
    with pytest.raises(RuntimeError, match="rebuilt"):
        s.trial(**args)


def test_warp_free_surface_rollback_and_exchange():
    from DARCY_WARP_PACKAGE.floodwarp_coupling import advance_floodwarp
    from DARCY_WARP_PACKAGE.solvers.native_surface import LocalInertialSurface

    s = session()
    live = LocalInertialSurface(
        ny=NY,
        nx=NX,
        dx=1.0,
        dy=1.0,
        active_mask=np.ones(SHAPE),
        bed_elevation=1.71,
        manning_n=0.04,
        device=s.model.device,
    )
    depth = np.full(SHAPE, 0.3)
    depth[3, 4] = 0.32
    live.set_water_depth(depth)
    checkpoint = live.capture_state()
    options = {
        "session": s,
        "surface": live,
        "grid": grid(),
        "surface_bed": 1.71,
        "solve_arguments": ARGS,
        "remaining_time": 0.05,
    }
    with pytest.raises(RuntimeError, match="failed to agree"):
        advance_floodwarp(**options, maximum_iterations=1)
    np.testing.assert_array_equal(live.get_water_depth(), depth)
    assert s.current_time == live.simulation_time == 0.0
    mass = depth.sum() + 0.25 * s.head.sum()
    initial = s.checkpoint()
    for run in range(2):
        live.restore_state(checkpoint)
        s.restore(initial)
        for _ in range(3):
            result = advance_floodwarp(**options)
            assert s.current_time == live.simulation_time
            assert abs(live.get_water_depth().sum() + 0.25 * s.head.sum() - mass) < 1e-10
            np.testing.assert_allclose(
                result.trial.surface_volume_end_m3, live.get_water_depth(), atol=1e-12
            )
        if not run:
            saved = live.get_water_depth(), live.get_qx(), s.head
        else:
            for a, b in zip(saved, (live.get_water_depth(), live.get_qx(), s.head), strict=True):
                np.testing.assert_array_equal(a, b)
    if s.model.device != "cpu":
        assert live.compute["batches"] >= 6


def test_warp_free_surface_caps_donor_and_infiltration():
    from DARCY_WARP_PACKAGE.solvers.native_surface import LocalInertialSurface

    a = np.ones((1, 3))
    a[:, -1] = 0
    live = LocalInertialSurface(
        ny=1,
        nx=3,
        dx=1.0,
        dy=2.0,
        active_mask=a,
        bed_elevation=0.0,
        manning_n=0.0,
        device=os.environ.get("DW_TEST_DEVICE", "cpu"),
    )
    live.set_water_depth(np.array([[0.01, 0.1, 0.0]]))
    live.set_source_rates(infil=np.array([[0.0, 4.0, 0.0]]))
    with pytest.raises(ValueError, match="closed"):
        live.set_face_fluxes(np.ones((1, 4)), np.zeros((2, 3)))
    live.set_face_fluxes(np.array([[0.0, 3.0, 0.0, 0.0]]), np.zeros((2, 3)))
    live.step(fixed_dt=0.05)
    np.testing.assert_allclose(live.get_water_depth(), [[0.0, 0.01, 0.0]], atol=1e-12)
    np.testing.assert_allclose(live.applied_source_depths()[1], [[0.0, 0.1, 0.0]])
    faces = live.get_cumulative_face_volumes()
    np.testing.assert_allclose(faces["cumulative_net_qx_volume_m3"], [[0.0, 0.02, 0.0, 0.0]], atol=1e-12)
    with pytest.raises(RuntimeError, match="CFL"):
        live.set_source_rates(infil=0.0)
        live.step(fixed_dt=100.0)
    assert live.simulation_time == 0.05


def test_richards_unequal_layers_and_boundary_volume_orientation():
    from DARCY_WARP_PACKAGE.solvers.native_richards import RichardsSoil

    g = StructuredGrid3D(
        NX, NY, 3, x_faces=np.arange(NX + 1), y_faces=np.arange(NY + 1), z_faces=[0.0, 0.1, 0.3, 0.6]
    )
    k, j, i = np.indices(g.shape)
    pressure = -0.9 + 0.02 * j - 0.01 * i + 0.1 * k
    fields = {"theta_r": 0.05, "theta_s": 0.45, "alpha": 1.25, "n": 1.8, "ks": 1e-5 * (1 + 0.05 * i)}
    device = os.environ.get("DW_TEST_DEVICE", "cpu")
    model = RichardsSoil(g, **fields, device=device)
    options = {
        "start_time": 0.0,
        "end_time": 360.0,
        "top_flux": 3e-7,
        "bottom_pressure": -0.6,
        "inflow_concentrations": {"zmin": 0.0, "zmax": 0.0},
    }
    saved = pressure.copy()
    with pytest.raises(RuntimeError, match="iteration limit"):
        model.step(pressure, **options, maximum_iterations=1)
    np.testing.assert_array_equal(saved, pressure)
    result = model.step(pressure, **options)
    assert result.krylov_iterations > 0
    assert result.max_defect_m3 <= 1.0e-13
    if device != "cpu":
        assert result.compute["batches"] > 0
    flow = result.interval
    assert np.any(flow.qz_volume[0] > 0) and np.any(flow.qz_volume[0] < 0)
    np.testing.assert_allclose(flow.qz_volume[-1], -360.0 * 3.0e-7)
    assert np.any(flow.qx_volume) and np.any(flow.qy_volume)
    residual = (
        flow.water_volume_end
        - flow.water_volume_start
        + np.diff(flow.qx_volume, axis=2)
        + np.diff(flow.qy_volume, axis=1)
        + np.diff(flow.qz_volume, axis=0)
    )
    np.testing.assert_allclose(residual, 0.0, rtol=0.0, atol=1e-13)
    expected = RichardsSoil(g, **fields).step(saved, **options)
    np.testing.assert_allclose(result.pressure_head, expected.pressure_head, rtol=0.0, atol=1e-11)
    np.testing.assert_array_equal(pressure, saved)
    with pytest.raises(ValueError, match="bottom"):
        model.step(saved, **options, bottom_flux=0.0)
    with pytest.raises(RuntimeError, match="van Genuchten"):
        RichardsSoil(g, **dict(fields, n=1.0)).step(saved, **options)


def test_native_catchment_uses_all_four_compute_paths(tmp_path):
    from examples.native_catchment import run

    device = os.environ.get("DW_TEST_DEVICE", "cpu")
    path = tmp_path / "report.json"
    reports = run(device=device, steps=3, compare_cpu=True, report=path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["compute"] == reports
    assert saved["agrees_with_cpu"]
    assert saved["accepted_time_s"] == pytest.approx(0.15)
    assert saved["max_water_error_m3"] <= 1e-10
    assert saved["max_relative_solute_error"] <= 1e-9
    assert set(saved["max_abs_difference_from_cpu"]) == {
        "surface_depth_m",
        "surface_qx_m2_s",
        "surface_qy_m2_s",
        "soil_pressure_head_m",
        "groundwater_head_m",
        "flood_concentration",
        "richards_concentration",
        "groundwater_concentration",
    }
    assert max(saved["max_abs_difference_from_cpu"].values()) <= 1e-8
    assert set(reports) == {"soil", "groundwater", "surface", "tracer"}
    for report in reports.values():
        assert report["device"] == device and report["precision"] == "fp64"
        if device != "cpu":
            assert report["batches"] > 0
