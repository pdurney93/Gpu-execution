# SPDX-License-Identifier: AGPL-3.0-or-later
"""One coupled step in a Warp-free environment. All times are seconds."""

import argparse

import numpy as np

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.hydraulic_coupling import HydraulicSession
from DARCY_WARP_PACKAGE.transport import (
    CoupledTransportSolver,
    StructuredGrid3D,
    floodwarp_interval,
    richardswarp_interval,
)


def simulate(*, device="cpu", predictor=None, output=None):
    if predictor is None:
        # Closed synthetic surface, one day and one soil column per surface cell.
        shape = (9, 13)
        dx = 1.0
        active = np.ones(shape, dtype=np.int32)
        bed = np.full(shape, 2.0)
        data = {
            "start_time": 0.0,
            "end_time": 86400.0,
            "water_depth_start": 0.3,
            "water_depth_end": 0.3,
            "qx_volume": 0.0,
            "qy_volume": 0.0,
        }
    else:
        # Measured predictor from a separate public FloodWarp environment.
        with np.load(predictor, allow_pickle=False) as archive:
            data = dict(archive)
        active, bed = data.pop("active"), data.pop("surface_bed")
        shape = active.shape
        dx = float(data.pop("dx"))
        if "absolute_qx" in data:
            data["absolute_face_volumes"] = data.pop("absolute_qx"), data.pop("absolute_qy")
    ny, nx = shape
    start, end = float(data["start_time"]), float(data["end_time"])
    geometry = {"x_faces": dx * np.arange(nx + 1), "y_faces": dx * np.arange(ny + 1)}
    surface = StructuredGrid3D(nx, ny, 1, active=active[None], **geometry)
    flood = floodwarp_interval(surface, **data)
    # Two-layer RichardsWarp schema in native top-down order. In the synthetic
    # case only, the lower layer drains 2 cm during this accepted interval.
    soil = StructuredGrid3D(nx, ny, 2, z_faces=[0.0, 1.0, 2.0], **geometry)
    theta = np.full(soil.shape, 0.4)
    qz = np.zeros((3, *shape))
    if predictor is None:
        qz[-1] = 0.02
        theta[-1] -= qz[-1] / dx**2
    richards = richardswarp_interval(
        soil,
        start_time=start,
        end_time=end,
        theta_start=0.4,
        theta_end=theta,
        qx_volume=0.0,
        qy_volume=0.0,
        qz_volume=qz,
    )
    model = create_solver(dim=2, ny=ny, nx=nx, dx=dx, device=device, backend="rust-native")
    model.build_from_fields(10.0, 0.0, active, np.zeros(shape), 0.0)
    previous = 2.0 if predictor is None else 2.29
    water = HydraulicSession(model, initial_head=previous, start_time=start)
    trial = water.trial(
        end_time=end,
        solve_arguments={
            "K_field": 1.0,
            "zbot_field": 0.0,
            "ztop_field": 5.0,
            "sy": 0.25,
            "hclose": 1.0e-9,
        },
        richards=(soil, richards),
        flood=(surface, flood),
        surface_bed=bed,
    )
    # In this example porosity equals Sy and the heads stay within the aquifer.
    # A general run must supply its actual mobile water inventories.
    old = np.full((1, *shape), previous * 0.25 * dx**2)
    new = trial.head[None] * 0.25 * dx**2
    transport = CoupledTransportSolver(
        {"groundwater": water.groundwater_grid, "richards": soil, "flood": surface},
        backend="rust-native",
        device=device,
    )
    transport.reset(
        {"richards": 1.0, "flood": 2.0, "groundwater": 0.0},
        start_time=start,
        water_volumes={
            "groundwater": old,
            "richards": richards.water_volume_start,
            "flood": flood.water_volume_start,
        },
    )
    report = water.accept_with_transport(
        trial, transport=transport, groundwater_water_start=old, groundwater_water_end=new
    )
    defect = (
        np.sum(new - old)
        + np.sum(trial.surface_volume_end_m3 - flood.water_volume_start)
        + np.sum(richards.water_volume_end - richards.water_volume_start)
    )
    if abs(defect) > 1e-8 or abs(report.budget.relative_mass_error) > 1e-9:
        raise RuntimeError("closed test inventory failed")
    if output is not None:
        np.savez(
            output,
            end_time=end,
            head=trial.head,
            water_depth=trial.surface_volume_end_m3 / dx**2,
            groundwater_concentration=transport.snapshot()["groundwater"]["concentration"],
        )
    print("Flow", trial.compute)
    print("Transport", transport.backend.engine.report())
    print(
        f"Accepted {water.current_time:g} s, water error {defect:.3g} m³, "
        f"relative solute error {report.budget.relative_mass_error:.3g}"
    )
    return trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor", help="NPZ from examples/floodwarp_predictor.py")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cpu")
    simulate(**vars(parser.parse_args()))
