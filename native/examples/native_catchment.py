# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed surface, soil, aquifer and tracer example. No Warp installation needed."""

import argparse
import json
from pathlib import Path

import numpy as np

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.floodwarp_coupling import advance_floodwarp
from DARCY_WARP_PACKAGE.hydraulic_coupling import HydraulicSession
from DARCY_WARP_PACKAGE.solvers.native_richards import RichardsSoil
from DARCY_WARP_PACKAGE.solvers.native_surface import LocalInertialSurface
from DARCY_WARP_PACKAGE.transport import CoupledTransportSolver, StructuredGrid3D


def _simulate(device, steps):
    """Run an explicitly partitioned example with a lagged lower soil pressure."""
    if steps < 1:
        raise ValueError("specify at least one step")
    ny, nx = 7, 9
    row, col = np.indices((ny, nx))
    active = np.ones((ny, nx), dtype=np.int32)
    bed = 2.5
    surface = LocalInertialSurface(
        ny=ny,
        nx=nx,
        dx=1.0,
        dy=1.0,
        bed_elevation=bed,
        manning_n=0.035,
        active_mask=active,
        device=device,
    )
    surface.set_water_depth(depth=0.05 + 0.005 * (col == 4))
    soil_grid = StructuredGrid3D(
        nx,
        ny,
        3,
        x_faces=np.arange(nx + 1),
        y_faces=np.arange(ny + 1),
        z_faces=[2.0, 2.1, 2.3, bed],
    )
    soil = RichardsSoil(soil_grid, theta_r=0.05, theta_s=0.45, alpha=1.25, n=1.8, ks=1e-5, device=device)
    pressure = -0.65 + 0.1 * np.arange(3)[:, None, None] + 0.015 * (col - 4) - 0.005 * (row - 3)
    infiltration = np.full((ny, nx), 3e-7)
    model = create_solver(dim=2, backend="rust-native", ny=ny, nx=nx, dx=1.0, device=device)
    model.build_from_fields(10.0, 0.0, active, np.zeros_like(active), 0.0)
    water = HydraulicSession(model, initial_head=1.60)
    flow = {
        "solver": "unconfined_semismooth_newton_kcycle",
        "newton_fallback_to_picard": False,
        "K_field": 1.0,
        "zbot_field": 0.0,
        "ztop_field": 2.0,
        "sy": 0.25,
        "hclose": 1e-10,
    }

    def inventory(head):
        # Unit cell area, mobile porosity equals Sy, zero datum and no Ss.
        return 0.25 * head[None]

    grids = {
        "flood": water.groundwater_grid,
        "groundwater": water.groundwater_grid,
        "richards": soil_grid,
    }
    tracer = CoupledTransportSolver(grids, backend="rust-native", device=device)
    max_water_error = max_tracer_error = 0.0
    for j in range(steps):
        start, dt = water.current_time, 0.05
        # Pressure at the lower face follows the last accepted water table.
        # The producer returns a trial. Reissue the old pressure after failure.
        soil_trial = soil.step(
            pressure,
            start_time=start,
            end_time=start + dt,
            top_flux=infiltration,
            bottom_pressure=water.head - soil_grid.z_faces[0],
            inflow_concentrations={"zmin": 0.0, "zmax": 0.0},
        )
        if j == 0:
            volumes = {
                "groundwater": inventory(water.head),
                "richards": soil_trial.interval.water_volume_start,
                "flood": surface.get_water_depth()[None],
            }
            initial = sum(float(v.sum()) for v in volumes.values())
            tracer.reset({"groundwater": 0.0, "richards": 1.0, "flood": 2.0}, water_volumes=volumes)
        accepted = advance_floodwarp(
            session=water,
            surface=surface,
            grid=grids["flood"],
            surface_bed=bed,
            remaining_time=dt,
            solve_arguments=flow,
            infiltration_rate=infiltration,
            richards=soil_trial.packet,
            link_soil_surface=True,
            transport=tracer,
            groundwater_inventory=inventory,
        )
        pressure = soil_trial.pressure_head
        total = (
            inventory(water.head).sum()
            + surface.get_water_depth().sum()
            + soil_trial.interval.water_volume_end.sum()
        )
        tracer_error = abs(accepted.transport_report.budget.relative_mass_error)
        if not np.isfinite(total) or not np.isfinite(tracer_error):
            raise RuntimeError("non-finite water or tracer inventory")
        max_water_error = max(max_water_error, abs(total - initial))
        max_tracer_error = max(max_tracer_error, tracer_error)
    if max_water_error > 1e-10 or max_tracer_error > 1e-9:
        raise RuntimeError("closed inventory check failed")
    reports = {
        "surface": surface.compute,
        "soil": soil_trial.compute,
        "groundwater": accepted.trial.compute,
        "tracer": tracer.backend.engine.report(),
    }
    fields = {
        "surface_depth_m": surface.get_water_depth(),
        "surface_qx_m2_s": surface.get_qx(),
        "surface_qy_m2_s": surface.get_qy(),
        "soil_pressure_head_m": pressure,
        "groundwater_head_m": water.head,
    }
    for domain, state in tracer.snapshot().items():
        fields[domain + "_concentration"] = state["concentration"]
    for name, values in fields.items():
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"non-finite final field {name}")
    return {
        "compute": reports,
        "accepted_time_s": water.current_time,
        "max_water_error_m3": float(max_water_error),
        "max_relative_solute_error": float(max_tracer_error),
    }, fields


def run(device="cpu", steps=3, compare_cpu=False, report=None):
    """Check conservation and optionally compare the final fields against host Rust."""
    result, fields = _simulate(device, steps)
    reports = result["compute"]
    for name, info in reports.items():
        print(name, info)
        if info["device"] != device or info["precision"] != "fp64":
            raise RuntimeError(f"unexpected device or precision for {name}")
        if device != "cpu" and info["batches"] == 0:
            raise RuntimeError(f"no device work reported for {name}")
    print(
        f"Accepted {result['accepted_time_s']:g} s, "
        f"max water error {result['max_water_error_m3']:.3g} m³, "
        f"max relative solute error {result['max_relative_solute_error']:.3g}"
    )
    if compare_cpu:
        reference, expected = _simulate("cpu", steps)
        if reference["accepted_time_s"] != result["accepted_time_s"]:
            raise RuntimeError("CPU and device advanced to different times")
        errors = {}
        for name, values in fields.items():
            if values.shape != expected[name].shape:
                raise RuntimeError(f"different CPU and device shapes for {name}")
            errors[name] = float(np.max(np.abs(values - expected[name])))
            print(f"Max absolute difference from CPU for {name} = {errors[name]:.3g}")
        result["cpu"] = reference
        result["max_abs_difference_from_cpu"] = errors
        result["absolute_tolerance"] = 1e-8
        result["agrees_with_cpu"] = max(errors.values()) <= result["absolute_tolerance"]
    if report is not None:
        Path(report).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if compare_cpu and not result["agrees_with_cpu"]:
        raise RuntimeError("catchment fields differ from the CPU reference by more than 1e-8")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="compare all final fields to host Rust",
    )
    parser.add_argument("--report", help="write computed device and error diagnostics as JSON")
    run(**vars(parser.parse_args()))
