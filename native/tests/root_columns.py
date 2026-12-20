# SPDX-License-Identifier: AGPL-3.0-only
"""Differential controls using the upstream unequal-layer root zone."""
from pathlib import Path
import sys

import numpy as np
import warp as wp
from richardswarp.coupling.root_storage import storage_slopes
from tests.coupling.test_root_zone import root_problem

from column_fields import verify_columns
from host_timing import Measurement


def evaluate(device):
    fields = {}
    # Reuse the upstream analytical and dry limits. Include a permuted
    # set of cells on both sides of saturation in the derivative check.
    for case, pressure, depth, duration, evaporation, transpiration, shape in (
        ("roots", -0.5, 0.7, 3600., 0., 0.001, 2.),
        ("dry", -9., 0., 86400., 100., 100., 0.),
        ("mixed", [-9.999999, -0.2, 0.1], 1., 86400., 0.1, 1., 0.),
    ):
        system, grid, demand = root_problem(pressure=pressure, device=device, shape=shape)
        demand.propose(duration_s=duration, rooting_depth_m=depth,
                       soil_evaporation_m_day=evaporation, transpiration_m_day=transpiration)
        ids = wp.array(np.array([2, 0, 1], dtype=np.int32), dtype=wp.int32, device=device)
        slopes = wp.zeros((grid.nz, 6), dtype=wp.float64, device=device)
        wp.launch(storage_slopes, dim=grid.nz, device=device, inputs=[
            system.geometry, system.state.pressure, demand.parameters.wilting_head_m,
            duration / 86400., ids, slopes])
        fields[case + ".slopes"] = slopes.numpy().copy()
        for name in ("available", "roots", "soil_loss", "root_loss", "source", "totals"):
            fields[case + "." + name] = getattr(demand, name).numpy().copy()
        totals = demand.totals.numpy()[0]
        assert (demand.source.numpy() <= 0.).all()
        integrated = -np.dot(np.diff(grid.zeta_faces), demand.source.numpy())
        np.testing.assert_allclose(integrated, totals.sum(), rtol=1.e-13, atol=1.e-14)
        if case == "roots":
            faces = np.minimum(grid.zeta_faces / depth, 1.)
            expected = np.exp(-shape * faces[:-1]) * np.expm1(-shape * np.diff(faces)) / np.expm1(-shape)
            np.testing.assert_allclose(demand.roots.numpy(), expected, rtol=0., atol=1.e-14)
            np.testing.assert_allclose(totals[1], transpiration, rtol=0., atol=1.e-14)
        elif case == "dry":
            assert totals[1] == 0. and 0. <= totals[0] < 1.e-3
    return fields


def main(label, output):
    converted = label != "reference"
    device = label if converted else "cpu"
    assert hasattr(wp, "device_stats") == converted
    wp.init()
    if converted:
        wp.start_kernel_trace(device)
    timer = Measurement()
    try:
        fields = evaluate(device)
        wp.synchronize_device(device)
        workflow = timer.finish(device)
    finally:
        trace = wp.stop_kernel_trace() if converted else []
    report = dict(scenario="nmpfa-root-demand", level="sequence", device=device, trace=trace,
                  scope="Unequal-layer root demand and storage derivatives", workflow_timing=workflow)
    verify_columns(output, label, fields, report)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
