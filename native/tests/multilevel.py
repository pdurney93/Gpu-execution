# SPDX-License-Identifier: AGPL-3.0-only
"""Compare original rolling terrain Galerkin, vertical and cached flux operators."""
import json
from pathlib import Path
import sys

import numpy as np
import warp as wp
from tests.fv3d import test_nmpfa_multilevel as suite
from tests.fv3d import test_nmpfa_operator as fixture

from host_timing import Measurement


def check(device):
    # Three calls in this CPU test explicitly select "cpu". Redirect only
    # those device arguments, leaving the original operators and tests intact.
    constructor = fixture.WarpNmpfaSystem
    original_matrix = suite.independent_matrix
    fields = {}

    def system(**kwargs):
        assert kwargs["device"] == "cpu"
        kwargs["device"] = device
        return constructor(**kwargs)

    class Placement:
        float64 = wp.float64

        @staticmethod
        def zeros(*args, **kwargs):
            assert kwargs["device"] == "cpu"
            kwargs["device"] = device
            return wp.zeros(*args, **kwargs)

        @staticmethod
        def launch(**kwargs):
            assert kwargs["device"] == "cpu"
            kwargs["device"] = device
            wp.launch(**kwargs)
            fields[f"vertical_{len(fields)}"] = kwargs["inputs"][0].residual.numpy().copy()

    def matrix(*, preconditioner, level_index):
        result = original_matrix(preconditioner=preconditioner, level_index=level_index)
        fields[f"matrix_{level_index}"] = result.copy()
        return result

    fixture.WarpNmpfaSystem = system
    suite.wp = Placement
    suite.independent_matrix = matrix
    try:
        suite.test_multilevel_coarse_actions_and_vertical_blocks_match_independent_galerkin()
        wp.synchronize_device(device)
    finally:
        suite.independent_matrix = original_matrix
        suite.wp = wp
        fixture.WarpNmpfaSystem = constructor
    return fields


def check_faces(device):
    # Observe the original test at all three nonlinear states. It checks
    # uncached versus cached kernels independently within each backend.
    system = fixture.WarpNmpfaSystem
    evaluate = system.evaluate
    jvp = system.jvp
    fields = {}

    def residual(model, **kwargs):
        result = evaluate(model, **kwargs)
        prefix = str(len(fields)) + "_"
        for key in ("flux", "selection", "residual", "boundary_flux", "status"):
            fields[prefix + key] = getattr(model.state, key).numpy().copy()
        return result

    def jacobian(model, **kwargs):
        result = jvp(model, **kwargs)
        prefix = str(len(fields)) + "_"
        fields[prefix + "action"] = result.numpy().copy()
        fields[prefix + "tangent"] = model.linear.flux.numpy().copy()
        return result

    system.evaluate = residual
    system.jvp = jacobian
    try:
        fixture.test_automatic_face_and_jacobian_parity(device)
        wp.synchronize_device(device)
    finally:
        system.jvp = jvp
        system.evaluate = evaluate
    assert len(fields) >= 54
    return fields


def main(label, output, faces=False):
    reference = label == "reference"
    assert hasattr(wp, "device_stats") != reference
    device = "cpu" if reference else label
    wp.init()
    if not reference:
        wp.start_kernel_trace(device)
    timer = Measurement()
    try:
        fields = check_faces(device) if faces else check(device)
        timing = timer.finish(device)
    finally:
        trace = [] if reference else wp.stop_kernel_trace()
    assert len(fields) >= 4 and all(np.isfinite(field).all() for field in fields.values())
    if faces:
        name = "nmpfa-rolling-faces"
        scope = "Rolling terrain cached and direct face fluxes, boundary terms and Jacobian actions"
    else:
        name = "nmpfa-rolling-galerkin"
        scope = "Rolling heterogeneous terrain, independent Galerkin matrices and vertical solves"
    errors = {}
    report = dict(scenario=name, level="sequence", device=device, validated=False,
                  trace=trace, end_to_end_timing=timing, max_errors=errors,
                  scope=scope)
    path = output / (name+".npz")
    try:
        if reference:
            with path.open("xb") as stream:
                np.savez(stream, **fields)
        else:
            assert trace and all(row["launches"] > 0 and row["execution_mode"] in
                                 ("standard", "checked_parallel") for row in trace)
            with np.load(path) as oracle:
                assert set(fields) == set(oracle.files)
                for key, field in fields.items():
                    expected = oracle[key]
                    assert field.shape == expected.shape and field.dtype == expected.dtype
                    assert np.isfinite(expected).all()
                    if field.dtype.kind in "biu":
                        np.testing.assert_array_equal(field, expected, err_msg=key)
                        errors[key] = 0.
                        continue
                    errors[key] = float(np.max(np.abs(field-expected)))
                    tol = 3.e-14 if key.startswith("matrix_") else 5.e-13
                    np.testing.assert_allclose(field, expected, rtol=tol, atol=tol, equal_nan=False)
        report["validated"] = True
    finally:
        with (output / f"{name}-{label}.json").open("x") as stream:
            json.dump(report, stream, allow_nan=False, indent=2, sort_keys=True)
    print(name, label, len(fields), "arrays, max absolute error", max(errors.values(), default=0.))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        main(sys.argv[1], Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[2] == "--faces":
        main(sys.argv[1], Path(sys.argv[3]), True)
    else:
        raise SystemExit("usage: multilevel.py DEVICE [--faces] RESULTS")
