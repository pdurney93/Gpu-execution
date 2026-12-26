# SPDX-License-Identifier: AGPL-3.0-only
"""Run a pinned external model's workflow in an isolated reference or candidate process."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


def darcy(device, output, reference):
    from working_tests.validate_npf662_confined import make_case, make_gpu_model

    case = make_case(shape=(3, 9, 17), spacing=(2., 3., 1.), variant="masked",
                     end_heads=(12., 9.), contrast=(-1., 1.), source=-.2, seed=561,
                     layer_kz=(.1, .2, 3.))
    with make_gpu_model(case=case, device=device) as model:
        heads, info = model.solve(acceptance_mode="independent", npf_preconditioner="kcycle",
                                  npf_final_relative_tolerance=1.e-11, npf_layout="packed",
                                  npf_krylov_method="fgmres")
    assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
    assert info["krylov_method"] == "FGMRES" and info["npf_layout"] == "packed"
    assert all(row["true_residual"] <= row["target"] for row in info["linear_history"])
    values = heads[case.active != 0]
    if reference:
        np.save(output / "heads.npy", values)
    else:
        np.testing.assert_allclose(values, np.load(output / "heads.npy"), atol=1.e-8, rtol=0.)


def run(model, device, output, reference):
    if model == "dw":
        darcy(device, output, reference)
    elif model == "fw":
        from test_hancock_pressure import test_masked_shoreline_lake_and_disconnected_pools
        test_masked_shoreline_lake_and_disconnected_pools(device)
    elif model == "gravity":
        import test_warp_gravity as tests
        tests.test_still_lake_and_dry_guard(device)
        tests.test_small_standing_wave_matches_discrete_midpoint_solution(device)
    elif model == "rw":
        from tests.fv3d import test_nmpfa_bdf2 as tests
        tests.test_failure_after_internal_acceptance_restores_temporal_state_and_replays(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["dw", "fw", "gravity", "rw"])
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="vulkan:0")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    root = args.repo.resolve(strict=True)
    output = args.output.resolve() / args.model
    output.mkdir(exist_ok=True, parents=True)
    manifest = output / "reference.json"
    device = "cpu" if args.reference else args.device
    package = root / {"dw": "DARCY_WARP_PACKAGE", "rw": "richardswarp"}.get(args.model, "src/floodwarp")
    if not args.reference:
        inputs = json.loads(manifest.read_text())
        os.environ.update(
            GPU_EXECUTION_SOURCES=os.pathsep.join(str(root / p) for p in inputs["sources"]),
            GPU_EXECUTION_DEVICE=device, WARP_ONLY_KERNELS=",".join(inputs["names"]),
            WARP_FLOAT="f64", WARP_IMPORT_ROOTS=str(package), WARP_CHECKED="1", WARP_ORDERED="0",
            GPU_EXECUTION_GPU_ONLY="0" if device in ("vulkan-software", "cpu") else "1",
        )
    import warp as wp
    sys.path[:0] = [str(root), str(package.parent), str(root / "tests")]
    wp.init()
    if args.reference:
        assert wp.__version__ == "1.17.0"
        names, sources = set(), set()
        launch = wp.launch

        def record(kernel, *args, **kwargs):
            path = Path(kernel.func.__code__.co_filename).resolve()
            if path.is_relative_to(root):
                sources.add(str(path.relative_to(root)))
                names.add(kernel.func.__name__)
            return launch(kernel, *args, **kwargs)

        wp.launch = record
    else:
        wp.start_kernel_trace(wp.get_device(device))
    try:
        run(args.model, device, output, args.reference)
        wp.synchronize_device(device)
    finally:
        if not args.reference:
            trace = wp.stop_kernel_trace()
            (output / "trace.json").write_text(json.dumps(trace, indent=2))
    if args.reference:
        assert names and sources
        # PCG is CPU-only in this model. Use packed FGMRES on both targets.
        # The accelerator branch updates Arnoldi state on device and uses tiled sums.
        if args.model == "dw":
            names.update({
                "masked_dot_tiles", "combine_scalar_tiled", "start_flexible_solve", "start_restart",
                "normalize_vector", "rotate_column", "back_substitute", "accumulate_correction",
                "finish_restart",
            })
        if args.model in ("fw", "gravity"):
            # Host arrays can be sliced directly. Accelerators use readback kernels.
            sources.add("src/floodwarp/_swe_readback.py")
            names.update(("_first", "_momentum", "_budget"))
        manifest.write_text(json.dumps(dict(names=sorted(names), sources=sorted(sources)), indent=2))
    else:
        assert trace and all(row["completed"] and not row["skipped_launches"] for row in trace)
        if device.startswith("vulkan"):
            assert all(row["backend"] == "vulkan" and row["software"] == (device == "vulkan-software")
                       for row in trace)
        print(sum(row["launches"] for row in trace), "launches")
    print(args.model, device, "passed")


if __name__ == "__main__":
    main()
