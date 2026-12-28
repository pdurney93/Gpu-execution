# SPDX-License-Identifier: AGPL-3.0-only
"""Run a pinned external model's workflow in an isolated reference or candidate process."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np


def darcy(device, output, reference, *, no_cuda_graph=False):
    from working_tests.validate_npf662_confined import make_case, make_gpu_model

    case = make_case(shape=(3, 9, 17), spacing=(2., 3., 1.), variant="masked",
                     end_heads=(12., 9.), contrast=(-1., 1.), source=-.2, seed=561,
                     layer_kz=(.1, .2, 3.))
    with make_gpu_model(case=case, device=device) as model:
        options = {}
        if no_cuda_graph:
            from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
            options["npf_kcycle_controls"] = NPF662KCycleControls(use_cuda_graph=False)
        heads, info = model.solve(acceptance_mode="independent", npf_preconditioner="kcycle",
                                  npf_final_relative_tolerance=1.e-11, npf_layout="packed",
                                  npf_krylov_method="fgmres", **options)
    assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
    assert info["krylov_method"] == "FGMRES" and info["npf_layout"] == "packed"
    assert all(row["true_residual"] <= row["target"] for row in info["linear_history"])
    values = heads[case.active != 0]
    if reference:
        np.save(output / "heads.npy", values)
    else:
        np.testing.assert_allclose(values, np.load(output / "heads.npy"), atol=1.e-8, rtol=0.)


def run(model, device, output, reference, *, no_cuda_graph=False):
    if model == "dw":
        darcy(device, output, reference, no_cuda_graph=no_cuda_graph)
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
    parser.add_argument("--no-cuda-graph", action="store_true",
                        help="disable DarcyWarp K-cycle graph capture and its pinned CPU buffers")
    parser.add_argument("--repeat", type=int, default=0,
                        help="time additional untraced candidate runs after verification and warm-up")
    args = parser.parse_args()
    if args.no_cuda_graph and args.model != "dw":
        parser.error("--no-cuda-graph only applies to dw")
    if args.repeat < 0 or (args.reference and args.repeat):
        parser.error("--repeat requires a nonnegative count and a candidate run")
    root = args.repo.resolve(strict=True)
    output = args.output.resolve() / args.model
    output.mkdir(exist_ok=True, parents=True)
    device = "cpu" if args.reference else args.device
    package = root / {"dw": "DARCY_WARP_PACKAGE", "rw": "richardswarp"}.get(args.model, "src/floodwarp")
    if not args.reference:
        # Build the complete package, including device-only branches.
        sources = [package]
        if args.model == "gravity":
            sources.append(root / "validation/warp_gravity.py")
        os.environ.pop("WARP_ONLY_KERNELS", None)
        os.environ.update(
            GPU_EXECUTION_SOURCES=os.pathsep.join(map(str, sources)),
            GPU_EXECUTION_DEVICE=device, WARP_FLOAT="f64", WARP_IMPORT_ROOTS=str(package),
            WARP_CHECKED="1", WARP_ORDERED="0",
            GPU_EXECUTION_GPU_ONLY="0" if device in ("vulkan-software", "cpu") else "1",
        )
    import warp as wp
    sys.path[:0] = [str(root), str(package.parent), str(root / "tests")]
    wp.init()
    if args.reference:
        assert wp.__version__ == "1.17.0"
    else:
        wp.start_kernel_trace(wp.get_device(device))
    try:
        run(args.model, device, output, args.reference, no_cuda_graph=args.no_cuda_graph)
        wp.synchronize_device(device)
    finally:
        if not args.reference:
            trace = wp.stop_kernel_trace()
            (output / "trace.json").write_text(json.dumps(trace, indent=2))
    if not args.reference:
        assert trace and all(row["completed"] and not row["skipped_launches"] for row in trace)
        assert all(row["device"] == device and row["launches"] > 0 for row in trace)
        if device == "cpu":
            assert all(row["backend"] == "cpu" for row in trace)
        elif device.startswith("vulkan"):
            assert all(row["backend"] == "vulkan" and row["software"] == (device == "vulkan-software")
                       for row in trace)
        print(sum(row["launches"] for row in trace), "launches")
        if args.repeat:
            samples = []
            for _ in range(args.repeat + 1):
                wp.synchronize_device(device)
                before = wp.launch_count(device)
                start = perf_counter()
                run(args.model, device, output, False, no_cuda_graph=args.no_cuda_graph)
                wp.synchronize_device(device)
                elapsed = perf_counter() - start
                if wp.launch_count(device) <= before:
                    raise RuntimeError("no launches during timed model run")
                samples.append(elapsed)
            report = dict(model=args.model, device=device, no_cuda_graph=args.no_cuda_graph,
                          warmup_s=samples[0], samples_s=samples[1:], median_s=median(samples[1:]))
            (output / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            print(f"Warm median {report['median_s']:.6f} s")
    print(args.model, device, "passed")


if __name__ == "__main__":
    main()
