# SPDX-License-Identifier: AGPL-3.0-only
"""Run a pinned external model's workflow in an isolated reference or candidate process."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

import numpy as np

from benchmark_device import adapter_key


def darcy_case(grid, contrast=1.):
    from working_tests.validate_npf662_confined import make_case

    return make_case(shape=(3, *grid), spacing=(2., 3., 1.), variant="masked",
                     end_heads=(12., 9.), contrast=(-contrast, contrast), source=-.2, seed=561,
                     layer_kz=(.1, .2, 3.))


def darcy_options(levels, graph):
    from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls

    controls = NPF662KCycleControls(levels=levels, use_cuda_graph=graph)
    return dict(acceptance_mode="independent", npf_preconditioner="kcycle",
                npf_final_relative_tolerance=1.e-11, npf_layout="packed",
                npf_krylov_method="fgmres", npf_kcycle_controls=controls)


def check_darcy(info, levels, graph):
    history = info["linear_history"]
    if not (info["converged"] and info["independent_acceptance"]["independent_accepted"]
            and info["krylov_method"] == "FGMRES" and info["npf_layout"] == "packed"
            and history and all(row["true_residual"] <= row["target"] for row in history)):
        raise ValueError("DarcyWarp failed independent acceptance or a linear residual check")
    mg = info["multigrid"]
    if mg["controls"]["levels"] != levels or mg["controls"]["use_cuda_graph"] != graph:
        raise ValueError("solver settings differ from the requested controls")
    if info["fgmres_graph_solves"] != (len(history) if graph else 0):
        errors = [row.get("restart_graph_error") for row in history]
        raise ValueError(f"unexpected restart graph execution, capture errors {errors}")


def darcy(device, output, reference, *, no_cuda_graph=False, grid=(9, 17), levels=5):
    import warp as wp
    from working_tests.validate_npf662_confined import make_gpu_model

    case = darcy_case(grid)
    graph = not no_cuda_graph and device != "cpu"
    options = darcy_options(levels, graph)
    with make_gpu_model(case=case, device=device) as model:
        wp.synchronize_device(device)
        start = perf_counter()
        heads, info = model.solve(**options)
        wp.synchronize_device(device)
        solve = perf_counter() - start
    check_darcy(info, levels, graph)
    values = heads[case.active != 0]
    if reference:
        np.save(output / "heads.npy", values)
    else:
        np.testing.assert_allclose(values, np.load(output / "heads.npy"), atol=1.e-8, rtol=0.)
    return dict(solve_s=solve, iterations=[int(row["iterations"]) for row in info["linear_history"]],
                graph_solves=info["fgmres_graph_solves"], readbacks=info["krylov_scalar_readbacks"],
                unknowns=info["multigrid"]["unknowns"], cycle=info["multigrid"]["cycle_kind"],
                storage=info["multigrid"]["storage_order"])


def run(model, device, output, reference, *, no_cuda_graph=False, grid=None, levels=5):
    if model == "dw":
        return darcy(device, output, reference, no_cuda_graph=no_cuda_graph, grid=grid or (9, 17), levels=levels)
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
    parser.add_argument("--device", help="default vulkan:0, or cpu with --reference")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true",
                        help="disable DarcyWarp K-cycle graph capture and its pinned CPU buffers")
    parser.add_argument("--grid", type=int, nargs=2, metavar=("NY", "NX"),
                        help="DarcyWarp grid in each of three layers (default 9 17)")
    parser.add_argument("--levels", type=int, default=5, help="packed multigrid level cap (production 9)")
    parser.add_argument("--cuda-target", type=Path,
                        help="compare DarcyWarp solve times against a same-card CUDA timing report")
    parser.add_argument("--repeat", type=int, default=0,
                        help="time additional untraced runs after verification and warm-up")
    args = parser.parse_args()
    if args.no_cuda_graph and args.model != "dw":
        parser.error("--no-cuda-graph only applies to dw")
    if args.grid and (args.model != "dw" or min(args.grid) < 2):
        parser.error("--grid requires dw and two dimensions of at least 2")
    if args.levels < 1:
        parser.error("use a positive hierarchy depth")
    if args.repeat < 0:
        parser.error("--repeat requires a nonnegative count")
    device = args.device or ("cpu" if args.reference else "vulkan:0")
    if args.reference and device != "cpu" and not re.fullmatch(r"cuda:[0-9]+", device):
        parser.error("use cpu or cuda:N with --reference")
    if not args.reference and device.startswith("cuda:"):
        parser.error("use --reference for native CUDA comparisons")
    if args.cuda_target and (args.model != "dw" or args.reference or not args.repeat
                             or not re.fullmatch(r"vulkan:[0-9]+", device)):
        parser.error("--cuda-target requires dw, --repeat and a physical Vulkan device")
    root = args.repo.resolve(strict=True)
    output = args.output.resolve() / args.model
    output.mkdir(exist_ok=True, parents=True)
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
    if ("Rust" in getattr(wp, "__implementation__", "")) == args.reference:
        parser.error("use separate GPU Execution and NVIDIA Warp environments")
    if args.reference and device.startswith("cuda:"):
        wp.config.enable_backward = False
    sys.path[:0] = [str(root), str(package.parent), str(root / "tests")]
    wp.init()
    shape = [3, *(args.grid or (9, 17))]
    adapter = None
    if args.model == "dw" and args.repeat and device.startswith(("cuda:", "vulkan:")):
        adapter = adapter_key(wp, device)
    if args.cuda_target:
        if args.cuda_target.resolve() == output / "timing.json":
            parser.error("save a separate copy of the CUDA timing report")
        target = json.loads(args.cuda_target.read_text())
        heads = output / "heads.npy"
        if not (target.get("model") == "dw" and target.get("reference")
                and target.get("device", "").startswith("cuda:")
                and adapter and adapter == target.get("adapter") and shape == target.get("shape")
                and args.no_cuda_graph == target.get("no_cuda_graph") and args.levels == target.get("levels")
                and heads.is_file() and sha256(heads.read_bytes()).hexdigest() == target.get("heads_sha256")
                and target.get("solves") and target.get("median_solve_s", 0) > 0):
            parser.error("use matching CUDA heads, host, card, grid and graph settings")
    if args.reference:
        assert wp.__version__ == "1.17.0"
    else:
        wp.start_kernel_trace(wp.get_device(device))
    try:
        run(args.model, device, output, args.reference, no_cuda_graph=args.no_cuda_graph, grid=args.grid, levels=args.levels)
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
        solves = []
        for _ in range(args.repeat + 1):
            wp.synchronize_device(device)
            before = None if args.reference else wp.launch_count(device)
            stats = wp.device_stats(device) if args.model == "dw" and not args.reference else None
            start = perf_counter()
            result = run(args.model, device, output, args.reference, no_cuda_graph=args.no_cuda_graph,
                         grid=args.grid, levels=args.levels)
            wp.synchronize_device(device)
            elapsed = perf_counter() - start
            if before is not None and wp.launch_count(device) <= before:
                raise RuntimeError("no launches during timed model run")
            samples.append(elapsed)
            if result is not None:
                if stats is not None:
                    after = wp.device_stats(device)
                    result.update({k: after[k] - stats[k] for k in ("dispatches", "synchronizations", "d2h_count")})
                solves.append(result)
        report = dict(model=args.model, device=device, reference=args.reference, no_cuda_graph=args.no_cuda_graph,
                      warmup_s=samples[0], samples_s=samples[1:], median_s=median(samples[1:]))
        if solves:
            report.update(shape=shape, adapter=adapter, levels=args.levels, solves=solves[1:],
                          heads_sha256=sha256((output / "heads.npy").read_bytes()).hexdigest(),
                          median_solve_s=median(s["solve_s"] for s in solves[1:]))
            print(f"Warm solve median {report['median_solve_s']:.6f} s")
            if args.cuda_target:
                if len({(tuple(s["iterations"]), tuple(s["unknowns"]), s["cycle"])
                        for s in solves + target["solves"]}) != 1:
                    parser.error("the solvers took different iteration paths")
                ratio = report["median_solve_s"] / target["median_solve_s"]
                report.update(solve_time_over_cuda=ratio, meets_cuda_target=ratio <= 1.)
                print(f"Vulkan / CUDA solve time {ratio:.3f}x, target met: {ratio <= 1.}")
        (output / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"Warm median {report['median_s']:.6f} s")
    print(args.model, device, "passed")


if __name__ == "__main__":
    main()
