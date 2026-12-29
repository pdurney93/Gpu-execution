# SPDX-License-Identifier: AGPL-3.0-only
"""Alternate fresh and persistent DarcyWarp solves in isolated GPU processes."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, thread_time

import numpy as np

from profile_vulkan import SolveRanges
from benchmark_device import NativeGraphs, adapter_key, changes, check_pointwise, conditions, cool, emit, receive
from model_workflows import check_darcy, darcy_case, darcy_options


def tracked_revision(root, path):
    """An exported model inside an unrelated checkout has no solver revision."""
    if not shutil.which("git"):
        return None
    tracked = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", path],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if tracked.returncode:
        return None
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def check_device(info, levels, graph):
    """Verify the device-only branch separately from the default independent audit."""
    history = info["linear_history"]
    if not (info["converged"] and info["physical_acceptance"]["production_accepted"]
            and info["acceptance_mode"] == "device" and not info["independent_audit_performed"]
            and info["independent_acceptance_seconds"] == 0
            and info["krylov_method"] == "FGMRES" and info["npf_layout"] == "packed"
            and history and all(row["true_residual"] <= row["target"] for row in history)):
        raise ValueError("device acceptance, timing scope or true residual failed")
    controls = info["multigrid"]["controls"]
    if (controls["levels"] != levels or controls["use_cuda_graph"] != graph
            or info["fgmres_graph_solves"] != (len(history) if graph else 0)):
        raise ValueError("unexpected hierarchy or graph fallback")


def readback_summary(history):
    fields = ("iterations", "restarts", "true_residual", "target", "device_restart",
              "restart_graph_error", "scalar_readbacks", "stopping", "initial_residual")
    return [{key: row.get(key) for key in fields} for row in history]


def layout_fixture(root, target, physical):
    """Reindex just the packed hierarchy in a private copy of revision 10ce6aef."""
    source = Path("DARCY_WARP_PACKAGE/solvers/npf662_packed.py")
    original = (root / source).read_bytes()
    if sha256(original).hexdigest() != "926d4d3181ef8c9bb8617cb8001ebf9632fffc5fb9f1fa9a9c00a212ede4de81":
        raise ValueError("layout experiment requires the qualified packed solver source")
    for directory in ("DARCY_WARP_PACKAGE", "working_tests", "tests/working_tests"):
        if (root / directory).is_dir():
            shutil.copytree(root / directory, target / directory,
                            ignore=shutil.ignore_patterns("__pycache__"))
    text = original.decode().replace("direction_major = wp.get_device(w.device).is_cuda",
                                     "direction_major = True")
    if physical:
        # Warp kernels now address [direction, cell] directly. NumPy topology
        # construction and every mathematical expression stay in source order.
        kernels, model = text.split("def _level(")
        kernels = kernels.replace("weights.shape[1]", "weights.shape[0]").replace("w.shape[1]", "w.shape[0]")
        kernels = re.sub(r"\b(adj|weights|w)\[([ipj]), ([^\]]+)\]", r"\1[\3, \2]", kernels)
        kernels = kernels.replace("coarse_weights, p, a,", "coarse_weights, a, p,")
        text = kernels + "def _level(" + model.replace("device).transpose()", "device)")
    (target / source).write_text(text)


def worker(args, root):
    mode = args.worker
    native = mode.startswith("cuda")
    graph = mode.endswith("-on")
    device = ("cuda:" if native else "vulkan:") + str(args.ordinal)
    package = root / "DARCY_WARP_PACKAGE"
    if not native:
        os.environ.update(GPU_EXECUTION_SOURCES=str(package), GPU_EXECUTION_DEVICE=device,
                          GPU_EXECUTION_RUNTIME="portable", GPU_EXECUTION_GPU_ONLY="1",
                          WARP_CHECKED="1", WARP_IMPORT_ROOTS=str(package), WARP_ORDERED="0",
                          WARP_FLOAT="f64")
        os.environ.pop("WARP_ONLY_KERNELS", None)
    start = perf_counter()
    import warp as wp
    if ("Rust" in getattr(wp, "__implementation__", "")) == native or wp.__version__ != "1.17.0":
        raise RuntimeError(f"unexpected runtime in {sys.executable}")
    if native:
        wp.config.enable_backward = False
    wp.init()
    adapter = adapter_key(wp, device)
    if not adapter:
        raise RuntimeError("a physical GPU with an identifiable PCI address is required")
    runtime_s = perf_counter() - start
    sys.path[:0] = [str(root), str(root / "tests")]
    start = perf_counter()
    from working_tests.validate_npf662_confined import make_gpu_model
    options = darcy_options(args.levels, graph)
    if not native:
        options["npf_vulkan"] = "importer"
    if args.device_acceptance:
        options["acceptance_mode"] = "device"
    tiled = mode.startswith("cuda-tiled-")
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
    # Pin the graph controls even when the checkout has a newer auto policy.
    options["npf_newton_controls"] = NPF662NewtonControls(
        tiled_reductions=tiled, reuse_trial_state=True)
    if args.restart:
        options["krylov_restart"] = args.restart
    case = darcy_case(args.grid, args.contrast)
    import_s = perf_counter() - start
    initial = case.initial.copy()
    reference = np.load(args.heads, allow_pickle=False)
    cuda_graphs = NativeGraphs(wp) if native else None

    def stats():
        if native:
            return cuda_graphs.counters()
        return dict(**wp.device_stats(device), **wp.graph_stats())

    emit("ready", adapter=adapter, runtime_sha256=sha256(Path(wp.__file__).read_bytes()).hexdigest(), runtime_init_s=runtime_s, model_import_s=import_s,
         initial_sha256=sha256(initial.tobytes()).hexdigest(),
         translation=wp.translation_stats() if hasattr(wp, "translation_stats") else None,
         sweeps=os.environ.get("GPU_EXECUTION_SWEEPS") if not native else None,
         pointwise=os.getenv("GPU_EXECUTION_POINTWISE", "off") if not native else None,
         typed_reads=os.environ.get("GPU_EXECUTION_TYPED_READS") if not native else None,
         execution={key: value for key, value in os.environ.items() if key in (
             "GPU_EXECUTION_COMPILER", "GPU_EXECUTION_GROUP_TRANSFERS", "GPU_EXECUTION_TYPED_REPLAY", "GPU_EXECUTION_CONTRACT", "GPU_EXECUTION_TRANSACTIONS", "GPU_EXECUTION_SCAN",
             "GPU_EXECUTION_REDUCER", "GPU_EXECUTION_STRUCTURED_SHADER")} if not native else None,
         packed_sha256=sha256((package / "solvers/npf662_packed.py").read_bytes()).hexdigest(),
         sequences=os.environ.get("GPU_EXECUTION_SEQUENCES") if not native else None,
         indirect=os.environ.get("GPU_EXECUTION_INDIRECT", "auto") if not native else None,
         device=device, graph_supported=bool(wp.is_conditional_graph_supported()))
    ranges = SolveRanges(args.nvtx and not native)
    persistent = None
    reused = 0
    with ExitStack() as stack:
        for line in sys.stdin:
            kind = line.strip()
            if kind == "exit":
                break
            if kind not in ("fresh", "persistent"):
                raise ValueError(kind)
            wp.synchronize_device(device)
            before = stats()
            start = perf_counter()
            with ExitStack() as fresh:
                created = kind == "fresh" or persistent is None
                if created:
                    owner = fresh if kind == "fresh" else stack
                    case.initial = initial.copy()
                    model = owner.enter_context(make_gpu_model(case=case, device=device))
                    if kind == "persistent":
                        persistent = model
                else:
                    model = persistent
                    reused += 1
                    model.update_initial_head(initial.copy())
                wp.synchronize_device(device)
                setup = perf_counter() - start
                pre = stats()
                profiling = args.profile and not native
                if profiling:
                    wp.start_execution_profile()
                cpu = thread_time()
                ranges.start()
                tick = perf_counter()
                heads, info = model.solve(**options)
                wp.synchronize_device(device)
                solve = perf_counter() - tick
                ranges.stop()
                thread = thread_time() - cpu
                profile = wp.stop_execution_profile() if profiling else None
                post = stats()
            wp.synchronize_device(device)
            wall = perf_counter() - start
            final = stats()
            verification = perf_counter()
            if args.device_acceptance:
                check_device(info, args.levels, graph)
            else:
                check_darcy(info, args.levels, graph)
            if info.get("sparse_recovery_solves", 0):
                raise ValueError("unexpected sparse recovery")
            if bool(info["tiled_reductions"]) != tiled:
                raise ValueError("unexpected metric reduction path")
            counters = changes(pre, post)
            if graph and counters["replays"] < info["fgmres_graph_solves"]:
                raise ValueError("restart graph was requested but not replayed")
            # Some versions lazily capture another graph on the first reuse.
            if graph and (info["multigrid"]["graph_capture_failed"]
                          or (created and not counters["captures"])
                          or (not created and reused > 1 and counters["captures"])):
                raise ValueError("graph capture failed or persistent recapture continued after warm-up")
            if not graph and (counters["captures"] or counters["replays"]):
                raise ValueError("unexpected graph work in the disabled control")
            if not native and counters["dispatches"] <= 0:
                raise ValueError("missing physical device work")
            if not created and not info["workspace_reused"]:
                raise ValueError("persistent solve rebuilt its workspace")
            values = heads[case.active != 0]
            np.testing.assert_allclose(values, reference, atol=1.e-8, rtol=0., equal_nan=False)
            mg = info["multigrid"]
            timing = {k: info[k] for k in (
                "numerical_solution_seconds", "numerical_setup_seconds", "reference_setup_seconds",
                "independent_acceptance_seconds", "solution_retrieval_seconds",
                "krylov_synchronization_seconds")}
            peak = wp.get_mempool_used_mem_high(device) if native else final["peak_bytes"]
            audit = info["physical_acceptance"] if args.device_acceptance else info["independent_acceptance"]
            emit("solve", kind=kind, created=created, profile=profile, setup_s=setup, solve_s=solve, wall_s=wall,
                 construction_s=setup if created else 0., restore_s=0. if created else setup,
                 recaptured=bool(not created and counters["captures"]),
                 main_thread_s=thread, model_times=timing, peak_bytes=peak,
                 verification_s=perf_counter() - verification,
                 retained_bytes=final.get("allocated_bytes"), solve_counters=counters,
                 workflow_counters=changes(before, final), layout=info["npf_layout"],
                 history=readback_summary(info["linear_history"]), restart=info["krylov_restart"],
                 hierarchy={k: mg[k] for k in ("controls", "smoother", "cycle_kind", "precision",
                            "unknowns", "actual_levels", "storage_order", "hierarchy_reused",
                            "graph_capture_failed", "applications", "cycles", "allocated_device_bytes")},
                 tiled=bool(info["tiled_reductions"]), workspace_reused=info["workspace_reused"], preconditioner=info["preconditioner"],
                 graphs=info["fgmres_graph_solves"], readbacks=info["krylov_scalar_readbacks"],
                 accepted=bool(audit["production_accepted" if args.device_acceptance else "independent_accepted"]),
                 acceptance_mode=options["acceptance_mode"], independent_audit_performed=not args.device_acceptance,
                 residuals={k: audit.get(k) for k in ("physical_rms", "physical_max", "relative_cell_imbalance",
                                                      "signed_imbalance", "head_residual_rms")},
                 state_sha256=sha256(values.tobytes()).hexdigest(),
                 max_error=float(np.max(np.abs(values - reference))))


def compare(args):
    modes = args.modes
    procs = {}
    metadata = {}
    samples = []
    oracle = {}
    source = args.repo / "DARCY_WARP_PACKAGE" / "solvers"
    digests = {}
    for name in ("fgmres", "packed", "newton", "kcycle"):
        file = source / f"npf662_{name}.py"
        digests[file.name] = sha256(file.read_bytes()).hexdigest()
    report = dict(shape=[3, *args.grid], levels=args.levels, restart=args.restart,
                  solver_revision=tracked_revision(args.repo, "DARCY_WARP_PACKAGE/solvers/npf662_fgmres.py"),
                  platform_revision=tracked_revision(Path(__file__).resolve().parent, Path(__file__).name),
                  driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  seed=561, contrast=args.contrast, final_relative_tolerance=1.e-11, source_sha256=digests, heads_sha256=sha256(args.heads.read_bytes()).hexdigest(),
                  workers=metadata, samples=samples)
    try:
        for mode in modes:
            python = args.reference_python if mode.startswith("cuda") else sys.executable
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            if mode.startswith("cuda"):
                env.pop("PYTHONPATH", None)
            else:
                env["CUDA_VISIBLE_DEVICES"] = "-1"
                if "vulkan-pointwise-on" in modes:
                    env["GPU_EXECUTION_POINTWISE"] = "on" if mode == "vulkan-pointwise-on" else "off"
                if mode in ("vulkan-typed-on", "vulkan-packed-on"):
                    env["GPU_EXECUTION_SEQUENCES"] = "on"
                    env["GPU_EXECUTION_INDIRECT"] = "off"
                    env["GPU_EXECUTION_SWEEPS"] = "off"
                    env["GPU_EXECUTION_TYPED_READS"] = "off" if mode == "vulkan-packed-on" else "on"
                elif mode in ("vulkan-sweeps-on", "vulkan-sweeps-indirect-on"):
                    env["GPU_EXECUTION_SEQUENCES"] = "on"
                    env["GPU_EXECUTION_INDIRECT"] = "off" if mode == "vulkan-sweeps-on" else "auto"
                    env["GPU_EXECUTION_SWEEPS"] = "on"
                elif mode == "vulkan-seq-on":
                    env["GPU_EXECUTION_SWEEPS"] = "off"
                    env["GPU_EXECUTION_SEQUENCES"] = "on"
                    env["GPU_EXECUTION_INDIRECT"] = "auto"
                elif mode == "vulkan-static-on":
                    env["GPU_EXECUTION_SWEEPS"] = "off"
                    env["GPU_EXECUTION_SEQUENCES"] = "on"
                    env["GPU_EXECUTION_INDIRECT"] = "off"
                elif mode in ("vulkan-plain-on", "vulkan-physical-on", "vulkan-transpose-on"):
                    env["GPU_EXECUTION_SEQUENCES"] = "off"
                elif mode == "vulkan-base-on":
                    env["PYTHONPATH"] = str(args.vulkan_baseline.resolve(strict=True))
                    env["GPU_EXECUTION_TYPED_REPLAY"] = "off"
                    env["GPU_EXECUTION_CONTRACT"] = "reference"
                    env["GPU_EXECUTION_TRANSACTIONS"] = "off"
                    env["GPU_EXECUTION_SCAN"] = "reference"
            proc = subprocess.Popen([str(python), "-Bu", __file__, *sys.argv[1:], "--worker", mode],
                                    text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
            procs[mode] = proc
            metadata[mode] = receive(proc, "ready")
            if metadata[mode]["initial_sha256"] != metadata[modes[0]]["initial_sha256"]:
                raise ValueError("different initial heads")
            if metadata[mode]["adapter"] != metadata[modes[0]]["adapter"]:
                raise ValueError("different GPU or host")
        for kind in args.kinds:
            for rnd in range(args.repeat + 1):
                trial = {}
                pci = metadata[modes[0]]["adapter"]["pci"]
                temp = cool(args.max_temperature, pci)
                hardware = conditions(pci) if temp is not None else None
                order = modes.copy()
                if rnd:
                    shift = ((rnd - 1) // 2) % len(modes)
                    order = order[shift:] + order[:shift]
                    if rnd % 2 == 0:
                        order.reverse()
                for position, mode in enumerate(order):
                    proc = procs[mode]
                    proc.stdin.write(kind + "\n")
                    proc.stdin.flush()
                    row = receive(proc, "solve")
                    row.update(mode=mode, round=rnd, position=position, temperature_c=temp, round_start=hardware)
                    samples.append(row)
                    trial[mode] = row
                    hist = [(r["iterations"], r["restarts"]) for r in row["history"]]
                    signature = [hist, row["hierarchy"]["unknowns"], row["hierarchy"]["cycle_kind"]]
                    if oracle.setdefault("work", signature) != signature:
                        raise ValueError("iteration or multigrid histories differ")
                    print(kind, rnd, mode, round(row["solve_s"] * 1000, 2), "ms",
                          row["graphs"], "graph solves", row["readbacks"], "readbacks", flush=True)
                if "vulkan-pointwise-on" in trial and "vulkan-on" in trial:
                    check_pointwise(trial["vulkan-on"], trial["vulkan-pointwise-on"], "solve_counters")
        summary = {}
        for kind in args.kinds:
            times = {}
            numerical = {}
            for mode in modes:
                group = [s for s in samples if s["kind"] == kind and s["mode"] == mode and s["round"]]
                times[mode] = [s["solve_s"] for s in group]
                numerical[mode] = [s["model_times"]["numerical_solution_seconds"] for s in group]
                entry = dict(numerical_s=median(numerical[mode]),
                             median_s=median(times[mode]), wall_s=median(s["wall_s"] for s in group),
                             setup_s=median(s["setup_s"] for s in group),
                             verification_s=median(s["verification_s"] for s in group),
                             peak_bytes=max(s["peak_bytes"] for s in group),
                             phases_s={name: median(s["model_times"][name] for s in group)
                                       for name in group[0]["model_times"]})
                summary.setdefault(kind, {})[mode] = entry
            if "cuda-on" in times:
                for mode in modes:
                    summary[kind][mode]["numerical_throughput_over_graph_cuda"] = median(
                        a / b for a, b in zip(numerical["cuda-on"], numerical[mode], strict=True))
                    summary[kind][mode]["throughput_over_graph_cuda"] = median(
                        a / b for a, b in zip(times["cuda-on"], times[mode], strict=True))
        report["summary"] = summary
        print(json.dumps(summary))
    finally:
        for proc in procs.values():
            proc.stdin.close()
        for proc in procs.values():
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
        with args.output.open("x") as stream:
            json.dump(report, stream, separators=(",", ":"), allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--grid", type=int, nargs=2, default=[9, 17])
    parser.add_argument("--ordinal", type=int, default=0)
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--restart", type=int)
    parser.add_argument("--contrast", type=float, default=1.,
                        help="symmetric log10 conductivity range, use 2 for the 161 x 257 restart case")
    parser.add_argument("--nvtx", action="store_true", help="mark each Vulkan solve for Nsight Systems")
    parser.add_argument("--device-acceptance", action="store_true",
                        help="use device physical acceptance and still check every true residual and reference head")
    parser.add_argument("--profile", action="store_true", help="diagnostic portable host times, preserves optimized paths")
    parser.add_argument("--max-temperature", type=int)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--kinds", nargs="+", choices=["fresh", "persistent"], default=["fresh", "persistent"])
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    modes = ["cuda-on", "cuda-off", "vulkan-on", "vulkan-off"]
    extras = ["vulkan-seq-on", "vulkan-plain-on", "vulkan-static-on", "vulkan-base-on"]
    extras.extend(["cuda-tiled-on", "cuda-tiled-off"])
    extras.extend(["vulkan-typed-on", "vulkan-packed-on"])
    extras.extend(["vulkan-sweeps-on", "vulkan-sweeps-indirect-on"])
    extras.append("vulkan-pointwise-on")
    extras.extend(["vulkan-physical-on", "vulkan-transpose-on"])
    parser.add_argument("--vulkan-baseline", type=Path, help="separate portable wheel directory")
    parser.add_argument("--modes", nargs="+", choices=modes + extras, default=modes)
    parser.add_argument("--worker", choices=modes + extras, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(*args.grid, args.repeat, args.levels) < 1 or args.output.exists():
        parser.error("use positive dimensions, levels, repetitions and a new output path")
    if not np.isfinite(args.contrast) or args.contrast < 0.:
        parser.error("contrast must be finite and nonnegative")
    if len(set(args.modes)) != len(args.modes):
        parser.error("duplicate worker")
    if "vulkan-base-on" in args.modes and not args.vulkan_baseline:
        parser.error("vulkan-base-on requires --vulkan-baseline")
    if args.worker in ("vulkan-physical-on", "vulkan-transpose-on"):
        with TemporaryDirectory(prefix="packed-layout-") as temporary:
            layout_fixture(args.repo, Path(temporary), args.worker == "vulkan-physical-on")
            worker(args, Path(temporary))
    elif args.worker:
        worker(args, args.repo.resolve(strict=True))
    else:
        compare(args)


if __name__ == "__main__":
    main()
