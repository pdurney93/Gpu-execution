# SPDX-License-Identifier: AGPL-3.0-only
"""Use DarcyWarp's own V-FCG inputs, driver, acceptance and independent audit."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import time

import bench_cpu as bench
import numpy as np
import warp as wp
from host_timing import Measurement, _snapshot


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class MeasuredSolver:
    def __init__(self, solver, report):
        self.solver = solver
        self.report = report

    def build_from_fields(self, **fields):
        return self.solver.build_from_fields(**fields)

    def solve(self, **options):
        converted = hasattr(wp, "device_stats")
        wp.synchronize_device("cpu")
        if converted:
            before = wp.device_stats("cpu")
            wp.start_kernel_trace("cpu", timing=self.report["profiled"])
        timer = Measurement()
        try:
            out = self.solver.solve(**options)
            wp.synchronize_device("cpu")
            self.report["solve_timing"] = timer.finish("cpu")
        finally:
            if converted:
                self.report["trace"] = wp.stop_kernel_trace()
        if converted:
            trace = self.report["trace"]
            assert trace and all(t["completed"] and t["device"] == "cpu" and
                                 t["execution_mode"] in ("standard", "checked_parallel") for t in trace)
            after = wp.device_stats("cpu")
            self.report["counters"] = {k: after[k]-v for k, v in before.items()
                                       if k not in ("peak_bytes", "allocated_bytes")}
            self.report["peak_bytes"] = after["peak_bytes"]
        return out


def run_api(args, path, report):
    factory = bench.create_solver

    @contextmanager
    def measured(**settings):
        assert settings["backend"] == "warp" and settings["device"] == "cpu"
        with factory(**settings) as model:
            yield MeasuredSolver(model, report)

    warm = time.perf_counter()
    bench.api_run(args.output/"200-42.npz", "warp", "v-fcg", 1)
    report["warmup_s"] = time.perf_counter()-warm
    bench.create_solver = measured
    try:
        heads, stats = bench.api_run(path, "warp", "v-fcg", 1)
    finally:
        bench.create_solver = factory
    report["algorithm"] = "warp_v_fcg"
    report["stats"] = stats
    with (args.output/f"{args.method}.npy").open("xb") as stream:
        np.save(stream, heads, allow_pickle=False)
    return heads


def timed_process(command):
    """Sample Linux thread counters. These cover the whole CLI process."""
    ticks, throttle, _ = _snapshot()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    threads = {}
    start = time.perf_counter()
    with subprocess.Popen(command, stdout=subprocess.PIPE) as child:
        tasks = Path(f"/proc/{child.pid}/task")
        while True:
            try:
                stdout, _ = child.communicate(timeout=.04)
                break
            except subprocess.TimeoutExpired:
                try:
                    for task in tasks.iterdir():
                        fields = (task/"schedstat").read_text().split()
                        threads[task.name] = (int(fields[0]), int(fields[1]))
                except (OSError, ValueError, IndexError):
                    pass
        if child.returncode:
            raise RuntimeError(f"Native solver exited with status {child.returncode}")
    wall = time.perf_counter()-start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    end, final_throttle, _ = _snapshot()
    steal = None
    if ticks and end and end[0] > ticks[0]:
        steal = (end[1]-ticks[1])/(end[0]-ticks[0])
    throttled = None
    if throttle is not None and final_throttle is not None:
        throttled = (final_throttle-throttle)*1.e-6
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    timing = dict(wall_s=wall, process_cpu_s=cpu, observed_threads=len(threads),
                  sampled_scheduler_wait_s=sum(w for _, w in threads.values())*1.e-9 if threads else None,
                  sampled_scheduler_run_s=sum(r for r, _ in threads.values())*1.e-9 if threads else None,
                  vm_steal_fraction=steal, cgroup_throttled_s=throttled, maxrss_kib=after.ru_maxrss)
    return json.loads(stdout), timing


def run_native(args, path, report):
    output = args.output/f"{args.method}.npy"
    if os.path.lexists(output):
        raise FileExistsError(output)
    command = [args.binary, path, "--threads", str(args.threads),
               "--hclose", str(bench.OPTIONS["hclose"]), "--output", output]
    if args.method != "fork":
        command.extend(["--device", args.device, "--cycle", "v-fcg"])
    doc, report["process_timing"] = timed_process(command)
    report["native"] = doc
    report["algorithm"] = doc["profile"]
    assert doc["profile"] == "v-fcg" and doc["threads"] == args.threads
    assert doc["hclose"] == bench.OPTIONS["hclose"]
    assert all(0 <= doc[k] <= 1 for k in ("max_cell_ratio", "max_component_ratio", "max_budget_ratio"))
    if args.method != "fork":
        assert doc["device"] == args.device
    if args.method == "accelerated":
        assert doc["gpu"]["precision"] == "fp64" and doc["gpu"]["systems"] > 0
    report["stats"] = dict(budget_pct=doc["budget_discrepancy_pct"], residual_rms=doc["max_residual_rms"],
                           max_change=doc["max_change"], outer=doc["outer_iterations"],
                           cycles=doc["cycles"], solve_s=doc["solve_s"])
    return np.load(output, allow_pickle=False)


def run(args, report):
    assert (args.method == "converted") == hasattr(wp, "device_stats")
    assert bench.NP_FLOAT == np.float64
    start = time.perf_counter()
    path = args.output/f"{args.size}-42.npz"
    if args.method == "reference":
        for size in sorted({200, args.size}):
            dest = args.output/f"{size}-42.npz"
            if os.path.lexists(dest):
                raise FileExistsError(dest)
            assert bench.make_case(args.output, size) == dest
        report["case_build_s"] = time.perf_counter()-start
    report["case_sha256"] = checksum(path)
    if args.method == "reference":
        control = None
    else:
        control = json.loads((args.output/"reference.json").read_text())
        assert control["validated"] and control["case_sha256"] == report["case_sha256"]
    if args.binary is None:
        heads = run_api(args, path, report)
    else:
        heads = run_native(args, path, report)
    report["to_heads_s"] = time.perf_counter()-start
    stats = report["stats"]
    assert stats["cycles"] > 0 and stats["outer"] > 0 and stats["solve_s"] > 0
    report["heads_sha256"] = bench.audit(bench.load(path), heads, stats)
    if control:
        oracle = np.load(args.output/"reference.npy", allow_pickle=False)
        assert oracle.shape == heads.shape and oracle.dtype == heads.dtype
        assert hashlib.sha256(oracle.tobytes()).hexdigest() == control["heads_sha256"]
        difference = heads - oracle
        report["max_head_error_m"] = float(np.max(np.abs(difference)))
        report["rms_head_error_m"] = float(np.sqrt(np.mean(difference*difference)))
        keys = ("outer", "cycles", "levels", "check_every") if args.method == "converted" else ("outer", "cycles")
        report["matched_iterations"] = all(stats[k] == control["stats"][k] for k in keys)
        assert report["max_head_error_m"] <= 1.e-7 and report["matched_iterations"]
    report["validated"] = True
    print(args.method, args.device, stats["solve_s"], stats["outer"], stats["cycles"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("method", choices=("reference", "fork", "workspace", "converted", "accelerated"))
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=os.getenv("WARP_VFCG_SIZE", "1000"))
    parser.add_argument("--threads", type=int, default=os.getenv("WARP_VFCG_THREADS", "4"))
    args = parser.parse_args()
    if not __debug__ or args.size < 2 or args.threads < 1:
        parser.error("enable assertions and use positive threads and a side of at least two cells")
    if (args.binary is None) != (args.method in ("reference", "converted")):
        parser.error("supply a binary only for a native CLI")
    if args.method == "accelerated":
        if not re.fullmatch(r"vulkan-software|vulkan:[0-9]+", args.device):
            parser.error("select an explicit Vulkan device")
    elif args.device != "cpu":
        parser.error("the selected method is CPU only")
    report = dict(method=args.method, device=args.device, side=args.size,
                  profiled=args.method == "converted" and os.getenv("WARP_PROFILE") == "1",
                  validated=False)
    if args.method == "converted":
        report["requested_cpu_threads"] = os.getenv("GPU_EXECUTION_CPU_THREADS", "1")
    with (args.output/f"{args.method}.json").open("x") as output:
        try:
            run(args, report)
        finally:
            report["maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(report, output, allow_nan=False, indent=2)
