# SPDX-License-Identifier: AGPL-3.0-only
"""Linux timing diagnostics for the original model and converted host tests."""
from pathlib import Path
import time


def _snapshot():
    ticks = None
    throttled = None
    threads = {}
    try:
        fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
        if len(fields) == 8:
            ticks = (sum(map(int, fields)), int(fields[-1]))
        for thread in Path("/proc/self/task").iterdir():
            try:
                parts = (thread / "schedstat").read_text().split()
                threads[thread.name] = (int(parts[0]), int(parts[1]))
            except (OSError, ValueError, IndexError):
                continue
    except (OSError, ValueError, IndexError):
        pass
    try:
        for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
            if line.startswith("throttled_usec "):
                throttled = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return ticks, throttled, threads


class Measurement:
    """Separate process CPU cost from elapsed time and availability estimates."""

    def __init__(self):
        self.ticks, self.throttle, self.threads = _snapshot()
        self.process = time.process_time()
        self.start = time.perf_counter()

    def finish(self, device):
        wall = time.perf_counter() - self.start
        process = time.process_time() - self.process
        ticks, throttle, threads = _snapshot()
        share = None
        throttled = None
        if ticks and self.ticks and ticks[0] > self.ticks[0]:
            share = (ticks[1]-self.ticks[1]) / (ticks[0]-self.ticks[0])
            if not 0. <= share <= 1.:
                share = None
        if throttle is not None and self.throttle is not None and throttle >= self.throttle:
            throttled = (throttle-self.throttle)*1.e-6
        run = 0
        delay = 0
        observed = 0
        for name, (r, w) in threads.items():
            if name in self.threads:
                old_r, old_w = self.threads[name]
                if r >= old_r and w >= old_w:
                    run += r-old_r
                    delay += w-old_w
                    observed += 1
        adjusted = None
        lost = None
        # Weight by runnable time across live threads. Summing worker
        # delays directly would subtract overlapping waits multiple times.
        if device in ("cpu", "vulkan-software") and observed and run and share is not None:
            exposure = min(wall, (run+delay)*1.e-9)
            lost = exposure * (1. - (run/(run+delay)) * (1. - share))
            # CPU service already omits descheduling. VM-wide steal may
            # fall on other vCPUs, so it cannot reduce the service floor.
            lost = min(lost, max(0., wall-process/observed))
            adjusted = wall - lost
        return dict(wall_s=wall, process_cpu_s=process,
                    scheduler_run_s=run*1.e-9 if observed else None,
                    scheduler_wait_s=delay*1.e-9 if observed else None,
                    observed_threads=observed, vm_steal_fraction=share,
                    cgroup_throttled_s=throttled, estimated_lost_s=lost,
                    estimated_uncontended_s=adjusted)


def launch_policy(wp, device):
    if not hasattr(wp, "tuning_profile") or not device.startswith("vulkan"):
        return {}
    status = wp.tuning_profile(device)
    profile = status["profile"]
    return dict(cache=status["cache"], enabled=status["enabled"], fixed=status["fixed"],
                runtime=profile["hardware"]["runtime"], choices=len(profile["choices"]),
                adjusted_launches=status["adjusted_launches"])


def report(directory):
    """Keep separate intervals, including failed comparisons and partial runs."""
    import json
    patterns = ("confined-pcg-*.json", "canterbury-100m-*.json", "nmpfa-*.json",
                "confined_pcg-*.json", "confined_kcycle-*.json", "unconfined_picard_kcycle-*.json",
                "npf_fgmres_*.json", "solute_*.json", "fv1_*.json", "fv2-restart-*.json",
                "fv1-native-*.json", "hancock-structures-*.json",
                "hancock-channel-*.json",
                "receipts-*.json", "sfr2-waves-*.json", "sfr-history-*.json",
                "sfr-extra-*.json", "npf-history-*.json", "exchange-controls-*.json",
                "packed_cycle_*.json", "krylov_*.json", "lines-*.json", "test_*.json",
                "quadrature-*.json")
    for pattern in patterns:
        for path in sorted(directory.glob(pattern)):
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or "device" not in data:
                continue
            # The deliberate FGMRES versus PCG control reuses the FGMRES
            # measurements. Count the original execution only once.
            if data.get("scenario", "").endswith("-vs-pcg"):
                continue
            mode = data["device"]
            if path.name.endswith("-reference.json"):
                mode = "Warp CPU"
            elif mode == "cpu":
                diagnostic = any(item.get("cpu_reference_sums") for item in data.get("trace", []))
                mode = "Rust CPU input-order control" if diagnostic else "Rust CPU"
            items = data.get("columns", data.get("runs", data.get("cases", [data])))
            layouts = set()
            for index, item in enumerate(items):
                key = next((k for k in ("solve_timing", "workflow_timing", "end_to_end_timing")
                            if k in item), None)
                if key is None:
                    continue
                row = dict(case=data["scenario"], method=mode, validated=data["validated"],
                           interval="solve" if key == "solve_timing" else "workflow",
                           iterations=item.get("iterations", item.get("steps")), **item[key])
                if "scope" in data:
                    row["scope"] = data["scope"]
                if "settings" in data:
                    row["settings"] = data["settings"]
                elif "precision" in data and isinstance(data["precision"], dict):
                    row["settings"] = data["precision"]
                if "runs" in data or "cases" in data:
                    row["run"] = index
                if "cases" in data:
                    row.update(subcase=item["name"], validated=item["passed"], settings=item["options"])
                if "layout" in item:
                    layout = item["layout"]
                    row["layout"] = layout
                    # Each layout is constructed once, even across restarts.
                    setup = data.get("setup")
                    if isinstance(setup, dict) and layout in setup and layout not in layouts:
                        row["layout_setup"] = setup[layout]
                        layouts.add(layout)
                # Keep counters and error metrics at the scope that produced
                # them. A workflow total cannot be attributed to each step.
                for field in ("duration_s", "layers", "tuning", "execution", "receipts", "calls",
                              "balance_m3", "be_steps", "bdf2_steps", "restarts", "graph_solves",
                              "construction_and_upload_s", "krylov_iterations", "balance_m3_day",
                              "compilation_s", "graph_capture_s", "counters", "stats", "seconds",
                              "process_maxrss", "signed_imbalance", "maximum_residual", "residual",
                              "metrics", "max_errors", "max_error", "budget", "rejected"):
                    if field in item:
                        row[field] = item[field]
                # High-water marks are absolute. A difference of two peaks
                # (such as a workflow stats delta) is not a memory reading.
                for source in ("final", "counters"):
                    stats = item.get(source)
                    if isinstance(stats, dict) and stats.get("peak_bytes") is not None:
                        row["peak_engine_bytes"] = stats["peak_bytes"]
                        break
                # A channel receipt has a single measured solve. Keep
                # setup and high-water marks separate from its counters.
                if "runs" in data and len(items) == 1:
                    for field in ("construction_and_upload_s", "warmup_and_restore_s",
                                  "warmup_compilation_s", "process_maxrss"):
                        if field in data:
                            row.setdefault(field, data[field])
                    if "end_to_end_s" in data:
                        row.setdefault("seconds", {}).setdefault("end_to_end", data["end_to_end_s"])
                    peak = data.get("counters", {}).get("peak_bytes")
                    if peak is not None:
                        row.setdefault("peak_engine_bytes", peak)
                yield row


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(list(report(Path(sys.argv[1]))), indent=2, allow_nan=False))
