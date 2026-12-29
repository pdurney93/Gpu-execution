# SPDX-License-Identifier: AGPL-3.0-only
"""Match physical GPUs across separated Warp and Vulkan benchmark processes."""
from hashlib import sha256
import json
from statistics import median
import socket
import subprocess
import sys
from time import perf_counter, sleep


def adapter_key(wp, device):
    """Match Warp's domain:bus:device to Vulkan's domain:bus:device.function."""
    if device.startswith("cuda:"):
        address = wp.get_device(device).pci_bus_id
    else:
        address = next(d["pci_bus_id"] for d in wp.list_vulkan()
                       if d["selector"] == device and not d["software"])
    if not address:
        return None
    pci = [int(part, 16) for part in address.split(".")[0].split(":")]
    return dict(host=sha256(socket.gethostname().encode()).hexdigest(), pci=pci)


class CaptureTimer:
    """Observe native Warp capture without adding any stream waits."""

    def __init__(self, implementation):
        self.implementation = implementation
        self.elapsed = 0.
        self.count = 0

    def __call__(self, *args, **kwargs):
        return TimedScope(self, self.implementation(*args, **kwargs))


class TimedScope:
    def __init__(self, timer, capture):
        self.timer = timer
        self.capture = capture

    def __enter__(self):
        self.start = perf_counter()
        return self.capture.__enter__()

    def __exit__(self, *args):
        result = self.capture.__exit__(*args)
        self.timer.elapsed += perf_counter() - self.start
        if args[0] is None:
            self.timer.count += 1
        return result


class ReplayTimer:
    def __init__(self, implementation):
        self.implementation = implementation
        self.count = 0
        self.elapsed = 0.

    def __call__(self, *args, **kwargs):
        start = perf_counter()
        result = self.implementation(*args, **kwargs)
        self.elapsed += perf_counter() - start
        self.count += 1
        return result


class NativeGraphs:
    """Count calls in a dedicated native Warp benchmark worker."""

    def __init__(self, wp):
        self.capture = CaptureTimer(wp.ScopedCapture)
        self.replay = ReplayTimer(wp.capture_launch)
        wp.ScopedCapture = self.capture
        wp.capture_launch = self.replay

    def counters(self):
        return dict(captures=self.capture.count, replays=self.replay.count,
                    capture_ns=round(self.capture.elapsed * 1e9),
                    replay_ns=round(self.replay.elapsed * 1e9))


def changes(before, after):
    return {key: value - before[key] for key, value in after.items()
            if key not in ("peak_bytes", "allocated_bytes")}


def check_pointwise(control, candidate, counter_key="counters"):
    """Require bit-identical Vulkan results, even when the CUDA oracle allows tolerance."""
    if control["state_sha256"] != candidate["state_sha256"]:
        raise ValueError("pointwise fusion changed the Vulkan result")
    for sample in (control, candidate):
        counts = sample[counter_key]
        if "pointwise_replay_savings" not in counts or "pointwise_recorded_savings" not in counts:
            raise ValueError("the Vulkan build lacks pointwise replay counters")
    counts = control[counter_key]
    if counts["pointwise_recorded_savings"] or counts["pointwise_replay_savings"]:
        raise ValueError("unexpected pointwise fusion in the control")


def emit(event, **payload):
    print("WP_JSON " + json.dumps(dict(event=event, **payload), allow_nan=False), flush=True)


def receive(proc, expected):
    for line in proc.stdout:
        if line.startswith("WP_JSON "):
            row = json.loads(line[8:])
            if row.pop("event") != expected:
                raise RuntimeError("worker protocol mismatch")
            return row
        print(line.rstrip(), file=sys.stderr)
    raise RuntimeError(f"benchmark worker exited with status {proc.wait()}")


def cool(limit, pci):
    if limit is None:
        return None
    address = "%04x:%02x:%02x.0" % tuple(pci)
    for _ in range(60):
        t = int(subprocess.check_output(["nvidia-smi", "-i", address, "--query-gpu=temperature.gpu",
                                         "--format=csv,noheader,nounits"]))
        if t <= limit:
            return t
        sleep(2)
    raise RuntimeError(f"cooling required ({t} C)")


def conditions(pci):
    """Sample hardware outside solve times for same-card NVIDIA comparisons."""
    address = "%04x:%02x:%02x.0" % tuple(pci)
    keys = ["name", "pci.bus_id", "driver_version", "temperature.gpu", "clocks.sm",
            "clocks.mem", "pstate", "power.draw", "memory.used"]
    text = subprocess.check_output(["nvidia-smi", "-i", address, "--query-gpu=" + ",".join(keys),
                                    "--format=csv,noheader"], text=True)
    return dict(zip(keys, text.strip().split(", "), strict=True))


def alternate_workers(args, path, commands, metric, work_keys):
    """Run persistent workers in opposing orders, starting with a CUDA oracle."""
    workers = {}
    samples = []
    metadata = {}
    try:
        for name, (command, env) in commands.items():
            proc = subprocess.Popen(command, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True, env=env)
            workers[name] = proc
            metadata[name] = receive(proc, "ready")
        adapter = metadata["cuda"]["adapter"]
        if not adapter or any(entry["adapter"] != adapter for entry in metadata.values()):
            raise ValueError("expected the same host and physical GPU")
        work = None
        for rnd in range(args.repeat + 1):
            temperature = cool(args.max_temperature, adapter["pci"])
            hardware = conditions(adapter["pci"]) if temperature is not None else None
            trial = {}
            order = list(workers)
            if rnd > 0:
                shift = ((rnd - 1) // 2) % len(workers)
                order = order[shift:] + order[:shift]
                if rnd % 2 == 0:
                    order.reverse()
            for pos, name in enumerate(order):
                proc = workers[name]
                proc.stdin.write("run\n")
                proc.stdin.flush()
                sample = receive(proc, "solve")
                sample.update(mode=name, round=rnd, position=pos, temperature_c=temperature, round_start=hardware)
                current = tuple(sample[key] for key in work_keys)
                if work is None:
                    work = current
                if current != work:
                    raise ValueError(f"different work per solve for {work_keys}")
                samples.append(sample)
                trial[name] = sample
                print(rnd, name, round(1000 * sample[metric], 3), "ms",
                      work, flush=True)
            if "baseline" in trial and "state_sha256" in trial["vulkan"]:
                if trial["baseline"]["state_sha256"] != trial["vulkan"]["state_sha256"]:
                    raise ValueError("different Vulkan results between candidate and baseline")
            if "pointwise" in trial:
                check_pointwise(trial["vulkan"], trial["pointwise"])
    finally:
        for proc in workers.values():
            proc.stdin.close()
        for proc in workers.values():
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
    reports = {}
    for name, proc in workers.items():
        if proc.returncode:
            raise RuntimeError(f"{name} worker failed")
        reports[name] = json.loads((path / (name + ".json")).read_text())
        reports[name].pop("samples")
    times = {}
    for mode in workers:
        times[mode] = [s[metric] for s in samples if s["round"] and s["mode"] == mode]
    throughput = median(a / b for a, b in zip(times["cuda"], times["vulkan"], strict=True))
    with args.output.open("x") as stream:
        json.dump(dict(reports=reports, samples=samples, throughput=throughput),
                  stream, indent=2, allow_nan=False)
    print(f"Matched Vulkan throughput {throughput:.2%}")
