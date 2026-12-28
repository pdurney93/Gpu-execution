# SPDX-License-Identifier: AGPL-3.0-only
"""Match physical GPUs across separated Warp and Vulkan benchmark processes."""
from hashlib import sha256
import json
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


def changes(before, after):
    return {key: value - before[key] for key, value in after.items()
            if key not in ("peak_bytes", "allocated_bytes")}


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
