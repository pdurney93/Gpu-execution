# SPDX-License-Identifier: AGPL-3.0-only
"""Reverse-order same-card graph trials with verification outside each interval."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from benchmark_device import adapter_key, changes, cool

CASES = ["add", "axpy", "triad", "dot", "stencil", "gather", "relax",
         "project", "smooth", "flux", "water"]
GENERATED = {
    "add": ("generated", "f4f33c73219cf0fa1ca8434a3e5af1455c45a1e62c45ef360818c0fb1a205341"),
    "prolong": ("generated_prolong", "bd8fc71e8d6c9bd9969828ef89200f6b88d052945463db8914d892924b5eb173"),
    "direction": ("generated_direction", "56bdcb150443c588b0ac9497d99a7c876f0f06137ad80612cb8b0d7cdaca8ed0"),
}
SOURCES = Path(__file__).with_name("vulkan_cases.py").resolve()


def vectors(n):
    i = np.arange(n, dtype=np.int64)
    return (1. + (i % 127) / 1024., 0.5 + (i % 31) / 512.,
            np.column_stack(((197*i+23) % n, (67*i+11) % n)).astype(np.int32))


def oracle(n, kind, reps):
    x, y, keys = vectors(n)
    z = x.copy()
    if kind == "add":
        z += reps*x
    elif kind == "prolong":
        z += (reps/8)*y[keys.ravel()[:n]]
    elif kind == "direction":
        for _ in range(reps):
            z = x + z/8
    elif kind == "axpy":
        z += (reps/8)*x
    elif kind == "triad":
        z = x + 0.125*y
    elif kind == "gather":
        z += (reps/8)*(x[keys[:, 0]] + x[keys[:, 1]])
    elif kind == "stencil":
        for stride, width in [(1, 37), (37, 1147), (1147, n)]:
            count = max(0, n-stride)
            delta = (x[stride:] - x[:count])*(reps/8)
            if stride < 1147:
                delta[np.arange(count) % width >= width-stride] = 0.
            z[:count] += delta
            z[stride:] -= delta
    elif kind in ("relax", "smooth"):
        for _ in range(reps*(5 if kind == "smooth" else 1)):
            for start in (2, 1):
                z[start:n-1:2] = (z[start-1:n-2:2]+z[start+1:n:2])*0.25 + x[start:n-1:2]*0.5
    elif kind in ("water", "flux"):
        for _ in range(reps if kind == "water" else 1):
            speed = np.abs(y/z) + np.sqrt(9.80665*z)
            f = y.copy()
            f[:-1] = ((y[1:]+y[:-1])-np.maximum(speed[1:], speed[:-1])*np.diff(z))*0.5
            z[1:] -= np.diff(f)/64.
        if kind == "flux":
            z = f
    elif kind in ("dot", "tree", "project"):
        if kind == "project":
            z -= x*(reps/8)
        terms = x*(z if kind == "project" else y)
        # The dyadic fixtures keep the products and partial sums exact.
        z = np.append(z, terms.sum())
    else:
        raise ValueError(kind)
    return z


def repositories(args):
    paths = []
    for name in ("darcy", "flood"):
        path = getattr(args, name)
        if path:
            paths.extend(["--" + name, str(path.resolve(strict=True))])
    return paths


def worker(args):
    cuda = args.worker == "cuda"
    device = ("cuda:" if cuda else "vulkan:") + str(args.ordinal)
    sources = [SOURCES]
    if args.darcy:
        sources.append(args.darcy / "DARCY_WARP_PACKAGE")
        sys.path.insert(0, str(args.darcy))
    if args.flood:
        sources.append(args.flood / "src/floodwarp")
        sys.path.insert(0, str(args.flood / "src"))
    if not cuda:
        if len(sources) > 1:
            os.environ["WARP_IMPORT_ROOTS"] = os.pathsep.join(map(str, sources[1:]))
        os.environ.update(GPU_EXECUTION_RUNTIME="portable", GPU_EXECUTION_DEVICE=device,
                          GPU_EXECUTION_GPU_ONLY="1", WARP_CHECKED="1", WARP_FLOAT="f64",
                          WARP_ORDERED="0", GPU_EXECUTION_SOURCES=os.pathsep.join(map(str, sources)))
    init = perf_counter_ns()
    import warp as wp
    if wp.__version__ != "1.17.0" or cuda == ("Rust" in getattr(wp, "__implementation__", "")):
        raise RuntimeError("wrong runtime")
    if cuda:
        wp.config.enable_backward = False
    wp.init()
    import vulkan_cases as k
    adapter = adapter_key(wp, device)
    if not adapter:
        raise RuntimeError("no physical GPU")
    n = args.n
    host_x, host_y, host_keys = vectors(n)
    x, y, indices = (wp.array(v, device=device) for v in (host_x, host_y, host_keys))
    z = wp.empty_like(x)
    application = {}
    digests = {}
    if args.darcy:
        from DARCY_WARP_PACKAGE.solvers import npf662_packed
        parent = wp.array(host_keys.ravel()[:n].copy(), device=device)
        application["prolong"] = npf662_packed._prolong, [z, parent, y, wp.float64(0.125)]
        digests["prolong"] = sha256(Path(npf662_packed.__file__).read_bytes()).hexdigest()
    if args.flood:
        from floodwarp import _surface_pressure
        stats = wp.array(np.array([0., 1., 4.]), device=device)
        application["direction"] = _surface_pressure._direction, [x, z, y, stats]
        digests["direction"] = sha256(Path(_surface_pressure.__file__).read_bytes()).hexdigest()
    del host_x, host_y, host_keys
    tmp = wp.empty_like(x)
    sums = []
    length = n
    while length > 1:
        length = (length + 255)//256
        sums.append(wp.empty(length, dtype=wp.float64, device=device))
    if cuda:
        start_event = wp.Event(device=device, enable_timing=True)
        end_event = wp.Event(device=device, enable_timing=True)
    wp.synchronize_device(device)
    print("VKPROBE", json.dumps(dict(adapter=adapter, sources=digests, init_ns=perf_counter_ns()-init,
                                    translation=wp.translation_stats() if not cuda else None)), flush=True)
    commands = []
    for line in sys.stdin:
        fields = line.strip().split()
        if fields == ["exit"]:
            break
        if fields != ["run"]:
            kind, count, mode = fields
            ops = dict(add=(k.add, [x, z]), axpy=(k.axpy, [x, z]),
                       triad=(k.triad, [x, y, z]), stencil=(k.stencil, [x, z]),
                       gather=(k.gather, [x, indices, z]), flux=(k.flux, [z, y, tmp]),
                       dot=(k.dot, [x, y, tmp]), project=(k.project, [x, z, tmp]))
            ops.update(application)
            commands = []
            if kind in ("relax", "smooth"):
                for _ in range(5 if kind == "smooth" else 1):
                    for colour in (0, 1):
                        commands.append((k.relax, n, [x, z, colour]))
            elif kind == "water":
                commands.extend([(k.flux, n, [z, y, tmp]), (k.update, n, [z, tmp])])
            else:
                kernel, inputs = ops[kind]
                commands.append((kernel, n, inputs))
                if kind in ("dot", "project"):
                    source = tmp
                    for dst in sums:
                        commands.append((k.reduce_ordered, dst.size, [source, dst]))
                        source = dst
            commands *= int(count)
            wp.copy(z, x)
            wp.synchronize_device(device)
            tick = perf_counter_ns()
            for kernel, size, inputs in commands[:len(commands)//int(count)]:
                wp.launch(kernel, size, inputs=inputs, device=device, block_dim=128)
            wp.synchronize_device(device)
            prepare = perf_counter_ns()-tick
            # Inspect the selected replay compiler before graph recording.
            # Reset z before each timed solve, including the first one.
            evidence = None
            if args.worker == "candidate" and kind in application:
                wp.start_execution_profile()
                kernel, inputs = application[kind]
                wp.launch(kernel, n, inputs=inputs, device=device, block_dim=128)
                wp.synchronize_device(device)
                evidence = wp.stop_execution_profile()
                if sum(row.get("typed_replay", 0) for row in evidence.values()) != 1:
                    raise RuntimeError(f"typed replay was not selected for {kind} {evidence}")
            tick = perf_counter_ns()
            if mode == "graph":
                with wp.ScopedCapture(device=device) as cap:
                    for kernel, size, inputs in commands:
                        wp.launch(kernel, size, inputs=inputs, device=device, block_dim=128)
                graph = cap.graph
            record = perf_counter_ns()-tick
            print("VKPROBE", json.dumps(dict(ready=True, evidence=evidence)), flush=True)
            continue
        wp.copy(z, x)
        wp.synchronize_device(device)
        if not cuda:
            before = dict(**wp.device_stats(device), **wp.graph_stats())
        if cuda:
            wp.record_event(start_event)
        tick = perf_counter_ns()
        replayed = 0
        if mode == "graph":
            wp.capture_launch(graph)
            replayed += 1
        else:
            for kernel, size, inputs in commands:
                wp.launch(kernel, size, inputs=inputs, device=device, block_dim=128)
        submit = perf_counter_ns()-tick
        if cuda:
            wp.record_event(end_event)
        wp.synchronize_device(device)
        wall = perf_counter_ns()-tick
        if cuda:
            gpu = wp.get_event_elapsed_time(start_event, end_event)*1e6
            peak = wp.get_mempool_used_mem_high(device)
            counters = dict(replays=replayed)
        else:
            gpu = None
            after = dict(**wp.device_stats(device), **wp.graph_stats())
            counters = changes(before, after)
            if counters["replays"] != 1 or counters["dispatches"] < 1:
                raise RuntimeError("missing Vulkan graph replay")
            peak = after["peak_bytes"]
        result = (tmp if kind == "flux" else z).numpy()
        if kind in ("dot", "project"):
            result = np.append(result, sums[-1].numpy())
        result.tofile(args.checkpoint)
        row = dict(wall_ns=wall, submit_ns=submit, gpu_ns=gpu, peak_bytes=peak, counters=counters,
                   record_ns=record, prepare_ns=prepare, commands=len(commands))
        print("VKPROBE", json.dumps(row, allow_nan=False), flush=True)


def receive(proc, direct=False):
    for line in proc.stdout:
        if direct:
            return line.strip()
        if line.startswith("VKPROBE "):
            return line[8:].strip()
        print(line.rstrip(), file=sys.stderr)
    raise RuntimeError(f"worker exited {proc.wait()}")


def request(proc, line, direct=False):
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    return receive(proc, direct)


def gpu_status(pci):
    row = subprocess.check_output(["nvidia-smi", "-i", pci, "--query-gpu=temperature.gpu,clocks.gr,clocks.mem",
                                   "--format=csv,noheader,nounits"], text=True)
    return list(map(int, row.split(",")))


def run(args, scratch):
    procs = {}
    outputs = {}
    metadata = {}
    records = []
    try:
        runtimes = {"cuda": args.reference_python, "bridge": sys.executable}
        if args.candidate:
            runtimes["candidate"] = sys.executable
        for name, python in runtimes.items():
            output = scratch / f"{name}.bin"
            outputs[name] = output
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            if name == "cuda":
                env.pop("PYTHONPATH", None)
            else:
                env["CUDA_VISIBLE_DEVICES"] = "-1"
                root = args.candidate if name == "candidate" else args.bridge
                if root:
                    env["PYTHONPATH"] = str(root.resolve(strict=True))
                env["GPU_EXECUTION_TYPED_REPLAY"] = "on" if name == "candidate" else "off"
                env["GPU_EXECUTION_COMPILER"] = "flow" if name == "candidate" else "reference"
            cmd = [str(python), "-Bu", __file__, "--worker", name, "--ordinal", str(args.ordinal),
                   "--n", str(args.n), "--checkpoint", str(output), *repositories(args)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
            procs[name] = proc
            metadata[name] = json.loads(receive(proc))
        adapter = metadata["cuda"]["adapter"]
        for name in runtimes:
            if metadata[name]["adapter"] != adapter or metadata[name]["sources"] != metadata["cuda"]["sources"]:
                raise ValueError("GPU, host or model sources differ")
        for name, root in (("bridge", args.bridge), ("candidate", args.candidate)):
            if root:
                binary = root / "warp.so"
                if not binary.exists():
                    binary = root / "gpu_execution/_native/warp.so"
                metadata[name]["binary"] = sha256(binary.read_bytes()).hexdigest()
        pci = "%04x:%02x:%02x.0" % tuple(adapter["pci"])
        outputs["direct"] = scratch / "direct.bin"
        procs["direct"] = subprocess.Popen([str(args.probe), str(args.shaders), str(args.n), pci,
                                            str(outputs["direct"])], stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, text=True)
        if receive(procs["direct"], True) != "ready":
            raise RuntimeError("direct Vulkan initialization failed")
        metadata["gpu"] = subprocess.check_output(["nvidia-smi", "-i", pci,
            "--query-gpu=name,driver_version,pci.bus_id,memory.total", "--format=csv,noheader"], text=True).strip()
        repo = SOURCES.parents[1]
        if (repo / ".git").exists():
            metadata["revision"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            metadata["source_changes"] = subprocess.check_output(
                ["git", "status", "--porcelain", "--", "native/rust/vulkan-probe",
                 "platform/benchmark_direct.py", "platform/vulkan_cases.py"], cwd=repo, text=True).splitlines()
        metadata["probe_sha256"] = sha256(args.probe.read_bytes()).hexdigest()
        metadata["driver_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
        metadata["kernels"] = sha256(SOURCES.read_bytes()).hexdigest()
        metadata["shaders"] = {f.stem: sha256(f.read_bytes()).hexdigest()
                               for f in sorted(args.shaders.glob("*.spv"))}
        for case in args.cases:
            kind, _, loops = case.partition(":")
            reps = int(loops or 1)
            if kind not in CASES and kind not in metadata["cuda"]["sources"]:
                raise ValueError("unknown case or missing model repository")
            if not 1 <= reps <= 1000:
                raise ValueError(case)
            expected = oracle(args.n, kind, reps)
            if not np.isfinite(expected).all():
                raise ValueError("non-finite oracle")
            variants = ["cuda", "bridge", "direct"]
            if args.generated and kind in GENERATED:
                shader, digest = GENERATED[kind]
                if metadata["shaders"].get(shader) != digest:
                    raise ValueError("unqualified generated shader or binding layout")
                variants.append("generated")
            if args.candidate:
                variants.append("candidate")
            if kind in ("dot",):
                variants.append("tree")
            if kind in ("project", "dot"):
                variants.extend(args.folds)
            if args.control:
                variants.append("eager")
            for name in runtimes:
                reply = json.loads(request(procs[name], f"{kind} {reps} graph"))
                if not reply["ready"]:
                    raise RuntimeError("capture failed")
                if reply["evidence"]:
                    metadata[name].setdefault("preflight", {})[case] = reply["evidence"]
            # Each direct variant keeps a separate prerecorded buffer.
            for name in variants[2:]:
                if name in runtimes:
                    continue
                if name == "eager":
                    if name not in procs:
                        outputs[name] = scratch / "eager.bin"
                        proc = subprocess.Popen([str(args.reference_python), "-Bu", __file__, "--worker", "cuda",
                            "--n", str(args.n), "--ordinal", str(args.ordinal), "--checkpoint", str(outputs[name]), *repositories(args)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            env={k:v for k,v in os.environ.items() if k != "PYTHONPATH"})
                        procs[name] = proc
                        metadata[name] = json.loads(receive(proc))
                        if metadata[name]["adapter"] != adapter:
                            raise ValueError("control GPU differs")
                    captured = json.loads(request(procs[name], f"{kind} {reps} eager"))
                    reply = "ready" if captured["ready"] else "eager preparation failed"
                else:
                    if name not in procs:
                        outputs[name] = scratch / (name+".bin")
                        procs[name] = subprocess.Popen([str(args.probe), str(args.shaders), str(args.n), pci,
                                                        str(outputs[name])], stdin=subprocess.PIPE,
                                                       stdout=subprocess.PIPE, text=True)
                        if receive(procs[name], True) != "ready":
                            raise RuntimeError("variant initialization failed")
                    op = kind if name == "direct" else name
                    if name in args.folds:
                        op = name + "_" + kind
                    if name == "generated":
                        op = GENERATED[kind][0]
                    reply = request(procs[name], f"{op} {reps}", True)
                if reply != "ready":
                    raise RuntimeError(reply)
            for rnd in range(args.repeat + 1):
                if args.max_temperature:
                    cool(args.max_temperature, adapter["pci"])
                status = gpu_status(pci)
                order = variants if rnd == 0 or rnd % 2 else list(reversed(variants))
                for position, name in enumerate(order):
                    result = json.loads(request(procs[name], "run", name not in runtimes and name != "eager"))
                    actual = np.fromfile(outputs[name], dtype=np.float64)
                    tol = 2e-13 if kind in ("flux", "water") else 0.
                    np.testing.assert_allclose(actual, expected, rtol=0., atol=tol, equal_nan=False)
                    result.update(kind=kind, iterations=reps, mode=name, round=rnd, position=position,
                                  temp_c=status[0], graphics_mhz=status[1], memory_mhz=status[2],
                                  max_error=float(np.max(np.abs(actual-expected))))
                    records.append(result)
            warm = {}
            for name in variants:
                rows = [r["wall_ns"] for r in records if r["kind"]==kind and r["iterations"]==reps
                        and r["round"] and r["mode"]==name]
                warm[name] = round(float(np.median(rows))/1000., 2)
            print(args.n, case, "warm us", warm, flush=True)
            args.output.write_text(json.dumps(dict(n=args.n, metadata=metadata, samples=records),
                                              allow_nan=False, separators=(",", ":"))+"\n")
    finally:
        for proc in procs.values():
            proc.stdin.close()
        for proc in procs.values():
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--darcy", type=Path, help="DarcyWarp checkout for the prolong case")
    parser.add_argument("--flood", type=Path, help="FloodWarp checkout for the direction case")
    parser.add_argument("--bridge", type=Path, help="baseline extension or unpacked wheel directory")
    parser.add_argument("--candidate", type=Path, help="additional unpacked compiler candidate")
    parser.add_argument("--worker", choices=["cuda", "bridge", "candidate"], help=argparse.SUPPRESS)
    parser.add_argument("--n", type=int, default=100003)
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--reference-python", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--shaders", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--ordinal", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--folds", nargs="+", choices=["serial", "shared", "shuffle"], default=[],
                        help="fused 256-term folds, serial preserves order and the others use 32-way trees")
    parser.add_argument("--generated", action="store_true", help="include qualified generated SPIR-V for supported cases")
    parser.add_argument("--max-temperature", type=int)
    args = parser.parse_args()
    if not 2 <= args.n <= 8000000 or args.repeat < 1:
        parser.error("use 2 to 8,000,000 elements and at least one repetition")
    if args.worker:
        worker(args)
    elif not (args.reference_python and args.probe and args.shaders and args.output) or args.output.exists():
        parser.error("provide the reference Python, probe binary, trusted shader directory and a new output")
    else:
        with TemporaryDirectory() as scratch:
            run(args, Path(scratch))


if __name__ == "__main__":
    main()
