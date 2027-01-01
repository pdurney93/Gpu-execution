# SPDX-License-Identifier: AGPL-3.0-only
"""Persistent local Rust/Vulkan plans for prepared finite-volume inputs.

No Warp installation is required. Enter one session per independent plan.
The Rust process owns all buffers, nonlinear steps and Krylov iterations.
Only explicitly requested fields cross the process boundary.
"""
from array import array
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import weakref
from time import perf_counter


def executable():
    """Locate the verified native wheel solver or an explicitly selected release binary."""
    configured = os.environ.get("FINITE_VOLUME_BIN")
    if configured:
        return Path(configured).resolve(strict=True)
    folder = Path(__file__).parent / "_native"
    name = "finite-volume.exe" if os.name == "nt" else "finite-volume"
    if (folder / name).exists():
        from .toolchain import native
        return native("finite-volume")
    source = Path(__file__).resolve().parents[3] / "native/rust/vulkan-solver/target/release" / name
    return source if source.is_file() else None


class _ResidentFrame:
    """Private Linux memory file for large resident schedules.

    The child opens its inherited descriptor through the existing file
    decoder. Only the parent writes, between completed worker replies.
    Retain a byte image, never a reference to mutable client fields.
    """

    def __init__(self):
        if hasattr(os, "memfd_create"):
            self.stream = os.fdopen(os.memfd_create("gpu-execution-plan"), "w+b", buffering=0)
        else:
            import tempfile
            self.stream = tempfile.TemporaryFile(dir="/dev/shm", buffering=0)
        self.path = f"/proc/self/fd/{self.stream.fileno()}"

    def replace(self, parts):
        import mmap
        import numpy as np

        length = sum(map(len, parts))
        previous = os.fstat(self.stream.fileno()).st_size
        if length > previous and hasattr(os, "posix_fallocate"):
            os.posix_fallocate(self.stream.fileno(), previous, length - previous)
        self.stream.truncate(length)
        offset = 0
        copied = 0
        with mmap.mmap(self.stream.fileno(), length) as image:
            for part in parts:
                size = len(part)
                end = offset + size
                # Compare raw bytes, including negative zero and NaN
                # payloads. Changing lengths may move all later fields.
                if size and (size < 4096 or end > previous or not np.array_equal(
                        np.frombuffer(image, dtype="u1", count=size, offset=offset),
                        np.frombuffer(part, dtype="u1"))):
                    image[offset:end] = part
                    copied += size
                offset = end
        return copied, length


def _trajectory_file():
    """Create an anonymous Linux output descriptor, including on older Python builds."""
    name = "dw-vulkan-output"
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create(name)
    else:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if not hasattr(libc, "memfd_create"):
            raise OSError("Linux memfd_create unavailable")
        create = libc.memfd_create
        create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
        create.restype = ctypes.c_int
        fd = create(name.encode("ascii"), 1)  # MFD_CLOEXEC
        if fd < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
    return os.fdopen(fd, "w+b")


def _resident_frame(parts):
    if (not parts or not parts[0].startswith(b"DWVK000M") or sys.platform != "linux"
            or not os.path.isdir("/proc/self/fd") or sum(map(len, parts)) < 1 << 20
            or os.environ.get("DW_VK_FRAME") != "shared"):
        return None
    try:
        if not hasattr(os, "memfd_create"):
            stats = os.statvfs("/dev/shm")
            if stats.f_bavail * stats.f_frsize < 2 * sum(map(len, parts)):
                return None
        return _ResidentFrame()
    except OSError:
        # Sandboxed clients can still use the original framed pipe.
        return None


class _Worker:
    """Framed local worker shared by prepared finite-volume sessions."""

    def _open(self, args, env=None, pass_fds=()):
        self._timed = False
        self._mapped_bytes = self._trajectory_bytes = 0
        self._transfer_stats = (0, 0, 0, 0)
        self._child = subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=pass_fds)
        # Bulk FP64 fields cross only at explicit output or rebind calls.
        # Linux may cap pipe growth when the user's page budget is full.
        if sys.platform == "linux":
            import fcntl

            for stream in (self._child.stdin, self._child.stdout):
                try:
                    fcntl.fcntl(stream, fcntl.F_SETPIPE_SZ, 1 << 20)
                except (AttributeError, OSError):
                    pass

    @property
    def closed(self):
        """Whether this worker can still receive requests."""
        return self._child.stdin.closed or self._child.poll() is not None

    def take_transfers(self):
        """Return bulk transfer totals since the last call and reset them.

        Counts cover staged host/device copies including fence time, outside
        the inline scalar reports. Older workers return an empty dictionary.
        No worker command or device synchronization is required.
        """
        if not self._timed:
            return {}
        upload, upload_ns, download, download_ns = self._transfer_stats
        self._transfer_stats = (0, 0, 0, 0)
        stats = dict(bulk_upload_bytes=upload, bulk_upload_seconds=upload_ns * 1.e-9,
                     bulk_download_bytes=download, bulk_download_seconds=download_ns * 1.e-9)
        if self._trajectory_bytes:
            stats.update(worker_trajectory_bytes=self._trajectory_bytes, worker_mapped_bytes=self._mapped_bytes)
            self._mapped_bytes = self._trajectory_bytes = 0
        return stats

    def _receive(self, out=None, *, split=None):
        header = self._child.stdout.readline()
        if not header:
            raise RuntimeError('Vulkan worker exited before returning a result')
        status, count, *timings = header.split()
        if timings:
            upload, upload_ns, download, download_ns = map(int, timings)
            self._transfer_stats = (
                self._transfer_stats[0] + upload, self._transfer_stats[1] + upload_ns,
                self._transfer_stats[2] + download, self._transfer_stats[3] + download_ns,
            )
            self._timed = True
        size = int(count)
        # Read requested bulk fields directly into their final storage.
        # Drain error and unexpected frames before raising so a checkpoint
        # restore can still be sent on the same connection.
        if out is not None and status == b'ok' and size == out.nbytes:
            if self._child.stdout.readinto(out) != size:
                raise RuntimeError('incomplete Vulkan result')
            return out
        if status == b"mapped":
            import mmap

            if split is None or not 0 < split <= size or self._mapped is None:
                raise RuntimeError("unexpected mapped Vulkan reply")
            fd = self._mapped.fileno()
            if os.fstat(fd).st_size < size:
                raise RuntimeError("truncated mapped Vulkan trajectory")
            data = mmap.mmap(fd, split, access=mmap.ACCESS_READ)
            self._mapping = weakref.ref(data)
            # Retain the seed as a distinct immutable bytes object. A later
            # solve may re-use the map only after all NumPy views expire.
            seed = os.pread(fd, size - split, split)
            if len(seed) != size - split:
                raise RuntimeError("incomplete mapped Vulkan seed")
            self.last_mapped_bytes = size
            self._mapped_bytes += size
            return data, seed
        if status == b"ok" and split is not None and 0 <= split <= size:
            # Keep a small rolling seed independently of the complete trajectory.
            leading = self._child.stdout.read(split)
            tail = self._child.stdout.read(size - split)
            if len(leading) != split or len(tail) != size - split:
                raise RuntimeError("incomplete Vulkan result")
            return leading, tail
        data = self._child.stdout.read(size)
        if len(data) != size:
            raise RuntimeError('incomplete Vulkan result')
        if status != b'ok':
            raise RuntimeError(data.decode())
        if out is not None or split is not None:
            raise RuntimeError('wrong Vulkan output length')
        return data

    def _call(self, command, *, out=None, split=None):
        if '\n' in command or '\r' in command:
            raise ValueError('invalid request')
        self._child.stdin.write((command+'\n').encode())
        self._child.stdin.flush()
        return self._receive(out, split=split)

    def _values(self, command, length):
        data = self._call(command)
        if len(data) != length*8:
            raise RuntimeError('wrong field length')
        values = array('d')
        values.frombytes(data)
        if sys.byteorder != 'little':
            values.byteswap()
        return values

    def close(self):
        if not self._child.stdin.closed:
            try:
                self._child.stdin.close()
            except BrokenPipeError:
                pass
        self._child.stdout.close()
        self._child.wait()
        if getattr(self, "_resident", None) is not None:
            self._resident.stream.close()
        if getattr(self, "_mapped", None) is not None:
            self._mapped.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class _InventoryCheckpoint:
    def __init__(self, plan):
        self.plan = plan
        self.slot = int(plan._values("checkpoint", 1)[0])
        self.release = weakref.finalize(self, self._release, plan, self.slot)

    @staticmethod
    def _release(plan, slot):
        if not plan.closed:
            plan._call(f"release {slot}")


class _TransientWorker(_Worker):
    def checkpoint(self):
        return _InventoryCheckpoint(self)

    def restore(self, saved):
        if saved.plan is not self or not saved.release.alive:
            raise ValueError("Inventory checkpoint belongs to another plan")
        self._call(f"restore {saved.slot}")


class LinearCheckpoint:
    """Reference to device-local inputs and accepted endpoints."""

    def __init__(self, session):
        self.session = session
        self.slot = None
        slot, size = session._call("save_linear").split()
        self.memory_bytes = int(size)
        self.slot = int(slot)
        session._retained += 1

    def close(self):
        if self.slot is None:
            return
        session = self.session
        slot, self.slot = self.slot, None
        session._retained -= 1
        if session._retired and not session._retained:
            session.close()
        elif not session.closed:
            session._call(f"free_linear {slot}")

    def __del__(self):
        try:
            self.close()
        except (OSError, RuntimeError, ValueError):
            pass


class Session(_Worker):
    """Local Vulkan plan accepting a field dictionary or archived DWVK file."""

    supports_deferred_waves = True
    supports_head_retry = True

    def __init__(self, binary, inputs, restart=24, *, lines=False, gradient_only=False, pci=None, head_pair=None,
                 tight_derivatives=None, plane_limit=None, linearize=False, prescribed_stage=False, ims=None, stage_linear_tolerance=None, stage_closure=None, routed_flow=None, allow_head_retry=False):
        env = os.environ.copy()
        env['DW_VK_REPLY_TIMINGS'] = '1'
        requested = env.pop("DW_VK_STAGE_LINEAR_TOLERANCE", None)
        if (stage_linear_tolerance is None and requested is not None
                and prescribed_stage and not linearize and ims is None):
            stage_linear_tolerance = float(requested)
        if stage_linear_tolerance is not None:
            if not prescribed_stage or ims is not None or not 0. < stage_linear_tolerance < 1.:
                raise ValueError("stage_linear_tolerance requires strict prescribed stage and a value in (0, 1)")
            env["DW_VK_STAGE_LINEAR_TOLERANCE"] = str(float(stage_linear_tolerance))
        env.pop("DW_VK_STAGE_CLOSURE", None)
        if stage_closure is not None:
            if not prescribed_stage or ims is not None or linearize or len(stage_closure) != 5:
                raise ValueError("Expected five experimental prescribed-stage forward controls")
            env["DW_VK_STAGE_CLOSURE"] = ",".join(map(str, stage_closure))
        env.pop("DW_VK_RETRY_HEADS", None)
        if allow_head_retry:
            if head_pair or ims is not None or linearize or routed_flow is None:
                raise ValueError("Head retry requires an unpaired forward solve")
            env["DW_VK_RETRY_HEADS"] = "1"
        env.pop("DW_VK_ROUTED_FLOW", None)
        if routed_flow is not None:
            if prescribed_stage or ims is not None or linearize or len(routed_flow) != 8:
                raise ValueError("Expected eight routed forward controls without IMS or prescribed stage")
            env["DW_VK_ROUTED_FLOW"] = ",".join(map(str, routed_flow))
        self.ims = ims
        env.pop("DW_VK_IMS", None)
        if ims is not None:
            env["DW_VK_IMS"] = ",".join(map(str, ims))
        env['DW_VK_PRESCRIBED_STAGE'] = str(int(prescribed_stage))
        env['DW_VK_LINEARIZE'] = str(int(linearize))
        env['DW_VK_LINES'] = str(int(lines))
        env['DW_VK_GRADIENT_ONLY'] = str(int(gradient_only))
        if pci is not None:
            env['DW_VK_PCI'] = pci
        if head_pair is not None:
            env['DW_VK_HEAD_PAIR'] = str(int(head_pair))
        if tight_derivatives is not None:
            env['DW_VK_TIGHT_DERIVATIVES'] = str(int(tight_derivatives))
        if plane_limit is not None:
            env['DW_VK_PLANE_MAX_LINEAR'] = str(int(plane_limit))
        parts = _parts(inputs, linearize=linearize)
        location = "-" if parts else Path(inputs).resolve(strict=True)
        # The paired worker decodes lossless templates. DW_VK_FRAME=raw
        # retains the original framing for cross-version diagnostics.
        encoded = None
        if parts and os.getenv("DW_VK_FRAME", "columns") == "columns":
            first = inputs["periods"][0]
            if "live_waves" in first and first["soil_count"] >= 64:
                settings = dict(soils=first["soil_count"], soil_start=first.get("soil_start", 0),
                                reaches=len(first["lake_records"]))
                encoded = _period_columns(parts, settings, initial=True)
                if encoded is not None:
                    location = "-columns"
        self._resident = _resident_frame(parts)
        descriptors = ()
        self._mapped = self._mapping = None
        env.pop("DW_VK_OUTPUT_FD", None)
        try:
            if self._resident is not None:
                self._stage_frame(parts)
                descriptors = (self._resident.stream.fileno(),)
                location = self._resident.path
            if (parts and parts[0].startswith(b"DWVK000M") and sys.platform == "linux"
                    and os.path.isdir("/proc/self/fd") and os.getenv("DW_VK_TRAJECTORY") == "mapped"):
                try:
                    self._mapped = _trajectory_file()
                except OSError:
                    pass
                else:
                    fd = self._mapped.fileno()
                    descriptors += (fd,)
                    env["DW_VK_OUTPUT_FD"] = str(fd)
            self._open(
                [Path(binary).resolve(strict=True), '--session', location, str(restart)],
                env=env, pass_fds=descriptors)
        except BaseException:
            if self._resident is not None:
                self._resident.stream.close()
            if self._mapped is not None:
                self._mapped.close()
            raise
        try:
            if parts and self._resident is None:
                self._send(encoded or parts, initial=True)
                if encoded is not None:
                    self.last_expanded_bytes = sum(map(len, parts))
                    del encoded
            self.settings = json.loads(self._receive())
            if routed_flow is not None and self.settings.get("routed_flow") != list(routed_flow):
                raise RuntimeError("Vulkan worker did not bind the requested routed flow controls")
            if stage_linear_tolerance is not None and self.settings.get("stage_linear_tolerance") != stage_linear_tolerance:
                raise RuntimeError("Worker did not confirm prescribed-stage linear tolerance")
            if stage_closure is not None and self.settings.get("experimental_stage_closure") != list(stage_closure):
                raise RuntimeError("Worker did not confirm experimental stage closure")
            self._remember_static(parts)
            self._terminal_seed = None
            self.last_device_seed_bytes = 0
            self._retained = 0
            self._retired = False
        except BaseException:
            self.close()
            raise

    def _field(self, command, planes=1):
        return self._values(command, self.settings['levels'][0]*planes)

    def trajectory(self, *, derivatives_only=False, defer_wave_seed=False):
        """Fetch packed endpoints and optional channel and shared sensitivity planes in bulk.

        NumPy views share the response buffer. After differentiate(), request
        derivatives_only=True to leave the entire forward history on device.
        With defer_wave_seed=True a uniform compact reply may supply an
        immutable WaveColumns in soil_waves. Call array() for a dense copy.
        """
        import numpy as np

        settings = self.settings
        if (derivatives_only or settings["pairs"]) and not settings["shared_k"]:
            raise ValueError("bulk derivative export requires shared coefficients")
        request = "derivatives" if derivatives_only else "trajectory"
        n = settings["levels"][0]
        steps = settings["steps"]
        seed = None
        self.last_wave_reply_bytes = 0
        self.last_mapped_bytes = 0
        if not derivatives_only and settings.get("compact_waves") and not settings["shared_k"]:
            width = 8 if settings.get("channel_storage") else 5
            boundary = steps * (n * (1 + int(settings["head_pair"])) + width * settings["reaches"])
            if (settings.get("wave_columns") and settings.get("device_wave_export")
                    and os.getenv("DW_VK_WAVE_REPLY", "columns") == "columns"):
                request = "trajectory_columns"
                if (self._mapped is not None and settings.get("mapped_columns")
                        and (self._mapping is None or self._mapping() is None)):
                    request = "mapped_columns"
            data, seed = self._call(request, split=boundary * 8)
            self.last_wave_reply_bytes = len(seed)
            self._trajectory_bytes += len(data) + len(seed)
        else:
            data = self._call(request)
        values = np.frombuffer(data, dtype="<f8")
        result = {}
        offset = 0

        def take(name, *shape):
            nonlocal offset
            end = offset + int(np.prod(shape))
            result[name] = values[offset:end].reshape(shape)
            offset = end

        if not derivatives_only:
            take("heads", steps, n)
            if settings["head_pair"]:
                if steps == 1:
                    take("low", n)
                else:
                    take("low", steps, n)
            if settings["reaches"]:
                reaches = settings["reaches"]
                if settings.get("channel_storage"):
                    take("channels", steps, reaches*8)
                    rows = result["channels"]
                    result["channels"] = rows[:, :5*reaches].reshape(steps, reaches, 5)
                    result["channel_storage"] = rows[:, 5*reaches:].reshape(steps, reaches, 3)
                else:
                    take("channels", steps, reaches, 5)
                if settings.get("compact_waves"):
                    begin = settings["soil_start"] + 4
                    counts = result["channels"][-1, begin:begin+4*settings["soils"]:4, 2]
                    if (not np.isfinite(counts).all() or (counts < 1).any()
                            or (counts > settings["soil_stride"] - 3).any() or (counts % 1).any()):
                        raise RuntimeError("invalid terminal UZF wave counts")
                    rows = int(counts.sum()) + 2 * len(counts)
                    if seed is None:
                        take("soil_waves", rows, 4)
                    else:
                        if len(seed) < rows * 32 and request in ("trajectory_columns", "mapped_columns"):
                            encoded = _wave_seed(seed, counts)
                            seed = encoded if defer_wave_seed else encoded.array().tobytes()
                        if isinstance(seed, WaveColumns):
                            result["soil_waves"] = seed
                        else:
                            if len(seed) != rows * 32:
                                raise RuntimeError("unexpected live seed size")
                            result["soil_waves"] = np.frombuffer(seed, dtype="<f8").reshape(rows, 4)
                elif settings.get("soil_stride"):
                    take("soil_waves", settings["soils"], settings["soil_stride"], 4)
        if settings["shared_k"]:
            if not settings["gradient_only"]:
                take("pairs", steps, 2, n)
            take("log_gradient", n)
        if offset != len(values):
            raise RuntimeError("unexpected trajectory size")
        if seed is not None and settings.get("device_wave_rebind") and settings.get("device_wave_export"):
            self._terminal_seed = seed
        return result

    def initial_low(self, values):
        """Bind an accepted previous head remainder in free DIS order."""
        import numpy as np

        low = np.asarray(values, dtype="<f8")
        if (not self.settings["head_pair"] or self.settings["directed"]
                or low.shape != (self.settings["levels"][0],) or not np.isfinite(low).all()):
            raise ValueError("Invalid initial low field")
        self._child.stdin.write(b"initial_low\n")
        self._child.stdin.write(np.ascontiguousarray(low).tobytes())
        self._child.stdin.flush()
        self._receive()
        self.last_input_bytes += low.nbytes

    def low_field(self):
        """Low-order terms for a compensated solve, in the same order as field."""
        return self._field('low')

    def channel_storage(self, step):
        """Checkpoint inlet, signed release and Courant number for each reach."""
        return self._values(f'channel_storage {int(step)}', self.settings['reaches']*3)

    def lake_state(self, step):
        """Return the packed reservoir, contact and table slots for one period."""
        if not self.settings.get("lakes"):
            raise ValueError("This plan has no lake history")
        return self.channel_state(step)

    def channel_state(self, step):
        """Reach-major upstream flow, depth, exchange, outflow and derivative."""
        return self._values(f'channels {int(step)}', self.settings['reaches']*5)

    def run(self):
        """Restore initial values and return forward and derivative reports."""
        self._terminal_seed = None
        return [json.loads(row) for row in self._call('run').splitlines()]

    def _stage_frame(self, parts):
        start = perf_counter()
        self.last_input_bytes, self.last_expanded_bytes = self._resident.replace(parts)
        self.last_send_seconds = perf_counter() - start

    def rebind(self, inputs):
        """Revalidate compatible new inputs while retaining the device plan."""
        parts = _parts(inputs, linearize=self.settings["linearized"],
                       retained=self._terminal_seed if self._period_grid else None)
        self.last_period_rebind = False
        self.last_device_seed_bytes = 0
        if self._resident is not None and parts:
            self._stage_frame(parts)
            self._call("rebind " + self._resident.path)
        elif parts:
            if self._replace_periods(parts):
                return
            if isinstance(parts[-1], WaveColumns):
                # A changed grid requires an ordinary full rebind.
                parts[-1] = memoryview(parts[-1].array()).cast("B")
            if self._replace_faces(parts):
                return
            self._send(parts, initial=False)
            self._receive()
        else:
            self._call('rebind ' + str(Path(inputs).resolve(strict=True)))
        self._remember_static(parts)

    def _remember_static(self, parts):
        # Only snapshot small physical plans. All mutable client fields,
        # including the mask and storage datum, must match bit for bit.
        self._terminal_seed = None
        self._static = None
        self._period_grid = None
        self.last_period_rebind = False
        if (parts and self._resident is None and self.settings.get("period_rebind")
                and parts[0][7:8] in (b"3", b"5", b"J", b"K", b"L", b"M")
                and len(parts[1]) * 25 <= 64 << 20):
            # The shape, mask and positive faces determine the grid and its
            # diagonal. Snapshot their bytes, including signed zero. A view
            # or array identity cannot prove equality after in-place updates.
            self._period_grid = tuple(bytes(field) for field in parts[:2] + parts[5:8])
        if parts and self.settings.get("face_rebind") and sum(map(len, parts)) <= 64 << 20:
            self._static = tuple(bytes(field) for field in parts[:4] + parts[8:])

    def _replace_periods(self, parts):
        if self._period_grid is None:
            return False
        import numpy as np

        for old, field in zip(self._period_grid, parts[:2] + parts[5:8]):
            if len(old) != len(field) or not np.array_equal(
                    np.frombuffer(old, dtype="u1"), np.frombuffer(field, dtype="u1")):
                return False
        state = np.frombuffer(parts[1], dtype="u1")
        initial = np.frombuffer(parts[2], dtype="<f8")
        if not (np.abs(initial) < 1e20).all():
            # Let the full decoder diagnose inactive-site errors too.
            return False
        # All scheduled base source planes are zero by construction.
        # Carry both free and prescribed initial values in DIS order.
        heads = [memoryview(initial[state == kind]).cast("B") for kind in (1, 2)]
        payload = heads + parts[8:]
        self.last_expanded_bytes = sum(map(len, parts[:-1]))
        command = "replace_periods"
        seed = self._terminal_seed
        if isinstance(payload[-1], WaveColumns):
            if payload.pop() is not seed:
                raise RuntimeError("stale wave export")
            command = "replace_exported"
            self.last_device_seed_bytes = seed.nbytes
            self.last_expanded_bytes += seed.nbytes
        elif (isinstance(seed, bytes) and isinstance(payload[-1], memoryview)
              and len(payload[-1]) == len(seed)):
            # Require the full immutable export of this exact run. Copies,
            # changed wave order and older checkpoints use ordinary uploads.
            owner = payload[-1].obj
            while isinstance(owner, np.ndarray):
                owner = owner.base
            if owner is seed:
                command = "replace_exported"
                payload.pop()
                self.last_device_seed_bytes = len(seed)
        if not isinstance(parts[-1], WaveColumns):
            self.last_expanded_bytes += len(parts[-1])
        start = perf_counter()
        if (self.settings.get("period_columns") and self.settings.get("compact_waves")
                and os.getenv("DW_VK_FRAME", "columns") == "columns"):
            reduced = _period_columns(payload, self.settings)
            if reduced is not None:
                payload = reduced
                command = "exported_columns" if command == "replace_exported" else "period_columns"
        self.last_input_bytes = sum(map(len, payload))
        self._child.stdin.write(f"{command} {self.last_input_bytes}\n".encode())
        self._child.stdin.writelines(payload)
        self._child.stdin.flush()
        self.last_send_seconds = perf_counter() - start
        self._receive()
        self.last_period_rebind = True
        self._terminal_seed = None
        return True

    def _replace_faces(self, parts):
        if self._static is None or len(parts) != len(self._static) + 4:
            return False
        import numpy as np

        # The three positive face planes determine the principal diagonal
        # at index 4. The worker derives it again in the same summation order.
        for old, field in zip(self._static, parts[:4] + parts[8:]):
            if len(old) != len(field) or not np.array_equal(
                    np.frombuffer(old, dtype='u1'), np.frombuffer(field, dtype='u1')):
                return False
        start = perf_counter()
        self._child.stdin.write(b"replace_faces\n")
        self._child.stdin.writelines(parts[5:8])
        self._child.stdin.flush()
        self.last_send_seconds = perf_counter() - start
        result = self._receive()
        if result == b"full":
            return False
        if result:
            raise RuntimeError("unexpected conductivity response")
        self.last_input_bytes = sum(map(len, parts[5:8]))
        self.last_expanded_bytes = sum(map(len, parts))
        return True

    def _send(self, parts, *, initial):
        length = sum(map(len, parts))
        header = length.to_bytes(8, 'little') if initial else f"replace {length}\n".encode()
        if not initial and self.settings.get("shared_frame") and length <= 128 << 20:
            compact = _shared_planes(parts, length)
            if compact is not None:
                parts = compact
                header = f"replace_shared {sum(map(len, parts))}\n".encode()
        self.last_input_bytes = sum(map(len, parts))
        self.last_expanded_bytes = length
        start = perf_counter()
        self._child.stdin.write(header)
        self._child.stdin.writelines(parts)
        self._child.stdin.flush()
        self.last_send_seconds = perf_counter() - start

    def field(self, step):
        return self._field(f'field {int(step)}')

    def log_gradient(self):
        return self._field('gradient')

    def endpoint_derivatives(self, step):
        values = self._field(f'pair {int(step)}', 2)
        n = len(values)//2
        return values[:n], values[n:]

    def bind_channel_partials(self, partials):
        """Bind the local exchange and discharge Jacobian per reach in routed order.

        Each row is exchange_h, exchange_upstream, outlet_h, outlet_upstream.
        Storage appends exchange and outlet slopes against prior inlet and
        outlet, followed by the inlet update flag. A primal replay invalidates the binding.
        """
        import numpy as np

        columns = 9 if self.settings.get("channel_storage") else 4
        shape = self.settings["steps"], self.settings["reaches"], columns
        fields = np.ascontiguousarray(partials, dtype="<f8")
        if not self.settings["linearized"] or not shape[1] or fields.shape != shape or not np.isfinite(fields).all():
            raise ValueError("Expected a finite routed channel Jacobian per endpoint")
        self._child.stdin.write(f"channels_linear {fields.size}\n".encode())
        self._child.stdin.write(memoryview(fields).cast("B"))
        self._child.stdin.flush()
        self._receive()

    def checkpoint_linearized(self):
        """Save a reusable trajectory without reading the fields back."""
        return LinearCheckpoint(self)

    def retire(self):
        """Close a replaced plan once its last saved trajectory is released."""
        self._retired = True
        if not self._retained:
            self.close()

    def solve_linearized(self, forcing, *, transpose=False, checkpoint=None):
        """Solve for one tangent or adjoint history without replaying the primal.

        Both input and result have shape (steps, free rows), in time order.
        Reports follow solve order, which is reversed for an adjoint.
        """
        import numpy as np

        if not self.settings.get("linearized"):
            raise ValueError("prepare with linearize=True")
        shape = self.settings["steps"], self.settings["levels"][0]
        data = np.ascontiguousarray(forcing, dtype="<f8")
        if data.shape != shape:
            raise ValueError("expected one forcing vector per endpoint")
        command = "transpose" if transpose else "tangent"
        if checkpoint is not None:
            if checkpoint.session is not self or checkpoint.slot is None:
                raise ValueError("Invalid linearization checkpoint")
            command += f" {checkpoint.slot}"
        self._child.stdin.write((command+"\n").encode())
        self._child.stdin.write(memoryview(data).cast("B"))
        self._child.stdin.flush()
        result = self._receive()
        offset = len(result)-data.nbytes
        if offset < 0:
            raise RuntimeError("truncated linearization")
        reports = [json.loads(line) for line in result[:offset].splitlines()]
        if len(reports) != shape[0]:
            raise RuntimeError("incomplete linearization")
        return np.frombuffer(result, dtype="<f8", offset=offset).reshape(shape), reports

    def differentiate(self, log_direction, observations):
        """Reuse the accepted trajectory for new direction and loss planes.

        Pass one log diffusivity direction and a chronological sequence of
        (source direction, target, inverse sigma) triples. All planes have
        one FP64 value per free row. This preserves the physical inputs.
        """
        if not self.settings['shared_k'] or len(observations) != self.settings['steps']:
            raise ValueError('expected a shared series and one triple per endpoint')
        fields = [log_direction]
        for observation in observations:
            if len(observation) != 3:
                raise ValueError('expected a source direction, target and weight')
            fields.extend(observation)
        n = self.settings['levels'][0]
        data = array('d')
        for values in fields:
            if len(values) != n:
                raise ValueError('wrong free row count')
            # Use the buffer directly for contiguous, native FP64 planes.
            try:
                view = memoryview(values)
            except TypeError:
                view = None
            if view is not None and view.format == 'd' and view.ndim == 1 and view.c_contiguous:
                data.frombytes(view.cast('B'))
            else:
                data.extend(values)
        if len(data) != n*len(fields):
            raise ValueError('inconsistent derivative input')
        if sys.byteorder != 'little':
            data.byteswap()
        self._child.stdin.write(b'directions\n')
        self._child.stdin.write(memoryview(data).cast('B'))
        self._child.stdin.flush()
        return [json.loads(row) for row in self._receive().splitlines()]


@dataclass(frozen=True)
class WaveColumns:
    """Immutable snapshot of validated uniform live histories in solver order."""

    ndim = 2
    payload: bytes
    soils: int
    width: int
    mask: int

    @property
    def shape(self):
        return (self.soils * (self.width // 4), 4)

    @property
    def nbytes(self):
        return self.soils * self.width * 8

    def array(self):
        """Return the usual wave-by-four representation for a new plan."""
        import numpy as np

        out = np.empty((self.soils, self.width), dtype="<f8")
        self._fill(out, 0, 1)
        return out.reshape(-1, 4)

    def fill_component(self, index, out):
        """Write one checkpoint plane directly into the destination slice."""
        if not 0 <= index < 4 or out.shape != (self.soils, self.width // 4):
            raise ValueError("invalid wave plane")
        self._fill(out, index, 4)

    def _fill(self, out, start, stride):
        import numpy as np

        words = np.frombuffer(self.payload, dtype="<f8")
        out[:] = words[1 + start:1 + self.width:stride]
        if not self.mask:
            return
        changed = words[1 + self.width:].reshape(self.soils, self.mask.bit_count())
        for dst, col in enumerate(range(start, self.width, stride)):
            bit = 1 << col
            if self.mask & bit:
                out[:, dst] = changed[:, (self.mask & (bit - 1)).bit_count()]


def _wave_seed(payload, counts):
    """Validate the lossless live-wave template before publishing a snapshot."""
    import numpy as np

    n = len(counts)
    width = 4 * (int(counts[0]) + 2)
    if width > 32 or not np.all(counts == counts[0]) or len(payload) < 8 * (1 + width):
        raise RuntimeError("invalid compact wave shape")
    words = np.frombuffer(payload, dtype="<f8")
    if not np.isfinite(words).all() or not words[0].is_integer() or not 0 <= words[0] < 1 << width:
        raise RuntimeError("invalid compact wave mask")
    mask = int(words[0])
    size = mask.bit_count()
    if len(words) != 1 + width + size * n:
        raise RuntimeError("invalid compact wave length")
    return WaveColumns(payload, n, width, mask)


def _period_columns(parts, settings, *, initial=False):
    """Lossless FP64 templates within one frame, including signed zeros."""
    import numpy as np

    size = sum(map(len, parts))
    if size > 512 << 20:
        return None
    encoded = []
    count = settings["soils"]
    start = (settings["soil_start"] + 1) * 80
    stop = start + 320 * count

    def literal(data):
        if len(data):
            encoded.extend((struct.pack("<II", len(data), 0), data))

    def template(data, width):
        # Compare raw bits, without assuming similar soil indices, forcing
        # or wave counts imply equality. Even signed zeros are significant.
        rows = np.frombuffer(data, dtype="<u8").reshape(-1, width)
        columns = np.flatnonzero(np.ptp(rows, axis=0))
        if len(columns) * 5 >= width * 4:
            return False
        mask = 0
        for column in columns:
            mask |= 1 << int(column)
        encoded.extend((struct.pack("<IIQ", len(rows), width, mask), data[:8 * width]))
        if len(columns):
            live = np.take(rows, columns, axis=1)
            encoded.append(memoryview(live).cast("B"))
        return True

    for part in parts:
        if not isinstance(part, memoryview) or len(part) < 4096 or len(part) % 8:
            literal(part)
            continue
        words = np.frombuffer(part, dtype="<u8")
        if initial and part is parts[-1] and len(words) % count == 0:
            width = len(words) // count
            if 0 < width <= 40 and template(part, width):
                continue
        if len(part) == 80 * settings["reaches"] and count >= 64 and stop <= len(part):
            literal(part[:start])
            if not template(part[start:stop], 40):
                literal(part[start:stop])
            literal(part[stop:])
            continue
        if words[0] == words[-1] and np.all(words == words[0]):
            encoded.extend((struct.pack("<IIQ", words.size, 1, 0), part[:8]))
        else:
            literal(part)
    if len(encoded) > 65536 or sum(map(len, encoded)) >= size:
        return None
    return encoded


def _shared_planes(parts, length):
    """Reference identical contiguous views within this one validated request.

    The views keep every buffer alive. Use the exact address and extent,
    never the identity of a mutable object retained from an earlier run.
    """
    direct = []
    ranges = bytearray()
    seen = {}
    position = 0
    for part in parts:
        size = len(part)
        if not size:
            continue
        offset = position
        if size >= 4096 and isinstance(part, memoryview):
            key = (part.obj.ctypes.data, size)
            offset = seen.setdefault(key, position)
        if offset == position:
            direct.append(part)
            position += size
        ranges.extend(struct.pack("<II", offset, size))
    if len(ranges) > 1 << 20 or position + len(ranges) + 4 >= length:
        return None
    return [struct.pack("<I", len(ranges)), ranges, *direct]


def _parts(inputs, *, linearize=False, retained=None):
    if not isinstance(inputs, dict):
        return None
    # Validate the whole plan before starting a frame. Keep borrowed views
    # of contiguous fields instead of assembling a second archive in RAM.
    parts = []
    _encode(parts.append, linearize=linearize, _retained=retained, **inputs)
    return parts


def write_input(path, *, state, initial, faces, periods, mobility=None, drain=None, calibration=None, linearize=False):
    """Write x-fastest lattice fields and packed schedules for Plan::load.

    The lattice has shape (z, y, x). Supply full positive x, y, z faces.
    State 3 skips a vertical site. Store its crossing face on the upper
    owner and enable vertical lines.
    Each period maps source, gross, storage, transfer, ambient and yield_rates
    to free-row vectors. Prescribed values use increasing fixed-site order.
    Exchanges are rows of (free index, coefficient, level, floor, kind).
    Mobility contains bottom and signed thickness in free then fixed order.
    Set linearize=True for a single steady period that will be used for
    physical derivatives. The compact static frame has no schedule.
    The native decoder remains responsible for physical validation.
    """
    with Path(path).open("wb") as stream:
        _encode(stream.write, state=state, initial=initial, faces=faces, periods=periods,
                mobility=mobility, drain=drain, calibration=calibration, linearize=linearize)


def live_wave_indices(counts):
    """Column and local offsets for the two sentinels and live waves."""
    import numpy as np

    lengths = np.asarray(counts, dtype=np.int64) + 2
    rows = np.repeat(np.arange(len(lengths)), lengths)
    starts = np.cumsum(lengths) - lengths
    return rows, np.arange(rows.size) - starts[rows]


def _encode(write, *, _retained=None, state, initial, faces, periods, mobility=None, drain=None, calibration=None, linearize=False):
    import numpy as np

    state = np.asarray(state)
    if state.ndim != 3 or not np.isin(state, [0, 1, 2, 3]).all() or len(faces) != 3 or not periods:
        raise ValueError("expected a 3D state, three positive faces and at least one period")
    free = state == 1
    n = int(free.sum())
    fixed = int((state == 2).sum())
    lakes = periods[0].get("lake_count", 0)
    soils = periods[0].get("soil_count", 0)
    soil_start = periods[0].get("soil_start", 0)
    seed = periods[0].get("soil_waves")
    compact = periods[0].get("live_waves")
    if compact is not None:
        if isinstance(compact, WaveColumns):
            if compact is not _retained:
                compact = compact.array()
        else:
            compact = np.asarray(compact, dtype="<f8")
        if (not soils or seed is not None or len(compact.shape) != 2 or compact.shape[1] != 4
                or any("live_waves" in step for step in periods[1:])):
            raise ValueError("Expected one packed initial soil history")
    if any("soil_waves" in step for step in periods[1:]):
        raise ValueError("Only the initial period may supply resident wave history")
    if seed is not None:
        seed = np.asarray(seed, dtype="<f8")
        if not soils or seed.ndim != 3 or seed.shape[0] != soils or seed.shape[2] != 4:
            raise ValueError("Expected a soil by wave by four seed array")
    if soils and any(step.get("soil_count") != soils or step.get("soil_start") != soil_start for step in periods):
        raise ValueError("Expected fixed UZF history layout")
    if (lakes or soils) and any(step.get("channels") is not None or step.get("lake_count") != lakes for step in periods):
        raise ValueError("Expected a fixed lake schedule without channels")
    routed = bool(lakes or soils) or periods[0].get("channels") is not None
    wave = any(step.get("channel_storage") is not None for step in periods)
    allocations = any(step.get("allocations") is not None for step in periods)
    capacity = 0
    for step in periods:
        sections = step.get("channel_sections")
        if sections is not None:
            capacity = max(capacity, sum(len(table) for table in sections))
    surface = capacity or allocations or wave or any(step.get("channel_evaporation") is not None for step in periods)
    if surface and not routed:
        raise ValueError("Channel evaporation requires routed reaches")
    connections = periods[0].get("connections")
    if allocations and connections is None:
        raise ValueError("Scheduled allocations require channel connections")
    if connections is not None and not routed:
        raise ValueError("Connections require channel records")
    if sum((routed, drain is not None, calibration is not None)) > 1:
        raise ValueError("routing, directed planes and calibration are mutually exclusive")
    if (routed or drain is not None) and mobility is None:
        raise ValueError("routing and drain planes require mobility fields")
    kind = b"5" if mobility is not None else b"3"
    if calibration is not None:
        kind = b"B" if mobility is not None else b"9"
    elif routed:
        kind = b"C" if connections is not None else b"7"
        if lakes or soils:
            if surface or connections is not None:
                raise ValueError("Invalid lake payload")
            kind = b"L" if seed is not None else b"K" if soils else b"J"
            if compact is not None:
                kind = b"M"
        if capacity:
            kind = b"I" if wave else b"H"
        elif allocations:
            kind = b"G" if wave else b"F"
        elif surface:
            kind = b"E" if wave else b"D"
    elif drain is not None:
        kind = b"6"
    elif (not linearize and len(periods) == 1 and mobility is None
          and periods[0].keys() <= {"source", "prescribed"}):
        kind = b"1"
    gaps = state == 3
    if gaps.any() and kind == b"1":
        kind = b"3"
    diagonal = np.zeros(state.shape)
    for axis, face in enumerate(faces):
        face = np.asarray(face)
        if face.shape != state.shape:
            raise ValueError("face shape must match the lattice")
        diagonal += face
        if axis == 2 and gaps.any():
            # A pass-through has no equation. Carry the last positive
            # z face forward to its owning cell, stopping at ordinary holes.
            pending = np.zeros(state.shape[1:])
            for layer, mask in enumerate(gaps):
                if np.any(face[layer][mask] != 0.) or np.any(pending[state[layer] == 0] != 0.):
                    raise ValueError("invalid pass-through face")
                diagonal[layer] += np.where(mask, 0., pending)
                pending = np.where(mask, pending, face[layer])
            if np.any(pending):
                raise ValueError("missing lower face owner")
            continue
        shifted = np.moveaxis(diagonal, 2-axis, 0)
        shifted[1:] += np.moveaxis(face, 2-axis, 0)[:-1]

    def plane(values, size):
        data = np.asarray(values, dtype="<f8")
        if data.size != size:
            raise ValueError(f"expected {size} doubles, received {data.size}")
        write(memoryview(np.ascontiguousarray(data).reshape(-1)).cast("B"))

    write(struct.pack("<8s3I", b"DWVK000" + kind, *state.shape[::-1]))
    write(memoryview(np.ascontiguousarray(state, dtype="u1")).cast("B"))
    source = np.zeros(state.shape)
    if kind == b"1":
        initial = np.array(initial, dtype=float, copy=True)
        initial[state == 2] = periods[0]["prescribed"]
        source[free] = periods[0]["source"]
    for values in (initial, source, diagonal, *faces):
        plane(values, state.size)
    if kind == b"1":
        return
    if calibration is not None:
        resistance, direction, observations = calibration
        if len(resistance) != 3 or len(observations) != len(periods):
            raise ValueError("expected three resistances and one observation triple per period")
        write(struct.pack("<I", len(periods)))
        for values in (*resistance, direction):
            plane(values, n)
        for source_direction, target, weight in observations:
            for values in (source_direction, target, weight):
                plane(values, n)
    write(struct.pack("<I", len(periods)))
    if routed:
        reaches = len(periods[0]["lake_records" if lakes or soils else "channels"])
        write(struct.pack("<I", reaches))
        if lakes or soils:
            write(struct.pack("<I", lakes))
            if soils:
                write(struct.pack("<II", soils, soil_start))
                if seed is not None:
                    write(struct.pack("<I", seed.shape[1]))
                if compact is not None:
                    stride = int(periods[0]["lake_records"][soil_start, 1]) + 3
                    write(struct.pack("<II", stride, compact.shape[0]))
        if surface and connections is None:
            write(struct.pack("<I", 0))
        if connections is not None:
            edges = np.asarray(connections, dtype=float)
            if edges.ndim != 2 or edges.shape[1] != 3 or not len(edges):
                raise ValueError("Expected upstream, downstream and fraction or rule per edge")
            if not np.all(np.isfinite(edges)) or np.any(edges[:, :2] != np.floor(edges[:, :2])):
                raise ValueError("Invalid reach index or split fraction")
            if np.any(edges[:, 0] < 0) or np.any(edges[:, 1] >= reaches) or np.any(edges[:, 0] >= edges[:, 1]):
                raise ValueError("Reach connections require topological order")
            write(struct.pack("<I", len(edges)))
            table = np.empty(len(edges), dtype=[("a", "<u4"), ("b", "<u4"), ("fraction", "<f8")])
            table["a"], table["b"], table["fraction"] = edges.T
            if capacity and not allocations:
                table["fraction"] = 0.
            write(memoryview(table).cast("B"))
        if capacity:
            write(struct.pack("<I", capacity))
    if mobility is not None:
        bottom, height = mobility
        plane(bottom, n + fixed)
        plane(height, n + fixed)
    if seed is not None:
        plane(seed, seed.size)
    if drain is not None:
        plane(drain, 3)
    zero = np.zeros(n)
    last_exchanges = None
    for index, step in enumerate(periods):
        records = np.asarray(step.get("exchanges", ()), dtype=float).reshape(-1, 5)
        previous = step.get("previous")
        transient = int(step.get("transient", False))
        if transient not in (0, 1):
            raise ValueError("Invalid transient flag")
        if previous is not None and (index != 0 or not transient):
            raise ValueError("Storage head requires a transient first step")
        write(struct.pack("<II", 2 if previous is not None else transient, len(records)))
        if previous is not None:
            plane(previous, n)
        plane(step["source"], n)
        plane(step["gross"] if "gross" in step else np.abs(step["source"]), n)
        for key in ("storage", "transfer", "ambient"):
            plane(step.get(key, zero), n)
        entries = step.get("exchanges")
        if last_exchanges is None or entries is not last_exchanges[0]:
            rows = records[:, 0]
            if len(rows) and (np.any(rows != np.floor(rows)) or rows[0] < 0 or
                              rows[-1] >= n or np.any(np.diff(rows) < 0)):
                raise ValueError("exchanges require ordered free row indices")
            offsets = np.searchsorted(rows, np.arange(n + 1)).astype("<f8")
            last_exchanges = (entries, offsets, np.ascontiguousarray(records[:, 1:]))
        plane(last_exchanges[1], n + 1)
        plane(last_exchanges[2], 4 * len(records))
        if mobility is not None:
            plane(step.get("yield_rates", zero), n)
        elif "yield_rates" in step:
            raise ValueError("specific yield requires mobility")
        plane(step["prescribed"], fixed)
        if step.get("connections") is not connections and not np.array_equal(step.get("connections"), connections):
            raise ValueError("Channel topology and routing rules must be fixed across the schedule")
        if routed:
            plane(step["lake_records" if lakes or soils else "channels"], 10 * reaches)
            if surface:
                controls = step.get("channel_evaporation")
                if controls is None:
                    controls = np.broadcast_to((0., 1.), (reaches, 2))
                plane(controls, 2 * reaches)
            if wave:
                if step.get("channel_storage") is None:
                    raise ValueError("Expected channel storage controls in every period")
                plane(step["channel_storage"], 6 * reaches)
            if allocations:
                if step.get("allocations") is None:
                    raise ValueError("Missing channel allocation controls")
                plane(step["allocations"], len(connections))
            elif capacity and connections is not None:
                plane(edges[:, 2], len(connections))
            if capacity:
                sections = step.get("channel_sections")
                if sections is None:
                    sections = [()] * reaches
                if len(sections) != reaches:
                    raise ValueError("Expected a cross section for every reach")
                offsets = np.zeros(reaches+1)
                points = np.zeros((capacity,3))
                count = 0
                for i, section in enumerate(sections):
                    if len(section):
                        values = np.asarray(section, dtype=float)
                        if values.shape != (len(section),3):
                            raise ValueError("Expected station, height and roughness multiplier")
                        points[count:count+len(section)] = values
                        count += len(section)
                    offsets[i+1] = count
                plane(offsets, reaches+1)
                plane(points, 3*capacity)
        elif step.get("channels") is not None:
            raise ValueError("channel layout changed")
    if isinstance(compact, WaveColumns):
        write(compact)
    elif compact is not None:
        plane(compact, compact.size)
