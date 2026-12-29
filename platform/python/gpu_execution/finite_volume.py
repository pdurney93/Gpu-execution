# SPDX-License-Identifier: AGPL-3.0-only
"""Persistent local Rust/Vulkan plans for prepared finite-volume inputs.

No Warp installation is required. Enter one session per independent plan.
The Rust process owns all buffers, nonlinear steps and Krylov iterations.
Only explicitly requested fields cross the process boundary.
"""
from array import array
import json
import os
from pathlib import Path
import subprocess
import sys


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


class Session:
    """Single-client context manager. Files use the documented DWVK format."""

    def __init__(self, binary, inputs, restart=24, *, lines=False, gradient_only=False, pci=None, head_pair=None,
                 tight_derivatives=None, plane_limit=None):
        env = os.environ.copy()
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
        self._child = subprocess.Popen(
            [Path(binary).resolve(strict=True), '--session',
             Path(inputs).resolve(strict=True), str(restart)],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.settings = json.loads(self._receive())
        except BaseException:
            self.close()
            raise

    def _receive(self):
        header = self._child.stdout.readline()
        if not header:
            raise RuntimeError('Vulkan worker exited before returning a result')
        status, count = header.split()
        size = int(count)
        data = self._child.stdout.read(size)
        if len(data) != size:
            raise RuntimeError('incomplete Vulkan result')
        if status != b'ok':
            raise RuntimeError(data.decode())
        return data

    def _call(self, command):
        if '\n' in command or '\r' in command:
            raise ValueError('invalid request')
        self._child.stdin.write((command+'\n').encode())
        self._child.stdin.flush()
        return self._receive()

    def _values(self, command, length):
        data = self._call(command)
        if len(data) != length*8:
            raise RuntimeError('wrong field length')
        values = array('d')
        values.frombytes(data)
        if sys.byteorder != 'little':
            values.byteswap()
        return values

    def _field(self, command, planes=1):
        return self._values(command, self.settings['levels'][0]*planes)

    def low_field(self):
        """Low-order terms for a compensated solve, in the same order as field."""
        return self._field('low')

    def channel_state(self, step):
        """Reach-major upstream flow, depth, exchange, outflow and derivative."""
        return self._values(f'channels {int(step)}', self.settings['reaches']*5)

    def run(self):
        """Restore initial values and return forward and derivative reports."""
        return [json.loads(row) for row in self._call('run').splitlines()]

    def rebind(self, inputs):
        """Revalidate compatible new inputs while retaining the device plan."""
        self._call('rebind ' + str(Path(inputs).resolve(strict=True)))

    def field(self, step):
        return self._field(f'field {int(step)}')

    def log_gradient(self):
        return self._field('gradient')

    def endpoint_derivatives(self, step):
        values = self._field(f'pair {int(step)}', 2)
        n = len(values)//2
        return values[:n], values[n:]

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

    def close(self):
        if not self._child.stdin.closed:
            try:
                self._child.stdin.close()
            except BrokenPipeError:
                pass
        self._child.stdout.close()
        self._child.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
