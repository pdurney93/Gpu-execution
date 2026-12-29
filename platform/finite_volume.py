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


class Session:
    """Single-client context manager. Files use the documented DWVK format."""

    def __init__(self, binary, inputs, restart=24, *, lines=False, gradient_only=False):
        env = os.environ.copy()
        env['DW_VK_LINES'] = str(int(lines))
        env['DW_VK_GRADIENT_ONLY'] = str(int(gradient_only))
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

    def close(self):
        if not self._child.stdin.closed:
            self._child.stdin.close()
        self._child.stdout.close()
        self._child.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
