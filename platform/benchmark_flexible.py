# SPDX-License-Identifier: AGPL-3.0-only
"""Warp graph control for the three files used by the Rust flexible example.

Put DarcyWarp on PYTHONPATH. Only the frozen operator and preconditioner
adapt the fixture layout. The actual restart graph comes from DarcyWarp.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import warp as wp

from benchmark_packed_product import make_action, read_fixture
from benchmark_two_colour import cycle, load, read_array
from DARCY_WARP_PACKAGE.solvers import npf662_fgmres as fgmres


@wp.kernel(enable_backward=False)
def start_vector(src: wp.array(dtype=wp.float64), norm: wp.array(dtype=wp.float64), index: int,
                 order: wp.array(dtype=wp.int32), scale: wp.array(dtype=wp.float64),
                 v: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64)):
    i = wp.tid()
    t = order[i]
    value = src[i] / norm[index]
    v[i] = value
    b[t] = value * scale[t]


class Frozen:
    """Logical RHS and residual, packed correction and hierarchy."""

    device = 'cuda:0'
    packed = True
    compact_input = True
    use_cg = False
    confined = True
    fgmres_graphs = True
    cache_arnoldi = False

    def __init__(self, fixture, hierarchy, rhs):
        n, width, order, links, fields, x, v, _, _ = fixture
        self.n = n
        self.shape = (1, 1, n)
        self.levels, self.pairs, ref = hierarchy
        if self.levels[0]['n'] != n or not np.array_equal(ref, x):
            raise ValueError('stencil and hierarchy inputs differ')
        b = self.levels[0]['b'].numpy()
        if np.any(fields[-n:] <= 0) or not np.allclose(b[order], v*fields[-n:][order], rtol=1.e-13, atol=0):
            raise ValueError('inconsistent scale or packed right hand side')
        self.order, self.links, self.fields = wp.array(order), wp.array(links), wp.array(fields)
        self.action = make_action(width)
        self.rhs, self.scale = wp.array(rhs), wp.array(fields[-n:])
        self.free = wp.ones(n, dtype=wp.int32)
        self.rows = self.slots = wp.array(np.arange(n, dtype=np.int32))
        self.delta = wp.zeros(n, dtype=wp.float64)
        self.partials = wp.empty((n+255)//256, dtype=wp.float64)
        self.applications = 0
        # Prime the fixture kernels independently of graph capture.
        self.enqueue_normalized(src=wp.array(v), norm=wp.ones(1, dtype=wp.float64), index=0,
                                vector=wp.empty_like(self.rhs), out=self.levels[0]['x'],
                                diagonal=self.scale)
        self.compact_matvec(vector=self.levels[0]['x'], out=self.delta, rows=self.rows, slots=self.slots)
        wp.synchronize_device()

    def enqueue_normalized(self, *, src, norm, index, vector, out, diagonal):
        level = self.levels[0]
        wp.launch(start_vector, dim=self.n,
                  inputs=[src, norm, index, self.order, diagonal, vector, level['b']])
        level['x'] = out
        cycle(self.levels, 0, self.pairs)

    def arnoldi_product(self, owner, x, w, v, partials):
        wp.launch(self.action, dim=partials.size*256, block_dim=256,
                  inputs=[self.order, self.links, self.fields, x, w, v, partials])

    def compact_matvec(self, *, vector, out, rows, slots):
        # The unused partials are overwritten. The true residual uses
        # the same stencil but the solver's own residual reduction.
        self.arnoldi_product(self, vector, out, self.rhs, self.partials)

    def record_applications(self, *, count):
        self.applications += count


def read_equation(path, fixture):
    n = fixture[0]
    with path.open('rb') as stream:
        if stream.read(8) != b'FP64FS01':
            raise ValueError('expected FP64FS01')
        size, restart, budget = map(int, read_array(stream, '<u4', 3))
        if size != n or not 1 <= restart <= 64 or not 1 <= budget <= 100000:
            raise ValueError('invalid linear dimensions')
        beta, target = read_array(stream, '<f8', 2)
        rhs = read_array(stream, '<f8', n)
        iterations, restarts = map(int, read_array(stream, '<u4', 2))
        last = read_array(stream, '<f8', 1)[0]
        expected = read_array(stream, '<f8', n)
        if (stream.read(1) or not beta > target > 0 or not 0 <= last <= target or
                not 0 <= restarts < iterations <= budget or not np.any(expected) or
                not np.isclose(np.linalg.norm(rhs), beta, atol=0, rtol=1.e-12) or
                not np.allclose(rhs/beta, fixture[6], rtol=1.e-13, atol=0)):
            raise ValueError('invalid or mismatched equation')
    return restart, budget, target, rhs, iterations, restarts, expected


def verify(fixture, rhs, x, expected, target):
    n, width, order, links, fields = fixture[:5]
    row = fields[width*n:(width+1)*n] * x
    for k in range(width):
        j = links[k*n:(k+1)*n]
        c = fields[k*n:(k+1)*n]
        adjacent = np.where(j >= 0, x[np.maximum(j, 0)], 0.)
        row += np.where(j != -1, c*(x-adjacent), 0.)
    r = rhs - (row/fields[-n:])[order]
    norm = float(np.sqrt(np.sum(r*r)))
    error = float(np.abs(x-expected).max()/np.abs(expected).max())
    if not norm <= target or not error <= 1.e-10:
        raise ValueError(f'independent norm {norm}, target {target}, correction error {error}')
    return norm, error


def measure(prefix, repeat):
    stencil = read_fixture(Path(prefix+'.ell'))
    restart, budget, target, rhs, iterations, restarts, expected = read_equation(Path(prefix+'.fs'), stencil)
    with wp.ScopedDevice('cuda:0'):
        owner = Frozen(stencil, load(Path(prefix+'.rb')), rhs)
        solver = fgmres.RestartedFGMRES3D(workspace=owner, restart=restart, packed_forward=True)
        samples = []
        first = None
        for trial in range(repeat+1):
            wp.synchronize_device()
            start = perf_counter_ns()
            solver.solve(preconditioner=owner, max_iterations=budget, absolute_tolerance=float(target),
                         stagnation_restarts=4, stagnation_min_reduction=1.e-3)
            wp.synchronize_device()
            elapsed = perf_counter_ns()-start
            info = solver.last_info
            if (not info['device_restart'] or not info['converged'] or info['iterations'] != iterations
                    or info['restarts'] != restarts or info['reorthogonalizations_skipped'] != 0
                    or owner.applications != (trial+1)*iterations):
                raise RuntimeError(f'unexpected graph or convergence {info}')
            x = owner.delta.numpy()
            if first is None:
                first = x.copy()
                norm, error = verify(stencil, rhs, x, expected, target)
            elif not np.array_equal(first.view('u8'), x.view('u8')):
                raise RuntimeError('replay changed the correction')
            samples.append(dict(round=trial, wall_ns=elapsed, verified_norm=norm, relative_inf=error,
                                true_norms=[item['true_residual'] for item in info['history']],
                                downloads=info['scalar_readbacks'], synchronization_s=info['synchronization_seconds']))
        solver.close()
    repo = Path(fgmres.__file__).resolve().parents[2]
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    checksums = {}
    for suffix in ('ell', 'rb', 'fs'):
        with Path(prefix+'.'+suffix).open('rb') as stream:
            checksums[suffix] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(solver_revision=revision, solver_sha256=hashlib.sha256(Path(fgmres.__file__).read_bytes()).hexdigest(),
                fixture_sha256=checksums, pool_high_bytes=wp.get_mempool_used_mem_high('cuda:0'),
                warp=wp.__version__, adapter=wp.get_device('cuda:0').name, graph=True, n=stencil[0],
                iterations=iterations, restarts=restarts, restart=restart, target=target, samples=samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix')
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeat', type=int, default=6)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('use at least one warm replay')
    report = measure(args.prefix, args.repeat)
    args.output.write_text(json.dumps(report, allow_nan=False)+'\n')
