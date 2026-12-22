# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated launch fixtures. Run each side in a fresh interpreter."""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np


def coefficients(n):
    dx = 8.5 / (n - 1)
    return dict(N_GRID=n, DX=dx, DT=0.95 * dx / math.sqrt(3.0),
                SOURCE_SCALE=((1.0 / 30.0) / dx)**2,
                SOURCE_IJ=(n - 1)//2, SOURCE_K=round(1.25/dx))


def cases(n):
    # (launch dimensions, arguments, writable argument indices)
    p, s = (17, 13), (n, n, n)
    return {
        'cupy': {'saxpy': (257, ['a', 'a', .125], [1])},
        'torch': {'eval_rosenbrock': (257, ['w', 'a'], [1])},
        'spin_lock': {'test_spinlock_counter': (257, ['j', 'j', 'j'], [0, 1, 2])},
        'work_queue': {'process_queue': (1, ['queue'], [0])},
        'marching_cubes': {'make_field': ((16,)*3, [.25, .7, .2, .125, 16, .5, 'm'], [6])},
        'mesh': {
            'deform': (257, ['v', .5], [0]),
            'simulate': (257, ['v', 'v', 'mesh', .125, .01], [0, 1])},
        'nvdb': {'simulate': (257, ['v', 'v', 'volume', .125, .01], [0, 1])},
        'mesh_intersect': {'intersect': (4, ['mesh', 'mesh', 2, 'x', 'r'], [4])},
        'raymarch': {'draw': (221, [(0., 0., 3.), (0., 0., 0., 1.), *p, 'v'], [4])},
        'raycast': {'draw': (221, ['mesh', (0., 0., 2.), *p, 'v'], [4])},
        'sample_mesh': {
            'compute_tri_areas': (2, ['points', 'faces', 'empty', 'z'], [2, 3]),
            'compute_probability_distribution': (2, ['areas', 'total', 'empty'], [2]),
            'accumulate_cdf': (1, [2, 'probs'], [1]),
            'sample_mesh': (257, ['mesh', 'cdf', 42, 'v'], [3])},
        'alloc_tracker': {
            'apply_gravity': (257, ['v', .03125], [0]),
            'integrate': (257, ['v', 'v', .03125], [0]),
            'enforce_ground': (257, ['v', 'v', .75], [0, 1])},
        'dem': {
            'apply_forces': (259, ['grid', 'v', 'v', 'v', .12, 10., .1, .2, .5], [3]),
            'integrate': (257, ['v', 'v', 'v', (0., -9.81, 0.), .03125, .75], [0, 1])},
        'wave': {
            'wave_displace': (221, ['a', 'a', *p, 5., 7., 4., .25, 1.], [0, 1]),
            'wave_solve': (221, ['a', 'a', *p, 2., 1., .125, .03125], [0]),
            'grid_update': (257, ['a', 'v'], [1])},
        'fluid': {
            'advect': ((256,128), ['velocity', 'velocity', 'field', 'field', .03125], [1, 3]),
            'divergence': ((256,128), ['velocity', 'field'], [1]),
            'pressure_solve': ((256,128), ['field', 'field', 'field'], [1]),
            'pressure_apply': ((256,128), ['field', 'velocity'], [1]),
            'integrate': ((256,128), ['velocity', 'field', .03125], [0, 1]),
            'init': ((256,128), ['field', 'velocity', 6, (.5, .25)], [0, 1])},
        'graph_capture': {
            'slide': (257, ['a', .125], [0]),
            'fbm': (p, [123, .5, .25, 'a', 'a', 'f'], [5])},
        'sph': {
            'compute_density': (259, ['grid', 'v', 'a', 1., .25], [2]),
            'get_acceleration': (259, ['grid', 'v', 'v', 'rho', 'v', 1., 1., -9.81, .1, .2, .25], [4]),
            'apply_bounds': (257, ['v', 'v', -.75, .5, .5, .5], [0, 1]),
            'kick': (257, ['v', 'v', .03125], [0]),
            'drift': (257, ['v', 'v', .03125], [0]),
            'initialize_particles': (257, ['v', .05, 2., 2., 2.], [0])},
        'fft_poisson_navier_stokes_2d': {
            'copy_float_to_vec2': (p, ['f', 'u'], [1]),
            'multiply_k2_inverse': (p, ['f', 'u', 'u'], [2]),
            'extract_real_and_normalize': (p, [32., 'u', 'f'], [2]),
            'rk3_update': ((512, 512), [.5, .5, .25, 'g', 'g', 'g', 'g'], [6]),
            'decaying_turbulence_initializer': ((512, 512), [4., 2, 'g', 'g', 'g', 'c'], [5]),
            'tiled_transpose': ((2, 2), ['t', 't'], [1]),
            'fft_tiled': ((3, 1), ['b', 'b'], [1]),
            'ifft_tiled': ((3, 1), ['b', 'b'], [1])},
        'fdtd_3d': {
            'update_h': (s, list('ssshhsss'), [5, 6, 7]),
            'update_e': (s, list('ssshhisss'), [6, 7, 8]),
            'compute_em_energy': (s, list('sssssszz'), [6, 7]),
            'increment_timestep': (1, ['i'], [0]),
            'extract_e_x_center_plane': ((n, n), ['s', n//2, 'q'], [2])},
    }


def initial(key, n, rng):
    if key == 'j':
        return np.zeros(1, np.int32)
    if key == 'r':
        return np.zeros(2, np.int32)
    if key == 'faces':
        return np.array([0, 1, 2, 0, 2, 3], np.int32)
    if key == 'rho':
        return np.ones(259, np.float32)
    if key == 'queue':
        return np.array([0, 3, 1, 5, 11, 0, 0, 0, 0, 0], np.int32)
    data = dict(points=[[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]],
                areas=[2., 2.], total=[4.], probs=[.5, .5], cdf=[.5, 1.],
                x=[[0,0,0,.70710677,0,0,.70710677], [0,0,5,0,0,0,1]])
    if key in data:
        return np.array(data[key], np.float32)
    if key == 'i':
        return np.array([3], np.int32)
    if key == 'z':
        return np.zeros(1, np.float32)
    shapes = dict(velocity=(256,128,2), field=(256,128), empty=(2,), m=(16,16,16), w=(259,2), v=(259, 3), a=(259,), f=(17, 13), u=(17, 13, 2),
                  h=(n,), s=(n,)*3, q=(n, n), g=(512, 512), c=(512, 512, 2),
                  b=(3, 512, 2), t=(32, 32, 2))
    return rng.uniform(0 if key in 'gh' else -1, 1, shapes[key]).astype(np.float32)


def run(core, dest, side, device, n):
    import warp as wp
    ref = side == 'reference'
    if ref:
        if wp.__version__ != '1.17.0':
            raise RuntimeError('wrong Warp release')
    elif not hasattr(wp, 'start_kernel_trace'):
        raise RuntimeError('expected standalone candidate')
    wp.init()
    if not ref:
        info = wp.get_device(device)
        adapter = dict(name=info.name, software=info.is_software, fp64=info.supports_fp64,
                       int64=info.supports_int64, uint64=info.supports_uint64,
                       gpu_only=os.environ.get('GPU_EXECUTION_GPU_ONLY') == '1')
    if ref:
        import warp.tests.unittest_utils
    # Imports used solely by the examples' host applications. No replacement
    # for any numerical operation, Warp kernel, decorator or device function.
    from types import ModuleType, SimpleNamespace
    for module_name in ('cupy', 'pxr', 'torch'):
        sys.modules.setdefault(module_name, ModuleType(module_name))
    sys.modules['pxr'].Usd = sys.modules['pxr'].UsdGeom = None
    if not hasattr(sys.modules['torch'], 'autograd'):
        sys.modules['torch'].autograd = SimpleNamespace(Function=object)
    if not ref:
        for name in ('warp.tests', 'warp.tests.unittest_utils', 'warp.examples'):
            sys.modules.setdefault(name, ModuleType(name))
    results = {}
    for family, group in cases(n).items():
        if (family == 'fdtd_3d') != bool(n):
            continue
        path = core / f'example_{family}.py'
        spec = importlib.util.spec_from_file_location('core.'+path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            if n:
                vars(module).update(coefficients(n))
        except Exception:
            for name in group:
                results[path.name+'/'+name] = dict(error=traceback.format_exc())
            continue
        for name, (dim, params, writes) in group.items():
            key = path.name+'/'+name
            root = dest / path.stem / name
            root.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(971)
            tracing = False
            try:
                before = {} if ref else wp.device_stats(device)
                resources = []
                args = []
                for j, param in enumerate(params):
                    if isinstance(param, str):
                        if param == 'grid':
                            args.append(None)
                            continue
                        if param == 'volume':
                            asset = root/'rocks.nvdb'
                            if ref:
                                import hashlib
                                data = (Path(wp.__file__).parent/'examples/assets/rocks.nvdb').read_bytes()
                                if hashlib.sha256(data).hexdigest() != 'ea322b4768e4e5d4c87e16a7301fc588d23fbc93aced809fccb5dc14f1a656e7':
                                    raise RuntimeError('wrong Warp asset')
                                asset.write_bytes(data)
                            with asset.open('rb') as volume:
                                resources.append(wp.Volume.load_from_nvdb(volume, device=device))
                            args.append(resources[-1].id)
                            continue
                        if param == 'mesh':
                            points = wp.array(initial('points', n, rng), dtype=wp.vec3, device=device)
                            faces = wp.array(initial('faces', n, rng), dtype=wp.int32, device=device)
                            resources.append(wp.Mesh(points=points, indices=faces))
                            args.append(resources[-1].id)
                            continue
                        seed = root / f'initial{j}.npy'
                        if ref:
                            np.save(seed, initial(param, n, rng))
                        if param == 'queue':
                            q = module.WorkQueue()
                            data = np.load(seed)
                            q.capacity = len(data)-2
                            q.head, q.tail, q.buffer = [wp.array(a, dtype=wp.int32, device=device)
                                                       for a in (data[:1], data[1:2], data[2:])]
                            args.append(q)
                            continue
                        dtype = wp.float32
                        if param in ('points', 'v'):
                            dtype = wp.vec3
                        elif param in ('u', 'c', 't', 'b', 'w', 'velocity'):
                            dtype = wp.vec2
                        elif param in ('i', 'j', 'r', 'faces'):
                            dtype = wp.int32
                        elif param == 'x':
                            dtype = wp.transform
                        args.append(wp.array(np.load(seed), dtype=dtype, device=device))
                    elif isinstance(param, tuple):
                        args.append((wp.quat if len(param)==4 else getattr(wp, f'vec{len(param)}'))(*param))
                    else:
                        args.append(param)
                if params[0] == 'grid':
                    grid = wp.HashGrid(16, 16, 16, device=device)
                    grid.build(args[1], .25)
                    args[0] = grid.id
                kernel = getattr(module, name)
                if not ref:
                    prior = wp.device_stats(device)
                    wp.start_kernel_trace(device, timing=True)
                    tracing = True
                if name in ('fft_tiled', 'ifft_tiled', 'tiled_transpose'):
                    wp.launch_tiled(kernel, dim=dim, inputs=args, device=device, block_dim=256)
                else:
                    wp.launch(kernel, dim=dim, inputs=args, device=device)
                wp.synchronize()
                trace = [] if ref else wp.stop_kernel_trace()
                tracing = False
                launch_stats = {} if ref else {k: v-prior[k] for k,v in wp.device_stats(device).items()
                                               if k != 'peak_bytes'}
                if not ref and n and name == 'update_h':
                    # A changed Python global must invalidate the compiled contract.
                    original = module.DT
                    try:
                        module.DT *= 2
                        try:
                            wp.launch(kernel, dim=dim, inputs=args, device=device)
                        except ValueError as exc:
                            if 'global DT changed' not in str(exc):
                                raise
                        else:
                            raise RuntimeError('stale specialization accepted')
                    finally:
                        module.DT = original
                for j, param in enumerate(params):
                    if isinstance(param, str):
                        if param in ('grid', 'mesh', 'volume'):
                            continue
                        data = (np.concatenate([a.numpy() for a in (q.head, q.tail, q.buffer)])
                                if param == 'queue' else args[j].numpy())
                        np.save(root / f'{side}{j}.npy', data)
                after = {} if ref else wp.device_stats(device)
                stats = {k: after[k]-before[k] for k in before if k != 'peak_bytes'}
                results[key] = dict(trace=trace, writes=writes, dim=dim, device=device,
                                    stats=stats, launch_stats=launch_stats, adapter=None if ref else adapter, process_peak_bytes=after.get('peak_bytes'))
            except Exception:
                results[key] = dict(error=traceback.format_exc())
                if tracing:
                    wp.stop_kernel_trace()
    (dest / (side+'.json')).write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]))
