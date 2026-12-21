"""Collect same-method differences when the history test stops at the execution mode assertion.

Use the same trusted source checkouts and completed reference runs as the engine's history test.
The source, original test assertions and test reports stay intact. Only the scratch copy
of the driver gains one write of fields before the assertion.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def observe(engine, model, results, scenario, device):
    history = engine / 'native/rust/warp-import/tests/history.rs'
    driver = history.read_text().split('const DRIVER: &str = r#"', 1)[1].split('"#;', 1)[0]
    guard = '            assert lines and counts["standard"]==sum(counts.values())'
    assert driver.count(guard) == 1
    driver = driver.replace(guard, '            np.savez("before-assertion.npz", **fields)\n' + guard)
    env = os.environ.copy()
    env.pop('DARCY_FLOAT', None)
    env.update(GPU_EXECUTION_DEVICE=device, SUITE=str(model/'tests/test_npf_packed.py'))
    env['PYTHONPATH'] = os.pathsep.join([str(results/'history-extension'), str(model), str(engine/'native/tests')])
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        for base in ('npf-history-fgmres', 'npf-history-refresh'):
            (work/(base+'.npz')).write_bytes((results/(base+'.npz')).read_bytes())
        run = subprocess.run([env.get('WARP_TEST_PYTHON', sys.executable), '-B', '-c', driver, device, device, scenario],
                             cwd=work, env=env, capture_output=True, text=True, check=False)
        if not (work/'before-assertion.npz').exists():
            raise RuntimeError(run.stderr)
        raw = json.loads((work/(scenario+'-'+device+'.json')).read_text())
        assert raw['original_checks_passed']
        checked = {}
        for row in raw['trace']:
            if row['execution_mode'] != 'standard':
                key = row['name']
                checked[key] = checked.get(key, 0) + row['launches']
        misses = []
        errors = {}
        with np.load(work/'before-assertion.npz', allow_pickle=False) as fields, np.load(
                results/(scenario+'.npz'), allow_pickle=False) as oracle:
            assert set(fields.files) == set(oracle.files) and len(oracle.files) == 9
            for key in oracle.files:
                x = fields[key]
                y = oracle[key]
                assert x.shape == y.shape and x.dtype == y.dtype
                assert np.isfinite(x).all() and np.isfinite(y).all()
                errors[key] = float(np.max(np.abs(x-y)))
                if not np.allclose(x, y, rtol=1.e-12, atol=1.e-10):
                    misses.append(key)
        return dict(scenario=scenario, device=device, original_exit=run.returncode,
                    driver_validated=raw['validated'], nonstandard_launches=checked,
                    vertical_line_launches=sum(row['launches'] for row in raw['trace']
                                               if row['name']=='vertical_line_relaxation_7point_kernel'),
                    max_abs_by_field=errors, same_method_misses=misses)


def inspect(engine, model, results):
    out = []
    for name, device in (('npf-history-refresh', 'cpu'), ('npf-history-fgmres', 'cpu'),
                         ('npf-history-fgmres', 'vulkan-software')):
        out.append(observe(engine, model, results, name, device))
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    inspect(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
