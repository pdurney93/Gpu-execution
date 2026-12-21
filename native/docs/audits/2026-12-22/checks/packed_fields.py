"""Snapshot each trusted packed test before its execution-mode assertion. Keep test failures visible."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def snapshot_driver(engine):
    raw = (engine/'native/rust/warp-import/tests/packed.rs').read_text()
    driver = raw.split('const MODEL: &str = r#"', 1)[1].split('"#;', 1)[0]
    point = '            report["trace"]=wp.stop_kernel_trace()'
    assert driver.count(point) == 1
    driver = driver.replace(point, point + '''
            np.savez(scenario + "-measured.npz", **fields)
            with open(scenario + "-trace.json", "w") as stream:
                json.dump(report["trace"], stream)
''')
    block = '    solve(name)\n'
    assert driver.count(block) == 1
    return driver.replace(block, '''    try:
        solve(name)
    except AssertionError:
        import traceback
        traceback.print_exc()
        with open(name + "-failed.txt","w") as target:
            traceback.print_exc(file=target)
''')


def compare(oracle, observed):
    differences = {}
    failed = []
    with np.load(oracle, allow_pickle=False) as ref, np.load(observed, allow_pickle=False) as values:
        assert set(ref.files) == set(values.files)
        for name in ref.files:
            x, y = values[name], ref[name]
            assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
            differences[name] = float(np.max(np.abs(x-y)))
            if x.dtype.kind in 'iu':
                ok = np.array_equal(x,y)
            else:
                ok = np.allclose(x, y, rtol=1.e-12, atol=1.e-10)
            if not ok:
                failed.append(name)
    return differences, failed


def inspect(engine, model, results, device):
    env = os.environ.copy()
    env['GPU_EXECUTION_DEVICE'] = device
    env['PYTHONPATH'] = os.pathsep.join([str(engine/'native/tests'), str(results/'packed-extension'), str(model)])
    driver = snapshot_driver(engine)
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        for ref in results.glob('npf_fgmres_*.npz'):
            (root/ref.name).write_bytes(ref.read_bytes())
        run = subprocess.run([env.get('WARP_TEST_PYTHON',sys.executable),'-B','-c',driver,device,device],
                             cwd=root,env=env,capture_output=True,text=True,check=False)
        if run.returncode:
            raise RuntimeError(run.stderr)
        rows = []
        for case in ('masked','restart','dry','drynear','layered','graph'):
            scenario = 'npf_fgmres_' + case
            trace = root/(scenario+'-trace.json')
            if not trace.exists():
                raise RuntimeError(case + ' stopped before snapshot. ' + run.stderr)
            checked = {}
            for item in json.loads(trace.read_text()):
                if item['execution_mode']!='standard':
                    kernel = item['name']
                    checked[kernel] = checked.get(kernel,0) + item['launches']
            errors, misses = compare(root/(scenario+'.npz'),root/(scenario+'-measured.npz'))
            rows.append(dict(case=case,device=device,nonstandard_launches=checked,
                             assertion_failed=(root/(case+'-failed.txt')).exists(),
                             max_abs_by_field=errors,same_method_misses=misses))
        return rows


if __name__ == '__main__':
    arguments = [Path(name).resolve() for name in sys.argv[1:4]]
    observations = []
    for target in ('cpu','vulkan-software'):
        observations.extend(inspect(*arguments, target))
    print(json.dumps(observations,indent=2,allow_nan=False))
