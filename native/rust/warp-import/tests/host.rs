// SPDX-License-Identifier: AGPL-3.0-only
//! Run an unchanged Python host in a fresh interpreter. The Python source
//! below is test input only. Building and running the library is Rust-only.
use std::{fs, process::Command};

const APPLICATION: &str = r#"
import warp as wp
import numpy as np
wp.init()
_WIDTH = 4

@wp.kernel
def accumulate(x: wp.array(dtype=wp.float64), count: int, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    start = i * _WIDTH
    end = wp.min(start + _WIDTH, count)
    value = wp.float64(0.0)
    for j in range(start, end):
        value += x[j]
    out[i] = value

@wp.kernel(enable_backward=False)
def norm(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64)):
    b[0] = wp.sqrt(a[0])

@wp.kernel
def scatter(a: wp.array(dtype=wp.int32), positions: wp.array(dtype=wp.int32)):
    i = wp.tid()
    a[positions[i]] = i

x=wp.array(np.arange(1,10,dtype=np.float64),dtype=wp.float64)
out=wp.zeros(3,dtype=wp.float64)
wp.launch(accumulate, dim=3, inputs=[x,9], outputs=[out])
np.testing.assert_array_equal(out.numpy(),[10.,26.,9.])
s=wp.zeros(1,dtype=wp.float64)
wp.copy(s,out,src_offset=2,count=1)
wp.launch(norm, dim=1, inputs=[s], outputs=[s])
np.testing.assert_array_equal(s.numpy(),[3.])
assert wp.launch_count()==2
stage=wp.zeros((2,2),dtype=wp.float64,device="cpu")
view=stage.numpy()
view[:]=[[1.,2.],[3.,4.]]
copied=wp.zeros((2,2),dtype=wp.float64)
wp.copy(copied,stage)
np.testing.assert_array_equal(copied.numpy(),view)
stage.zero_()
np.testing.assert_array_equal(view,np.zeros((2,2)))
stage.fill_(2.)
np.testing.assert_array_equal(view,np.full((2,2),2.))
wp.copy(stage,copied)
np.testing.assert_array_equal(view,[[1.,2.],[3.,4.]])
assert wp.types.vector(3,wp.float64).itemsize==24
try:
    wp.launch(scatter,dim=1,inputs=[])
except NotImplementedError as err:
    assert 'scatter' in str(err)
else:
    raise AssertionError('unsupported kernel was dispatched')
"#;

#[test]
#[ignore = "requires a Python host with NumPy and a Rust compiler"]
fn isolated_extension_recognizes_only_the_compiled_program() {
    let root = std::env::temp_dir().join(format!("warp-bridge-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let script = root.join("main.py");
    let module = root.join("ext");
    fs::write(&script, APPLICATION).unwrap();
    let device = std::env::var("DW_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    let feature = match device.as_str() {
        "arc" | "vulkan-software" => "vulkan",
        other => other,
    };
    let build = Command::new(env!("CARGO_BIN_EXE_warp-import"))
        .arg("build")
        .arg(&script)
        .arg(&module)
        .arg(feature)
        .status()
        .unwrap();
    assert!(build.success());
    let run = || {
        Command::new(std::env::var_os("WARP_TEST_PYTHON").unwrap_or_else(|| "python3".into()))
            .arg(&script)
            .env("PYTHONPATH", &module)
            .env("GPU_EXECUTION_DEVICE", &device)
            .output()
            .unwrap()
    };
    let good = run();
    assert!(
        good.status.success(),
        "{}",
        String::from_utf8_lossy(&good.stderr)
    );
    fs::write(&script, APPLICATION.replace("_WIDTH = 4", "_WIDTH = 3")).unwrap();
    let changed = run();
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("source is new or changed"));
    fs::remove_dir_all(root).unwrap();
}
