// SPDX-License-Identifier: AGPL-3.0-only
//! Opt-in dynamic dispatch must preserve invocation and memory semantics.
use std::{fs, path::Path, process::Command};
const SOURCE: &str = r#"
import warp as wp
import numpy as np
wp.init()

@wp.func_native("""
#ifdef __CUDA_ARCH__
    return false;
#else
    return true;
#endif
""")
def on_host()->bool:
    pass

@wp.func_native("""
#ifdef __CUDA_ARCH__
    return __dadd_rn(a,b);
#else
    return a + b;
#endif
""")
def pair(a:wp.float64,b:wp.float64)->wp.float64:
    pass

@wp.struct
class Result:
    value: wp.vec3d
    count: int

@wp.struct
class State:
    table: wp.array2d(dtype=wp.vec3d)
    rows: wp.array(dtype=int)
    visits: wp.array(dtype=int)

@wp.func
def transform(x: wp.vec3d, limit: int, scale: int = 2):
    result=Result()
    result.value=wp.vec3d(wp.float64(0.))
    result.count=int(0)
    if not on_host():
        return result
    if limit < 0:
        return result
    unit=wp.vec3d(wp.float64(1.),wp.float64(0.),wp.float64(0.))
    unit[0]=pair(wp.float64(0.75),wp.float64(0.25))
    m=wp.identity(n=3,dtype=wp.float64)+wp.outer(unit,unit)
    for j in range(limit,-1,-1):
        if j>4:
            continue
        if j==0:
            break
        result.value+=m*x
        result.count+=scale
    return result

@wp.kernel
def process(s:State,data:wp.array(dtype=wp.vec3d),start:int):
    w=wp.tid()
    for i in range(w,data.shape[0],start):
        at=s.rows[i]
        v=transform(data[i],limit=i-1)
        q=v.value
        q[1],q[0]=q[0],q[1]
        s.table[at,0]=q
        if at<s.table.shape[0] and s.table[at,0]==q:
            s.table[at,1]=wp.cross(q,data[i])
        wp.atomic_add(s.visits,0,v.count)

@wp.kernel
def alias_values(a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64),rows:wp.array(dtype=int),peer:int):
    i=wp.tid()
    j=rows[i]
    point=transform(wp.vec3d(wp.float64(i+1)),1)
    b[j]=point.value[2]
    if peer!=0:
        b[j]+=a[i]
    else:
        b[j]+=a[j]

@wp.kernel
def signal(data:wp.array(dtype=wp.vec3d),flags:wp.array(dtype=int)):
    i=wp.tid()
    v=transform(data[i],2)
    if wp.isfinite(v.value):
        wp.atomic_or(flags,i%3,1<<(i%7))
    elif wp.isnan(data[i]):
        wp.atomic_or(flags,i%3,256)
    else:
        wp.atomic_or(flags,i%3,512)
"#;
const DRIVER: &str = r#"
n=137
work=17
rows=np.arange(n,dtype=np.int32)[::-1].copy()
data=np.arange(n*3,dtype=np.float64).reshape(n,3)
s=State()
s.rows=wp.array(rows,dtype=wp.int32)
s.visits=wp.array([9],dtype=wp.int32)
s.table=wp.zeros((n,2),dtype=wp.vec3d)
x=wp.array(data,dtype=wp.vec3d)
assert process.execution_mode=='checked_parallel'
wp.launch(process,work,inputs=[s,x,work])
weight=np.clip(np.arange(n)-1,0,4)
q=data[:,[1,0,2]]*[1.,2.,1.]*weight[:,None]
expected=np.stack((q,np.cross(q,data)),axis=1)[::-1].copy()
np.testing.assert_array_equal(s.table.numpy(),expected)
total=9+2*int(weight.sum())
np.testing.assert_array_equal(s.visits.numpy(),[total])
for step,bad,reason in [(work,-1,"index"),(work,n,"index"),(work,1,"more than one"),(0,n-1,"integer")]:
    rows[0]=bad
    s.rows=wp.array(rows,dtype=wp.int32)
    try:
        wp.launch(process,work,inputs=[s,x,step])
        raise AssertionError(reason)
    except (ValueError,RuntimeError) as exc:
        assert reason in str(exc),exc
    np.testing.assert_array_equal(s.table.numpy(),expected)
    np.testing.assert_array_equal(s.visits.numpy(),[total])
# Overlapping storage must be represented by one argument.
saved=s.visits
s.visits=s.rows
try:
    wp.launch(process,work,inputs=[s,x,work])
    raise AssertionError("overlapping alias")
except ValueError as exc:
    assert "overlaps" in str(exc)
s.visits=saved
# Rows 0 and 136 share worker zero. Repeated writes are sequential.
rows[0]=0
s.rows=wp.array(rows,dtype=wp.int32)
wp.launch(process,work,inputs=[s,x,work])
np.testing.assert_array_equal(s.table.numpy(),expected)
np.testing.assert_array_equal(s.visits.numpy(),[2*total-9])
flags=wp.array([1024,2048,4096],dtype=wp.int32)
data[4,1]=np.nan
data[9,2]=np.inf
x=wp.array(data,dtype=wp.vec3d)
wp.launch(signal,n,inputs=[x,flags])
np.testing.assert_array_equal(flags.numpy(),[1024+512+127,2048+256+127,4096+127])
assert alias_values.execution_mode=="checked_parallel"
array=wp.zeros(n,dtype=wp.float64)
rev=wp.array(np.arange(n,dtype=np.int32)[::-1].copy(),dtype=wp.int32)
wp.launch(alias_values,n,inputs=[array,array,rev,0])
np.testing.assert_array_equal(array.numpy(),2*np.arange(n,0,-1))
try:
    wp.launch(alias_values,n,inputs=[array,array,rev,1])
    raise AssertionError("read through another worker's alias")
except (ValueError,RuntimeError) as exc:
    assert "conflict" in str(exc)
np.testing.assert_array_equal(array.numpy(),2*np.arange(n,0,-1))
"#;
fn translate(source: &str, enabled: Option<&str>) -> warp_import::Result<warp_import::Translation> {
    let report = warp_import::audit_modes(
        Path::new("tests/checked.rs"),
        source,
        None,
        None,
        Some("0"),
        enabled,
    )?;
    warp_import::select(report.findings, "process")
}

#[test]
fn fallback_is_explicit_and_checks_helper_and_storage_types() {
    assert!(translate(SOURCE, None).is_err());
    assert!(translate(SOURCE, Some("maybe")).is_err());
    let kernel = translate(SOURCE, Some("1")).unwrap();
    assert!(kernel.checked && !kernel.ordered && !kernel.indirect);
    for (a, b) in [
        ("return a + b;", "return a + b + b;"),
        ("return a + b;", "return a + sub(b);"),
        ("return a + b;", "return a + b; b++;"),
        ("limit=i-1", "limit=wp.float64(i)"),
        ("limit=i-1", "lim=i-1"),
        (
            "wp.atomic_add(s.visits,0,v.count)",
            "s.visits[0]=wp.atomic_add(s.visits,0,v.count)",
        ),
        (
            "wp.atomic_add(s.visits,0,v.count)",
            "wp.atomic_add(s.visits,0,s.visits[0])",
        ),
        ("at=s.rows[i]", "if i>0:\n            at=s.rows[i]"),
        ("s.table[at,0]=q", "s.table[at]=q"),
        ("s.table[at,0]=q", "s.table[at,0]=v.count"),
        ("q=v.value", "q=wp.unknown(v.value)"),
    ] {
        let changed = SOURCE.replace(a, b);
        assert_ne!(changed, SOURCE);
        assert!(translate(&changed, Some("1")).is_err(), "{changed}");
    }
}
#[test]
#[ignore = "requires Python with NumPy and an explicit test device"]
fn dynamic_records_and_rollback() {
    let dir = std::env::temp_dir().join(format!("wp-checked-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let script = dir.join("case.py");
    let ext = dir.join("ext");
    fs::write(&script, format!("{SOURCE}\n{DRIVER}")).unwrap();
    let device = std::env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let build = Command::new(env!("CARGO_BIN_EXE_warp-import"))
        .arg("build")
        .arg(&script)
        .arg(&ext)
        .arg(backend)
        .arg("--strict")
        .env("WARP_ORDERED", "0")
        .env("WARP_CHECKED", "1")
        .status()
        .unwrap();
    assert!(build.success());
    let python = std::env::var_os("WARP_TEST_PYTHON").unwrap_or("python3".into());
    let status = Command::new(python)
        .arg("-B")
        .arg(&script)
        .env("PYTHONPATH", &ext)
        .env("GPU_EXECUTION_DEVICE", &device)
        .status()
        .unwrap();
    assert!(status.success());
    fs::remove_dir_all(dir).unwrap();
}
