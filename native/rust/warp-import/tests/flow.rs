// SPDX-License-Identifier: AGPL-3.0-only
//! Check the original terrain operators and solve independent tridiagonal
//! systems without distributing source from the reference project.
mod common;
use std::{env, fs, process::Command};
const MODEL: &str = r#"
import numpy as np
from host_timing import Measurement
import warp as wp
import sys, json
from richardswarp.parflow import kernels as ops
dev,mode=sys.argv[1:]
converted=mode!="reference"
assert hasattr(wp,"device_stats")==converted
wp.init()
def save(report):
    with open(report["scenario"]+"-"+mode+".json","w") as output:
        json.dump(report,output,allow_nan=False,sort_keys=True,indent=2)
    if converted:
        assert report["trace"] and all(row["execution_mode"]=="standard" for row in report["trace"])
def upload(v,dtype):
    return wp.array(v,dtype=dtype,device=dev)
def check_lines(cols,nz):
    n=cols*nz
    dt=.125
    rng=np.random.default_rng(4732)
    rhs=rng.normal(size=n)
    weights=rng.uniform(.25,.5,size=(n,6))
    diagonal=1.+rng.uniform(.1,.5,size=n)
    top=(np.arange(n)<cols)
    bottom=(np.arange(n)>=n-cols)
    faces=(np.arange(6*n,dtype=np.int32)+1).reshape(n,6)
    faces[::2]*=-1
    other=np.full((n,6),-1,dtype=np.int32)
    other[~top,4]=np.arange(n-cols)
    other[~bottom,5]=np.arange(cols,n)
    coeff=np.zeros((n*6,3))
    coeff[:,2]=weights.ravel()
    matrix=np.diag(diagonal+dt*weights.sum(axis=1))
    if nz>1:
        matrix+=np.diag(-dt*weights[~top,4],-cols)+np.diag(-dt*weights[~bottom,5],cols)
    target=np.linalg.solve(matrix,rhs)
    f=wp.empty(n,dtype=wp.vec3d,device=dev)
    x=wp.empty(n,dtype=wp.float64,device=dev)
    args=[upload(faces,wp.int32),upload(other.ravel(),wp.int32),upload(coeff,wp.vec3d),
          upload(diagonal,wp.float64),dt,cols,nz,f]
    apply=[f,cols,nz,upload(rhs,wp.float64),x]
    if converted:
        wp.start_kernel_trace(dev)
    wp.synchronize_device(dev)
    timer=Measurement()
    wp.launch(ops.factor_lines,cols,inputs=args,device=dev)
    wp.launch(ops.apply_lines,cols,inputs=apply,device=dev)
    wp.synchronize_device(dev)
    timing=timer.finish(dev)
    trace=wp.stop_kernel_trace() if converted else []
    value=x.numpy().copy()
    factors=f.numpy().copy()
    field='lines-%d-%d.npz'%(cols,nz)
    if not converted:
        np.savez(field,x=value,f=factors)
    with np.load(field) as oracle:
        np.testing.assert_allclose(value,oracle['x'],rtol=1.e-13,atol=1.e-14)
        np.testing.assert_allclose(factors,oracle['f'],rtol=1.e-13,atol=1.e-14)
        diff=float(np.max(np.abs(value-oracle['x'])))
    np.testing.assert_allclose(value,target,rtol=1.e-13,atol=1.e-14)
    res=float(np.max(np.abs(matrix@value-rhs)))
    assert res<1.e-13
    print(mode,n,"line error",diff,"residual",res,flush=True)
    if converted:
        assert len(trace)==2 and all(row["execution_mode"]=="standard" for row in trace)
    if converted and nz>1:
        invalid=[]
        for sentinel in [0,-2147483648,6*n+1,-6*n-1]:
            bad=faces.copy()
            bad[-1,-1]=sentinel
            invalid.append([upload(bad,wp.int32)]+args[1:])
        invalid.extend([
            [upload(faces[:,:5].copy(),wp.int32)]+args[1:],
            args[:1]+[upload(other.ravel()[:-1],wp.int32)]+args[2:],
            args[:2]+[upload(coeff[:-1],wp.vec3d)]+args[3:],
            args[:3]+[upload(diagonal[:-1],wp.float64)]+args[4:],
            args[:5]+[cols-1,nz,f],
            args[:5]+[cols,0,f],
            args[:5]+[2147483647,nz,f],
        ])
        for trial in invalid:
            try:
                wp.launch(ops.factor_lines,cols,inputs=trial,device=dev)
            except ValueError:
                pass
            else:
                raise AssertionError("unsafe strided line launch accepted")
            np.testing.assert_array_equal(f.numpy(),factors)
        # Overwrite a previously validated index buffer and try again.
        wp.copy(args[0],invalid[0][0])
        try:
            wp.launch(ops.factor_lines,cols,inputs=args,device=dev)
        except ValueError:
            pass
        else:
            raise AssertionError("stale index table proof")
        np.testing.assert_array_equal(f.numpy(),factors)
    return dict(scenario="lines-%d-%d"%(cols,nz),device=dev,level="sequence",solve_timing=timing,
                scope="factor records and solution against Warp CPU, independent dense matrix residual",shape=[nz,cols],validated=True,max_error=diff,max_residual=res,trace=trace)
for cols,nz in [(7,5),(67,1),(131,3)]:
    result=check_lines(cols,nz)
    save(result)
from tests.parflow import test_formulation as checks
device=wp.get_device(dev)
for test in [checks.test_exact_horizontal_gradient_and_lowest_interface,
             checks.test_nonplanar_terrain_and_unsaturated_infiltration_refinement,
             checks.test_seepage_one_sided_and_internal_flow_reversal,
             checks.test_patched_values_and_history_jacobian,
             checks.test_masked_rest_donor_reversal_and_jvp]:
    print(test.__name__,flush=True)
    if converted:
        wp.start_kernel_trace(dev)
    report=dict(scenario=test.__name__,device=dev,level="sequence",scope="original formulation assertions",validated=False)
    timer=Measurement()
    try:
        test(device)
        wp.synchronize_device(dev)
        report["validated"]=True
    finally:
        report["workflow_timing"]=timer.finish(dev)
        report["trace"]=wp.stop_kernel_trace() if converted else []
        save(report)
    print("passed",flush=True)
"#;

#[test]
#[ignore = "requires a trusted RichardsWarp checkout and a separate Warp CPU interpreter"]
fn terrain_operators_and_column_solves() {
    let root = fs::canonicalize(env::var_os("RICHARDSWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("flow-extension");
    let package = root.join("richardswarp/parflow");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(package.join("kernels.py"))
        .arg(&extension)
        .arg(backend)
        .env("WARP_ORDERED", "0")
        .env("WARP_FLOAT", "f64");
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    let mut labels = vec!["reference", "cpu"];
    if device != "cpu" {
        labels.push(device.as_str());
    }
    for label in labels {
        let (interpreter, selected, paths) = if label == "reference" {
            ("WARP_REFERENCE_PYTHON", "cpu", vec![&root])
        } else {
            ("WARP_TEST_PYTHON", label, vec![&extension, &root])
        };
        let status = Command::new(env::var_os(interpreter).unwrap())
            .args(["-B", "-c", MODEL, selected, label])
            .env("GPU_EXECUTION_DEVICE", selected)
            .env("PYTHONPATH", common::python_path(paths))
            .current_dir(&output)
            .status()
            .unwrap();
        assert!(status.success(), "flow scenarios failed for {label}");
    }
}

// Warp's reference JIT needs a real file to inspect this test kernel.
const QUADRATURE: &str = r#"
from host_timing import Measurement
import warp as wp
import sys,json,numpy as np
from richardswarp.fv3d.nmpfa_math import integrated_mobility
@wp.kernel
def compare_quadrature(a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64),
                       laws:wp.array2d(dtype=wp.float64),out:wp.array2d(dtype=wp.float64)):
    i=wp.tid()
    total,left,right=integrated_mobility(a[i],b[i],laws,0)
    out[i,0]=total
    out[i,1]=left
    out[i,2]=right

mode=sys.argv[1]
device='cpu' if mode=='reference' else mode
assert hasattr(wp,'device_stats')==(mode!='reference')
wp.init()
def array(x):
    return wp.array(np.asarray(x,np.float64),dtype=wp.float64,device=device)
a=[.1,-.3,-.5,-.1,-1.,-10.,-.25,-1.e-6,-.2,-.75,-.091,-1.001,-.5,-.7,.4,-.25,-12.]
b=[.2,-.3,.1,-.11,-.7,-.1,-.2,.25,-.25,-.21,-.21,-.7,-.500000000001,-1.,-.5,-12.,-.25]
laws=np.array([[.4,.04,2.,3.,2./3.,1.e-6,1.e-4,1.,1.,1.,.02]],np.float64)
out=wp.zeros((len(a),3),dtype=wp.float64,device=device)
if mode!='reference':
    wp.start_kernel_trace(device)
inputs=[array(a),array(b),array(laws),out]
wp.synchronize_device(device)
timer=Measurement()
wp.launch(compare_quadrature,len(a),inputs=inputs,device=device)
wp.synchronize_device(device)
timing=timer.finish(device)
trace=wp.stop_kernel_trace() if mode!='reference' else []
y=out.numpy().copy()
assert np.isfinite(y).all()
np.save('quadrature-'+mode+'.npy',y)
ref=np.load('quadrature-reference.npy')
errors=np.max(np.abs(ref-y),axis=0)
print(mode,'quadrature error',errors,flush=True)
np.testing.assert_allclose(y,ref,rtol=1.e-13,atol=1.e-14,equal_nan=False)
np.testing.assert_array_equal(y[0],[1.,0.,0.])
np.testing.assert_allclose(y[6],y[8,[0,2,1]],rtol=1.e-13,atol=1.e-14)
if mode!='reference':
    assert len(trace)==1 and trace[0]['execution_mode']=='standard'
report=dict(level='kernel',device=device,scenario='quadrature',scope='test wrapper calling the original helper on 17 pressure pairs',
            validated=True,trace=trace,max_error=errors.tolist(),solve_timing=timing)
with open('quadrature-'+mode+'.json','x') as output:
    json.dump(report,output,allow_nan=False,indent=2)
"#;

#[test]
#[ignore = "requires a trusted RichardsWarp checkout and a separate Warp CPU interpreter"]
fn adaptive_integral_and_derivatives() {
    let root = fs::canonicalize(env::var_os("RICHARDSWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let source = output.join("quadrature.py");
    fs::write(&source, QUADRATURE).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let ext = output.join("quadrature-extension");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(&source)
        .arg(&ext)
        .arg(backend)
        .env("WARP_IMPORT_ROOTS", root.join("richardswarp"))
        .env("WARP_FLOAT", "f64")
        .env("WARP_ORDERED", "0");
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    let mut labels = vec!["reference", "cpu"];
    if device != "cpu" {
        labels.push(&device);
    }
    for label in labels {
        let (interpreter, selected, paths) = if label == "reference" {
            ("WARP_REFERENCE_PYTHON", "cpu", vec![&root])
        } else {
            ("WARP_TEST_PYTHON", label, vec![&ext, &root])
        };
        let status = Command::new(env::var_os(interpreter).unwrap())
            .arg("-B")
            .arg(&source)
            .arg(label)
            .env("GPU_EXECUTION_DEVICE", selected)
            .env("PYTHONPATH", common::python_path(paths))
            .current_dir(&output)
            .status()
            .unwrap();
        assert!(status.success(), "quadrature failed for {label}");
    }
}
