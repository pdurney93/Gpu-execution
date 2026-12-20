// SPDX-License-Identifier: AGPL-3.0-only
//! Compare original FGMRES kernels using an independent Warp CPU process.
mod common;
use std::{env, fs, process::Command};

const MODEL: &str = r#"
from host_timing import Measurement
import sys,json
import numpy as np
import warp as wp
from DARCY_WARP_PACKAGE.solvers import npf662_fgmres as gm

device,tag=sys.argv[1:]
converted=tag!="reference"
assert hasattr(wp,"device_stats")==converted
wp.init()

def load(data,dtype=wp.float64):
    return wp.array(data,dtype=dtype,device=device)

def zeros(size,dtype=wp.float64):
    return wp.zeros(shape=size,dtype=dtype,device=device)

def run(kernel,*args,dim=1,block_dim=256):
    wp.launch(kernel,dim=dim,inputs=list(args),device=device,block_dim=block_dim)

def begin():
    global timer
    wp.synchronize_device(device)
    if converted:
        wp.start_kernel_trace(device)
    timer=Measurement()

def compare(fields,name,scope,level="sequence"):
    wp.synchronize_device(device)
    timing=timer.finish(device)
    trace=wp.stop_kernel_trace() if converted else []
    metrics={}
    report=dict(device=device,scenario=name,level=level,scope=scope,trace=trace,validated=False,
                metrics=metrics,workflow_timing=timing)
    try:
        if not converted:
            np.savez(name+".npz",**fields)
            report["validated"]=True
            return
        assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
        with np.load(name+".npz") as oracle:
            assert set(fields)==set(oracle.files)
            for key,actual in fields.items():
                expected=oracle[key]
                assert actual.shape==expected.shape and expected.dtype==actual.dtype
                # record_column_norm returns NaN for negative and nonfinite
                # squared norms. The NaN column also enters the Hessenberg matrix.
                sentinels={"nonfinite_hessenberg":(1,1),"norm_1":(1,),"norm_2":(2,),"norm_3":(3,)}
                finite=np.ones(expected.shape,dtype=bool)
                if name=="krylov_control" and key in sentinels:
                    slot=sentinels[key]
                    assert np.isnan(actual[slot]) and np.isnan(expected[slot]),key
                    finite[slot]=False
                assert np.isfinite(actual[finite]).all() and np.isfinite(expected[finite]).all(),key
                diff=np.abs(actual[finite]-expected[finite])
                metrics[key]=float(diff.max(initial=0.))
                if expected.dtype!=np.float64:
                    np.testing.assert_array_equal(actual,expected,err_msg=key)
                else:
                    np.testing.assert_allclose(actual[finite],expected[finite],rtol=1.e-14,atol=1.e-15,equal_nan=False,err_msg=key)
        report["validated"]=True
    finally:
        with open(name+"-"+tag+".json","w") as stream:
            json.dump(report,stream,allow_nan=False)
    print(name,device,len(trace),"kernels, max absolute error",max(metrics.values()))

def state_for(k):
    state=gm.RestartState()
    state.columns=zeros(1,wp.int32)
    state.restart_pending=zeros(1,wp.int32)
    state.column_pending=zeros(1,wp.int32)
    state.report=zeros(19)
    state.settings=load([1.e-10,7.,2.,.1])
    state.rotations=zeros(k,wp.vec2d)
    state.hessenberg=zeros((k+1,k))
    state.residual=zeros(k+1)
    state.weights=zeros(k)
    state.length=zeros(1)
    return state

def snapshot(out,s,prefix):
    for name in ("columns","restart_pending","column_pending","report","rotations","hessenberg","residual","weights","length"):
        out[prefix+"_"+name]=getattr(s,name).numpy().copy()

def controls():
    fields={}
    begin()
    for name,column in (("regular",[.5,4.,1.5]),("happy",[.5,4.,0.]),("breakdown",[0.,0.,0.]),
                        ("nonfinite",[.5,np.nan,1.5]),("infinite",[.5,4.,np.inf])):
        s=state_for(3)
        run(gm.start_flexible_solve,load([25.]),s)
        run(gm.start_restart,s)
        run(gm.rotate_column,s,load([3.,4.]),0)
        run(gm.rotate_column,s,load(column),1)
        run(gm.back_substitute,s)
        run(gm.finish_restart,load([9.]),s)
        snapshot(fields,s,name)
        if name=="regular":
            run(gm.finish_restart,load([25.]),s)
            snapshot(fields,s,"stagnation")
            assert s.report.numpy()[2]==6
            s.hessenberg.zero_()
            run(gm.back_substitute,s)
            snapshot(fields,s,"singular")
            assert s.report.numpy()[2]==5
    for j,v in enumerate((9.,-1.,np.inf,np.nan)):
        dst=zeros(5)
        run(gm.record_column_norm,load([v]),dst,j)
        fields[f"norm_{j}"]=dst.numpy().copy()
    compare(fields,"krylov_control","two Givens rotations, singular factors, restart, nonfinite and stagnation state")
    if converted:
        original={}
        snapshot(original,s,"control")
        for dim,values,k in ((2,[1.,2.],0),(1,[1.,2.],-1),(1,[1.,2.,3.,4.,5.],3)):
            try:
                run(gm.rotate_column,s,load(values),k,dim=dim)
            except (RuntimeError,ValueError) as err:
                assert "single" in str(err) or "bounds" in str(err),str(err)
            else:
                raise AssertionError("unchecked control dimension or coordinate")
            latest={}
            snapshot(latest,s,"control")
            for key in latest:
                np.testing.assert_array_equal(latest[key],original[key])
controls()

def vectors():
    idx=np.arange(100003,dtype=np.int32)
    rows=np.flatnonzero(idx%3!=2).astype(np.int32)
    n=rows.size
    assert n==66669
    slots=load(rows,wp.int32)
    grid=load((idx%117-58)*.125)
    packed=zeros(n)
    begin()
    run(gm.gather_vector,grid,packed,slots,dim=n)
    compare(dict(packed=packed.numpy().copy()),"krylov_gather","100003 cells to 66669 rows","kernel")
    out=zeros(idx.size)
    begin()
    run(gm.scatter_vector,packed,out,slots,dim=n)
    compare(dict(grid=out.numpy().copy()),"krylov_scatter","66669 rows to 100003 cells","kernel")
    masked=load((rows%7!=4).astype(np.int32),wp.int32)
    empty=zeros(0,wp.int32)
    rhs=load((rows%21-10)*.125)
    tmp=zeros(n)
    column=zeros(5)
    begin()
    run(gm.masked_copy,packed,masked,tmp,wp.float64(.5),dim=n)
    run(gm.masked_axpy_device_scalar,tmp,rhs,masked,load([.125]),column,2,dim=n)
    normalized=zeros(n)
    run(gm.normalize_vector,tmp,normalized,masked,load([2.,4.]),1,dim=n)
    fields=dict(updated=tmp.numpy().copy(),normalized=normalized.numpy().copy(),column=column.numpy().copy())
    state=state_for(3)
    state.columns=load([3],wp.int32)
    state.weights=load([.125,.5,-.25])
    for host_type,dtype in ((np.float32,wp.float32),(np.float64,wp.float64)):
        basis=load(np.stack((rows%17-8,rows%5,rows%2)).astype(host_type),dtype)
        run(gm.accumulate_correction,tmp,basis,masked,state,dim=n)
        run(gm.masked_axpy,tmp,load((rows%5).astype(host_type),dtype),masked,wp.float64(.25),dim=n)
        fields["step_"+host_type.__name__]=tmp.numpy().copy()
    compare(fields,"krylov_mixed","masked device AXPY, norm, mixed correction and basis")
    for width in (1,32,256):
        groups=(n+width-1)//width
        parts=zeros(groups)
        begin()
        # Warp CPU executes tiles with one lane. Its original block kernel
        # is the correct oracle for the multi-lane mathematical sum.
        if width>1 and not converted:
            run(gm.masked_dot_blocks,packed,rhs,masked,parts,width,dim=groups)
        else:
            run(gm.masked_dot_tiles,packed,rhs,masked,parts,width,dim=n,block_dim=width)
        compare(dict(dot=parts.numpy().copy()),f"krylov_tiles_{width}","dyadic FP64 tile partials against Warp CPU equivalent block sums","kernel")
    for span,width,norm in ((256,1,False),(251,32,True),(256,256,False)):
        mask=empty if norm else masked
        groups=(n+span-1)//span
        partials=zeros(groups)
        w=load((rows%13-5)*.25)
        col=zeros(9)
        lanes=width if converted else 1
        begin()
        run(gm.project_and_dot,w,packed,rhs,mask,load([.125]),col,2,norm,partials,span,lanes,dim=groups*lanes,block_dim=lanes)
        compare(dict(dot=partials.numpy().copy(),w=w.numpy().copy(),col=col.numpy().copy()),
            f"krylov_project_{width}","MGS projection and next inner product against original width-one specialization","kernel")
        begin()
        run(gm.masked_dot_blocks,w,rhs,mask,partials,span,dim=groups)
        compare(dict(dot=partials.numpy().copy()),f"krylov_blocks_{width}","block sums on projected field","kernel")
    if converted:
        before=[a.numpy().copy() for a in (w,col,partials)]
        for basis,mask,index,stride in ((zeros(n-1),empty,0,256),(packed,zeros(n-1,wp.int32),0,256),
            (packed,masked,9,256),(packed,empty,-1,256),(packed,empty,0,0),(packed,empty,0,2147483647)):
            try:
                run(gm.project_and_dot,w,basis,rhs,mask,load([.125]),col,index,False,partials,stride,256,
                    dim=groups*256,block_dim=256)
            except (ValueError,RuntimeError):
                pass
            else:
                raise AssertionError("accepted invalid partition or column")
            for old,new in zip(before,(w,col,partials)):
                np.testing.assert_array_equal(new.numpy(),old)
vectors()

def cycle():
    from types import SimpleNamespace
    from DARCY_WARP_PACKAGE.solvers.npf662_packed import PackedHierarchy
    from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
    for shape in ((1,21,31),(3,15,21)):
        n=int(np.prod(shape))
        flat=np.arange(n,dtype=np.int32)
        z,y,x=np.indices(shape)
        fixed=x==shape[2]-1
        neighbors=np.empty((n,3),dtype=np.int32)
        faces=np.empty((n,3),dtype=np.float64)
        for col,coordinate in enumerate((x,y,z)):
            step=int(np.prod(shape[3-col:]))
            neighbors[:,col]=np.where(coordinate.ravel()==shape[2-col]-1,-1,flat+step)
            faces[:,col]=.5+((flat+col)%5)/8.
        opposite=np.full_like(neighbors,-1)
        cell,axis=np.where(neighbors>=0)
        opposite[neighbors[cell,axis],axis]=cell
        workspace=SimpleNamespace(active_snapshot=np.ones(shape,bool),fixed_snapshot=fixed,shape=shape,
            left=load(opposite,wp.int32),right=load(neighbors,wp.int32),device=device,c0=load(faces),
            previous_operator_tangent=load(np.ones(n)*.125))
        begin()
        hierarchy=PackedHierarchy(workspace,NPF662KCycleControls())
        assert hierarchy.invalid_count==0 and len(hierarchy.levels)>=3
        selected=hierarchy.rows.numpy()
        levels=len(hierarchy.levels)
        outputs=dict(rows=selected.copy(),levels=np.array(levels))
        for j,level in enumerate(hierarchy.levels):
            for attr in ("adj","weights","anchor","diag","inv"):
                outputs[f"{j}_"+attr]=getattr(level,attr).numpy().copy()
        u=(selected%13-6)/8.
        v=(selected%9-4)/4.
        for field,probe in (("u",u),("v",v)):
            out=zeros(selected.size)
            hierarchy.apply(vector=load(probe),out=out,diagonal=load(np.ones(n)),free=None,rows=hierarchy.rows,slots=hierarchy.slots)
            outputs[field]=out.numpy().copy()
            assert np.dot(probe,outputs[field])>0.
        np.testing.assert_allclose(u@outputs["v"],v@outputs["u"],rtol=1.e-12,atol=1.e-13)
        compare(outputs,f"packed_cycle_{shape[0]}","original multilevel hierarchy construction and two red-black V cycles")
        hierarchy.close()
cycle()

"#;

#[test]
#[ignore = "requires a trusted DarcyWarp checkout and a separate Warp CPU interpreter"]
fn fgmres_solutions() {
    let root = fs::canonicalize(env::var_os("DARCYWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("fgmres-extension");
    let package = root.join("DARCY_WARP_PACKAGE/solvers");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(package.join("npf662_fgmres.py"))
        .arg(&extension)
        .arg(backend)
        .arg("--also")
        .arg(package.join("npf662_packed.py"))
        .env("WARP_ORDERED", "0")
        .env("WARP_CHECKED", "1")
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
        assert!(status.success(), "fgmres scenarios failed for {label}");
    }
}
