// SPDX-License-Identifier: AGPL-3.0-only
//! End-to-end external FloodWarp check. All time integration, array
//! construction and kernels come from the original solver.
mod common;
use std::{env, fs, path::Path, process::Command};

const MODEL: &str = r#"
from host_timing import Measurement
import json, sys, time, resource
start=time.perf_counter()
import numpy as np, warp as wp
from floodwarp import FullSWESolver
dev, out, oracle, scenario = sys.argv[1:]
assert hasattr(wp,"device_stats")==bool(oracle)
if oracle:
    wp.start_kernel_trace(dev)
ready=time.perf_counter()
ny,nx=7,11
yi,xi=np.indices((ny,nx))
active=np.ones((ny,nx),dtype=bool)
active[2,5]=False
lake=scenario=="fv1_lake"
bed=(xi*2+yi)/32. if lake else .01*xi+.003*yi
initial=np.maximum(.5-bed,0.) if lake else np.where(xi<4,.75,np.where(xi<7,.125,0.))
mode={"fv1_star":"star_contact_hll","fv1_hllc":"hllc"}.get(scenario,"contact_hll")
stage="characteristic" if scenario=="fv1_stage" else "velocity_extrapolation"
reconstruction="limited_linear" if scenario=="fv1_linear" else "constant"
model=FullSWESolver(ny=ny,nx=nx,dx=1.25,dy=1.,bed_elevation=bed,manning_n=.03,
        active_mask=active,device=dev,maximum_dt=.0625,execution_mode="dense",flux_scheme=mode,
        bed_reconstruction=reconstruction,stage_boundary_momentum=stage)
constructed=time.perf_counter()
model.set_water_depth(depth=initial)
if not lake:
    model.set_source_rates(rain=.00015,infil=.00001)
if scenario=="fv1_stage":
    boundary=np.zeros((ny,nx+1),dtype=np.int32)
    boundary[:,0]=3
    model.set_boundary_type_qx(boundary_type=boundary)
    model.set_boundary_stage_qx(stage=np.full_like(boundary,.75,dtype=np.float64))
wp.synchronize_device(dev)
uploaded=time.perf_counter()
timer=Measurement()
cpu_graph=scenario=="fv1_cpu_graph"
info=model.run_device_loop(duration=.5,max_steps=128,use_cpu_graph=cpu_graph,track_flux=mode=="hllc")
wp.synchronize_device(dev)
end=time.perf_counter()
timing=timer.finish(dev)
budget=model.cumulative_accounting()
fields=dict(state=model.get_conservative_state(),peak=model.get_max_water_depth(),
    histogram=np.asarray(model.get_timestep_histogram()["counts"]),soil=model.cumulative_infiltration_m(),
    totals=np.array([budget[key] for key in sorted(budget)]),
    steps=np.array([info[k] for k in ("steps","time_s","dt_min_s","dt_max_s","dt_rms_s")]))
fields.update(model.get_cumulative_face_volumes())
if "flux_outcomes" in info:
    fields["flux_outcomes"]=np.array(list(info["flux_outcomes"].values()))
    assert fields["flux_outcomes"][0]>0
assert abs(budget["residual"])<1.e-12 and info["time_s"]==.5
assert info["steps"]==int(fields["histogram"].sum()) and bool(info["cpu_graph"])==cpu_graph
assert all(np.isfinite(value).all() for value in fields.values())
assert fields["state"][:,:,0].min()>=0.
if lake:
    np.testing.assert_allclose(fields["state"][:,:,0],np.where(active,initial,0.),rtol=0.,atol=1.e-14)
    np.testing.assert_allclose(fields["state"][:,:,1:],0.,rtol=0.,atol=1.e-14)
result=dict(scenario=scenario,device=dev,solve_timing=timing,validated=True,iterations=info["steps"],cpu_graph=cpu_graph,
    residual=budget["residual"],water=budget,time_s=info["time_s"],
    seconds=dict(imports=ready-start,construction=constructed-ready,assembly_and_upload=uploaded-constructed,
        solve_and_sync=timing['wall_s'],end_to_end=end-start),process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if not oracle:
    np.savez(out+".npz",**fields)
else:
    reference=np.load(oracle+".npz")
    assert set(fields)==set(reference.files)
    metrics={}
    for key,y in fields.items():
        expected=reference[key]
        assert y.shape==expected.shape and np.isfinite(expected).all(),key
        delta=y-expected
        norm=float(np.linalg.norm(expected))
        metrics[key]=dict(max_abs=float(np.max(np.abs(delta))),rms=float(np.mean(delta**2)**.5),
            relative_l2=float(np.linalg.norm(delta))/norm if norm else None)
        np.testing.assert_allclose(y,expected,rtol=1.e-14,atol=1.e-15)
    trace=wp.stop_kernel_trace()
    assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
    assert wp.launch_count(dev)>=sum(row["launches"] for row in trace)
    for row in trace:
        if row["name"]=="finish_step":
            assert row["launches"]==info["steps"]
            break
    else:
        raise AssertionError("no accepted timestep kernel")
    result.update(validated=True,level="model",scope="FullSWESolver state, peak, water balance, face volumes, step statistics and histogram",
        trace=trace,counters=wp.device_stats(dev),metrics=metrics)
with open(out+".json","w") as f:
    json.dump(result,f,allow_nan=False,sort_keys=True,indent=2)
print(json.dumps(result,sort_keys=True))
"#;

#[test]
#[ignore = "requires a trusted FloodWarp checkout and a separate Warp CPU oracle interpreter"]
fn flood_solutions() {
    let root = fs::canonicalize(env::var_os("FLOODWARP_ROOT").unwrap())
        .unwrap()
        .join("src");
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let reference = env::var_os("WARP_REFERENCE_PYTHON").unwrap();
    let interpreter = env::var_os("WARP_TEST_PYTHON").unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("flood-extension");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(root.join("floodwarp/full_swe_kernels.py"))
        .arg(&extension)
        .arg(backend)
        .arg("--also")
        .arg(root.join("floodwarp/fv1_cfl.py"))
        .env("WARP_FLOAT", "f64")
        .env("WARP_CHECKED", "1")
        .env("WARP_ORDERED", "0");
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    for scenario in [
        "fv1_lake",
        "fv1_dam",
        "fv1_cpu_graph",
        "fv1_star",
        "fv1_hllc",
        "fv1_stage",
        "fv1_linear",
    ] {
        let expected = output.join(format!("{scenario}-reference"));
        let mut targets = vec!["oracle", "cpu"];
        if device != "cpu" && scenario != "fv1_cpu_graph" {
            targets.push(&device);
        }
        for target in targets {
            let (python, selected, location, oracle, paths) = if target == "oracle" {
                (
                    &reference,
                    "cpu",
                    expected.clone(),
                    Path::new(""),
                    vec![&root],
                )
            } else {
                (
                    &interpreter,
                    target,
                    output.join(format!("{scenario}-{target}")),
                    expected.as_path(),
                    vec![&extension, &root],
                )
            };
            let status = Command::new(python)
                .args(["-B", "-c", MODEL, selected])
                .arg(location)
                .arg(oracle)
                .arg(scenario)
                .env("PYTHONPATH", common::python_path(paths))
                .current_dir(&output)
                .status()
                .unwrap();
            assert!(status.success(), "{scenario} failed on {target}");
        }
    }
}

const RESTART: &str = r#"
from host_timing import Measurement
import collections,json,resource,sys,time
from pathlib import Path
import numpy as np
import test_fv2 as suite
import warp as wp
device,label=sys.argv[1:]
converted=label!="reference"
assert hasattr(wp,"device_stats")==converted
factory=suite.create_overland_solver

def counters():
    return wp.device_stats(device) if converted else {}

def delta(before):
    after=counters()
    return {k:after[k]-v for k,v in before.items() if k not in ("peak_bytes","allocated_bytes")}

def observe(**options):
    layout=options.get("execution_mode","dense")
    before=counters()
    t=time.perf_counter()
    solver=factory(**options)
    wp.synchronize_device(device)
    built=time.perf_counter()
    if layout in models:
        return solver  # the original test also checks a configuration mismatch
    models[layout]=solver
    setup[layout]=dict(construction_s=built-t,construction_counters=delta(before))
    initialized=counters()
    original=solver.run_device_loop
    def measure(**kwargs):
        wp.synchronize_device(device)
        if "initialization_s" not in setup[layout]:
            setup[layout].update(initialization_s=time.perf_counter()-built,initialization_counters=delta(initialized))
        before=counters()
        timer=Measurement()
        result=original(**kwargs)
        wp.synchronize_device(device)
        timing=timer.finish(device)
        runs.append(dict(solve_timing=timing,layout=layout,duration_s=kwargs["duration"],steps=result["steps"],
                         solve_and_sync_s=timing['wall_s'],counters=delta(before),
                         compilation_s=result.get("compilation_seconds"),graph_capture_s=result.get("graph_capture_seconds")))
        return result
    solver.run_device_loop=measure
    return solver

def snapshot(model):
    budget=model.cumulative_accounting()
    assert all(np.isfinite(v) for v in budget.values()) and abs(budget["residual"])<2.e-12
    data=dict(state=model.get_conservative_state(),peak=model.get_max_water_depth(),
              infiltration=model.cumulative_infiltration_m(),steps=np.array(model.steps),time=np.array(model.time))
    data.update(model.get_cumulative_face_volumes())
    assert data["state"][:,:,0].min()>=0.
    assert all(np.isfinite(x).all() for x in data.values())
    return data,budget

suite.create_overland_solver=observe
for method,integration in [("fv1_hancock","hancock"),("fv1_hancock","hancock_low_froude"),
                           ("fv2","rk2"),("fv1_muscl_euler","euler")]:
    scenario="fv2-restart-"+integration
    key=scenario+"-"+label
    target=Path(key)
    target.mkdir()
    models,setup,runs={},{},[]
    if converted:
        wp.start_kernel_trace(device)
    start=time.perf_counter()
    try:
        suite.test_fv2_oracle_and_restart(device,target,method,integration)
        wp.synchronize_device(device)
        elapsed=time.perf_counter()-start
        data,budget=snapshot(models["dense"])
        restarted,restarted_budget=snapshot(models["sparse"])
        for name,value in data.items():
            np.testing.assert_array_equal(value,restarted[name],err_msg=name)
        for solver in models.values():
            del solver.run_device_loop
    finally:
        trace=wp.stop_kernel_trace() if converted else []
    counts=collections.Counter()
    for item in trace:
        counts[item["execution_mode"]]+=item["launches"]
    report=dict(device=device,scenario=scenario,level="model",validated=False,
                scope="Original adaptive oracle and dense/sparse restart, final fields against Warp CPU",
                method=method,integration=integration,launch_modes=counts,elapsed=elapsed,trace=trace,
                setup=setup,runs=runs,water=budget,restart_water=restarted_budget,steps=int(data["steps"]),
                process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,counters=counters())
    errors={}
    try:
        if converted:
            assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
            with np.load(scenario+".npz") as oracle:
                assert set(data)==set(oracle.files)
                for name,x in data.items():
                    y=oracle[name]
                    assert x.shape==y.shape and x.dtype==y.dtype and np.isfinite(y).all(),name
                    if x.dtype.kind=="f":
                        errors[name]=float(np.max(np.abs(x-y),initial=0.))
                        np.testing.assert_allclose(x,y,rtol=2.e-13,atol=2.e-14,equal_nan=False,err_msg=name)
                    else:
                        np.testing.assert_array_equal(x,y,err_msg=name)
        else:
            np.savez(scenario+".npz",**data)
        report["validated"]=True
    except Exception as exc:
        report["failure"]=str(exc)
        raise
    finally:
        report["max_errors"]=errors
        Path(key+".json").write_text(json.dumps(report,allow_nan=False,sort_keys=True,indent=2))
    print(key,counts,report["steps"],errors,budget["residual"],flush=True)
"#;

#[test]
#[ignore = "requires FloodWarp with tests, NumPy, SciPy, pytest and separate Warp CPU"]
fn adaptive_restart() {
    let root = fs::canonicalize(env::var_os("FLOODWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("restart-extension");
    let package = root.join("src/floodwarp");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(package.join("fv2_kernels.py"))
        .arg(&extension)
        .arg(backend)
        .env("WARP_FLOAT", "f64")
        .env("WARP_CHECKED", "1")
        .env("WARP_ORDERED", "0");
    for name in [
        "fv1_plus_kernels",
        "full_swe_kernels",
        "fv1_cfl",
        "fv2_diagnostics",
        "hancock_structures",
        "hancock_tiles",
        "hancock_hybrid",
        "_swe_readback",
    ] {
        build.arg("--also").arg(package.join(format!("{name}.py")));
    }
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    let mut targets = vec!["reference", "cpu"];
    if device != "cpu" {
        targets.push(device.as_str());
    }
    for target in targets {
        let mut paths = vec![root.join("src"), root.clone(), root.join("tests")];
        let (python, selected) = if target == "reference" {
            ("WARP_REFERENCE_PYTHON", "cpu")
        } else {
            paths.insert(0, extension.clone());
            ("WARP_TEST_PYTHON", target)
        };
        let path = common::python_path(paths);
        for source in [
            RESTART,
            include_str!("../../../tests/structure_links.py"),
            include_str!("../../../tests/hancock_channel.py"),
        ] {
            let status = Command::new(env::var_os(python).unwrap())
                .args(["-B", "-c", source, selected, target])
                .env("GPU_EXECUTION_DEVICE", selected)
                .env("PYTHONPATH", &path)
                .current_dir(&output)
                .status()
                .unwrap();
            assert!(status.success(), "restart scenarios failed on {target}");
        }
    }
}
