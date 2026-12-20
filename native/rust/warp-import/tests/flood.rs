// SPDX-License-Identifier: AGPL-3.0-only
//! End-to-end external FloodWarp check. All time integration, array
//! construction and kernels come from the original solver.
use std::{env, fs, path::Path, process::Command};

const MODEL: &str = r#"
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
cpu_graph=scenario=="fv1_cpu_graph"
info=model.run_device_loop(duration=.5,max_steps=128,use_cpu_graph=cpu_graph,track_flux=mode=="hllc")
wp.synchronize_device(dev)
end=time.perf_counter()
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
assert np.isfinite(fields["state"]).all() and fields["state"][:,:,0].min()>=0.
if lake:
    np.testing.assert_allclose(fields["state"][:,:,0],np.where(active,initial,0.),rtol=0.,atol=1.e-14)
    np.testing.assert_allclose(fields["state"][:,:,1:],0.,rtol=0.,atol=1.e-14)
result=dict(scenario=scenario,device=dev,iterations=info["steps"],cpu_graph=cpu_graph,
    residual=budget["residual"],water=budget,time_s=info["time_s"],
    seconds=dict(imports=ready-start,construction=constructed-ready,assembly_and_upload=uploaded-constructed,
        solve_and_sync=end-uploaded,end_to_end=end-start),process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if not oracle:
    np.savez(out+".npz",**fields)
else:
    reference=np.load(oracle+".npz")
    assert set(fields)==set(reference.files)
    metrics={}
    for key,y in fields.items():
        expected=reference[key]
        delta=y-expected
        norm=float(np.linalg.norm(expected))
        metrics[key]=dict(max_abs=float(np.max(np.abs(delta))),rms=float(np.mean(delta**2)**.5),
            relative_l2=float(np.linalg.norm(delta))/norm if norm else None)
        np.testing.assert_allclose(y,expected,rtol=1.e-14,atol=1.e-15)
    trace=wp.stop_kernel_trace()
    assert trace and wp.launch_count(dev)>=sum(row["launches"] for row in trace)
    for row in trace:
        if row["name"]=="finish_step":
            assert row["launches"]==info["steps"]
            break
    else:
        raise AssertionError("no accepted timestep kernel")
    result.update(validated=True,level="model",scope="FullSWESolver state, peak, water balance, face volumes, step statistics and histogram",
        trace=trace,counters=wp.device_stats(dev),metrics=metrics)
with open(out+".json","w") as f:
    json.dump(result,f,sort_keys=True,indent=2)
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
        .env("WARP_FLOAT", "f64");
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
                .env("PYTHONPATH", env::join_paths(paths).unwrap())
                .current_dir(&output)
                .status()
                .unwrap();
            assert!(status.success(), "{scenario} failed on {target}");
        }
    }
}

const RESTART: &str = r#"
import collections,json,sys,time
from pathlib import Path
import test_fv2 as suite
import warp as wp
device=sys.argv[1]
assert hasattr(wp,"device_stats")
for method,integration in [("fv1_muscl_euler","euler"),("fv2","rk2"),
                           ("fv1_hancock","hancock"),("fv1_hancock","hancock_low_froude")]:
    scenario="fv2-restart-"+integration
    key=scenario+"-"+device
    target=Path(key)
    target.mkdir(exist_ok=True)
    wp.start_kernel_trace(device)
    start=time.perf_counter()
    try:
        suite.test_fv2_oracle_and_restart(device,target,method,integration)
        wp.synchronize_device(device)
    finally:
        trace=wp.stop_kernel_trace()
    counts=collections.Counter()
    for item in trace:
        counts[item["execution_mode"]]+=item["launches"]
    assert trace
    print(key,counts,flush=True)
    report=dict(device=device,scenario=scenario,level="model",validated=True,
                scope="Original FloodWarp adaptive oracle, accounting and dense/sparse restart checks",
                method=method,integration=integration,launch_modes=counts,elapsed=time.perf_counter()-start,trace=trace)
    Path(key+".json").write_text(json.dumps(report,allow_nan=False,sort_keys=True,indent=2))
"#;

#[test]
#[ignore = "requires a trusted FloodWarp checkout with its tests, NumPy, SciPy and pytest"]
fn adaptive_restart() {
    let root = fs::canonicalize(env::var_os("FLOODWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let interpreter = env::var_os("WARP_TEST_PYTHON").unwrap();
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
        .env(
            "WARP_ORDERED",
            env::var("WARP_ORDERED").unwrap_or("1".into()),
        );
    for name in [
        "fv1_plus_kernels",
        "full_swe_kernels",
        "fv1_cfl",
        "fv2_diagnostics",
        "_swe_readback",
    ] {
        build.arg("--also").arg(package.join(format!("{name}.py")));
    }
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    let mut targets = vec!["cpu"];
    if device != "cpu" {
        targets.push(device.as_str());
    }
    let paths = env::join_paths([
        extension,
        root.join("src"),
        root.clone(),
        root.join("tests"),
    ])
    .unwrap();
    for target in targets {
        let status = Command::new(&interpreter)
            .args(["-B", "-c", RESTART, target])
            .env("GPU_EXECUTION_DEVICE", target)
            .env("PYTHONPATH", &paths)
            .current_dir(&output)
            .status()
            .unwrap();
        assert!(status.success(), "restart scenarios failed on {target}");
    }
}
