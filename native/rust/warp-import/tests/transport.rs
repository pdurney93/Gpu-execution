// SPDX-License-Identifier: AGPL-3.0-only
//! Compare original stationary and transient solute solvers across
//! storage precisions. Keep inputs, budgets and execution evidence separate.
mod common;
use std::{env, fs, process::Command};

const MODEL: &str = r#"
from host_timing import Measurement
import dataclasses,json,sys,resource,time
start=time.perf_counter()
import numpy as np
import warp as wp
from richardswarp._transport_core.mesh.structured3d import StructuredGrid3D
from richardswarp._transport_core.transport.model import TransportProblem
from richardswarp._transport_core.transport.solver import TransportSolver
from richardswarp._transport_core.backend.precision import PrecisionPolicy
from richardswarp._transport_core.transport.flow import FlowInterval
from richardswarp._transport_core.transport.transient import TransientTransportSolver
dev,label=sys.argv[1:]
converted=label!="reference"
assert hasattr(wp,"device_stats")==converted
ready=time.perf_counter()

def compare(fields, name):
    metrics={}
    with np.load(name) as oracle:
        assert set(oracle.files)==set(fields)
        for key,value in fields.items():
            expected=oracle[key]
            assert value.shape==expected.shape
            assert np.isfinite(value).all() and np.isfinite(expected).all()
            if key in ("counts","steps","times") or value.dtype==np.float32:
                np.testing.assert_array_equal(value,expected)
            else:
                np.testing.assert_allclose(value,expected,rtol=1.e-14,atol=1.e-15)
            delta=value.astype(np.float64)-expected.astype(np.float64)
            norm=float(np.linalg.norm(expected.astype(np.float64)))
            metrics[key]=dict(max_abs=float(np.max(np.abs(delta))),rms=float(np.mean(delta**2)**.5),
                relative_l2=float(np.linalg.norm(delta))/norm if norm else None)
    return metrics

def tracer(transient,precision,method,advection):
    mode="changing" if transient else "steady"
    scenario=f"solute_{mode}_{method}_{advection}_{precision.__name__}"
    if converted:
        wp.start_kernel_trace(dev)
        before=wp.device_stats(dev)
    began=time.perf_counter()
    mesh=StructuredGrid3D(17,5,4)
    k,j,i=np.indices(mesh.shape)
    initial=.25+.75*np.exp(-((i-6.)**2+(j-2.)**2+(k-1.)**2)/5.)
    settings=dict(backend="warp",device=dev,method=method,advection=advection,
                  maximum_time_step=.125,linear_preconditioner="diagonal",use_cuda_graphs=False)
    source=dict(output_times=[.25,.5,.75],observation_cells=[0,29,142,339])
    policy=PrecisionPolicy(storage_dtype=precision)
    if transient:
        source["intervals"]=[
            FlowInterval(0.,.5,.375,.40625,.0625,-.015625,0.,dispersion=.002,
                         injection_volume=.03125,injection_concentration=.25,
                         inflow_concentrations={"xmin":.75,"ymax":.5}),
            FlowInterval(.5,1.,.40625,.375,-.0625,.015625,0.,dispersion=.002,
                         extraction_volume=.03125,inflow_concentrations={"xmax":.5,"ymin":.375})]
        built=time.perf_counter()
        solver=TransientTransportSolver(mesh,precision_policy=policy,**settings)
    else:
        source["stop_time"]=1.
        problem=TransportProblem(mesh,.375,.125,-.03125,0.,dispersion=.002,
                inflow_concentrations={"xmin":.75,"ymax":.5},precision_policy=policy)
        built=time.perf_counter()
        solver=TransportSolver(problem,**settings)
    wp.synchronize_device(dev)
    uploaded=time.perf_counter()
    timer=Measurement()
    result=solver.run(initial,**source)
    wp.synchronize_device(dev)
    end=time.perf_counter()
    timing=timer.finish(dev)
    assert result.backend=="warp" and result.accepted_steps==8 and not result.rejected_steps
    assert (result.linear_iterations>0)==(method=="backward_euler")
    fields=dict(states=np.stack(result.states),times=result.times,mass=result.mass_history,
        observations=result.observation_history,steps=result.step_times,
        counts=np.array([result.accepted_steps,result.rejected_steps,result.linear_iterations,result.limited_faces]),
        budget=np.array(dataclasses.astuple(result.budget)))
    if transient:
        fields.update(water=np.stack(result.water_volumes),inventory=np.stack(result.solute_masses),
                      retained=np.stack(result.retained_masses))
        assert np.all(fields["water"][-1]==.375)
    report=dict(scenario=scenario,device=dev,solve_timing=timing,validated=True,iterations=result.accepted_steps,
        linear_iterations=result.linear_iterations,mass_error=float(result.budget.mass_error),
        seconds=dict(session_imports=ready-start,construction=built-began,assembly_and_upload=uploaded-built,
                     solve_and_sync=timing['wall_s'],end_to_end=end-began),
        process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    name=scenario+"-reference.npz"
    if converted:
        trace=wp.stop_kernel_trace()
        counts=wp.device_stats(dev)
        for key in counts:
            if key not in ("peak_bytes","allocated_bytes"):
                counts[key]-=before[key]
        assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
        assert sum(row["launches"] for row in trace)>result.accepted_steps
        report.update(trace=trace,counters=counts,metrics=compare(fields,name),validated=True,
            level="model",scope="TransportSolver states, budgets, mass, observations and step history including water and solute inventories for transient flow")
    else:
        np.savez(name,**fields)
    with open(f"{scenario}-{label}.json","w") as out:
        json.dump(report,out,sort_keys=True,indent=2,allow_nan=False)
    print(scenario,label,result.accepted_steps,result.linear_iterations,result.budget.mass_error,flush=True)

for changing in (False,True):
    for storage in (np.float64,np.float32):
        tracer(changing,storage,"ssprk2","muscl")
        if not changing:
            tracer(changing,storage,"ssprk2","upwind")
    tracer(changing,np.float64,"backward_euler","upwind")
"#;

#[test]
#[ignore = "requires a trusted RichardsWarp checkout and a separate Warp CPU interpreter"]
fn transport_solutions() {
    let root = fs::canonicalize(env::var_os("RICHARDSWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("transport-extension");
    let package = root.join("richardswarp/_transport_core");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(package.join("transport/warp_backend.py"))
        .arg(&extension)
        .arg(backend)
        .env("WARP_FLOAT", "f64")
        .env("WARP_CHECKED", "1")
        .env("WARP_ORDERED", "0");
    for path in [
        "transport/warp_transient.py",
        "transport/warp_coupled.py",
        "backend/warp_vector.py",
    ] {
        build.arg("--also").arg(package.join(path));
    }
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
            .env("PYTHONPATH", common::python_path(paths))
            .current_dir(&output)
            .status()
            .unwrap();
        assert!(status.success(), "transport scenarios failed for {label}");
    }
}
