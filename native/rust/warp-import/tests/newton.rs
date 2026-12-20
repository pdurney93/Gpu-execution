// SPDX-License-Identifier: AGPL-3.0-only
//! Run the reference project's own column tests against both runtimes.
//! Only device selection and independent observation of final state are
//! added. No numerical code or fixture data from the checkout is embedded.
mod common;
use std::{env, fs, process::Command};

const DRIVER: &str = r#"
from host_timing import Measurement
import collections,json,sys,time
import numpy as np
import warp as wp
from tests.fv3d import test_nmpfa_newton as suite
dev,mode=sys.argv[1:]
converted=mode!="reference"
assert hasattr(wp,"device_stats")==converted
wp.init()
real_system=suite.WarpNmpfaSystem
real_solver=suite.WarpNmpfaNewton

def create_system(**options):
    options["device"]=dev
    return real_system(**options)

def create_solver(**options):
    global solver,system
    system=options["system"]
    solver=real_solver(**options)
    return solver

suite.WarpNmpfaSystem=create_system
suite.WarpNmpfaNewton=create_solver

def snapshot():
    fields={}
    for name,value in vars(system.state).items():
        if isinstance(value,wp.array):
            fields[name]=value.numpy().copy()
    assert "pressure" in fields and "boundary_flux" in fields
    return fields

def run_case(name,test):
    print("start",mode,name,flush=True)
    timer=Measurement()
    if converted:
        wp.start_kernel_trace(dev)
    try:
        test()
        wp.synchronize_device(dev)
    finally:
        trace=wp.stop_kernel_trace() if converted else []
    timing=timer.finish(dev)
    elapsed=timing['wall_s']
    state=snapshot()
    scenario="nmpfa-"+name
    if not converted:
        np.savez(scenario+".npz",**state)
    errors={}
    with np.load(scenario+".npz") as oracle:
        assert set(oracle.files)==set(state)
        for key,values in state.items():
            expected=oracle[key]
            assert values.shape==expected.shape and values.dtype==expected.dtype,key
            if expected.dtype.kind=="f":
                assert np.isfinite(values).all() and np.isfinite(expected).all(),key
                np.testing.assert_allclose(values,expected,rtol=1.e-13,atol=1.e-14,equal_nan=False,err_msg=key)
                errors[key]=float(np.max(np.abs(values-expected),initial=0.))
            else:
                np.testing.assert_array_equal(values,expected,err_msg=key)
    counts=collections.Counter()
    for item in trace:
        counts[item["execution_mode"]]+=int(item["launches"])
    stats=solver.statistics
    report=dict(scenario=scenario,workflow_timing=timing,scope="original one-cell Newton scenario with device selection and post-solve state comparison",
             level="model",validated=True,device=dev,trace=trace,launch_modes=counts,fields=len(state),
             max_errors=errors,elapsed=elapsed,pressure=float(state["pressure"][0]),
             iterations=stats.get("iterations"),water_budget=stats.get("independent_water_budget_m3"),
             rollback=stats.get("rollback_exact"))
    print(mode,name,counts,len(state),max(errors.values()),report["pressure"],report["iterations"],elapsed,flush=True)
    if converted:
        assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
    with open(scenario+"-"+mode+".json","x") as output:
        json.dump(report,output,allow_nan=False,indent=2,sort_keys=True)
run_case("saturated",suite.test_native_backward_euler_matches_analytical_boundary_and_storage)
run_case("rollback",suite.test_native_failure_restores_entry_pressure_old_pressure_active_and_storage)
run_case("unsaturated",suite.test_unsaturated_nonlinear_storage_and_adaptive_forcing_match_independent_root)
"#;

#[test]
#[ignore = "requires RichardsWarp with its tests, SciPy, pytest and an isolated Warp CPU environment"]
fn original_newton_columns() {
    let root = fs::canonicalize(env::var_os("RICHARDSWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("newton-extension");
    let package = root.join("richardswarp");
    let modules = package.join("fv3d");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(modules.join("nmpfa_kernels.py"))
        .arg(&extension)
        .arg(backend)
        .env("WARP_IMPORT_ROOTS", &package)
        .env("WARP_FLOAT", "f64")
        .env("WARP_ORDERED", "0")
        .env("WARP_CHECKED", "1");
    for suffix in [
        "flat_donor",
        "donor_search",
        "donor_geometry",
        "donor_tangent",
        "donor_cached_actions",
        "newton",
        "krylov",
        "convergence",
        "packed",
        "preconditioner",
    ] {
        build
            .arg("--also")
            .arg(modules.join(format!("nmpfa_{suffix}.py")));
    }
    for file in ["norms.py", "convergence_gpu.py"] {
        build.arg("--also").arg(package.join("fv").join(file));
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
            .args(["-B", "-c", DRIVER, selected, label])
            .env("GPU_EXECUTION_DEVICE", selected)
            .env("PYTHONPATH", common::python_path(paths))
            .current_dir(&output)
            .status()
            .unwrap();
        assert!(status.success(), "Newton scenarios failed for {label}");
    }
}
