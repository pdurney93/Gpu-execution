// SPDX-License-Identifier: AGPL-3.0-only
//! Execute intact external coupled scenarios. Observe the model returned
//! by the original case factory to compare paired state after each test.
use std::{env, fs, process::Command};
const DRIVER: &str = r#"
import collections,importlib.util,json,os,sys,time
import numpy as np
import warp as wp

dev,label=sys.argv[1:]
converted=label!="reference"
assert hasattr(wp,"device_stats")==converted
wp.init()
spec=importlib.util.spec_from_file_location("external_suite",os.environ["SHANZ_SUITE"])
suite=importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
factory=suite.coupled_column
warmup=[]

def prepare_driver():
    # A first Vulkan pipeline build can exhaust a physical interval's
    # deadline. Warm a separate model, leaving every test budget unchanged.
    for attempt in range(3):
        trial=factory(device=dev,interval_s=.01,surface_depth_m=.2,subsurface_head_m=.1,
                      time_scheme="bdf2",temporal_control=True)
        start=time.perf_counter()
        try:
            trial.advance_interval(duration_s=.01)
            wp.synchronize_device(dev)
        except Exception as exc:
            if "wall_budget:" not in str(exc) or attempt==2:
                raise
            wp.synchronize_device(dev)
            warmup.append(dict(elapsed=time.perf_counter()-start,failure=str(exc)))
        else:
            warmup.append(dict(elapsed=time.perf_counter()-start))
            break
    print("separate BDF2 warm-up",warmup,flush=True)

if dev!="cpu" and os.environ.get("WARP_COUPLED_WARMUP")=="1":
    prepare_driver()

def observe_model(**kwargs):
    global model
    model=factory(**kwargs)
    return model

suite.coupled_column=observe_model

def snapshot():
    state=model.capture_state()
    fields={}
    for name in ("time_s","infiltration_m3","exfiltration_m3","last_rate_m3_s","cumulative_mass_defect_m3"):
        fields[name]=np.asarray(state[name]).copy()
    fields["surface"]=model.surface.get_conservative_state().copy()
    fields["pressure"]=model.richards.system.state.pressure.numpy().copy()
    for group in ("arrays","temporal","forcing"):
        for key,value in (state["native"][group] or {}).items():
            if isinstance(value,np.ndarray):
                fields[group+"."+key]=value.copy()
    for key in ("inward","outward","inward_compensation","outward_compensation"):
        fields["exchange."+key]=getattr(model,key).numpy().copy()
    return fields

def compare(data,scenario):
    errors={}
    if not converted:
        np.savez(scenario+".npz",**data)
    with np.load(scenario+".npz") as oracle:
        assert set(data)==set(oracle.files)
        for key,x in data.items():
            y=oracle[key]
            assert x.shape==y.shape and x.dtype==y.dtype,key
            if x.dtype.kind=="f":
                np.testing.assert_allclose(x,y,rtol=1.e-13,atol=1.e-14,err_msg=key,equal_nan=True)
                good=np.isfinite(x)&np.isfinite(y)
                if good.any():
                    errors[key]=float(np.max(np.abs(x[good]-y[good])))
            else:
                np.testing.assert_array_equal(x,y,err_msg=key)
    return errors

def run_case(name,test,*args):
    scenario="fv1-native-"+name
    print("starting",label,scenario,flush=True)
    if converted:
        wp.start_kernel_trace(dev)
    start=time.perf_counter()
    try:
        test(dev,*args)
        wp.synchronize_device(dev)
    finally:
        trace=wp.stop_kernel_trace() if converted else []
    elapsed=time.perf_counter()-start
    data=snapshot()
    counts=collections.Counter()
    for item in trace:
        counts[item["execution_mode"]]+=int(item["launches"])
    report=dict(scenario=scenario,scope="Original coupled surface and subsurface tests and separate checkpoint comparison",
        level="model",device=dev,trace=trace,launch_modes=counts,fields=len(data),elapsed=elapsed,
        budget=float(data["cumulative_mass_defect_m3"]),pressure=float(data["pressure"].item()),
        depth=float(data["surface"][0,0,0]),infiltration=float(data["infiltration_m3"].item()),
        exfiltration=float(data["exfiltration_m3"].item()),records=len(model.records),validated=False)
    report["warmup"]=warmup
    report["accepted_end_s"]=[float(row["end_s"]) for row in model.records]
    report["rejections"]=[dict(failure=row["failure"],deadline=bool(row["execution_deadline"])) for row in model.rejections]
    try:
        errors=compare(data,scenario)
        report["max_errors"]=errors
        if converted:
            assert counts["standard"]>0 and counts["checked_parallel"]>0 and not counts["ordered"]
        report["validated"]=True
    except Exception as exc:
        report["failure"]=str(exc)
        raise
    finally:
        if converted:
            with open(scenario+"-"+label+".json","w") as output:
                json.dump(report,output,allow_nan=False,sort_keys=True,indent=2)
    print("passed",label,scenario,counts,len(data),max(errors.values()),report["budget"],elapsed,flush=True)

run_case("rain-retry",suite.test_rainfall_guess_cannot_force_infiltration_or_change_rollback)
run_case("withdrawal",suite.test_finite_supply_rain_cessation_and_complete_momentum_withdrawal,"backward_euler",0)
run_case("bdf2-replay",suite.test_failure_restores_both_physical_states_and_temporal_history)
"#;

#[test]
#[ignore = "requires three trusted source checkouts and an isolated Warp CPU environment"]
fn native_surface_exchange() {
    let sh = fs::canonicalize(env::var_os("SHANZ_ROOT").unwrap()).unwrap();
    let rw = fs::canonicalize(env::var_os("RICHARDSWARP_ROOT").unwrap()).unwrap();
    let fw = fs::canonicalize(env::var_os("FLOODWARP_ROOT").unwrap())
        .unwrap()
        .join("src");
    let output = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&output).unwrap();
    let output = fs::canonicalize(output).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("coupled-extension");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    let surface = fw.join("floodwarp");
    let soil = rw.join("richardswarp");
    let interface = sh.join("shanz");
    build
        .arg("build")
        .arg(interface.join("coupling/fv1_native.py"))
        .arg(&extension)
        .arg(backend)
        .env(
            "WARP_IMPORT_ROOTS",
            env::join_paths([&surface, &soil, &interface]).unwrap(),
        )
        .env("WARP_FLOAT", "f64")
        .env("WARP_ORDERED", "0")
        .env("WARP_CHECKED", "1");
    for file in [
        "nmpfa_kernels",
        "nmpfa_flat_donor",
        "nmpfa_donor_search",
        "nmpfa_newton",
        "nmpfa_krylov",
        "nmpfa_convergence",
        "nmpfa_packed",
        "nmpfa_preconditioner",
        "nmpfa_session",
        "nmpfa_temporal",
        "nonlinear_accuracy",
        "storage_history_error",
        "temporal_error",
    ] {
        build
            .arg("--also")
            .arg(soil.join(format!("fv3d/{file}.py")));
    }
    for file in ["fv/norms.py", "fv/convergence_gpu.py"] {
        build.arg("--also").arg(soil.join(file));
    }
    for file in [
        "full_swe_kernels.py",
        "sparse_fv1_kernels.py",
        "_swe_readback.py",
    ] {
        build.arg("--also").arg(surface.join(file));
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
        let (python, selected, paths) = if label == "reference" {
            ("WARP_REFERENCE_PYTHON", "cpu", vec![&sh, &rw, &fw])
        } else {
            ("WARP_TEST_PYTHON", label, vec![&extension, &sh, &rw, &fw])
        };
        let status = Command::new(env::var_os(python).unwrap())
            .args(["-B", "-c", DRIVER, selected, label])
            .env("GPU_EXECUTION_DEVICE", selected)
            .env("PYTHONPATH", env::join_paths(paths).unwrap())
            .env("SHANZ_SUITE", sh.join("tests/coupling/test_fv1_native.py"))
            .current_dir(&output)
            .status()
            .unwrap();
        assert!(status.success(), "coupled scenarios failed for {label}");
    }
}
