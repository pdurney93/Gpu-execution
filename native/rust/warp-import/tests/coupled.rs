// SPDX-License-Identifier: AGPL-3.0-only
//! Execute intact external coupled scenarios. Observe the model returned
//! by the original case factory to compare paired state after each test.
mod common;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};
const DRIVER: &str = r#"
from host_timing import Measurement
import collections,importlib.util,json,os,sys,time
from pathlib import Path
import numpy as np
import warp as wp

dev,label,group=sys.argv[1:]
converted=label!="reference"
assert hasattr(wp,"device_stats")==converted
wp.init()
spec=importlib.util.spec_from_file_location("external_suite",os.environ["SHANZ_SUITE"])
suite=importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
if group=="mixed":
    from tests.coupling import test_fv1_chronology as suite
    factory=suite.mixed_contact_case
else:
    factory=suite.coupled_column
warmup=[]

def prepare_driver():
    # A first Vulkan pipeline build can exhaust a physical interval's
    # deadline. Warm a separate model, leaving every test budget unchanged.
    for attempt in range(3):
        if group=="mixed":
            trial=factory(device=dev,device_acceptance=True,device_supply=True)
            duration=.02
        else:
            trial=factory(device=dev,interval_s=.01,surface_depth_m=.2,subsurface_head_m=.1,
                          time_scheme="bdf2",temporal_control=True)
            duration=.01
        start=time.perf_counter()
        try:
            trial.advance_interval(duration_s=duration)
            wp.synchronize_device(dev)
        except Exception as exc:
            if "wall_budget:" not in str(exc) or attempt==2:
                raise
            wp.synchronize_device(dev)
            warmup.append(dict(elapsed=time.perf_counter()-start,failure=str(exc)))
        else:
            warmup.append(dict(elapsed=time.perf_counter()-start))
            break
    print("separate warm-up",group,warmup,flush=True)

if group in ("column","mixed") and dev!="cpu" and os.environ.get("WARP_COUPLED_WARMUP")=="1":
    prepare_driver()

def observe_model(**kwargs):
    global model
    model=factory(**kwargs)
    return model

if group=="mixed":
    suite.mixed_contact_case=observe_model
else:
    suite.coupled_column=observe_model

def snapshot():
    state=model.capture_state()
    fields={}
    for name in ("time_s","infiltration_m3","exfiltration_m3","last_rate_m3_s","cumulative_mass_defect_m3"):
        fields[name]=np.asarray(state[name]).copy()
    fields["surface"]=model.surface.get_conservative_state().copy()
    fields["pressure"]=model.richards.system.state.pressure.numpy().copy()
    for section in ("arrays","temporal","forcing"):
        for key,value in (state["native"][section] or {}).items():
            if isinstance(value,np.ndarray):
                fields[section+"."+key]=value.copy()
    for key in ("inward","outward","inward_compensation","outward_compensation"):
        fields["exchange."+key]=getattr(model,key).numpy().copy()
    if group=="mixed":
        assert len(model.records)==2
        fields["corrections"]=np.array([r["correction"] for r in model.records])
        for i,row in enumerate(model.records):
            fields[f"interval.{i}.steps"]=np.asarray(row["native_dts_days"])
        assert fields["pressure"].size==2 and fields["surface"].shape[:2]==(1,1)
        assert all(x>0. for x in (model.infiltration_m3.item(),model.exfiltration_m3.item()))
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
            if key.startswith("interval."):
                assert np.isfinite(x).all() and np.isfinite(y).all(),key
                np.testing.assert_array_equal(x,y,err_msg=key)
            elif x.dtype.kind=="f":
                assert np.isfinite(x).all() and np.isfinite(y).all(),key
                np.testing.assert_allclose(x,y,rtol=1.e-13,atol=1.e-14,err_msg=key,equal_nan=False)
                errors[key]=float(np.max(np.abs(x-y),initial=0.))
            else:
                np.testing.assert_array_equal(x,y,err_msg=key)
    return errors

def run_case(name,test,*args):
    scenario="fv1-native-"+name
    print("starting",label,scenario,flush=True)
    if converted:
        wp.start_kernel_trace(dev)
    timer=Measurement()
    try:
        test(dev,*args)
        wp.synchronize_device(dev)
    finally:
        trace=wp.stop_kernel_trace() if converted else []
    timing=timer.finish(dev)
    elapsed=timing['wall_s']
    data=snapshot()
    counts=collections.Counter()
    for item in trace:
        counts[item["execution_mode"]]+=int(item["launches"])
    report=dict(scenario=scenario,workflow_timing=timing,scope="Original coupled surface and subsurface tests and separate checkpoint comparison",
        level="model",device=dev,trace=trace,launch_modes=counts,fields=len(data),elapsed=elapsed,
        budget=float(data["cumulative_mass_defect_m3"]),pressure=data["pressure"].squeeze().tolist(),
        depth=float(data["surface"][0,0,0]),infiltration=float(data["infiltration_m3"].item()),
        exfiltration=float(data["exfiltration_m3"].item()),records=len(model.records),validated=False)
    report["warmup"]=warmup
    report["accepted_end_s"]=[float(row["end_s"]) for row in model.records]
    report["rejections"]=[dict(failure=row["failure"],deadline=bool(row["execution_deadline"])) for row in model.rejections]
    try:
        errors=compare(data,scenario)
        report["max_errors"]=errors
        if converted:
            assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
        report["validated"]=True
    except Exception as exc:
        report["failure"]=str(exc)
        raise
    finally:
        with open(scenario+"-"+label+".json","x") as output:
            json.dump(report,output,allow_nan=False,sort_keys=True,indent=2)
    print("passed",label,scenario,counts,len(data),max(errors.values()),report["budget"],elapsed,flush=True)

def mixed_restart(device,supply):
    # The last successful factory call constructs the restart target.
    directory=Path(f"restart-{label}-{supply}")
    directory.mkdir()
    suite.test_mixed_device_gate_preserves_schedule_fields_and_durable_restart(directory,supply,device)

if group=="mixed":
    run_case("mixed-device",mixed_restart,True)
    run_case("mixed-host",mixed_restart,False)
elif group=="controls":
    from tests.coupling import test_richards_device_control as controls
    if converted:
        wp.start_kernel_trace(dev)
    timer=Measurement()
    controls.test_device_contact_capacity_and_shared_pool_match_host(dev)
    controls.test_surface_ledger_rebinds_and_differences_before_summing(dev)
    controls.test_mixed_device_reduction_matches_host_and_rejects_invalid_links(dev)
    wp.synchronize_device(dev)
    timing=timer.finish(dev)
    trace=wp.stop_kernel_trace() if converted else []
    if converted:
        assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
    report=dict(scenario="exchange-controls",scope="Shared-pool capacity, surface ledger rebinding and mixed reduction",
        level="sequence",device=dev,trace=trace,validated=True,workflow_timing=timing)
    with open("exchange-controls-"+label+".json","x") as output:
        json.dump(report,output,allow_nan=False,indent=2)
else:
    run_case("rain-retry",suite.test_rainfall_guess_cannot_force_infiltration_or_change_rollback)
    run_case("withdrawal",suite.test_finite_supply_rain_cessation_and_complete_momentum_withdrawal,"backward_euler",0)
    run_case("bdf2-replay",suite.test_failure_restores_both_physical_states_and_temporal_history)
"#;

#[test]
#[ignore = "requires three trusted source checkouts and an isolated Warp CPU environment"]
fn native_surface_exchange() {
    verify("column");
}

#[test]
#[ignore = "requires SHANZ, RichardsWarp, FloodWarp and Warp CPU"]
fn multiresolution_exchange() {
    verify("mixed");
}

#[test]
#[ignore = "requires SHANZ, RichardsWarp, FloodWarp and Warp CPU"]
fn exchange_controls() {
    verify("controls");
}

#[test]
#[ignore = "requires SHANZ native exchange configuration, RichardsWarp, FloodWarp and Warp CPU"]
fn native_workflow_checkpoint() {
    verify("workflow");
}

fn verify(group: &str) {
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
    // All controls use the same immutable registry. Only share it
    // inside this test process, never by trusting a pre-existing file.
    static EXTENSION: OnceLock<PathBuf> = OnceLock::new();
    let extension =
        EXTENSION.get_or_init(|| build_extension(&output, &sh, &rw, &fw, backend, group));
    if group == "workflow" {
        let directory = output.join("native-exchange");
        fs::create_dir(&directory).unwrap();
        let config = match env::var_os("SHANZ_EXCHANGE_CONFIG") {
            Some(path) => fs::canonicalize(path).unwrap(),
            None => sh.join("examples/native_fv1/exchange.json"),
        };
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/shanz_native.py");
        for phase in ["reference", "cpu", "stop", "resume"] {
            let (python, paths) = if phase == "reference" {
                ("WARP_REFERENCE_PYTHON", vec![&sh, &rw, &fw])
            } else {
                ("WARP_TEST_PYTHON", vec![extension, &sh, &rw, &fw])
            };
            let status = Command::new(env::var_os(python).unwrap())
                .arg("-B")
                .arg(&script)
                .arg(phase)
                .arg(&config)
                .env("GPU_EXECUTION_DEVICE", "cpu")
                .env("PYTHONPATH", common::python_path(paths))
                .current_dir(&directory)
                .status()
                .unwrap();
            assert!(status.success(), "native exchange failed during {phase}");
        }
        return;
    }
    let mut labels = vec!["reference", "cpu"];
    if device != "cpu" {
        labels.push(device.as_str());
    }
    for label in labels {
        let (python, selected, paths) = if label == "reference" {
            ("WARP_REFERENCE_PYTHON", "cpu", vec![&sh, &rw, &fw])
        } else {
            ("WARP_TEST_PYTHON", label, vec![extension, &sh, &rw, &fw])
        };
        let status = Command::new(env::var_os(python).unwrap())
            .args(["-B", "-c", DRIVER, selected, label, group])
            .env("GPU_EXECUTION_DEVICE", selected)
            .env("PYTHONPATH", common::python_path(paths))
            .env("SHANZ_SUITE", sh.join("tests/coupling/test_fv1_native.py"))
            .current_dir(&output)
            .status()
            .unwrap();
        assert!(status.success(), "coupled scenarios failed for {label}");
    }
}

fn build_extension(
    output: &Path,
    sh: &Path,
    rw: &Path,
    fw: &Path,
    backend: &str,
    group: &str,
) -> PathBuf {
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
    if group != "column"
        || interface
            .join("coupling/multiresolution/device_supply.py")
            .is_file()
    {
        for file in ["device_supply", "device_acceptance"] {
            build
                .arg("--also")
                .arg(interface.join(format!("coupling/multiresolution/{file}.py")));
        }
    }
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
        "surface_trajectory",
        "nonlinear_accuracy",
        "storage_history_error",
        "temporal_error",
    ] {
        build
            .arg("--also")
            .arg(soil.join(format!("fv3d/{file}.py")));
    }
    for file in [
        "fv/norms.py",
        "fv/convergence_gpu.py",
        "coupling/root_zone.py",
        "coupling/root_storage.py",
    ] {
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
    extension
}
