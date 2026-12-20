// SPDX-License-Identifier: AGPL-3.0-only
//! Run the trusted, unmodified host checks in fresh processes. Record
//! model evidence only after every original assertion and field comparison.
use std::{env, fs, process::Command};
const DRIVER: &str = r#"
from host_timing import Measurement
import importlib.util,os,sys,collections,json
from pathlib import Path
import numpy as np
import warp as wp
from working_tests import validate_npf662_confined as factory
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

dev,label,scenario=sys.argv[1:]
streams=scenario=="sfr-history"
converted=label!="reference"
assert hasattr(wp,"device_stats")==converted
wp.init()
spec=importlib.util.spec_from_file_location("history_suite",os.environ["SUITE"])
suite=importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
build=factory.make_gpu_model
solver=WarpDarcySolver3D.solve
transient=WarpDarcySolver3D.solve_transient_npf
tangent=NPFLinearization.jvp
fields={}
periods=[]
durations=[]
methods=[]
fgmres=scenario=="npf-history-fgmres"

def select_method(options):
    # This symmetric problem automatically uses PCG on CPU, FGMRES
    # elsewhere. Keep GPU defaults. Choose its public equivalent on CPU.
    if fgmres and dev=="cpu" and options.get("npf_layout")=="packed":
        options["npf_krylov_method"]="fgmres"


def select_device(*,case,device):
    return build(case=case,device=dev)

def observe_head(model,**options):
    select_method(options)
    result=solver(model,**options)
    if isinstance(result,tuple) and isinstance(result[0],np.ndarray):
        methods.append(result[1]["krylov_method"])
        fields["solve_"+str(len(fields))]=result[0].copy()
    return result

def observe_history(model,**options):
    select_method(options)
    result=transient(model,**options)
    fields["history_"+str(len(fields))]=np.array(result[0],copy=True)
    for step in result[1]["periods"]:
        methods.append(step["krylov_method"])
        assert step["converged"]
        periods.append(dict(layout=step["npf_layout"],reused=bool(step["multigrid"]["hierarchy_reused"])))
    return result

def observe_direction(op,*args,**kwargs):
    result=tangent(op,*args,**kwargs)
    fields["response_"+str(len(fields))]=np.array(result,copy=True)
    return result


def observe_streams(model,*args,**options):
    result=transient(model,*args,**options)
    heads,info=result
    assert info["converged"]
    prefix="segment_"+str(len(durations))
    durations.append(list(options["dt"]))
    fields[prefix+"_head"]=np.array(heads,copy=True)
    for name in ("stage","upstream","outflow","exchange","storage","storage_volume"):
        fields[prefix+"_"+name]=np.stack([getattr(period["sfr_results"][0],name) for period in info["periods"]])
    for name in ("upstream","downstream"):
        fields[prefix+"_checkpoint_"+name]=np.array(getattr(info["sfr_states"][0],name),copy=True)
    return result

if streams:
    WarpDarcySolver3D.solve_transient_npf=observe_streams
else:
    factory.make_gpu_model=select_device
    WarpDarcySolver3D.solve=observe_head
    WarpDarcySolver3D.solve_transient_npf=observe_history
    NPFLinearization.jvp=observe_direction
if converted:
    wp.start_kernel_trace(dev)
    before=wp.device_stats(dev)
timer=Measurement()
failure=None
try:
    if streams:
        suite._check_sfr_resident_history_and_restart(solver_device=dev,use_graph=False,
            native_reference=False,request=None,tmp_path=Path.cwd())
    else:
        suite._check_history_refresh_and_rebinding()
    wp.synchronize_device(dev)
except Exception as exc:
    failure=exc
finally:
    timing=timer.finish(dev)
    elapsed=timing["wall_s"]
    trace=wp.stop_kernel_trace() if converted else []
    counts=collections.Counter()
    for row in trace:
        counts[row["execution_mode"]]+=int(row["launches"])
    print("completed",scenario,label,len(fields),len(trace),counts,elapsed,flush=True)
scope="resident routing, storage, checkpoint and heads" if streams else "packed and dense heads, reuse and directional responses"
report=dict(scenario=scenario,level="model",device=dev,trace=trace,scope=scope,methods=methods,
    workflow_timing=timing,launch_modes=counts,fields=len(fields),periods=periods,durations=durations,elapsed=elapsed,validated=False)
if converted:
    stats=wp.device_stats(dev)
    report["stats"]={k:v-before[k] for k,v in stats.items() if k in before}
elif failure is None:
    np.savez(scenario+".npz",**fields)
try:
    if failure is not None:
        raise failure
    report["original_checks_passed"]=True
    if streams:
        assert durations==[[30.,60.,20.,80.],[30.,60.],[20.,80.],[20.,80.]]
        assert len(fields)==36
        rtol,atol=0.,1.e-9
    else:
        assert len(fields)==9
        assert methods==(["FGMRES"]*11 if fgmres else ["PCG"]*6+["FGMRES"]*5),methods
        assert [p["layout"] for p in periods]==["packed"]*3+["dense"]*3
        assert [p["reused"] for p in periods]==[True]*3+[False,True,True]
        rtol,atol=1.e-12,1.e-10
    if converted:
        assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
        if not streams:
            lines=[r for r in trace if r["name"]=="vertical_line_relaxation_7point_kernel"]
            assert lines and counts["standard"]==sum(counts.values())
            if dev!="cpu":
                assert any(r["name"]=="dot_partials_3d_f64_kernel" for r in trace)
    errors={}
    report.update(max_errors=errors,atol=atol,rtol=rtol)
    missed=[]
    np.savez(scenario+"-"+label+".npz",**fields)
    def compare(baseline,errors,missed):
        with np.load(baseline+".npz") as ref:
            assert set(fields)==set(ref.files)
            for name,x in fields.items():
                y=ref[name]
                assert x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all() and np.isfinite(y).all()
                errors[name]=float(np.max(np.abs(x-y)))
                try:
                    np.testing.assert_allclose(x,y,rtol=rtol,atol=atol,err_msg=name)
                except AssertionError:
                    missed.append(name)
    compare(scenario,errors,missed)
    if fgmres:
        # Retain the stricter, cross-algorithm control independently.
        control_errors={}
        control_misses=[]
        compare("npf-history-refresh",control_errors,control_misses)
        control=dict(report,scenario="npf-history-fgmres-vs-pcg",max_errors=control_errors,
            scope="cross-algorithm control against Warp CPU PCG",validated=not control_misses,
            failed_fields=control_misses)
        with open(control["scenario"]+"-"+label+".json","w") as output:
            json.dump(control,output,sort_keys=True,indent=2,allow_nan=False)
        print("FGMRES vs PCG control",label,"failed fields",control_misses,max(control_errors.values()),flush=True)
    if missed:
        raise AssertionError(f"field tolerances exceeded for {missed}, absolute errors {errors}")
    report["validated"]=True
    print("passed",scenario,label,max(errors.values()),flush=True)
except Exception as exc:
    report["failure"]=str(exc)
    raise
finally:
    with open(scenario+"-"+label+".json","w") as output:
        json.dump(report,output,sort_keys=True,indent=2,allow_nan=False)
"#;

const EXTRA: &str = r#"
from host_timing import Measurement
import sys, os, importlib.util, collections, traceback, json, pytest, contextlib
import warp as wp
dev,label,scenario=sys.argv[1:]
converted=label!="reference"
assert hasattr(wp,"device_stats")==converted
wp.init()
spec=importlib.util.spec_from_file_location("streams",os.environ["SUITE"])
suite=importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
records=[]
class Scenarios:
    @contextlib.contextmanager
    def test(self,title,**options):
        item=dict(name=title,options=options,passed=False)
        timer=Measurement()
        try:
            yield
            wp.synchronize_device(dev)
            item["passed"]=True
        except Exception as exc:
            item["failure"]=str(exc)
            traceback.print_exc(limit=4)
        finally:
            item["workflow_timing"]=timer.finish(dev)
            item["elapsed"]=item["workflow_timing"]["wall_s"]
            records.append(item)
            if not item["passed"]:
                print("failed",title,options,item.get("failure","")[:170],flush=True)

scenarios=Scenarios()
if converted:
    wp.start_kernel_trace(dev)
with pytest.MonkeyPatch.context() as patch:
    suite.test_resident_restart_and_rollback(scenarios,dev,patch)
    suite.test_dry_stream_and_acceptance_modes(scenarios,dev,patch)
suite.test_diversions_supply_and_shared_cells(scenarios,dev)
suite.test_tabular_rating_inversion(scenarios,dev)
suite.test_connected_and_floating_streams(scenarios,dev)
trace=wp.stop_kernel_trace() if converted else []
counts=collections.Counter()
for row in trace:
    counts[row["execution_mode"]]+=int(row["launches"])
passed=sum(row["passed"] for row in records)
print("completed",label,passed,len(records),len(trace),counts,flush=True)
with open("sfr-extra-"+label+".json","w") as f:
    if converted:
        assert trace and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in trace)
    success=passed==len(records)==35
    json.dump(dict(scenario=scenario,level="model",scope="original routing assertions across 35 cases",
        device=dev,cases=records,trace=trace,passed=passed,total=len(records),launch_modes=counts,
        validated=success),f,sort_keys=True,indent=2)
assert success

"#;

#[test]
#[ignore = "requires a trusted DarcyWarp tree, Warp CPU and a separate NumPy environment"]
fn transient_history() {
    let root = fs::canonicalize(env::var_os("DARCYWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("history-extension");
    let package = root.join("DARCY_WARP_PACKAGE");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(package.join("solvers/npf662_fgmres.py"))
        .arg(&extension)
        .arg(backend)
        .env("WARP_FLOAT", "f64")
        .env("WARP_ORDERED", "0")
        .env("WARP_CHECKED", "1");
    for name in [
        "solvers/npf662_kernels",
        "solvers/npf662_packed",
        "solvers/npf662_adjoint",
        "solvers/npf662_mixed_kernels",
        "solvers/npf662_kcycle",
        "solvers/npf662_stress_adjoint",
        "solvers/face_kernels_3d_f64",
        "kernels_3d",
        "physics/sfr_kernels",
        "physics/sfr2_wave_routing",
        "physics/sfr2_eight_point",
    ] {
        build.arg("--also").arg(package.join(format!("{name}.py")));
    }
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    let mut labels = vec!["reference", "cpu"];
    if device != "cpu" {
        labels.push(device.as_str());
    }
    let scripts = fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests")).unwrap();
    let mut failed = vec![];
    for (scenario, suite, driver) in [
        ("sfr-history", "tests/test_sfr_history.py", DRIVER),
        ("sfr-extra", "tests/test_sfr_history.py", EXTRA),
        (
            "sfr2-waves",
            "tests/test_sfr2_wave_routing.py",
            include_str!("../../../tests/sfr_waves.py"),
        ),
        ("npf-history-refresh", "tests/test_npf_packed.py", DRIVER),
        ("npf-history-fgmres", "tests/test_npf_packed.py", DRIVER),
    ] {
        if scenario == "sfr2-waves"
            && !root
                .join("benchmark_results/sfr_mf662_audit/sfr2_native_wave_columns.json")
                .is_file()
        {
            eprintln!("Skipping SFR2 wave receipt check. Include benchmark_results/sfr_mf662_audit in the DarcyWarp checkout.");
            continue;
        }
        for &label in &labels {
            if scenario == "npf-history-refresh" && label != "cpu" && label != "reference" {
                continue;
            }
            let (python, selected, mut paths) = if label == "reference" {
                ("WARP_REFERENCE_PYTHON", "cpu", vec![&root])
            } else {
                ("WARP_TEST_PYTHON", label, vec![&extension, &root])
            };
            paths.push(&scripts);
            let status = Command::new(env::var_os(python).unwrap())
                .args(["-B", "-c", driver, selected, label, scenario])
                .env("GPU_EXECUTION_DEVICE", selected)
                .env("PYTHONPATH", env::join_paths(paths).unwrap())
                .env("SUITE", root.join(suite))
                .env_remove("DARCY_FLOAT")
                .current_dir(&output)
                .status()
                .unwrap();
            if !status.success() {
                failed.push((scenario, label));
                if label == "reference" {
                    break;
                }
            }
        }
    }
    assert!(failed.is_empty(), "history scenarios failed {failed:?}");
}
