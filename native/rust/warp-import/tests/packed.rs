// SPDX-License-Identifier: AGPL-3.0-only
//! Original packed flexible GMRES with independent physical acceptance.
//! Use separate interpreters for the Warp CPU oracle and Rust module.
mod common;
use std::{env, fs, process::Command};
const MODEL: &str = r#"
from host_timing import Measurement
import json,sys,time,resource
import numpy as np
import warp as wp
from working_tests.validate_npf662_confined import make_case,make_gpu_model
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.validation.npf662_benchmark_cases import generate_case,make_layered_dry_source
dev,mode=sys.argv[1:]
converted=mode!="reference"
assert hasattr(wp,"device_stats")==converted
wp.init()

def create_case(name):
    if name.startswith("dry"):
        return make_layered_dry_source(initial=-.2 if name=="dry" else 1.e-8)
    if name=="layered":
        settings=dict(shape=(3,7,13),seed=4861,surface_base=10.,surface_rise=.5,surface_wave=.2,
            layer_thickness=4.,layer_increment=.5,thickness_wave=.12,layer_phase=.3,logk_wave=.3,
            logk_noise=.15,layer_k=np.array([1.,2.,.75]),ky_ratio=.8,ky_wave=.1,kz_ratio=.15,
            kz_wave=.03,coast_head=8.,cold_rise=.2,recharge=.002,recharge_wave=.2,dx=2.,dy=3.)
        return generate_case(settings=settings,convertible=[0])
    return make_case(shape=(3,9,17),spacing=(2.,3.,1.),variant="masked",end_heads=(12.,9.),
        contrast=(-1.,1.),source=-.2,seed=561,layer_kz=(.1,.2,3.))

def solve(name):
    case=create_case(name)
    if converted:
        wp.start_kernel_trace(dev)
        before=wp.device_stats(dev)
    t=time.perf_counter()
    with make_gpu_model(case=case,device=dev) as model:
        u=name not in ("masked","restart","graph")
        options=dict(npf_layout="packed",npf_krylov_method="fgmres",
                     npf_kcycle_controls=NPF662KCycleControls(use_cuda_graph=name=="graph"),
                     npf_preconditioner="kcycle",acceptance_mode="independent")
        if u:
            options.update(unconfined=True,npf_cell_type=case.cell_type)
        if name in ("restart","graph"):
            options.update(krylov_restart=3)
        if name.startswith("dry"):
            options.update(npf_final_relative_tolerance=1.e-11)
        wp.synchronize_device(dev)
        built=time.perf_counter()
        timer=Measurement()
        h,info=model.solve(**options)
        wp.synchronize_device(dev)
        ended=time.perf_counter()
        timing=timer.finish(dev)
        independent=info["independent_acceptance"]
        history=info["linear_history"]
        assert info["converged"] and independent["independent_accepted"] and independent["local_balance_valid"]
        assert info["npf_layout"]=="packed" and info["krylov_method"]=="FGMRES"
        assert history and all(row["preconditioner"]=="packed_vcycle" for row in history)
        assert all(row["true_residual"]<=row["target"] for row in history)
        iterations=sum(r["iterations"] for r in history)
        restarts=sum(r["restarts"] for r in history)
        if name in ("graph","restart"):
            assert restarts>0
        if name=="graph" and dev!="cpu":
            assert info["fgmres_graph_solves"]==len(history)
        if name.startswith("dry"):
            eps=1.e-6
            expected=.5*(eps+np.sqrt(eps**2+3.*(1.-eps)))
            np.testing.assert_allclose(h[0,0,0],expected,rtol=0.,atol=1.e-9)
        fields=dict(head=h.copy(),iterations=np.array([r["iterations"] for r in history]),
                    restarts=np.array([r["restarts"] for r in history]),
                    residual=np.array([r["true_residual"] for r in history]),
                    target=np.array([r["target"] for r in history]))
        for key in ("physical_max","head_residual_rms","gross_throughput","signed_imbalance",
                    "chd_inflow","chd_outflow","relative_cell_imbalance"):
            fields[key]=np.array([independent[key]],np.float64)
        scenario="npf_fgmres_"+name
        report=dict(scenario=scenario,device=dev,level="model",validated=True,solve_timing=timing,
            scope="packed FGMRES head, linear convergence history, physical residuals, independent budgets and dry-source check where applicable",
            iterations=iterations,restarts=restarts,graph_solves=info["fgmres_graph_solves"],
            maximum_residual=float(np.max(fields["residual"])),signed_imbalance=float(fields["signed_imbalance"][0]),
            seconds=dict(construction=built-t,solve_readback_sync=timing['wall_s'],end_to_end=ended-t),
            process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if converted:
            report["trace"]=wp.stop_kernel_trace()
            assert report["trace"] and all(row["launches"]>0 and row["execution_mode"]=="standard" for row in report["trace"])
            stats=wp.device_stats(dev)
            for key in stats:
                if key not in ("live_bytes","allocated_bytes","peak_bytes"):
                    stats[key]-=before[key]
            report["counters"]=stats
            report["validated"]=False
            report["metrics"]={}
            try:
                with np.load(scenario+".npz") as oracle:
                    assert set(oracle.files)==set(fields)
                    for key,actual in fields.items():
                        expected=oracle[key]
                        assert expected.shape==actual.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
                        delta=actual-expected
                        norm=float(np.linalg.norm(expected))
                        report["metrics"][key]=dict(max_abs=float(np.abs(delta).max()),rms=float(np.mean(delta**2)**.5),
                             relative_l2=float(np.linalg.norm(delta))/norm if norm else None)
                        if actual.dtype.kind in "iu":
                            np.testing.assert_array_equal(actual,expected,err_msg=key)
                        else:
                            np.testing.assert_allclose(actual,expected,rtol=1.e-12,atol=1.e-10,err_msg=key)
                report["validated"]=True
            finally:
                save(report,scenario)
        else:
            np.savez(scenario+".npz",**fields)
            save(report,scenario)
        print(scenario,mode,iterations,restarts,report["signed_imbalance"],flush=True)

def save(report,scenario):
    with open(scenario+"-"+mode+".json","w") as output:
        json.dump(report,output,sort_keys=True,indent=2,allow_nan=False)

for name in ("masked","restart","dry","drynear","layered","graph"):
    solve(name)

"#;

#[test]
#[ignore = "requires a trusted DarcyWarp checkout and a separate Warp CPU interpreter"]
fn packed_npf_models() {
    let root = fs::canonicalize(env::var_os("DARCYWARP_ROOT").unwrap()).unwrap();
    let dir = env::var_os("WARP_RESULTS").unwrap();
    fs::create_dir_all(&dir).unwrap();
    let output = fs::canonicalize(dir).unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let extension = output.join("packed-extension");
    let package = root.join("DARCY_WARP_PACKAGE/solvers");
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(package.join("npf662_fgmres.py"))
        .arg(&extension)
        .arg(backend)
        .env("WARP_ORDERED", "0")
        .arg("--also")
        .arg(package.join("npf662_kernels.py"))
        .arg("--also")
        .arg(package.join("npf662_packed.py"))
        .arg("--also")
        .arg(package.join("face_kernels_3d_f64.py"))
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
