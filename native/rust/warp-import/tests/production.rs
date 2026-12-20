// SPDX-License-Identifier: AGPL-3.0-only
//! Optional differential test. The application and its kernels stay outside
//! this repository. The reference interpreter is only used for the oracle.
mod common;
use std::{env, fs, path::Path, process::Command, time::Instant};

const PCG: &str = r#"
from host_timing import Measurement
import time, sys, json, os, resource
start = time.perf_counter()
import numpy as np
import warp as wp
from DARCY_WARP_PACKAGE.warped_darcy import WarpDarcySolver
dev, out, reference = sys.argv[1:4]
solver = sys.argv[4] if len(sys.argv)>4 else "confined_pcg"
if reference:
    assert hasattr(wp, "launch_count"), wp.__file__
else:
    assert not hasattr(wp, "launch_count"), "reference must use NVIDIA Warp"
if reference:
    wp.start_kernel_trace(dev)
ready = time.perf_counter()
picard = solver == "unconfined_picard_kcycle"
nx, ny = (9,7) if picard else (17,13)
model = WarpDarcySolver(nx=nx,ny=ny,dx=100.,device=dev,diag_preconditioner_backend="device")
setup = time.perf_counter()
if picard:
    base = np.broadcast_to(np.linspace(25.,24.,nx),(ny,nx)).copy()
    fixed = np.zeros_like(base,dtype=np.int32)
    fixed[:,[0,-1]] = 1
    model.build_from_fields(T_field=2.*base,R_field=.0001,active=np.ones_like(fixed),
        bc_mask=fixed,bc_values=base)
else:
    model.build_from_truth_inputs(T_truth=50.,R_truth=0.00025)
wp.synchronize_device(dev)
built = time.perf_counter()
timer = Measurement()
if picard:
    head, info = model.solve(solver=solver,formulation="unconfined",max_cycles=60,check_every_no=2,
        min_coarse_cells=500,fallback_to_pcg=False,K_field=np.full_like(base,2.),
        zbot_field=np.zeros_like(base),initial_head=base,max_outer_iterations=40)
    assert info["picard_converged"] and info["production_acceptance_passed"]
    residual, tolerance = info["final_max_abs_head_change"],info["picard_head_tol"]
    iterations, history_key = info["outer_iterations"],"max_abs_head_change"
elif solver=="confined_kcycle":
    head, info = model.solve(solver=solver,max_cycles=60,check_every_no=2,min_coarse_cells=12,
        fallback_to_pcg=False)
    assert info["n_levels"] == 3 and info["solver_type"] == "kcycle"
    residual, tolerance = info["r_rms_end"], info["tol_abs"]
    iterations, history_key = info["n_cycles_used"], "r_rms"
else:
    head, info = model.solve(solver=solver,max_iter=300,history_every=1)
    residual, tolerance = info["rms_res_final_phys"], info["tol_abs_phys"]
    iterations, history_key = info["n_iter_used"], "rms_res_phys"
wp.synchronize_device(dev)
end = time.perf_counter()
timing = timer.finish(dev)
records=info["outer_history"] if picard else info["history"]
history = np.array([x[history_key] for x in records])
assert info["converged"] and residual <= tolerance
assert np.isfinite(head).all() and np.isfinite(history).all()
result = dict(solver=solver, scenario=solver, solve_timing=timing, validated=True, device=dev, iterations=iterations,
    residual=residual, tolerance=tolerance,
    seconds=dict(imports=ready-start,construction=setup-ready,assembly_and_upload=built-setup,
        solve_and_sync=timing['wall_s'],end_to_end=end-start),
    process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
result["history_key"]=history_key
if picard:
    result["final_head_residual_rms"]=info["final_head_residual_rms"]
if hasattr(wp,"device_stats"):
    result["counters"]=wp.device_stats(dev)
if not reference:
    np.savez(out+".npz",head=head,history=history,n=iterations)
else:
    data = np.load(reference+".npz")
    assert data["n"] == iterations
    for key, value in [("head",head),("history",history)]:
        assert value.shape==data[key].shape and np.isfinite(data[key]).all(),key
        delta = value-data[key]
        result[key]=dict(max_abs=float(np.abs(delta).max()),rms=float(np.mean(delta**2)**.5),
            relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(data[key])))
        np.testing.assert_allclose(value,data[key],rtol=1.e-12,atol=1.e-10)
    observed=wp.stop_kernel_trace()
    assert observed and all(row["launches"]>0 and row["execution_mode"] in ("standard","checked_parallel") for row in observed)
    assert wp.launch_count(dev)>=sum(row["launches"] for row in observed)
    result.update(scenario=solver,level="model",scope="solver heads, residual history and iteration count",validated=True,trace=observed)
with open(out+".json","w") as f:
    json.dump(result,f,allow_nan=False,indent=2,sort_keys=True)
print(json.dumps(result,sort_keys=True))
"#;

#[test]
#[ignore = "requires a trusted external DarcyWarp dev checkout and a separate Warp CPU reference"]
fn groundwater_solves() {
    verify(false);
}

#[test]
#[ignore = "requires the original DarcyWarp water receipt suite and a separate Warp CPU reference"]
fn groundwater_receipts() {
    verify(true);
}

fn verify(receipts: bool) {
    let repo = fs::canonicalize(env::var("DARCYWARP_ROOT").unwrap()).unwrap();
    let output = env::var("WARP_RESULTS").unwrap_or_else(default_output);
    fs::create_dir_all(&output).unwrap();
    let output = fs::canonicalize(output).unwrap();

    let source = repo.join("DARCY_WARP_PACKAGE/warped_darcy.py");
    assert!(source.is_file());
    let oracle = env::var_os("WARP_REFERENCE_PYTHON").unwrap();
    let python = env::var_os("WARP_TEST_PYTHON").unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let module = output.join(if receipts {
        "receipts-extension"
    } else {
        "extension"
    });
    let start = Instant::now();
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(&source)
        .arg(&module)
        .arg(backend)
        .env("WARP_FLOAT", "f64")
        .env("WARP_CHECKED", "1")
        .env("WARP_ORDERED", "0");
    if receipts {
        for file in [
            "nonlinear/kernels.py",
            "solvers/newton_kernels.py",
            "solvers/fas_kernels.py",
            "solvers/face_kernels_f64.py",
            "solvers/face_transient_f64.py",
            "physics/sfr_kernels.py",
        ] {
            build.arg("--also").arg(source.parent().unwrap().join(file));
        }
    }
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    println!(
        "extension build including translation {:.3}s",
        start.elapsed().as_secs_f64()
    );
    if receipts {
        let mut targets = vec![
            (&oracle, "reference", vec![&repo]),
            (&python, "cpu", vec![&module, &repo]),
        ];
        if device != "cpu" {
            targets.push((&python, &device, vec![&module, &repo]));
        }
        for (interpreter, label, imports) in targets {
            let status = Command::new(interpreter)
                .args([
                    "-B",
                    "-c",
                    include_str!("../../../tests/receipts.py"),
                    label,
                ])
                .arg(&output)
                .env("DARCYWARP_ROOT", &repo)
                .env("PYTHONPATH", common::python_path(imports))
                .env(
                    "GPU_EXECUTION_DEVICE",
                    if label == "reference" { "cpu" } else { label },
                )
                .current_dir(&output)
                .status()
                .unwrap();
            assert!(status.success(), "receipt comparison failed on {label}");
        }
        return;
    }
    for solver in [
        "confined_pcg",
        "confined_kcycle",
        "unconfined_picard_kcycle",
    ] {
        let reference = output.join(format!("{solver}-reference"));
        let mut targets = vec![
            (
                &oracle,
                "cpu",
                reference.clone(),
                Path::new(""),
                vec![&repo],
            ),
            (
                &python,
                &*device,
                output.join(format!("{solver}-converted")),
                reference.as_path(),
                vec![&module, &repo],
            ),
        ];
        if device != "cpu" {
            targets.insert(
                1,
                (
                    &python,
                    "cpu",
                    output.join(format!("{solver}-cpu")),
                    reference.as_path(),
                    vec![&module, &repo],
                ),
            );
        }
        for (interp, dev, location, expected, imports) in targets {
            let status = Command::new(interp)
                .args(["-B", "-c", PCG, dev])
                .arg(location)
                .arg(expected)
                .arg(solver)
                .env("PYTHONPATH", common::python_path(imports))
                .current_dir(&output)
                .status()
                .unwrap();
            assert!(status.success(), "{solver} failed on {dev}");
        }
    }
}
fn default_output(_: env::VarError) -> String {
    format!("outputs/pcg-{}", std::process::id())
}
