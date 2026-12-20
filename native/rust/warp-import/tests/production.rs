// SPDX-License-Identifier: AGPL-3.0-only
//! Optional differential test. The application and its kernels stay outside
//! this repository. The reference interpreter is only used for the oracle.
use std::{env, fs, path::Path, process::Command, time::Instant};

const PCG: &str = r#"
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
seen = {}
launch = wp.launch
def trace(kernel,*args,**kwargs):
    answer = launch(kernel,*args,**kwargs)
    seen[kernel.key] = seen.get(kernel.key,0) + 1
    return answer
wp.launch = trace
ready = time.perf_counter()
model = WarpDarcySolver(nx=17,ny=13,dx=100.,device=dev,diag_preconditioner_backend="device")
setup = time.perf_counter()
model.build_from_truth_inputs(T_truth=50.,R_truth=0.00025)
wp.synchronize_device(dev)
built = time.perf_counter()
if solver=="confined_kcycle":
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
history = np.array([x[history_key] for x in info["history"]])
assert info["converged"] and residual <= tolerance
assert np.isfinite(head).all() and np.isfinite(history).all()
result = dict(solver=solver, device=dev, launches=seen, iterations=iterations,
    residual=residual, tolerance=tolerance,
    seconds=dict(imports=ready-start,construction=setup-ready,assembly_and_upload=built-setup,
        solve_and_sync=end-built,end_to_end=end-start),
    process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if hasattr(wp,"device_stats"):
    result["counters"]=wp.device_stats(dev)
if not reference:
    np.savez(out+".npz",head=head,history=history,n=iterations)
else:
    data = np.load(reference+".npz")
    assert data["n"] == iterations
    for key, value in [("head",head),("history",history)]:
        delta = value-data[key]
        result[key]=dict(max_abs=float(np.abs(delta).max()),rms=float(np.mean(delta**2)**.5),
            relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(data[key])))
        np.testing.assert_allclose(value,data[key],rtol=1.e-12,atol=1.e-10)
    assert wp.launch_count(dev) >= sum(seen.values())
with open(out+".json","w") as f:
    json.dump(result,f,indent=2,sort_keys=True)
print(json.dumps(result,sort_keys=True))
"#;

#[test]
#[ignore = "requires a trusted external DarcyWarp dev checkout and a separate Warp CPU reference"]
fn confined_pcg_and_multigrid() {
    let repo = fs::canonicalize(env::var("DARCYWARP_ROOT").unwrap()).unwrap();
    let output = env::var("WARP_RESULTS").unwrap_or_else(default_output);
    fs::create_dir_all(&output).unwrap();
    let output = fs::canonicalize(output).unwrap();

    let source = repo.join("DARCY_WARP_PACKAGE/warped_darcy.py");
    assert!(source.is_file());
    let oracle = env::var_os("WARP_REFERENCE_PYTHON").unwrap();
    let python = env::var_os("WARP_TEST_PYTHON").unwrap();
    let device = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = match device.as_str() {
        "arc" | "vulkan-software" => "vulkan",
        other if other.starts_with("vulkan:") => "vulkan",
        other => other,
    };
    let module = output.join("extension");
    let start = Instant::now();
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(&source)
        .arg(&module)
        .arg(backend)
        .env("WARP_FLOAT", "f64");
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    println!(
        "extension build including translation {:.3}s",
        start.elapsed().as_secs_f64()
    );
    for solver in ["confined_pcg", "confined_kcycle"] {
        let reference = output.join(format!("{solver}-reference"));
        for (interp, dev, location, expected, imports) in [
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
        ] {
            let status = Command::new(interp)
                .args(["-B", "-c", PCG, dev])
                .arg(location)
                .arg(expected)
                .arg(solver)
                .env("PYTHONPATH", env::join_paths(imports).unwrap())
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
