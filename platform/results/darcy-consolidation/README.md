# DarcyWarp on the GTX 1050 and i7-8750H

## Release controls on the original diffusion grids

[Current control samples](controls.json) use the same three input hashes as
[the historical shared solver qualification](../reductions-gtx1050/README.md#complete-steady-diffusion-through-the-typed-library).
Use these workloads for performance decisions. The small debug check
below only established API compatibility.

| Cells | Newton / Krylov / restarts | CUDA numerical s | Direct finite-volume Vulkan s | CUDA pool / direct buffers MB |
|---|---|---:|---:|---:|
| 592,515 | 7 / 71 / 0 | 0.671 | 0.479 | 474 / 348 |
| 124,131 high contrast | 8 / 145 / 6 | 0.338 | 0.285 | 83 / 64 |
| 2,955,075 | 7 / 79 / 0 | 3.716 | 2.644 | 2,366 / 1,706 |

GPU jobs ran sequentially on the same GTX 1050. The numerical columns
are warm medians after one cold solve, three repeats on primary and
high contrast, two on large. CUDA includes numerical setup and retrieval.
Direct Vulkan includes device assembly and excludes restore and final
download. Host construction and independent verification are outside
both intervals. Process seconds include all trials. Direct verification
is a separate process. Memory counters cover different allocators.

Use Warp 1.17.0, FP64, seed 561, graph replay, nine levels maximum and
restart 24 (16 for high contrast). Each restore starts from the original
field. All final true linear residuals met their targets, local balance
passed and the maximum active head difference was 1.78e-15 m. The
physical gate accepts RMS at most 1e-12 or relative imbalance at most
1e-11, with the head and local tests also required. No sparse recovery
occurred. Direct measurements use the release finite-volume binary on
main with hydrology support, default reduction and the same DWVK0001
input as the shared implementation.

## Small compatibility check

The test used [DarcyWarp dev](https://github.com/pdurney93/DarcyWarp/commit/b47f31fcc26e6e19bacece9f9ed59962dbcbc29f)
and GPU Execution 9b89c28. The three-layer 33 by 49 confined grid
has 4,650 free rows and a masked central column. CPU, CUDA and Vulkan
started from 12 m with the same boundary values, anisotropy and pumping
(seed 561). The convergence target was 1e-11 relative cell imbalance.
The timing includes independent acceptance. Two warm samples follow
verification and warmup. Other compilation and validation jobs shared
the host, so use these as an integration check.

| Engine | Audited solve ms | Warm workflow ms | Krylov iterations |
|---|---:|---:|---:|
| DarcyWarp native Rust CPU, one worker | 94.1 | 102.4 | 43 PCG |
| NVIDIA Warp 1.17.0 CPU | 285.8 | 296.0 | 44 FGMRES |
| NVIDIA Warp 1.17.0 CUDA | 249.2 | 262.6 | 44 FGMRES |
| GPU Execution portable Vulkan, debug build | 954.1 | 969.2 | 44 FGMRES |

The native CPU solver timer alone averaged 49.9 ms. Its maximum
active head difference from CUDA was 3.35e-12 m or less. The workflows
include case generation, model construction and result handling. The
audited solve excludes those stages. Each GPU used six graph solves
and a three-level FP64 packed Galerkin V-cycle with level cap nine.
The device identity matched across APIs on PCI 0000:01:00.0 with
driver 580.196.07. All 2,251 traced launches used physical Vulkan.
The 1e-8 m active-head gate passed. Vulkan took 3.83 times the
CUDA solve time in this debug build.

Run in separate NVIDIA Warp and GPU Execution portable environments
with Python 3.12 and DARCY_FLOAT=float64. Preserve the CUDA timing
receipt before the Vulkan command replaces it.

```sh
export DARCY_FLOAT=float64
dw_case=(platform/model_workflows.py dw ../DarcyWarp)
options=(--grid 33 49 --levels 9 --repeat 2)
"$WARP_REFERENCE_PYTHON" "${dw_case[@]}" cpu "${options[@]}" --reference --device cpu
"$WARP_REFERENCE_PYTHON" "${dw_case[@]}" gpu "${options[@]}" --reference --device cuda:0
cp gpu/dw/timing.json cuda.json
GPU_EXECUTION_RUNTIME=portable "$GPU_EXECUTION_PYTHON" "${dw_case[@]}" gpu "${options[@]}" --device vulkan:0 --cuda-target cuda.json
```

For native CPU, use the same `darcy_case((33, 49))` arrays with
`create_solver(dim=3, device="cpu", formulation="mf6_6_6_2_npf", ...)`,
`build_from_K_fields` and `solve(acceptance_mode="independent",
npf_final_relative_tolerance=1.e-11)`. The native route selects PCG.

The separate direct finite-volume backend passed both release test
configurations in `bash platform/check-finite-volume.sh device` (54 Rust
test executions including shared tests, plus the Python client). This
does not qualify an MF6 translator for arbitrary regional models.

## Application integration on the same physical card

[Release records](integration.json) include already completed controls and
the first DarcyWarp application trials. The additional warm numerical
medians for primary, high contrast and large were 0.519, 0.280 and
2.607 s for the earlier CubeCL example (replay batch one). The separately
selected portable importer took 1.764 and 0.874 s for the smaller two.
Its large run failed with an uninitialized memory location. No successful
time or established root cause is available. Portable numerical totals
include setup and retrieval. Compare model_times for the breakdown.
These controls came from bda3be4 with the importer graph settings pinned
to reuse trial states. The checked iteration counts and independent
audits were preserved before retiring the static example.

The following are cold application runs through run_mf6_model on the
GTX 1050. All times are seconds. The analysis uses original DEM heads,
prepared data, FP64, independent acceptance, and release hydrology.
Setup includes operator assembly, input binding and recording. Check
excludes independent reference creation. Wall includes loading and output.
Some driver intervals overlap. Use the measured wall value directly.

| Model | Setup | Solve | Retrieval | Check | Wall | Newton / Krylov | Max MF6 head error mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Freyberg, 25 separate requests | 0.430 | 0.845 | 0.019 | 4.833 | 8.713 | 171 / 1563 | 0.0633 |
| Freyberg, one 25-step plan | 0.298 | 0.765 | 0.006 | 0.760 | 4.991 | 171 / 1563 | 0.0633 |
| 1503, other validation jobs active | 5.541 | 95.500 | 0.274 | 19.664 | 160.570 | 52 / 1966 | 0.00335 |
| 1504, two-part heads | 2.331 | 125.492 | 0.452 | 14.829 | 162.305 | 54 / 3676 | 0.00936 |

Freyberg used 2,118 free cells and 40 reaches. Both paths agreed on all
52,950 active endpoint heads. The resident driver sends one packed
schedule, reads one bulk trajectory, and reuses the independent reach
evaluation. Maximum summed gross package differences divided by gross
MF6 throughput were 3.25e-5 for Freyberg, 3.11e-10 for 1503 and 5.18e-10
for 1504. Regional work counts match the archive. The 1503 timing is
confounded by concurrent validation. Thermal slowdown was recorded on
1504. Freyberg's DEM and controls differ from the historical warm receipt.
These timings qualify the application bridge only.

Reproduce with DarcyWarp dev 548f411 and GPU Execution 1527845 or later.
Build the direct wheel, set DARCY_FLOAT=float64, and run the normal
run_mf6_model with device="vulkan:0" and acceptance_mode="independent".
Supply solver_options={"npf_compensated_head": True} for the historical
1504 settings. Use the external DEM workspaces with MF6 6.6.2 and
DVCLOSE 1e-6 for the tight regional references. Use saved GWF storage
flows for the Freyberg CBC comparison. Compare solve_seconds per step,
excluding retention, reference setup, output and verification.

## Hāwea restart and fixed-stage streams

DarcyWarp 64bdfd4 and GPU Execution 36020bd completed the prepared
Hāwea model (setup 8a38d823cb714f149bd31cb2db5563b3, 3 × 235 × 170,
32,436 active cells) on the GTX 1050. Use the direct release worker and
the default resident controls. The measured run resumed after step 40
following the GHB restraint fix. The initial and resumed logs cover all
1,807 accepted steps including the steady-to-transient transition.

| Backend | Setup s | Solve s | Retrieval s | Independent audit s | Outer / Krylov |
|---|---:|---:|---:|---:|---:|
| Rust CPU, one worker | 9.75 | 483.68 | 86.60 | disabled | 5038 / 74587 |
| Direct Vulkan | 166.22 | 52.87 | 5.49 | 311.11 | 5258 / 48257 |

The CPU report recorded 650.97 s wall. The Vulkan resumed invocation
recorded 573.17 s for the remaining 1,767 steps. No uninterrupted
Vulkan wall measurement was made. Concurrent jobs and different
verification settings preclude an end-to-end speedup claim. GPU peak
allocation was 74,634,240 bytes. No Krylov restarts, stalled linear
solves or sparse recoveries were reported on Vulkan. Maximum independently
checked relative imbalance was 1.986e-6 and head-equivalent RMS was
9.936e-7 m. All 5,421 saved layer records matched CPU time and layer
indices. Maximum head difference from Rust CPU was 0.005376 m and RMS
over the full grid history was 2.8815e-6 m. This is a cross-backend
comparison. An independent MF6 comparison would need the original inputs.

## Matched Warp CUDA application comparisons

Run the two backends sequentially. Use the direct release worker on a
GTX 1050 with the same prepared input for both. Call run_mf6_model with
acceptance_mode="independent", detailed_diagnostics=True, checkpoint_interval=4,
and output every step. Summarise with
`python platform/compare_darcy_history.py CUDA_OUTPUT VULKAN_OUTPUT`.
It refuses different setup IDs, grids, tolerances and incomplete histories.
Numerical time is solve_seconds. The setup and field retrieval columns
include host work. Input uploads and in-loop synchronization remain in
their respective timers. No separate PCIe-only duration was measured.

[Freyberg, 25 steps with 40 reaches](freyberg-matched.json) used
DarcyWarp 416d946 and GPU Execution 8a87724. Both used FP64 and a
1e-11 relative limit. Select solver_options with npf_layout="packed"
and npf_final_relative_tolerance=1e-11 on CUDA. Vulkan uses defaults.
These are fresh application invocations with precompiled kernels.
The 200 ms board memory samples include the desktop.

| Backend | Preparation s | Setup s | Solve s | Retrieval s | Audit s | Run s | Board peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warp CUDA packed | 1.800 | 0.581 | 1.036 | 0.004 | 0.400 | 4.354 | 583 |
| Direct Vulkan | 1.422 | 0.245 | 0.712 | 0.007 | 0.352 | 3.017 | 481 |

CUDA used 167 Newton and 1,529 Krylov iterations, Vulkan 171 and
1,563. No sparse corrections or stalled solves. The maximum head
difference was 1.41e-11 m across the complete histories. The default
CUDA mixed hierarchy with the matched tolerance took 2.040 s solving,
172 Newton and 592 Krylov iterations. Earlier runs with a 1e-7 gate
use a different definition. The warm static controls above are unchanged.

[Hāwea, 1,807 steps and 419 reaches](hawea-matched.json) used the
same prepared input, prescribed stages, FP64 and a relative limit of
2e-6. Both runs were uninterrupted with precompiled kernels. Use
DarcyWarp 29ffda3 and GPU Execution 8a87724 for the audited definition
above. Vulkan used automatic settings. CUDA used the fastest successful
prefix configuration with the following solver options.

```python
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

solver_options = dict(
    npf_layout="packed", krylov_restart=40, npf_final_relative_tolerance=2.e-6,
    npf_newton_controls=NPF662NewtonControls(
        inner_forcing=1.e-5, reuse_trial_state=True, timestep_predictor=True,
        tiled_reductions=True),
)
```

| Backend | Setup s | Solve s | Retrieval s | Independent s | Run s | Wall including report s |
|---|---:|---:|---:|---:|---:|---:|
| Warp CUDA | 11.789 | 65.724 | 0.757 | 285.291 | 416.809 | 441.790 |
| Direct Vulkan | 121.685 | 48.142 | 5.300 | 238.986 | 460.758 | 490.746 |

Vulkan used 43 schedules. Both runs completed without sparse recovery.
The active head RMS difference was 5.53e-6 m, with a peak of 0.008079 m
at period 157, step 6. The 200 ms board samples include the desktop.
Python peak RSS excludes the worker. Some CPU regression work overlapped
the runs, so treat host timings as indicative. The two GPU paths ran
serially on the same card.

These figures include explicitly requested independent audits. Production
device mode uses the GPU physical and local checks. With GPU Execution
f3294ba and DarcyWarp 54acc15, an eight-step integration check took
0.593 s of Vulkan solve time and 1.222 s on CUDA, with zero independent
audit time on both. The full production wall time cannot be inferred by
subtracting audit time from the table.

## Native production mode on the same GTX 1050

[Detailed measurements and numerical differences](native-gtx1050.json)
include original and optimized Vulkan runs. Use DarcyWarp 4e17f7e with the
f3294ba release worker. Each backend ran alone, with a warmup before
measurement. Board memory sampling at 100 ms covers the first set of runs
and includes desktop use. Optimized repeats report allocated device storage
and Python RSS. Backend solve times include in-loop synchronization. Host
transfer measurements cover the instrumented calls only.

Run from the DarcyWarp root with DARCY_FLOAT=float64. Use a distinct
filename per profile. For the first command substitute auto, packed or
mixed for vulkan to measure CUDA. For calibration use auto, packed or rust.
For solute use auto for CUDA.

```sh
python -m working_tests.benchmark_resident_models large vulkan large-vk.npz
python -m working_tests.benchmark_native_calibration vulkan canterbury-vk.npz
python -m working_tests.benchmark_resident_models solute vulkan solute-vk.npz
```

| Four convertible steps, 592,515 sites | Solve s | Warm wall s |
|---|---:|---:|
| CUDA automatic at 0856c34 | 5.815 | 5.927 |
| CUDA packed | 2.161 | 2.306 |
| CUDA mixed graph | 2.028 | 2.218 |
| Vulkan before budget optimization | 0.839 | 2.769 |
| Vulkan incident faces only | 0.816 | 2.233 |

Largest active head difference under 3e-11 m. Both GPU methods took
about 2.2 s end to end. Profiling showed that building the full incidence
matrix and evaluating all face derivatives for fixed-head budgets was
unnecessary. DarcyWarp now selects only incident faces. This is a new
transient workload with changing forcing, separate from static controls.

| Canterbury 100 m, three warm updates | Solve s | JVP s | VJP s | Objective and gradient s |
|---|---:|---:|---:|---:|
| Warp CUDA auto | 0.349 | 0.210 | 0.203 | 0.949 |
| Warp CUDA packed restart 10 | 0.348 | 0.212 | 0.204 | 0.914 |
| Rust CPU one thread | 0.859 | 0.382 | 0.404 | 1.322 |
| Direct Vulkan | 0.204 | 0.209 | 0.224 | 0.867 |

Medians include physical conductivity updates in the objective column.
Tangent and transpose calls include the host control maps. The centered
objective derivative agreed within 9e-10 relative on each backend.
Vulkan reverse calls still took longer than CUDA.

Stationary solute needed 1,316 accepted trials without rejection. CUDA
with graphs took 8.497 s for trials and 9.247 s for the warm run. Vulkan
took 4.39 s and 5.51 s respectively. Trials include scalar reports.
Maximum concentration difference was 7.22e-15. Both preserved mass to
better than 1e-12 relative.
