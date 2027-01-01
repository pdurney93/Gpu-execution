# DarcyWarp on the GTX 1050 and i7-8750H

## Hāwea production comparison on the GTX 1050

[Installed CLI measurement](hawea-cli.json) with DarcyWarp d00c367
and the locked release worker 9105394. Run the installed wheels outside
both checkouts with the prepared setup identified in the receipt.

```sh
dw run hawea.dw prod-hv-cli-rebind --device vulkan --checkpoint-interval 4 --head-output-interval 1
```

All 1,807 steps and 419 reaches completed in 43 resident batches.
The 1.7 GB head file matched the earlier Vulkan run byte for byte.
Every existing non-timing journal field matched except worker input
size in 41 batches. This includes budgets, stream histories, acceptance,
5,226 Newton updates and 47,870 Krylov iterations. No sparse recovery
or stalled linear solve occurred. The earlier matched CUDA results
therefore remain the numerical control. No new CUDA run was needed.

| Run | Model prep s | Numerical setup s | Solve s | Retrieval s | Production checks s | Independent s | Reported run s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warp CUDA control | 4.122 | 6.634 | 57.223 | 0.054 | 2.504 | 0 | 104.547 |
| Vulkan installed CLI | 1.446 | 10.236 | 48.194 | 2.559 | 2.178 | 0 | 83.364 |

Both rows use the run timer inside DarcyWarp. The installed Vulkan CLI
took **84.54 s** from process start to exit including report writing.
The CUDA control has a Python call timer below. Numerical setup on
Vulkan fell 21.6% from 13.063 s. The numerical solve stayed within 1%
of the earlier Vulkan time. The separate head comparison took 2.09 s.
Comparing the parsed journal against the previous one took 3.25 s.

The Vulkan worker received 1.292 GB of 3.618 GB expanded, with 0.693 s
of pipe writes. Staged uploads took 0.211 s for 1.070 GB and downloads
took 0.340 s for 499.18 MB. These include copy and fence waits and
overlap the phase timers. Inline solver reports added 4.52 MB. The
largest plan was 74,641,040 bytes. Board use peaked at 519 MiB and
83 °C sampled every 200 ms with the display active. GNU time reported
654,544 KiB peak RSS for the command.

### Earlier matched application calls

[Full timings and agreement](hawea-journal.json) cover 1,807 accepted
steps, 419 reaches and 32,436 active cells. Both automatic paths used
the same prepared input, FP64, starting heads, step durations, output
every step, checkpoints every four steps and the same physical limits.
The two application calls ran sequentially with precompiled kernels.
These are fresh sessions, including startup and report writing in wall time.

| Automatic path | Model prep s | Numerical setup s | Solve s | Retrieval s | Production checks and budgets s | Independent s | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warp CUDA | 4.122 | 6.634 | 57.223 | 0.054 | 2.504 | 0 | 105.479 |
| Shared direct Vulkan | 1.558 | 13.063 | 47.895 | 2.468 | 2.319 | 0 | 87.884 |

Vulkan used 16.7% less wall time and 16.3% less solve time in this pair.
Warp retained a 6.43 s setup advantage. These measurements include host
work and overlap. Retrieval includes archive work on Vulkan. The CUDA
history transfers also occur during output. Neither timer isolates PCIe.
Board peaks sampled every 200 ms including display use were 682 MiB for
CUDA and 496 MiB for Vulkan. Python RSS excludes the Rust worker. Peak
temperatures were 88 and 81 °C respectively. Treat a single pair as an
application measurement, especially given the different preparation costs.

| Direct Vulkan changes | Setup s | Solve s | Wall s |
|---|---:|---:|---:|
| Before schedule alignment | 63.187 | 49.073 | 187.281 |
| Reusable plans and shared transient state | 25.705 | 49.367 | 138.442 |
| Shared inputs and device flow totals | 16.275 | 48.879 | 97.848 |
| Reuse accepted storage and validated well inputs | 13.063 | 47.895 | 87.884 |

The importer reuses packed wells on replay and the preceding accepted
head for routed device budgets. Independent audits and initial inputs
still take the full validation path. Both paths now write finite reach
histories directly into the journal. The 43 accepted schedule frames
accounted for 1.342 GB of worker input and 0.712 s of pipe writes,
included in setup. These counters cover successful bindings only.
Differences in clocks, temperatures and file caching also affect timings.

The [earlier full comparison](hawea-production.json) used two workers for
43 successive schedules. Reusing stress
and storage arrays reduced Python-to-worker input from 3.70 GB expanded
to 1.37 GB sent. The archive submission now reduces storage and GHB flows
once per accepted endpoint. A 134-step integration check reduced production
checks and budgets from 1.752 to 0.172 s. Full saved Vulkan heads were
unchanged. All four Vulkan runs used 5,226 Newton and 47,870 Krylov
iterations. CUDA used 4,700 and 45,202. Neither used sparse recovery.

A subsequent setup-only check replayed the first 43-step input four
times on one warm release worker. The shared frame was 30,163,994 bytes.
Median elapsed time from sending the prepared parts to receiving the
acknowledgment, less pipe writes and measured bulk upload, fell from
74.22 ms at ec51051 to 54.15 ms with schedule scratch reuse and shared
stress validation. This residual includes client overhead. Repeated
stress addresses must match bit for bit within the new frame. Storage,
specific yield, prescribed heads and channel controls remain live.

The first 19 periods exercised the changed schedule decoder on the
GTX 1050. All 127 steps were accepted and saved heads matched the
corresponding prefix of the full run. Setup took 1.246 s, solve 3.726 s,
retrieval 0.223 s, independent verification 0 s and wall 8.306 s with
380 Newton and 3,689 Krylov iterations. The full-run table above predates
this change.

The initial transfer instrumentation check used only the first seven
periods, one 43-step batch. Every saved head matched the complete run.
The worker received 85,950,662 input bytes in 91.71 ms of pipe writes.
The direct plan staged 28,226,660 bytes to the GPU in 6.71 ms and
11,878,664 bytes back in 24.46 ms. These timings include host copies and
fence waits. Each bulk total was reported once. Inline convergence reports
accounted for another 133,760 bytes across the 43 solves. Setup was
0.515 s, solve 1.721 s and retrieval 0.087 s within 4.237 s application
wall. Keep this short instrumentation check separate from the full pair.

All endpoints passed physical and local acceptance. Across backends the
active-head RMS difference was 5.53e-6 m and the maximum was 0.008079 m.
The largest SFR outflow difference was 0.06387 m³/day. CUDA omitted
storage from the production acceptance record. An offline check applied
DarcyWarp storage_terms to each saved pair of consecutive heads, using
the prepared layer geometry, active mask, storage and timestep. This case
has no fixed cells. Over 1,806 transient steps the accumulation differences
had RMS 0.05645 and maximum 0.75336 m³/day. That comparison took 46.35 s
across both histories, outside the two application timings.

Use DarcyWarp 89d5016 for both paths with GPU Execution a7e8e40. Build the locked release worker with hydrology enabled. Set
DARCY_FLOAT=float64. Use a new output folder per invocation.

```python
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

for device in ("cuda", "vulkan"):
    run_mf6_model("hawea.dw", device + "_out", device=device + ":0",
                  solver_options={}, acceptance_mode="device",
                  detailed_diagnostics=True, checkpoint_interval=4)
```

Compare the resulting reports and saved fields with
`python platform/compare_darcy_history.py --device-acceptance cuda_out vulkan_out`.
Run each backend in a fresh process for startup and peak memory measurements.
The earlier independent qualification remains a separate measurement.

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

## Native transient adjoint actions on the GTX 1050

[Trajectory results](transient-adjoint.json) use the four-step 124,131-site
convertible problem with changing source rates. DarcyWarp 9f956ad and
GPU Execution 7336178. Run
`python -m working_tests.benchmark_transient_adjoint PROFILE OUTPUT.npz`
in the DarcyWarp dev checkout separately for cuda, vulkan and rust.
Compare heads, tangent and gradient in the archives. The first action
pair warms the plan. The table gives the median of the next three
pairs on the same accepted trajectory. Timings include physical control
maps, device operations, checkpoint restores and NumPy results. They
exclude forward preparation, solve and binding, recorded separately.
CUDA and Rust use per-step native checkpoints. Vulkan uses one resident
schedule per trajectory. The benchmark checks the transpose product on
each pair. It uses native DarcyWarp construction throughout.

| Backend | Derivative relative target | Tangent s | Reverse s |
|---|---:|---:|---:|
| Warp CUDA packed default derivative | 1e-11 | 0.724 | 0.685 |
| Warp CUDA packed matched derivative | 1e-12 | 0.804 | 0.775 |
| Rust CPU one thread | 1e-12 | 1.261 | 1.487 |
| Direct Vulkan before reuse | 1e-12 | 0.476 | 0.541 |
| Direct Vulkan after reuse | 1e-12 | 0.325 | 0.408 |

The script selects the matched target. Omit the explicit CUDA rtol for
the default derivative. Reuse applies only to the current accepted
state. Refresh or close releases the cached partials. Long histories
stream when the additional maps would exceed 64 MiB. No head, tangent
or gradient changed with reuse. The maximum absolute gradient difference
against matched CUDA was 3.47e-12. The largest transpose discrepancy over
all backends was below 1.6e-12. No sparse recovery was recorded.

## Transient solute on changing water volumes

[Four intervals and 32 accepted SSPRK2 steps](transient-solute.json).
Use DarcyWarp ce38df5 with the direct release worker. Invoke
`python -m working_tests.benchmark_resident_models interval PROFILE OUTPUT.npz`
with auto and vulkan separately. Each second session includes reset and
backend setup, accepted-step observations and a final field snapshot.
Both exclude the separate host inventory check. The first CUDA run
compiled the transient module, so only warmed sessions are compared.

| GTX 1050, 32,768 cells | Earlier wall s | Reused geometry wall s | Stage binding s | Trial calls s | Sample and snapshot s |
|---|---:|---:|---:|---:|---:|
| Warp CUDA graphs | 2.759 | 0.871 | 0.106 | 0.099 | 0.009 |
| Direct Vulkan | 2.836 | 0.906 | 0.225 | 0.037 | 0.019 |

The application builds one grid and flow operator per interval and
updates water-dependent coefficients, reusing the last accepted endpoint.
Trial calls include scalar reports. Vulkan binding includes lazy plan
creation, uploads and dispersion checks. The worker stages both endpoint
volumes and dispersion fields in one upload. Its device checkpoint holds
both inventory and concentration. The application retains its positivity
and local and cumulative mass gates. Neither run rejected a step. Maximum
concentration difference was 4.44e-16. The separate check took under
0.001 s per application. Wet/dry implicit events are outside this case.

### Implicit solute on a GTX 1050

Run the same interval case with backward Euler and upwind advection.
Use a release hydrology worker and the paired DarcyWarp dev checkout.
Run the commands consecutively.

```sh
python -m working_tests.benchmark_resident_models implicit vulkan /tmp/iv.npz
python -m working_tests.benchmark_resident_models implicit auto /tmp/ic.npz
```

[Measurements](implicit-solute.json) use FP64, 32,768 cells, four flow
intervals and 32 accepted steps. Each backend used 152 Krylov iterations
and zero retries. The relative mass error was -4.04e-10 on both, within
the native 1e-9 gate. Maximum concentration difference was 1.89e-15.
Fixed water tests separately cover reuse, rejection and restoration.
A dry inventory test covers evaporation, loading and redissolution.

| Backend | Prepare s | Cold wall s | Warm reset s | Warm staging s | Trial calls s | Read s | Audit s | Warm wall s | Peak host KiB | GPU increase MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct Vulkan | .00386 | 1.069 | .0509 | .1742 | .1247 | .0145 | .00060 | .978 | 233476 | 42 |
| Warp CUDA auto | .00284 | 1.475 | .0308 | .1008 | .4476 | .0064 | .00055 | 1.152 | 488956 | 110 |

Warm wall includes reset, per-interval construction, lazy solver setup,
transfers, trials with scalar reports and requested outputs. Add initial
preparation and independent audit for measured totals of .982 and 1.155 s.
Staging combines setup and uploads. GPU use is device-wide sampled every
100 ms above 401 MiB idle. Host peak covers the Python process only.
Backward Euler uses the native implicit CUDA path. CUDA graph capture
in this transport implementation covers explicit stages.

### Upwind heat on the GTX 1050

[Release measurements](upwind-heat.json) use 64 × 64 × 8 one-metre cells,
four snapshots and flow reversals from DarcyWarp's thermal regression.
Both production defaults accepted all four steps in 67 iterations without
recovery. Maximum temperature difference was 6.22e-15 °C. The scalar
solver checks the true residual and the application checks energy
balance before acceptance.

```sh
python -m working_tests.benchmark_resident_models heat vulkan /tmp/hv.npz
python -m working_tests.benchmark_resident_models heat auto /tmp/hc.npz
```

| Warm reconstruction | Setup s | Advance s | Outputs s | Wall s | Restore and replay s | Peak host KiB | Sampled GPU increase MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Vulkan | .0936 | .0606 | .0061 | .1607 | .0813 | 156976 | 40 |
| Warp CUDA graphs | .0151 | .0516 | .0005 | .0673 | .0435 | 424120 | 116 |

Setup includes thermal geometry. Preparing the grid and four controls
cost another .00065 and .00053 s respectively. Independent checks
cost .00030 and .00021 s. Advance includes input transfers, solves and
budget checks. Direct worker solve time was .0579 s. CUDA advance
includes input binding. Snapshot read time is separate. Wall includes
the checkpoint. Replay restores that checkpoint and reuses all prepared
state. Cold walls were .214 and .282 s. Host peaks cover the Python
process. Device-wide 100 ms samples started at 401 MiB.

Before sharing face preparation, fresh warm setups were .118 s on
Vulkan and .046 s on CUDA. A uniform thermal step now transfers 256
bytes of forcing. New Vulkan worker setup still accounts for .076 s
including .019 s to create pipelines. Set DW_VK_PROFILE=1 for separate
instrumented kernel times on stderr. The first step spent 13.55 of
19.12 GPU ms in ordered projection and combine. A per-workgroup fold
of the previous partials reduced dispatches from 929 to 529 and cost
20.87 GPU ms. Retain the existing two-pass ordered implementation.

### Native routed derivatives

The GTX 1050 release worker matched analytical forward and transpose
solves of a three-row channel matrix and rejected stale partials after
primal replay. DarcyWarp tests/test_shared_channel_adjoint.py covers a
three-reach permuted chain with two active stages and one fixed stage,
evaporation, roughness and bed controls. Central difference relative
errors were 7.90e-11 steady and 4.89e-11 over two storage steps.
Transpose defects were at most 1.06e-15. The largest steady tangent
difference from native Warp CUDA was 9.47e-12. These small cases
qualify numerical integration only. No compilation time is compared.

### Implicit TVD heat

The [GTX 1050 release results](tvd-heat.json) use the four-step upwind
case above with --heat-advection tvd on both commands. Each solver made
20 Newton updates and 71 Krylov iterations with no failed steps. Maximum
temperature difference over all four fields was 3.55e-15 °C.

| Warm profile | Prep ms | Setup ms | Advance ms | Outputs ms | Wall ms | Independent checks ms | Restore and replay ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Vulkan | 0.56 | 112.3 | 86.3 | 8.0 | 207.0 | 0.87 | 107.3 |
| Warp CUDA graphs | 0.59 | 16.7 | 101.8 | 0.55 | 119.1 | 0.23 | 91.0 |

Wall starts after preparation and includes checkpointing. Cold walls
were 209 and 346 ms. Advances include binding, input transfers and
budget checks. Vulkan spent 82.3 ms inside the worker solve and sent
1,024 forcing bytes. CUDA transfers within advance were not isolated.
Of the Vulkan setup, 98.7 ms was worker preparation including 23.4 ms
for pipelines. GPU peaks are device-wide 100 ms samples. Host peak
covers Python only. Reuse the prepared plan for repeated evaluations.

### Regional Warp CUDA qualification, incomplete

GTX 1050, prepared 1503 and 1504 DEM starts, DarcyWarp dev device
acceptance, final relative target 1e-10 and automatic mixed-fast
FGMRES K-cycle with restart 16. Both trials stopped for temperature.
The measurements below describe the last accepted Newton updates.
Seconds are elapsed since application entry including setup. Memory
and temperature are device-wide peaks sampled every 200 ms.

| Model | Elapsed s | Newton / Krylov | Relative imbalance | MiB | °C |
|---|---:|---:|---:|---:|---:|
| 1503 | 371.59 | 37 / 4108 | 0.00111156 | 3510 | 96 |
| 1504 | 40.96 | 17 / 386 | 0.156974 | 3391 | 90 |

1503 accepted a SciPy SuperLU correction at update 36 because cuDSS was
unavailable. The 1504 trial used a 90 °C stop and had no sparse recovery.
Neither reached an accepted physical solution. No matched speed ratio,
final head comparison or warm timing follows from these attempts. Use
a cooled device and check CUDA sparse recovery availability before a
full regional comparison. Preserve the separate Vulkan receipts above.

### Tabulated stream integration on GTX 1050

DarcyWarp working_tests.npf_adjoint.run with streams, structures,
tabular, storage and prepare_only enabled, dt=4, other fixture defaults.
Use layout="auto" or "packed", device="vulkan:0" or "cuda:0" and pass
the returned controls to model.solve. This 2 × 4 × 8 layered model has
six reaches, a confluence, repeated cells, diversion requests, evaporation
and a prescribed stage. The first channel has four station points and
different roughness multipliers. Use FP64, relative target 1e-11 and
independent acceptance. Solve is the iteration interval, including the
physical convergence gates. The call includes setup and verification
but excludes model preparation. Times in seconds, separate device runs
with cached kernels. Each call uses a fresh model.

| Method | Prep | Setup | Solve | Retrieval | Audit | Call | Newton / Krylov |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Vulkan auto | .0018 | .0978 | .2839 | .0022 | .0292 | .4148 | 5 / 39 |
| Warp CUDA packed | .0020 | 2.7323 | 11.0045 | .00009 | .0574 | 13.8035 | 5 / 39 |
| Warp CUDA auto dense | .1640 | 2.8340 | 13.5093 | .00009 | .0697 | 16.4406 | 6 / 26 |

The dense call was first in a fresh process. The packed and Vulkan
trials shared a Python process. CUDA used graphs throughout. No sparse
recoveries. Maximum absolute difference was 8.63e-13 or less over active
heads, channel depth, outlet flow, exchange, release, evaporation and
connection rates. Inactive-cell fill values differ. Vulkan reported
8,454,736 device bytes. Device-wide peaks for the sequential Vulkan and
packed trials combined and the separate dense trial were 569 and 579 MiB
at 100 ms sampling. Cumulative Python peak RSS was 374, 459 and 493 MiB
respectively. Input transfer is included in setup. Retrieval combines
readback and unpacking. A cold Vulkan call including driver pipeline
preparation dropped from 20.52 s with nested inversions to 6.22 s with
the direct depth equation. This is a small hydraulic stress test.
Do not extrapolate its ratio to regional groundwater flow.

### Canterbury native calibration with conductivity updates

Run DarcyWarp dev's `python -m working_tests.benchmark_native_calibration vulkan result.npz`
on the bundled 100 m fit. Use the release worker with hydrology. The
control files are the earlier sequential GTX 1050 runs, including the
fastest matched Warp CUDA layout. Each column is a median in seconds
over three warm perturbations after the first evaluation. The objective
and gradient span the K update through the reverse call. The tangent is
a separate check. Setup includes the worker send and device upload.

| Phase | CUDA packed | Vulkan 42a37cd with DarcyWarp 7801cf6 | Vulkan face update |
|---|---:|---:|---:|
| K update | .123 | .091 | .087 |
| Numerical setup | .204 | .207 | .106 |
| Forward iterations | .348 | .196 | .194 |
| Retrieval | .0015 | .020 | .027 |
| Forward call | .583 | .447 | .363 |
| Bind | .017 | .029 | .025 |
| Tangent | .212 | .185 | .175 |
| Reverse | .204 | .190 | .198 |
| Objective and gradient | .914 | .7625 | .663 |

The new request sent 13,685,376 bytes of the 41,364,744-byte model.
Writing the pipe took .0075 s. Device upload was not timed separately.
Independent audits were off. The local and physical checks remained on.
All three methods took 11 outer and 63 Krylov iterations without recovery.
The new tangent and transpose solves took 33 and 34 iterations. Centered
objective derivative error was 7.08e-10 relative or less. Maximum absolute
difference from packed CUDA was below 3e-14 over all saved arrays. GPU
allocation stayed at 197,227,552 bytes. Python peak RSS increased from
596,168 to 620,100 KiB for the immutable copy of non-face data.

The subsequent [DarcyWarp conductance reuse change](https://github.com/pdurney93/DarcyWarp/commit/7702940)
reduced warm setup from 0.106 to 0.092 s and objective plus gradient
from 0.663 to 0.633 s on this fit. The packed CUDA control remained
0.914 s. Independent recomputation rejected a deliberately incorrect
reciprocal face. The table above isolates the earlier worker change.

### Proportional changes in transient solute storage

[Matched GTX 1050 receipts](proportional-solute.json) cover the existing
32,768-cell interval and implicit cases. Use the commands above for
each case with auto and vulkan separately. All rows use the same new
DarcyWarp preparation. Times are in seconds for the warm session.
The wall column includes reset, interval construction, binding, trials,
observations and snapshot. Preparation and the mass audit are separate.
Staging includes lazy plan setup and uploads.

| Method | Prep | Reset | Staging | Trials | Read | Audit | Wall | Previous wall | Peak Python KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SSPRK2 CUDA graphs | .0034 | .0314 | .1054 | .1085 | .0099 | .00055 | .5182 | .871 | 488660 |
| SSPRK2 Vulkan | .0055 | .0475 | .1305 | .0392 | .0188 | .00050 | .5155 | .906 | 233928 |
| Implicit CUDA | .0040 | .0405 | .1160 | .4885 | .0095 | .00068 | .9878 | 1.152 | 490208 |
| Implicit Vulkan | .0043 | .0545 | .1560 | .1179 | .0152 | .00064 | .6459 | .978 | 235776 |

All 32 steps were accepted without retries. Implicit took 152 Krylov
iterations for both methods. Maximum concentration errors against CUDA
were 4.45e-16 explicit and 1.89e-15 implicit. Observations agreed within
5.56e-16. Relative mass errors were 1.04e-16 and 4.04e-10 in magnitude.
Independent archive comparisons took about 6 ms per pair.

Vulkan stage payloads dropped from 165,150,720 bytes for SSPRK2 and
82,575,360 bytes for backward Euler to 17,662,464 bytes each. This
counts only stage inputs across the worker pipe. GPU transfer time is
included in staging. No additional device buffers are required. Peak
board usage was not sampled for this change. Cross terms, dry cells,
a changed stencil or nonuniform ratios require the full binding.

### Native steady drain derivatives on the GTX 1050

The direct release worker uses the accepted directed plane, including
any low head, with zero continuation shift. The following integration
check used a 64 by 128 layer with unit spacing, bottom 0, top 10 and
all cells convertible. Start every head and every unit drain at 5 m.
Use unit GHB conductance at the right edge with ambient head 5 m.
With zero-based row i and column j, set all three K components to
`0.1 + 0.03*cos(0.163*i + 0.25*j)` and the source to
`0.75 + 0.22*sin(0.91*i + 0.32*j)`. Use the native layered constructor,
FP64, device checks and a final relative target of 1e-10. Draw two
standard normal arrays from NumPy default_rng(1947) in sequence.
Use the first as a source perturbation and the second as a head seed.
Set CUDA NPFLinearization rtol to 1e-12 to match the prepared worker.

Each result is the second construction in its own process, after
warming the kernels. The Vulkan session is new and worker startup is
included. Wall time ends after returning the reverse source gradient.
The independent audit was off. Runs were sequential. Times are in ms.

| Path | Model | Setup | Forward solve | Bind | JVP | VJP | Wall | Newton / Krylov | JVP / VJP iterations | Python peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Warp CUDA dense, previous default | 3.13 | 149.78 | 2635.25 | 2.08 | 1174.25 | 1307.69 | 5276.04 | 6 / 154 | 188 / 188 | 601756 |
| Warp CUDA packed | 3.76 | 17.80 | 125.28 | 2.07 | 108.82 | 107.01 | 368.28 | 6 / 20 | 12 / 12 | 512800 |
| Warp CUDA automatic d00c367 | 3.00 | 13.11 | 99.29 | 1.60 | 83.75 | 83.51 | 286.90 | 6 / 20 | 12 / 12 | 515696 |
| Vulkan directed | 3.66 | 101.94 | 15.25 | 1.10 | 6.37 | 8.19 | 137.74 | 4 / 12 | 6 / 6 | 168532 |

DarcyWarp d00c367 selected packed CUDA automatically for this fully
drained, positively recharged plane. Timings vary between processes.
Both packed runs had identical iteration counts and agreement.
Vulkan reported 14,350,640 allocated device bytes and staged forward
upload and download times of 1.30 and 0.16 ms within the totals. CUDA
transfer times, worker RSS and peak board memory were not isolated.
No sparse recovery occurred. Maximum differences versus packed CUDA
were 1.17e-12 m for heads, 1.50e-12 for JVP and 5.95e-12 for VJP.
The Vulkan transpose identity differed by 9.24e-13. Centered source
differences with a 1e-4 increment agreed within 3.55e-7. This small
model checks the newly exposed operation. Regional timings remain
separate.

### Scheduled stream mover device regression

On the GTX 1050 with driver 580.196.07, the locked release hydrology
worker passed the four tests selected by
`platform/test_finite_volume.py -k "routed or prescribed_stage"`.
The mover regression routes two scheduled steps through eight reaches.
After a diversion reduces 12 to 10, two factors of 0.25 each transfer
2.5. The second step limits the second factor to 7.5. The receiver
sum is 12 on each step and the worker rejects a factor of 1.2 on rebind.
This check covers stream allocation in the native solver only.

## Native reservoir balance

The locked release worker with hydrology ran ex-gwf-lak-p01 on a
GTX 1050. At all 100 steps the largest head and lake stage errors
against the unchanged MF6 6.8.2 example were both below 1.31e-8.
The first device acceptance run of this build took 2.369 s numerical
and 4.630 s prepared. A second run with independent acceptance took
2.401 s and 5.367 s respectively. Both used 245 nonlinear and 2,252
Krylov iterations. The Python client reports the full comparisons
in DarcyWarp dev under benchmark_results/mf6_surface/vulkan-lak-p01.json.

Run platform/test_finite_volume.py with FINITE_VOLUME_BIN pointing at
the release worker and select `-k 'lake or routed or prescribed_stage'`.
The lake tests check a changing interval against the exact solution
for two independent groundwater cells, rebind and an impossible
steady balance with an otherwise converged groundwater field.

The extended DWVK000J layout includes a validated dependency graph,
internal and external outlets and ordered stream and lake rights.
The GTX 1050 ran all 200 steps of ex-gwf-lak-p02 in 9.964 s numerical
and 12.074 s prepared. An independent endpoint audit reproduced
445,400 heads within 1.34e-10 of stock MF6, 400 lake stages within
3.53e-12 and 800 transfers within 2.84e-6 in model units. See DarcyWarp
benchmark_results/mf6_surface/vulkan-lak-p02.json for work counts,
budgets, device memory, setup and audit costs. No mixed adjoint.

## Native unsaturated flow

DWVK000K adds a bounded wave history per soil after the DWVK000J routing
records. The packed history of the preceding accepted step is read-only
during nonlinear trials. Each chain has one owner and a packed triangular
response for the groundwater rows below it. The smoother uses the positive
part of the local slope. Krylov verification includes the adverse part.
Both the physical and local closure tests still apply.

On the GTX 1050 with the locked release hydrology build, eight tests in
`platform/test_finite_volume.py -k 'uzf or lake or routed or prescribed_stage'`
passed, including a steady flux balance and rejection of an invalid wave
count on rebind. Five DarcyWarp tests selected by `-k vulkan_lake` in
`tests/test_uzf_lak_rust.py` passed with FINITE_VOLUME_BIN set. These
compare compiled restart against Rust workspace execution, including UZF
alone, changing time series, ordered pumping rights to UZF, SFR and LAK,
and the two reservoir controls. The client packs forcing and retrieves
accepted wave histories in bulk for checkpointing and diagnostics. This
traffic is included in application timings. Soil sensitivities and cyclic
mover graphs are outside this qualification.

### Transient wetting and Sagehen

After four unsuccessful reductions of a Newton step, a transient UZF
schedule may test a wetting direction. A cell must have net incoming
flow, a negative correction and a negative local slope including its
soil response. The GPU brackets the next trial between the base head
and the soil surface. Up to ten local trials are eligible. Every trial
recomputes routed flow, exchange and the full residual from immutable
history. If none improves closure, normal backtracking continues from
the original basis. The direction uses the existing V and Z buffers
after back substitution. The ordinary Newton scale is reported as zero
when a separate wetting direction succeeds.

The GTX 1050 resumed the official Sagehen setup at period 177 and
finished all 399 periods. At period 180, row 30, column 17 the accepted
head was 2356.563782229912 against 2356.563782229008 in tightened MF6.
Over the joined trajectory the maximum difference was 8.49e-8 or less.
These are checkpoint recovery measurements. No continuous runtime can
be inferred from the separate process timers. The matched workspace,
original stock comparison and package differences are recorded under
DarcyWarp benchmark_results/mf6_surface/vulkan-sagehen-restart.json.

### UZF uptake workspace

The first packed response offset after the soil rows distinguishes
one wave slot per front from the older two-slot ET layout. The compact
form reserves four doubles per front once in the device workspace.
Scratch does not enter transfer, archive or checkpoint buffers. Every
period must use the same stride and capacity. Host CI covers both
layouts, invalid offsets, changing ET mode within a column, invalid rows
and out-of-range wave counts.

With a locked release worker on the GTX 1050, nine tests selected by
`-k 'uzf or lake or routed or prescribed_stage'` passed, including
bitwise agreement between the legacy and compact histories after
changing infiltration and ET demand. All seven direct Vulkan tests in
DarcyWarp's test_uzf_lak_rust.py passed with the compact client. Two of
these exercise pumping to LAK or UZF in a model without SFR.

### Maximum local residual for lake and soil plans

DWVK000J and DWVK000K expose `max_cell_residual` in the accepted step
report. The absolute free-row groundwater residual is reduced within
the existing physical and metrics dispatches. The reduction uses the
spare partial and report slots that belong to the separate directed
plane algorithm. No additional host read or submission is required.
The signed, RMS and local acceptance checks are unchanged.

On the GTX 1050 the locked release hydrology worker passed ten tests
selected by `-k 'uzf or lake or routed or prescribed_stage'`. These
include an isolated residual of 5e-13 across 513 cells, a single-row
UZF balance and two independent lake contacts through rebind. The
five DarcyWarp tests selected by `-k vulkan_lake` also passed.

### Sagehen initial steady step on GTX 1050

A replay of period 1 with the original heads and complete coupled
forcing exposed stale active-set coefficients. Point smoothing had
factored the initial drain and soil tangents only once. The point
V-cycle now refreshes its diagonal and aggregates the current restraints
after the physical evaluation. It retains saturated intercell weights.
Both routed profiles exhausted 400 Krylov iterations on the frozen
hierarchy. Both converged on the refreshed hierarchy with zero
restarts and no alternate initial head guesses.

The client supplies `Session(routed_flow=...)` in the order head RMS,
relative imbalance, flow RMS, absolute local allowance, steady and
transient linear forcing, outer limit and inner limit. These values
are part of the recorded plan and echoed by the worker. The profile
does not set channel status. A partial final Arnoldi block stops at
the inner budget and checks the true residual before accepting it.

| Profile | Newton | Krylov | Solve s | Numerical s | Prepared s | Relative imbalance | Head RMS vs tight MF6 m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strict | 49 | 430 | 1.484 | 1.957 | 2.698 | 2.01e-12 | 3.70e-10 |
| jrel | 46 | 158 | 1.267 | 1.571 | 2.363 | 1.06e-9 | 5.13e-9 |

These single untraced locked release measurements exclude translation.
Both used restart 24, 80 outer iterations and 400 inner iterations as
limits. The steady forcing was 1e-6 and 3e-4 respectively. The earlier
traced 130,126-iteration measurement also differed in restart, forcing,
limits and initial guesses. It cannot isolate the speedup of a single
change. See DarcyWarp dev, benchmark_results/mf6_surface, for the input
identity, local balance, saved stock and tightened comparisons and other
backend results. No transient performance inference is intended.

The locked release hydrology build passed four Rust control tests and
11 worker tests selected with `-k 'routed or prescribed_stage or lake or uzf'`.
The tests exercise replay, rebind and an inner budget shorter than the
restart. The DarcyWarp client also exercised seven native surface restart
and routing cases on this GPU.

### Groundwater settings without stream records

The same eight values in `Session(routed_flow=...)` now cover steady
and transient groundwater plans without streams and the directed drain
plane. The client owns profile selection. The directed plane applies the
supplied forcing after scaling and uses the requested head limit in its
independent component check. Explicit IMS and derivative plans still
use their respective stopping rules.

On GTX 1050 the locked release hydrology build passed 16 tests and four
subtests with `python -m pytest platform/test_finite_volume.py -k
'forward_controls or routed or directed or prescribed_stage or lake or uzf'`.
The new tests measure target divided by initial residual on steady and
transient solves and after installing the directed diagonal. The
stream-free tests request 0.0003 steady and 0.01 transient. This is a
correctness check. Full application timings are on DarcyWarp dev.

### Rolling UZF history on the GTX 1050

DWVK000L keeps the initial seed intact for replay, rotates two committed
wave planes and shares trial workspace across the schedule. Checkpoints
bound batches. Device acceptance retains every step's fluxes and cell
residual diagnostics. Use DWVK000K for independent intermediate wave reads.

The locked hydrology worker passed the legacy/compact uptake test including
replay and failed rebind. The 399-period DarcyWarp Sagehen run used the
prepared model, jrel and a four-step checkpoint interval on both runs.
The original and rolling runs each took 1,475 Newton and 4,102 Krylov steps.
The maximum head difference was 6.29e-10 m. Final wave counts matched and
the largest difference in live wave depths was below 8.5e-11 m.

| History | Batches | Bulk up/down GB | Loop s | Numerical s | Prepared s |
|---|---:|---:|---:|---:|---:|
| Full | 390 | 41.15 / 20.56 | 110.23 | 352.98 | 404.21 |
| Rolling | 144 | 5.47 / 5.14 | 108.63 | 206.04 | 294.85 |

Times exclude translation. The rolling run reached 94 °C with eight thermal
slowdown samples. Bulk volumes are worker protocol payloads. See
DarcyWarp dev benchmark_results/mf6_surface for the comparison with MF6.

### Production prescribed-stage recognition

The shared forward schedule now scans the reach iteration limits at bind
time. A zero limit means the reach needs no depth solve. Only schedules
with fixed depths throughout, one permanently connected groundwater
component and no prescribed groundwater heads qualify for the existing
component GHB restraint. The device uses the mean GHB conductance as a
lower bound on mean external restraint. Local flow, head, global and
roundoff checks remain active. Rebinding a different restraint changes
the recorded push constants and requires a new plan. An explicit
prescribed-stage request still rejects a routed reach.

On the GTX 1050, the same seven-step Hāwea input frame gave 6 Newton
and 28 Krylov iterations on the first transient step with either restart
24 or 40 before the fix. After five Newton steps 43 local checks still
failed because the component restraint was absent. Restoring it under
jrel gave 5 Newton and 22 Krylov iterations at restart 24. The two runs
used the same linear residual targets. The previous fixed-stage replay
also gave 5 and 22. The initial steady step took 14 and 199 throughout.

The full 1,807-step production baseline on DarcyWarp dev c58f2e9 matched
the archived Hāwea repeat at every step, including all 7,518 Newton and
34,428 Krylov iterations, the FP64 active head history, reach exchange
and package rates. Loop time fell from 50.594 to 38.842 s, numerical
time from 62.967 to 53.550 s and prepared child wall time from 89.239
to 85.409 s. These individual observations exclude translation and the
independent audit. Use GroundwaterBenchmarks `gwbench.rerun --primary
--engines dw-vulkan` and `gwbench.hawea_regression` for the paired check.
Exercise the worker with `platform/test_finite_volume.py -k
'prescribed_stage or forward_'` using the locked hydrology release build.

### Compact resident wave exchange

The [GTX 1050 transfer and replay receipt](uzf-live-gtx1050.json)
compares the rectangular DWVK000L protocol with DWVK000M under production
jrel. Both use packed FGMRES, V cycles and the same four-step checkpoint
interval. The new request appends the four values for indices 0 through
nwav + 1 of each soil in routing order. The decoder derives all source
offsets from validated counts, independently of the mover links. The seed
allocation stays fixed even if rebind changes the live count. Rejected
trials still read the committed plane. One bulk trajectory returns each
step's fluxes and a terminal history gathered from the live device ranges.
The host reads terminal counts from the requested exchange output. It
creates copy regions in bounded groups and reconstructs checkpoint arrays.

| Case | Worker input GB before / after | Device download GB before / after | Setup s before / after | Retrieval s before / after |
| --- | --- | --- | --- | --- |
| Regional 100k | 0.299 / 0.191 | 0.198 / 0.097 | 1.529 / 1.349 | 0.887 / 0.621 |
| Sagehen 399 periods | 5.650 / 2.532 | 5.143 / 2.050 | 68.190 / 35.129 | 29.223 / 10.896 |

Both executions reproduced all compared fields exactly, including live
checkpoint waves. The regional case took 10 Newton and 21 Krylov steps.
Sagehen took 1,475 and 4,102. Treat these times as diagnostics. The CPU
reported thermal events on both trials. The Sagehen supervisor also paused
the process group for 100.03 s. Raw timings include pauses. Use the locked
release worker with the hydrology feature, run the platform UZF tests and
DarcyWarp device resident restart tests, then compare both prepared runs
with DarcyWarp working_tests/mf6_surface_replay.py. Translation and replay
checks are outside the prepared call.

### Mixed channel storage and movers

The GTX 1050 release worker now accepts rectangular kinematic channels
in the mixed soil, lake and mover schedule. An explicit storage flag adds
a third record block with geometry and accepted rates. The packed order
addresses all three blocks. The worker rejects a change of storage layout
on rebind. The channel kernel uses the ordinary kinematic update, keeping
the previous inlet and outlet fixed throughout a nonlinear trial.

DarcyWarp's `test_vulkan_stored_mover_restart` compares a continued solve
with an uninterrupted one, including reach flows and individual transfers.
All nine selected Vulkan and mover cases passed on the locked release build
with `DW_LAKE_DEVICE=vulkan:0` and
`pytest tests/test_uzf_lak_rust.py -k 'vulkan or test_warp_mvr_order'`.
This qualifies the exercised forward schedules. It does not qualify
mover derivatives or arbitrary channel networks.

### River control on a connected confined aquifer

A single connected confined component without prescribed heads uses its
current mean restraint for the local head-change bound. The physical
kernel reduces storage and live exchange slopes and the largest residual
after face roundoff. The existing metrics dispatch applies the common
bound as well as each row's local flux check. It adds no host polling
or device submissions. Qualification is repeated on rebind. The separate
permanent GHB treatment for prescribed-stage streams remains in place.

For steady components with only fixed fluxes and RIV, the sum of fixed
sources plus the maximum river inflows must be strictly positive to
establish a head-dependent river at equilibrium. The worker rounds the
lower bound down. A two-cell test rejects both a singular plateau and
a net extraction above that plateau, preserving the last trajectory.

On GTX 1050, ex-gwf-lgrv-gr had 0.05104 m maximum disagreement with
CUDA under point smoothing and the earlier local test. Line smoothing
alone left a 0.16568 m discrepancy. With the component test and lines,
the same prepared jrel model took 2 corrections and 27 Krylov iterations
on each GPU, agreeing to 1.43e-14 m. The largest difference from Rust
was 1.32e-5 m. On ex-gwf-lgrv-gc the two GPUs also agreed to 1.43e-14 m.
The platform tests include test_shared_river_head_tolerance, which places
a small source away from the only river and changes its conductance.

### Terminal wave export on regional grids

The DWVK000M trajectory query uses three recorded compute dispatches
in one extra submission for more than 4,096 soils. They calculate
local offsets, scan the workgroup totals and gather the accepted
prefixes including sentinels. The output fits in the older trial
plane. The immutable seed and most recent accepted plane remain intact.
This work is included in retrieval, outside solve-loop counters.
The smaller path retains bounded copy regions. The worker reports
`device_wave_export` on the live plan.

GTX 1050 locked hydrology release, five advancing periods, jrel, all
outputs. With 50,000 soils bulk download went from 0.172 to 0.085 s
and retrieval from 0.435 to 0.359 s. With 500,000 soils bulk download
went from 1.272 to 0.759 s and retrieval from 9.16 to 8.50 s. All 33
head, exchange, storage and live checkpoint comparisons were identical
on each grid. Slower setup on both new runs outweighed the transfer
savings. The host reported thermal events. These are diagnostic readings.
The session suite passed 44 tests including a 66,049-soil mixed-prefix
case spanning a second scan block, repeat requests and rebind.

On Linux, `DW_VK_FRAME=shared` opts into staging a large compact input
in a private memory file inherited by the worker. The encoder compares
bytes with the last staged image. The decoder still validates every
field. On 100k cells host send time fell from 0.343 to 0.113 s but
numerical time rose from 2.124 to 2.275 s. Pipes remain the default.

### Reusing the finite-volume grid across schedules

The release worker advertises `period_rebind` on compatible forward
grids. Session keeps a bounded byte snapshot of the shape, mask and
three positive face planes. When all bits match, it sends the new
initial heads and a complete physical schedule. Grid numbering,
multigrid indices, topology and the recorded plan remain resident.
The worker checks all period values, restraint, storage, addressing
and lake or UZF bindings before replacing accepted state. A changed
mask, face, format or incompatible plan still goes through ordinary
validation. Linearisation and calibration retain their original protocols.

A rolling DWVK000M batch reserves distinct forcing slots for successive
periods. This prevents accidental sharing in the first dry periods from
invalidating the plan on later rainfall. On a GTX 1050, the two drain
examples went from nine rejected rebinds each to zero. The 346-step
stream case went from sixteen to zero. Production jrel numerical times
changed from 6.97 to 4.65 s, 7.24 to 4.48 s and 32.25 to 27.35 s.
The 38, 38 and 50 replay fields respectively matched exactly, including
the final checkpoint state. The 100,000-cell coupled replay matched
on all 33 fields.

For the 1.25 million cell convertible case with 20 intervals, worker
send time fell from 11.93 to 2.87 s, numerical time from 26.07 to 15.54 s
and prepared process time from 41.11 to 24.88 s. Every output head
matched byte for byte. The checkpoint payloads agree apart from journal
metadata. CPU thermal events make these diagnostic comparisons. See
the gpu27 reports in GroundwaterBenchmarks for complete timings.

Reproduce with the locked hydrology release worker, the platform
finite-volume suite, then the GroundwaterBenchmarks campaign groups
`surface`, `layered` and `scale`. Run DarcyWarp's
`working_tests/mf6_surface_replay.py` on the two solution directories.

### Routed GHB heads at strict closure

With conductance 1e10 and stage near 340.9 m, a single FP64 head spacing
represents 0.000568 cubic metres per day. This can exceed a requested
flow tolerance even when an additional Newton update is physically
meaningful. Routed forward plans with `head_pair=True` preserve the low
part of every accepted increment and its previous storage datum. Initial,
previous and trial fields are distinct. Face differences, GHB discharge,
storage changes and the per-step budget consume the two terms on device.
A batch exports the low history in the same free DIS order as its high
heads. Restarts bind the low seed with `Session.initial_low`. Normal
single-term plans retain the original allocation and pipeline variants.

The GTX 1050 test `test_routed_compensated_boundary_storage_and_restart`
uses a two-layer grid with varying source rates. It checks steady GHB
exchange, a transient change of source with a storage coefficient equal
to boundary conductance, replay and an independent plan restart. The
DarcyWarp test `test_routed_roundoff.py` interrupts the first transient
commit and verifies the final analytical flow of 1.75 after restart
on native Vulkan, Warp CUDA and Rust. This extension is for groundwater
with stream routing. Coupled soil and lake plans and stream derivatives
retain their existing representations.

### Bulk trajectory transfer

The local worker now validates and collects the requested endpoint planes
before writing the response header. It streams the planes directly to the
client in the original byte order. This removes a second complete worker
allocation. The Python session reads live soil prefixes into a separate
immutable buffer so retaining the next seed can release the larger response.
The byte format for ordinary trajectory clients and file-based plans is
unchanged.

The GTX 1050 locked release passed the finite-volume platform suite
(46 tests plus 14 subtests). With the matching DarcyWarp checkpoint and
grid changes, the five-step regional case at 1M cells used 3,043 MiB
sampled process RSS and 3.33 seconds for retrieval. The earlier campaign
recorded 3,814 MiB and 9.16 seconds. These are diagnostic comparisons
on a thermally limited host. The changes include client work, so this
difference cannot be attributed solely to worker serialization.

### Device reuse of terminal UZF state

On the device export path, `Session.rebind` can reuse the complete
immutable seed returned by the most recent successful trajectory of
that same session. Rust revalidates the schedule and the live length,
then copies the packed GPU export to the next initial slot. The slots
are disjoint, so replay restores the same initial state. Mutated values,
a different layout, older snapshots and external restarts use the
ordinary full seed. Every requested diagnostic and checkpoint is retained.
`last_device_seed_bytes` reports the size of the local copy.

Run `test_device_wave_export` for mixed counts, rejected period changes,
repeat solves and earlier-state restoration. Five-step GTX 1050 regional
comparisons with the original upload matched all 33 replay fields at
both sizes. Worker input and GPU upload each fell by 41,600,000 bytes
for 100k cells and 304,000,000 bytes for 1M cells. The 1M worker send
timer fell from 3.21 to 2.53 seconds. Numerical wall time moved from
13.92 to 13.66 seconds. Both 100k trials measured 1.676 numerical
seconds. These short observations include CPU thermal events.

## UZF rebind traffic on the GTX 1050

The release worker keeps unchanged grid planes and geometry resident. On
compact UZF period rebinds, the client sends a template and only varying
FP64 columns when this reduces the wire payload. Comparison uses raw bits,
including signed zero. The worker expands into the validated period layout.
The default requires an advertised worker capability. Set `DW_VK_FRAME=raw`
to reproduce the uncompressed control. The terminal device wave export is
eligible only for the matching immutable history of this session.

| Five steps, jrel | Worker input MB | Device upload MB | Loop s | Numerical s | Prepared s |
|---|---:|---:|---:|---:|---:|
| 100k raw | 133.30 | 136.81 | 0.469 | 1.591 | 3.699 |
| 100k columns | 53.30 | 136.81 | 0.481 | 1.375 | 3.097 |
| 1M raw | 1482.80 | 1632.83 | 2.095 | 14.566 | 28.358 |
| 1M columns | 882.80 | 1632.83 | 2.072 | 12.102 | 23.651 |

GroundwaterBenchmarks `gwbench.gpu_replay` found zero differences in all
33 fields on all five steps of both models. Run `gwbench.gpu_campaign`
with `--groups scale --engines dw-vulkan` under separate roots. Use
the default environment for period compression alone. Compare the same generated
inputs. Verification and generation are timed separately. The host package
reported thermal events in all four trials. These are individual diagnostic
measurements. Device upload still includes the expanded period data.

## Routed trials and UZF recovery

The wet-face guard for a transient routed stream now uses the sum of
squared relative changes in flow and head residuals during backtracking.
This permits a temporary increase of one measure when the combined
residual decreases. Each accepted endpoint still has to pass the original
local and global gates. The previously blocked ex-gwf-sfr-p01 completed
101 steps on the GTX 1050.

Transient UZF schedules can retry a failed line search or exhausted
Krylov budget from a saturated or unsaturated initial guess on device.
The immutable previous state remains the physical storage datum. Other
worker failures propagate. Check `device_retries`, `rejected_outer`,
`rejected_krylov` and `retry_s` alongside the inclusive solve counters.
A Sagehen checkpoint experiment through period 208 matched the incoming
trajectory through 205. The period 206 retry included 71 rejected Krylov
iterations and avoided replaying 205. Its maximum subsequent change in
head was 0.094 mm rounded up. This checkpoint exercise tests retry handling
separately from the full 399-period solution and wetting comparison.

## Uniform UZF history and first-frame qualification

The paired client and worker default to `DW_VK_FRAME=columns` for eligible
compact initial frames and rebinds. The initial packet precedes capability
discovery. Set `DW_VK_FRAME=raw` with an older binary that lacks column
decoding. The default `DW_VK_WAVE_REPLY=columns` uses a recorded GPU bit comparison
and template gather when live wave lengths are equal and fit in 32 doubles.
The mixed-length scan remains available for all other lengths. Both paths
leave the raw export in device memory. Only the immutable snapshot returned
by the latest successful solve can request a direct device rebind. A stale
checkpoint, changed geometry or another session requires its own upload.

| Five steps, both options | Worker input MB | Download MB | Setup s | Loop s | Retrieval s | Numerical s | Prepared s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100k | 24.40 | 46.20 | 0.836 | 0.468 | 0.200 | 1.504 | 3.416 |
| 1M | 268.80 | 460.40 | 7.337 | 2.086 | 2.367 | 11.790 | 25.123 |

The 1M download fell from 968.40 MB and retrieval from 3.635 s. Process
tree peak RAM fell from 2776 to 2655 MiB. Extra packing and plan setup
offset most gains. These settings remain optional. The 100k and 1M
receipts both include CPU thermal events. On the GTX 1050 the locked
release worker passed 47 finite-volume tests and 14 subtests. These
include a repeated export, a stale reply, a failed replacement and a
fresh session initialized from a compact snapshot.

The five-step replay checked all 33 available head, budget, package and
checkpoint fields at both sizes. The maximum change was zero.

### Reusing the contact lists

For compatible replacements on J through M schedules the worker checks
the new record positions and free rows against the first installed
period. It keeps the existing device lists and no longer copies the
host grid indices or constructs a second set of contact lists. Values
such as conductance still pass through the ordinary schedule decoder.
The release test changes both periods to the same incorrect mapping,
checks rejection and retrieves the preceding accepted field before a
valid rebind.

[GTX 1050 replay](contact-reuse-gtx1050.json) used five jrel steps,
checkpoint interval four, production transfers and all outputs.
Times below are seconds on the locked hydrology build.

| Cells | Setup | Loop | Retrieval | Numerical | Prepared | Peak process MiB | Peak board MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100k | 0.624 | 0.459 | 0.277 | 1.360 | 2.651 | 477 | 686 |
| 1M | 4.976 | 2.066 | 2.288 | 9.329 | 20.253 | 2700 | 2426 |

The preceding 100k worker with the same client took 1.460 numerical and
2.755 prepared. The 1M comparator took 12.102 and 23.651 with an older
client. The latter includes intervening changes to checkpoint and import
costs. CPU thermal events affected all runs. Neither new run required
a GPU cooling pause. Both comparisons gave zero maximum change across
33 head, exchange, storage and checkpoint fields. The host still sends
53.3 MB and 882.8 MB respectively. The linked lists stay on device
across rebinds even though forcing and restart data can change.

### Directed drain grounding and precision recovery

The directed graph already labels current hydraulic components on the
device. An isolated site can test its own restraint and dry datum
directly. For a component touching a fixed head, the final bound is
per row. Its mean restraint was used only to check finite positive
grounding. The label kernel now certifies this property for nonnegative
terms with a positive fixed contribution and sufficient exponent range
for division and summation. Other groups retain the full deterministic
reduction. This avoids a whole-grid scan per eligible group. The
separate endpoint imbalance, head and grounding gates remain active.

A client able to restart a rejected steady drain solve can pass
`allow_head_retry=True` with unpaired forward controls. The worker
observes the head RMS in the existing Newton report. If the physical
and relative targets are both met, but the head target still fails,
two successive unshifted corrections with fractional change at most
the square root of FP64 epsilon trigger rejection. The error includes
the head RMS and both iteration counts. The client must restore the
original inputs for the compensated solve. No head is accepted by
this test. The option defaults off. It does not apply to IMS,
linearizations, paired solves or surface schedules.

The [locked GTX 1050 measurements](drain-grounding-gtx1050.json) use
identical DEM inputs and jrel controls within each pair. All three
accepted HEAD files were byte-identical across revisions. The client
also started reading ordered drains as columns. Prepared time includes
that improvement. All clocks are seconds. Numerical time includes
both attempts. Loop time describes the accepted attempt.

| USGS group | Loop before / after | Rejected before / after | Numerical before / after | Prepared before / after | Cooling before / after |
|---|---:|---:|---:|---:|---:|
| 0101 | 43.24 / 12.16 | 331.23 / 11.89 | 376.56 / 25.95 | 395.58 / 37.46 | 254.41 / 1.09 |
| 0104 | 4.08 / 3.34 | 0 / 0 | 5.41 / 4.69 | 17.27 / 10.56 | 0 / 0 |
| 0108 | 16.20 / 4.67 | 164.93 / 6.19 | 183.78 / 13.21 | 205.83 / 29.82 | 74.66 / 0 |

The first 0101 and 0108 attempts previously reached 80 corrections.
They now reject after 31 and 18. The corresponding recovered solves
still take 31 / 120 and 17 / 96 Newton / Krylov iterations respectively.
The 0104 solve still uses 17 / 74 without recovery. CPU thermal events
and changes in cooling preclude an unthrottled timing claim.

On physical hardware, run `cargo test --release --locked --features hydrology --test plane -- --test-threads=1 --include-ignored`
from the worker crate and `python -m pytest platform/test_finite_volume.py -k directed`
from the repository root. Seven Rust plane tests and five Python tests
with four additional subtests passed.

## GTX 1050 kinematic routing and plan setup

The [four network trials](https://github.com/pdurney93/GroundwaterBenchmarks/tree/c910a95b2b6a61587f065328eab4d4ba2c884230/results/gpu28)
compare the same release worker with and without `DW_VK_SERIAL_WAVE=1`.
Leave the variable unset for production. For standalone rectangular
kinematic networks with at least 32 reaches, each connected component
advances in 256-reach tiles. The predictor doubles the distance along
unit edges, including interleaved tributaries. At every correction,
each lane reads the true upstream allocations. Only a contiguous prefix
with exact inlets can commit. The first mismatch receives the exact flow,
so progress also holds at a dry front or discontinuous hydraulic switch.
The original ordered equations still serve short networks, tables and
mixed lake or soil plans. The slope and transpose operators are unchanged.

Ten routing dispatches took 34.35 ms instead of 818.67 ms for the single
channel. Joining tributaries took 32.05 ms instead of 878.16 ms.
All saved Vulkan heads and hydraulic histories matched. Full timings
and thermal flags are separate from these instrumented dispatches.

On Linux the worker stores bounded, device-specific Vulkan pipeline cache
data in the user's cache directory. Set `DW_VK_PIPELINE_CACHE` to a private
directory or `0` to disable it. The cache contains no physical model data.
Driver identifiers and a checksum guard loading. A miss leaves compilation
in the measured setup. On the [100k cold and warm runs](https://github.com/pdurney93/GroundwaterBenchmarks/blob/e8e55bd65839f3f15bb411e2740103346dd5f4de/results/gpu28/cache-100k.json)
pipeline time fell from 318 to 31 ms with identical head histories and work.

## Compact trajectory transport experiment

On Linux, `DW_VK_TRAJECTORY=mapped` opts into an anonymous memory file
for the compact UZF trajectory reply. The worker writes only its inherited
descriptor after validating its name. If the descriptor is unavailable,
the worker lacks the capability or an earlier NumPy view still exists,
the ordinary framed pipe preserves that view and the original output.
The device computation stays in the Vulkan worker in both cases.
The client maps the trajectory read-only and keeps the restart seed as
independent bytes. `Session.take_transfers()` reports
`worker_trajectory_bytes` and its subset `worker_mapped_bytes`. These
counters measure worker traffic separately from GPU transfer bytes.

A locked release GTX 1050 run used the libc entry point on Python without
`os.memfd_create`. The endpoint test kept an old view through a second
solve and verified the file could be reused after its release. The suite
passed 49 tests and 14 subtests. Five-step jrel runs measured the following
seconds, including all requested outputs.

| Cells | Transport | Mapped / total bytes | Setup | Loop | Retrieval | Numerical | Prepared |
|---|---|---:|---:|---:|---:|---:|---:|
| 100k | pipe | 0 / 46201696 | 0.454 | 0.446 | 0.153 | 1.053 | 2.424 |
| 100k | mapped | 46201696 / 46201696 | 0.455 | 0.456 | 0.137 | 1.048 | 2.439 |
| 1M | pipe | 0 / 460401696 | 5.290 | 2.074 | 2.099 | 9.463 | 20.294 |
| 1M | mapped | 460401696 / 460401696 | 5.171 | 2.046 | 2.115 | 9.332 | 20.244 |

All four runs had CPU thermal events. There was no supervisory hold.
The file removed the pipe traffic but retained GPU readback and host
state reconstruction. The small, mixed retrieval changes leave the
pipe as the production default. The paired receipts and replay scripts
are in GroundwaterBenchmarks `results/gpu28`.
