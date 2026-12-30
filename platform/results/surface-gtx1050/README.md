# Full shallow water on GTX 1050

The direct worker uses adaptive MC limiting, Taylor midpoint prediction,
a shared contact-HLL flux, hydrostatic bed corrections, a donor budget
and split Manning and source updates. State and ledgers are FP64. The
default evaluates just the range-checked Manning power in FP32, matching
the FloodWarp factory. Set fp32_power=False for double precision throughout.
By default on rejection the solver recomputes the trial at 95% of the CFL limit.
A failed interval requires an explicit checkpoint restore. Checkpoints
retain the proposal, forcing, accepted state, maximum and cumulative depths.

## Repeated hydraulic evaluations

Capture the initial state once with `Surface.checkpoint()`. Before each
trial, restore that slot and rebind just the changed fields with
`set_manning`, `set_rainfall_rates`, `set_rainfall_spatial_multiplier`
or `set_exponential_infiltration`. This leaves the mesh, stage curves,
pipelines and command recordings in place. Rain and exponential soil
controls need those planes at construction. Changing knot times requires
a new plan. Alongside the accepted fields each device checkpoint now
copies one roughness plane, one multiplier plane and rate ordinates when
rainfall is present, and three planes when exponential losses are present.
All use FP64. The host retains no copy of evolving hydraulics for these
controls. See `platform/test_surface.py` for the fresh-plan comparison.

## Matched masked dam break

Use FloodWarp dev at 702f1b1e on PYTHONPATH, NVIDIA Warp 1.17 and the
locked release build described in the project README. Run the commands
sequentially on the same physical card. Use the path to the release
finite-volume worker as FINITE_VOLUME_BIN.

```sh
python platform/check_surface.py cuda /tmp/surface-cuda.npz
python platform/check_surface.py vulkan /tmp/surface-vk.npz
python platform/check_surface.py compare /tmp/surface-cuda.npz /tmp/surface-vk.npz
(cd platform && python -m unittest test_surface)
```

The 512 × 256 mesh has unequal uniform widths, a mask hole, spatially
varying bed, two stage boundaries, free outflow, wet and dry regions,
rain, infiltration and friction. Integrate 4 s from the same initial
state with CFL 0.4 and maximum step 0.5 s. Fetch h, hu, hv and peak depth.
The first run includes module loading and graph capture. Restore the
initial state before measuring the warm loop. Compare fields separately.
The internal volume balance gate stays enabled.

Initial release measurement on 30 December 2026, in seconds. Setup here
includes the initial checkpoint. The wall column includes the warm loop
and requested outputs, excluding restore and comparison.

|Implementation|Setup|Restore|Warm numerical|Volume gate|Outputs|Warm wall|
|---|---:|---:|---:|---:|---:|---:|
|FloodWarp factory, dense CUDA graph|0.0989|0.0082|0.2344|separate accounting|0.0019|0.2374|
|Shared Vulkan, 16 trials per batch|0.0923|0.0006|0.2471|0.00058|0.0458|0.2937|

Both took 42 accepted steps and one rejection. Maximum depth difference
was 2.69e-8 m and maximum momentum difference 3.40e-8 m²/s. Net balance
residuals were -2.91e-11 and -4.37e-11 m³ respectively. Vulkan committed
50,912,608 bytes before checkpointing. The initial run did not sample
process peak memory. The independent comparison was outside both timers.

## Scope

Use uniform or graded rectangular meshes, static masks and reflecting, free or
velocity-extrapolated stage faces. Update prescribed stages, rain and
finite-supply loss rates between calls. No automatic conversion of
FloodWarp project files, sparse tiles, structures
or implicit gravity is implied by this result. Face volumes, last unit-width discharge and
gross boundary exchanges are available from the accepted state.

## Profile and targeted optimization

The initial implementation at 69e6a16 spent 78 ms predicting traces,
70 ms on faces and 95 ms on the two source and commit passes in a
timestamped warm replay. Set DW_VK_PROFILE=1 for stage totals on stderr.
The updated kernels share reciprocal depths and use FloodWarp's short
interval expansion for the momentum integral. The common transfer
buffer now prefers host-cached coherent memory. On Linux the worker
also requests 1 MiB pipes when permitted.

On the same card and input the unprofiled release replay took 0.20335 s
numerical (0.20288 s GPU), 0.00048 s volume check, 0.00875 s for both
outputs and 0.21271 s warm wall. Device checkpoint restore took 0.00070 s.
The new shader cache was cold. Model preparation took 0.01847 s. The
initial setup with the revised shaders took 1.0523 s
including 0.9309 s pipeline creation and the initial checkpoint. Committed
bytes before checkpointing were 53,009,760. Reusing the CUDA control
above, 42 steps, one rejection and the maximum field errors were unchanged
at the reported precision. Net volume error was -1.46e-11 m³. Loading
and independently checking the two saved results took 0.126 s outside
the warm timers. These are single measurements on one workload.

## Resident channel storm sequence

Use Surface.from_floodwarp(solver.capture_state()) with an initial or accepted
native FloodWarp Hancock snapshot. It checks the numerical options
before binding. Further intervals and checkpoints use the Vulkan plan.
The absolute simulation clock, finite-support piecewise-linear rain,
per-cell multipliers, optional exponential infiltration history and
both stage series remain on device. Trial durations stop at every knot
before midpoint stage or split source sampling. Static and changing
stage levels apply to the velocity-extrapolated boundary law.

Add FloodWarp's repository root and src directory to PYTHONPATH.
The CUDA runs use the original validation/hancock_channel.py fixture and
in-place graph warmup. Vulkan binds the same fixture's initial arrays.
Run each job separately.

```sh
for mode in cuda tiles hybrid vulkan
do
    python platform/check_surface.py --channel "$mode" "/tmp/$mode.npz"
done
python platform/check_surface.py compare /tmp/hybrid.npz /tmp/vulkan.npz
```

GTX 1050, 256 × 128, 480 simulated seconds, four wet channel rows,
three storms and the original seven reporting times. Warm seconds
exclude compilation, graph capture, setup and checkpoint restoration.

|Mode|Numerical|Endpoint readback|Balance gate|Warm wall|
|---|---:|---:|---:|---:|
|Warp CUDA factory dense|0.4512|0.0031|separate accounting|0.4557|
|Warp CUDA tiles|0.3315|0.0016|separate accounting|0.3349|
|Warp CUDA hybrid|0.3057|0.0015|separate accounting|0.3087|
|Shared Vulkan before dry optimization|0.5339|0.0252|0.0020|0.5641|
|Shared Vulkan with exact dry shortcut|0.3377|0.0233|0.0021|0.3647|

CUDA fixture preparation including the initial snapshot took 75, 88
and 76 ms respectively. The initial CPU fixture for binding took 22 ms.
Vulkan setup with a driver cache hit and initial checkpoint took 80 ms.
All modes accepted 662 steps and rejected one. Maximum errors across
the seven fields were 4.61e-9 m for h and 1.76e-8 and 1.18e-9 m²/s
for hu and hv. Both budgets closed within 1.5e-11 m³. The saved field
comparison took 0.168 s separately. CUDA hybrid was fastest. The Vulkan
shortcut applies only at zero depth and leaves positive films and
stage-driven inundation active.

## Accepted flux and volume histories

The worker posts each internal face once and lets the live cell own each
exposed face. Use get_face_discharge() for the last accepted m²/s,
get_cumulative_face_volumes() for signed m³ and get_boundary_volumes()
for gross inflow and outflow by cell. A device checkpoint retains these
fields. test_masked_face_ownership_and_restore checks every live cell's
balance around holes and rebuilds the global net volume from face data.

The masked dam-break harness now includes an additional ledger retrieval
after the warm timer. Same GTX 1050 and 42 accepted steps plus one retry.
Timings in seconds follow. The setup includes the initial checkpoint.

|Mode|Preparation|Setup|Restore|Numerical|Volume gate|State and peak|Warm wall|Peak board MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Warp CUDA graph|0.0127|0.1362|0.0097|0.2371|separate|0.0026|0.2407|521|
|Shared Vulkan|0.0184|0.1267|0.0009|0.1935|0.0012|0.0071|0.2020|480|

Board totals were sampled every 50 ms with nvidia-smi starting at 409 MiB.
The peaks include the desktop and sampling may miss short spikes.
Vulkan ledger retrieval took 8.9 ms. The first CUDA ledger call included
706 ms of compilation, so there is no warm ledger comparison. Independent
output verification took 0.183 s. Maximum absolute differences were
1.60e-7 m³ for volume and 3.21e-8 m²/s for unit discharge. Total inflow
was 293.03939 versus 293.03938 m³ and outflow 713.21819 versus 713.21819 m³.

## Mid-storm CUDA to Vulkan restart

With the same FloodWarp checkout, put its root and src directory on
PYTHONPATH. Run the following with the release worker on a CUDA host.

```sh
(cd platform && FLOODWARP_CUDA_RESTART=1 python -m unittest test_surface -k floodwarp)
```

The native 48 × 16 channel uses dense CUDA graphs to 132 s, 185 accepted
steps into the first storm. Capture the solver and finish the CUDA
reference before starting Vulkan. After import, every accepted field,
maximum, unit discharge, rain, infiltration and volume ledger matched
the stored values exactly. Both advanced 19 s to 151 s in 27 steps
without a retry. Maximum errors were 5.97e-9 over h, hu and hv,
6.03e-9 m²/s for unit discharge and 6.10e-7 m³ for integrated face
volumes. Vulkan balance error was 1.82e-12 m³. The test also verifies
on-device restoration, invalid clocks, understated peaks and incorrect
initial volume. This is a restart check. There is no speed claim for
this small case. Only accepted physical histories transfer. Internal
CUDA graph and diagnostic histogram state stay with FloodWarp.

## Dry rows between storms

The shared solver bounds the rows with stored water or rain for each
trial. Include prescribed stage faces even if the domain is dry. Visit
one additional row for incoming water and both faces of that row. Donor
values also cover the adjacent row. Reset the CFL contribution for any
skipped group. Time-dependent rainfall triggers full coverage. Steady
rain in both outer eighths bypasses row detection as well. Source changes
and device restores carry that decision with the rates.

On the same GTX 1050, the channel with face ledgers took 0.3158 s
numerically, 0.0015 s for the gate and 0.0087 s for seven outputs.
Warm wall was 0.3269 s versus 0.3087 s for the fastest CUDA hybrid
control. The independent comparison took 0.1721 s. Same 662 steps,
one rejection and maximum h error of 4.61e-9 m. A wider reduction tree
with an early exit in the source kernel took 0.3402 s and was discarded.

The extra scan first raised the masked dam-break solve to 0.2232 s.
Bypassing it for widespread steady rain reduced that to 0.2071 s,
versus 0.1935 s before the change and 0.2371 s for dense CUDA. Restore
took 0.0011 s, the balance gate 0.0005 s and state retrieval 0.0097 s.
Warm wall was 0.2174 s. The extra ledger read and independent comparison
outside the warm timer took 0.0108 and 0.1982 s. Same 42 steps and one
rejection. Maximum integrated face volume difference stayed at 1.60e-7 m³.
The channel result preceded the static rain bypass, which that case never
activates. No memory or kernel compilation costs were remeasured.

## Graded rectangular cells

Pass one width per column and one height per row, or a scalar on either
axis. The shader scales each slope by the cell width divided by the distance
between centres. Both adjacent widths constrain the face CFL. Face volumes
use the transverse span. Rain, soil and storage use each cell's area.
The same shader supports scalar spacing without the width table. The
specialization flag stays fixed across graded grid sizes and storm histories.

Use the masked dam break above with the same 512 × 256 geometry and forcing.
Column widths increase linearly from 1 to 3 m and row heights decrease
from 2 to 1 m. Run each process separately with the locked release worker.

```sh
python platform/check_surface.py --graded cuda /tmp/graded-cuda.npz
python platform/check_surface.py --graded vulkan /tmp/graded-vk.npz
python platform/check_surface.py compare /tmp/graded-cuda.npz /tmp/graded-vk.npz
(cd platform && FLOODWARP_CUDA_RESTART=1 python -m unittest test_surface)
```

GTX 1050 with FloodWarp 702f1b1e dense CUDA graphs and mixed Manning
power on both paths. Setup includes the initial snapshot. The warm wall
interval includes the loop and state output. Compilation, restore, the
extra face ledger and independent comparison are outside that interval.

| Implementation | Prep s | Setup s | Restore s | Warm solve s | State output s | Warm wall s | Ledger s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warp CUDA | 0.0141 | 0.1364 | 0.0113 | 0.3910 | 0.0032 | 0.3958 | 0.0069 |
| Direct Vulkan | 0.0154 | 0.1187 | 0.0009 | 0.3541 | 0.0073 | 0.3620 | 0.0089 |

Vulkan setup includes 0.0268 s for cached pipelines and reports 58,271,072
device bytes before checkpointing. The Vulkan volume gate took 0.00049 s
within wall time and closed to 1.46e-10 m³. CUDA accounting closed to
4.37e-11 m³. The independent check took 0.204 s. Both accepted 73 steps
and rejected one trial. Maximum differences were 2.10e-8 m in depth,
2.90e-8 m²/s in momentum and 2.67e-7 m³ in integrated face volumes.
The tests check cellwise volume changes and a separate graded CUDA
checkpoint continued on Vulkan.

## Directional CFL and geometric proposals on the graded dam break

Use the same graded input and output schedule as above. Each axis reduces
its maximum wave speed divided by local width over cells and faces. The
timestep limit is CFL divided by the sum of these two maxima. Geometric
damping changes only the next proposal. Every trial must still pass
the midpoint limit before contributing to the water budget.

```sh
python platform/check_surface.py --graded --directional --geometric cuda /tmp/m-cuda.npz
python platform/check_surface.py --graded --directional --geometric vulkan /tmp/m-vulkan.npz
python platform/check_surface.py compare /tmp/m-cuda.npz /tmp/m-vulkan.npz
```

| Implementation | Prep s | Setup s | Restore s | Warm solve s | State output s | Warm wall s | Ledger s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warp CUDA | 0.0101 | 0.1017 | 0.0080 | 0.3403 | 0.0019 | 0.3432 | 0.0173 |
| Direct Vulkan | 0.0135 | 0.1002 | 0.0011 | 0.3154 | 0.0212 | 0.3376 | 0.0249 |

These sequential GTX 1050 runs used adaptive slopes. Both accepted 62
steps, rejected four proposals and closed the volume budget to 5.83e-11 m³.
Maximum differences were 2.12e-8 m in depth, 2.99e-8 m²/s in momentum
and 2.66e-7 m³ in integrated face volumes. Independent comparison took
0.136 s. Vulkan used 58,283,376 device bytes before checkpointing.
Its production volume check took 0.00064 s within warm wall time.
The solve advantage largely disappeared during state retrieval.

Use `--limiter mc` or `--limiter minmod` on both run commands to request
fixed slopes. The CUDA checkpoint tests above cover each limiter and
both timestep policies. These choices alter the numerical trajectory,
so import follows the saved configuration and retains the factory defaults
for snapshots without explicit timestep options.

### Combined state output

The current harness uses `Surface.get_state_and_peak()` for the same two
Vulkan outputs in one transfer. The individual getters remain available.
The combined state is a strided NumPy view, so consumers needing a packed
array should budget for a copy. Neither output aliases the running model.

Rechecking the Vulkan output against the saved CUDA case above gave
identical errors and work counts. All saved Vulkan arrays were unchanged.
Preparation took 0.0129 s, setup 0.1044 s and restore 0.00091 s. The warm
solve took 0.3294 s, production balance 0.00052 s, output 0.00356 s and
warm wall 0.3336 s. Extra ledger retrieval took 0.00635 s and independent
comparison 0.152 s. Individual output timings vary with host load.

To isolate the change, read the same 512 by 256 lake at rest (depth
0.1 m, widths 1 and 2 m) after 0.05 s on one worker. Alternate the two
getters from 4bf96c0 with the combined call. After one warm-up pair the
median of seven reads was 4.09 ms for the old pair and 3.19 ms combined.

## Installed public API and sparse north-flowing channels

Use the direct wheel at this revision alongside FloodWarp dev with the
Vulkan factory and automatic tile selection. Invoke each run in a separate
process from outside both source checkouts. Use a physical FP64 device.
All times below are seconds on the same GTX 1050 with Python 3.14.11 and
NVIDIA Warp 1.17. The earlier 702f1b1e comparison above predates this API.

```sh
python "$GPU_EXECUTION/platform/check_surface.py" --north hybrid cuda cuda.npz
python "$GPU_EXECUTION/platform/check_surface.py" --north auto vulkan vk.npz
python "$GPU_EXECUTION/platform/check_surface.py" compare cuda.npz vk.npz
```

Two independent north-flowing channels cross every row of a 768 by 384
grid with 10 m cells. The initial depth is 0.45 m in each four-cell
channel, with free drainage and a fixed 0.5 m upstream stage. Warm up
for one second and restore the initial state. Advance 90 s and retrieve
depth, momentum, maximum depth and integrated volumes on both face sets.

| Mode | Model | Worker setup | Numerical | State and volumes | Warm wall | Process | Peak board MiB | Peak RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA hybrid | 0.216 | included in model | 0.1921 | 0.0095 | 0.2029 | 3.63 | 694 | 429228 |
| Vulkan auto (tiles) | 0.176 | 0.126 | 0.1168 | 0.0228 | 0.1419 | 3.49 | 574 | 365748 |

The model timer includes runtime initialization and input setters.
The Vulkan worker reports 0.026 s for cached pipelines within setup.
The numerical timers exclude compilation. Warm wall includes the 0.0011 s
CUDA graph recapture or 0.00097 s Vulkan inventory check. Output includes
host transfers. Process time includes imports, warmup, restore and writing
NPZ. Board use is device-wide at 100 ms intervals including display load.
Peak temperatures were 78 and 79 °C. Independent comparison took 0.278 s.

Both paths accepted 126 steps and rejected one proposal. Water balance
residuals were below 5e-10 m³. Maximum differences were 3.52e-9 m in
depth and peak, 1.33e-8 m²/s in momentum and 7.44e-6 m³ in face volumes.

Separate development profiles with DW_VK_PROFILE=1 measured 0.406 s
dense, 0.262 s with 32 by 8 tiles, and 0.129 s with the retained 8 by
32 tiles. Prediction and face work dropped from 270 to 67 ms combined.
The retained tile and dense outputs were identical in this case. The
earlier CUDA tile and hybrid trials took 0.330 and 0.185 s respectively.
Development profiles had other host work active. Use the installed pair
for comparison. This is a synthetic scaling case, separate from the
east-flowing storm channel and catchment simulations.

## Sparse observation transfers

Use `plan.gauges([("depth", [0, 5]), ("volume_x", [6])])` on the same
resident plan after an accepted interval. Indices are zero-based and
south-first within each field. The example returns three FP64 values
(24 bytes). Rust coalesces adjacent sources into Vulkan buffer copy
regions and fences once per 4096 output values. No reconstruction or
raster download is needed. The release test compares mixed cell, face
and ledger gauges against whole fields on a partially tiled grid,
including repeated indices and a 4160-element request.

### Accepted-step replay regression

On a GTX 1050 (driver 580.196.07), the locked release worker passed the
surface suite with FLOODWARP_CUDA_RESTART=1, including graded and storm-channel
CUDA restart tests. Run from platform with the FloodWarp checkout and its src
directory on PYTHONPATH and FINITE_VOLUME_BIN set to the release worker.

```sh
FLOODWARP_CUDA_RESTART=1 python -m unittest test_surface
```

The 320 s case covers a rejected proposal, a rainfall knot and more than
4,096 accepted steps. Recorded and prescribed runs have identical depth
and duration histograms. A separate tiled test checks clock, knot and CFL
failures followed by device restore and return to adaptive stepping.

## Uniform gravity and packed pressure sweeps

The [release corridor receipt](pressure-corridor.json) uses FloodWarp dev
870abe3a, Warp 1.17.0 and the same GTX 1050 for all runs. A 512 × 256
raster with 2 m cells has a wet 31-row channel between high banks. The
initial depth is 1.2 m plus a 15 mm cosine displacement. The run spans
20 s with a 2 s cap, CFL acceptance, default roughness precision and
one final read of conserved fields and cumulative face volumes.
Run from this checkout with the FloodWarp checkout and its src directory
on PYTHONPATH and the release worker selected. Use writable RAM paths
for the output prefixes. Run each command separately.

```sh
python platform/check_gravity.py corridor local vulkan:0 /dev/shm/vk-local
python platform/check_gravity.py corridor explicit vulkan:0 /dev/shm/vk-explicit
python platform/check_gravity.py corridor local cuda:0 /dev/shm/cu-local
python platform/check_gravity.py corridor global cuda:0 /dev/shm/cu-global
python platform/check_gravity.py corridor explicit cuda:0 /dev/shm/cu-explicit
```

| Solver | Hydraulic ms | Steps | Rejected | Simulated s / wall s |
|---|---:|---:|---:|---:|
| CUDA explicit dense | 394.61 | 182 | 1 | 50.7 |
| Vulkan explicit | 165.00 | 182 | 1 | 121.2 |
| CUDA global gravity | 138.21 | 19 | 1 | 144.7 |
| CUDA local enabled | 110.19 | 19 | 1 | 181.5 |
| Vulkan local before packing | 104.34 | 19 | 1 | 191.7 |
| Vulkan local with packing | 66.47 | 19 | 1 | 300.9 |

No explicit subcycling was needed inside the pressure steps. The solver
visited 15,872 polynomial row slots per solve, with 590 sweeps in total.
The assembled matrix retains all cells for true residual checks.
Packing preserved the uncompressed result exactly. The maximum conserved
state difference from CUDA local was 1.31e-11 and the Vulkan water ledger
closed to 1.46e-11 m³. The changed explicit timestep sequence and
formulation gave a maximum state difference of 0.00115 from projection.

With DW_VK_PROFILE=1 in separate runs, sweep time fell from 61.54 to
14.82 ms, while assembly including diagonal refresh rose from 4.51 to
4.94 ms. The preconditioner is the current inverse diagonal. No coarse
hierarchy or stale coefficients are carried between steps. Profiled
dispatch totals include instrumentation and are separate from the
unprofiled hydraulic clock. The receipt records construction, device
preparation, CUDA capture, verification, readback and application wall
time. The reproduction script also retrieves peak depth at output.
The worker allocation is a plan size. Whole-process peak device memory
and separate CUDA transfer times were not measured for these runs.
This case does not qualify the separate leaf-grid floodplain model.

## Which schedule won on matched controls?

The [measurements](hancock-selection.json) distinguish output retrieval,
loop times, worker allocation, phase timings, residuals and differences.
All rows use the same physical GTX 1050 on release builds, FP64 state and
the standard FP32 Manning power. CUDA graphs were enabled. Each cell
below gives numerical loop milliseconds for the complete stated interval.
A dash means this comparison was not run.

| Control | Simulated s | Vulkan explicit | CUDA explicit | Vulkan local gravity | CUDA local gravity |
|---|---:|---:|---:|---:|---:|
| 256 × 128 smooth basin | 64 | 783.9 | 864.1 | 164.6 | 142.4 |
| 128 × 5 weak wet dam | 20 | 17.1 | 20.5 | 52.9 | 28.9 |
| Curved rain basin and exponential losses | 240 | — | — | 259.9 | 275.4 |
| East–west channel | 20 | 165.0 | 394.6 | 66.5 | 110.2 |
| North–south channel | 40 | 147.8 | 304.5 | 149.2 | 591.2 |

The east–west explicit comparison uses dense execution. The north–south
explicit comparison uses Vulkan tiles and the faster CUDA hybrid schedule
(CUDA tiles took 351.5 ms). In that case 41 of 103 accepted steps used
pressure, with 14 rejections. All 364 accepted explicit steps together
took about as long as the Vulkan switching run. Tiling the hydraulic work
reduced Vulkan gravity from 365.0 to 157.1 ms. Using that queue for the
screen gave 149.2 ms with identical state and face volumes. In separate
timestamp runs, screening fell from 47.6 to 4.0 ms. The first trial
covers all tiles and pressure residuals always cover the full grid.

The weak dam selected local subcycling six times. Use explicit execution
for this small transient. The smooth basin used 59 pressure steps or
590 explicit steps. Relative to the same spatial grid with an explicit
0.025 s cap, RMS final depth differences were 0.0284 mm with projection
and 0.00373 mm with adaptive explicit steps. A 0.5 s pressure cap took
375.7 ms and retained 0.0284 mm RMS difference. The explicit 0.05 s cap
gave 0.00114 mm RMS difference. This test isolates temporal sensitivity
at fixed resolution. It does not bound spatial error.

On four physical cores (affinity 0–3) the resident Rust worker took
488.7 ms in automatic compact mode or 2,128.4 ms dense on the east–west
channel. Projection took 188.7 ms and 356 PCG iterations, with maximum
state difference 1.8e-9 from Vulkan. The CPU explicit measurements use
the implementation introduced at b8e0209. CPU pressure uses 3dd1b6a.
Measurements use FloodWarp 870abe3a through d865f08a, direct gravity
introduced at 0213bd67, packing at f7c6cc36 and the tile changes in this
revision. The records span development increments. They are single
runs on a thermally variable laptop. Do not rank small timing differences.

To reproduce, substitute `north`, `basin`, `weak` or `rain` in the
commands above. For the north case use `--execution tiles` on Vulkan,
`--execution hybrid` for CUDA explicit and `--execution dense` for CUDA
gravity. The north fixture uses 15 wet columns out of 512. For basin
refinement use `validation.warp_default.raster(**basin(256, 128,
device="vulkan:0"), explicit_maximum_dt=cap, implicit_gravity=gravity)`
for one 64 s interval. For the four-core run use
`CpuSurface.from_floodwarp(model.capture_state(), threads=4)` with
the CPU native initial state from `corridor` in check_gravity.py.

## Native explicit trajectory adjoint

Use FloodWarp's `examples.orton_bradley.spatial_adjoint.check_gradient`
with the original 5 m release directory, a 30 s spin-up and a 0.36 s
observation window. Set DW_VK_PROFILE=1 to reproduce per-dispatch
timestamps. This window has two fixed accepted steps. On the GTX 1050,
the six directional evaluations at each reconstructed contact in
63e7d4f93ddf0888f43705f5288b700d089eee01 took 114.41 ms. Accumulating
the analytical transpose of both selected signal speeds, transverse
contact and physical fluxes together took 46.46 ms. The complete VJP
including checkpoint restoration, recomputation and readout went from
0.370 to 0.340 s. Both weighted products were -1.29147715418e-6.
Short timings on this laptop are sensitive to temperature. Full phase
receipts are in FloodWarp's examples/orton_bradley/spatial_gtx1050.json.

The worker in this measurement held up to 16 water and infiltration snapshots.
The current worker separates 16-step commands from the 64 MiB history
budget. The default ceiling of 4,096 input states can be increased with
`DW_VK_SURFACE_TAPE_STEPS` within that budget. The 1123 by 843 raster
fits two steps at once. Recomputing the forward stages, including the
full checkpoint prefix when short of slots, dominates long histories.
The Orton Bradley measurement above covers dense explicit Hancock.
Dense pressure and local-interface trajectories now have native actions
too. See ARCHITECTURE.md for the projection and band derivative contracts.

### Diagonal pressure reduction on a refined mesh

[Timestamp profile](diagonal-profile.json) from the first four seconds
of FloodWarp's crest window. Use the 20 s CUDA hydrograph output,
`--pressure-window crest --methods diagonal --subcycle-predictor face`,
a restored one-second warmup and `DW_VK_PROFILE=1`. Both release runs
used the same 26,516 rows, 11 solves, 59 PCG iterations and two worker
synchronisations. Maximum differences were zero for h, hu and hv.

Combining the unscaled residual and Jacobi products reduced standalone
reductions from 4.61 to 2.29 ms. Jacobi now runs in assembly and vector
update. Matrix actions took 3.49 then 5.10 ms. Total pressure stages
fell from 14.88 to 12.45 ms and the worker from 120.44 to 117.04 ms.
These individual timestamps are noisy. Across four unprofiled crest
and recession trials worker times summed to 1.012 then 0.802 s.
Do not extrapolate to multilevel PCG. A separate trial fusing the
initial smoother into multilevel restriction showed mixed results and
was left out. Source, reconstruction, face and update kernels dominate
the profiled hydraulic interval.

### Refined river reverse sweep

On the 304,552-leaf baseflow case at four simulated seconds with 12,400
observations, keeping the last nine states (64 MiB history budget)
eliminated ten prefix steps. Worker reverse time went from 269 to 237 ms,
including reading the gradient planes. Public reverse time went from 284
to 265 ms. Worker memory at the end of reverse increased from 485 to 522 MB.
The larger history displaced the three extra checked states used by the
first build. The dot-product difference was 3.11e-15 or less in both runs.

Run `benchmarks.rust_local_actions.measure("vulkan:0")` from FloodWarp
dev with the prepared six-week case. The detailed device and control
timings are in FloodWarp's `benchmarks/leaf_adjoint_gtx1050.json`.
The production-duration cost of a reverse history cannot be inferred
from eight accepted steps.

### Refined-grid friction and cell limit reuse

[GTX 1050 paired profiles](leaf-source-profile.json) after the diagonal
reduction above. FP64 on 304,552 leaves. Crest and recession use the
face predictor and diagonal pressure preconditioner. Channel uses the
hydraulic switch and stays compact. Measurements are milliseconds.

| Window | Worker before / after | Source + update before / after | Subcycle cell limits + backup before / after |
|---|---:|---:|---:|
| Crest 4 s | 124.90 / 97.47 | 48.00 / 31.04 | 4.50 / 0.99 |
| Channel 40 s | 104.31 / 80.18 | 34.38 / 17.69 | — |
| Recession 4 s | 141.41 / 96.40 | 40.19 / 24.82 | 5.11 / 1.11 |

The release worker reduces the FP64 cube root to a bounded mantissa,
uses a rational initial estimate and applies one Halley correction.
The optional single-precision Manning power is unchanged. At zero
source and sink the two consecutive friction factors at fixed depth
compose into a single update. The source derivatives still differentiate
the two exchanges to retain the response to a perturbation at zero.
The subcycle snapshot computes the first fast-cell CFL bound. Later
trials read the bound left by the last accepted update. Retrying keeps
the bound. Outer rollback restores state and computes a fresh bound.

Both workers made the same step and retry decisions, including four
rejected short steps at crest and one in recession. PCG took 59 and 64
iterations respectively. The largest depth difference was below 1.2e-15 m
and water residuals stayed below 4.3e-9 m³. Frequencies varied, particularly
in recession. Unchanged kernel times varied too. Use these profiles to
locate costs. They do not isolate individual speedups or replace the
unprofiled comparisons. Set `DW_VK_PROFILE=1` for per-kernel timings
on fixed-clock signed-grid replay, tangent and transpose passes as well.

The same receipt includes the unprofiled two-window comparison in
`matched`. At crest the Vulkan worker loop went from 212 to 199 ms.
With full state exchange the two calls took 319 and 312 ms respectively,
against 235 ms on CUDA. In recession the worker went from 144 to 216 ms
and wall time from 276 to 384 ms against 207 ms on CUDA. The second
four-second window alone took 143 ms in the new worker. Isolating that
window with the saved CUDA state gave 79.35 and 65.78 ms on the old
worker, 70.74 and 59.59 ms on the new one. All four runs used 58 iterations
and matched CUDA within 4e-15 across h, hu and hv. The isolated window
did not reproduce the slowdown. Its cause remains unresolved. Retain the
lower kernel cost without claiming a faster application on this laptop.

The [retained pressure reverse](leaf-gradient-selection.json) now downloads
2,452,832 bytes for Manning and the necessary normal-depth boundary
chain rule on 304,552 leaves. Returning all controls costs 17,071,328 bytes.
Both replies give exactly the same physical Manning pullback. Median bulk
download took 1.24 versus 6.30 ms. Median public reverse time was 82.87
versus 115.25 ms. Five alternating calls with varying clocks establish
the transfer reduction more precisely than the runtime effect.

### Compact single-rate pressure on refined leaves

[Matched hydraulic windows](leaf-compact-pressure.json) with one-level
diagonal PCG on the 304,552-leaf river. All public times in ms include
the requested advance and synchronisation. Native calls also pay for
restoring 17.05 MB of host state after warmup and reading back the result.
CUDA holds its state on the device. Separate native loop times exclude
these costs. All three use the original FV2 equations and FP64 controls.

| Window | Accepted / native retries | PCG iterations | Vulkan loop dense / compact | Vulkan public dense / compact | Warp CUDA public | Rust four threads public dense / compact |
|---|---:|---:|---:|---:|---:|---:|
| Channel 5 s | 3 / 1 | 39 | 27.3 / 13.9 | 76.1 / 59.3 | 52.9 | 208 / 98 |
| Crest 2 s | 6 / 5 | 27 | 221.6 / 189.4 | 286.4 / 250.1 | 219.4 | 719 / 708 |
| Recession 2 s | 4 / 2 | 31 | 95.7 / 99.5 | 142.6 / 168.5 | 136.1 | 418 / 488 |

Channel work fell from 1,218,208 to 56,720 cell visits on Vulkan.
At crest and recession both schedules processed identical numbers
of cells. Clock variation and host contention limit interpretation
of small time differences. Prefer compact execution on narrow channels
and dense on widespread water. Maximum absolute difference against
CUDA across depth and both momenta was 3.11e-15. Water residuals stayed
below 2.8e-9 m³. Maximum pressure residual ratio was 0.977.

### Retained rollback and dry traces

[Paired reverse and rollback timings](leaf-reverse-restore.json) on
the 304,552-leaf pressure case. The two reverse kernels for faces and
reconstruction took 25.64 ms together before and 16.01 ms after skipping
inactive traces. Total profiled reverse dispatch fell from 69.87 to
58.74 ms. Public reverse calls took 77.37 and 66.45 ms. The mixed
directional product was -0.6720103069218634 with 5.46e-14 or smaller
absolute transpose error in both builds. The GTX clock varied.

The first five-second advance following warmup undo sent 40 bytes
instead of 17,054,952. The measured call including retrieval fell
from 63.68 to 40.35 ms. The undo call itself is outside that timing.
Subsequent intervals already used 40 bytes. All four outputs matched
the original worker exactly.

A four-neighbour pressure product with cached weights was also tested
on the first 20 s of baseflow. Its product time fell from 8.59 to
7.01 ms. The unchanged explicit control varied from 44.06 to 38.07 ms
and the full projected kernel sum from 52.05 to 43.47 ms. Relative to
that control the change in the projected loop was only about 3%.
Keep the general graph product. The measurement does not justify a
second layout, extra indexing storage and special handling of split faces.

### Signed river checkpoint reuse

[Matched trial and transpose](leaf-forward-checkpoints.json) on the
304,552-leaf river. Take 32 accepted steps, measure 768 sites at every
step, retain nine inputs on the 64 MiB tape and allow four checkpoint
slots including the initial state. Values are means of two calls in ms.

| Scheme | Record before / after | Reverse before / after | Sum before / after |
|---|---:|---:|---:|
| Explicit | 226 / 216 | 653 / 561 | 879 / 777 |
| Diagonal pressure | 249 / 271 | 791 / 680 | 1,040 / 951 |

Saving two device checkpoints during the trial reduced the additional
steps from 41 to 23 for both methods. Reverse pressure iterations fell
from 630 to 522. Pressure action allocations stayed at 582.51 MB and
explicit at 545.51 MB. Predictions and all 304,552 Manning gradients
matched exactly. The pressure recording cost increased, but the combined
cost decreased. Time per call varied with temperature and clock speed.

### Aligned river cells on the GTX 1050

[Paired results](leaf-aligned.json) use FloodWarp's 304,552-cell
`benchmarks/floodplain_switching.py` with the diagonal pressure solver,
face predictor and two 4 s windows per phase. The initial states come
from the CUDA hydrograph. Both Vulkan releases gave identical state
hashes after every interval. Times in ms exclude model setup and warmup.

| Window | Worker before / after | Interval wall before / after | Warp CUDA wall | Pressure iterations | Substeps / retries |
|---|---:|---:|---:|---:|---:|
| Crest | 169 / 179 | 276 / 247 | 235 | 118 | 22 / 5 |
| Recession | 125 / 119 | 193 / 197 | 207 | 122 | 16 / 2 |

With timestamps enabled on the first 4 s alone, predictor time fell
from 27.0 to 18.6 ms at crest and 16.7 to 12.6 ms in recession. On the
40 s initial channel interval with automatic selection it fell from
24.3 to 11.6 ms. These are individual runs with variable clocks. The
unprofiled crest loop and the recession wall cost both rose. Treat the
kernel timings as evidence of reduced reconstruction work only.

The worker spends 16 bytes per cell to look up the four neighbours on
aligned interiors. It still checks dry neighbours and compression each
step. Other cells use the signed incidence list including all split
faces. Only exactly zero tangential offsets skip the second slope read.

### Signed fixed-clock observation table

[Matched 32-step experiment](leaf-observation-table.json), same
hydraulic and checkpoint settings as the signed river test above.
The original adaptive record still gathers by output time. On fixed
trials the host uploads the requested addresses once and reads 393,216
bytes of results in one block. Checkpoint saves can still divide a batch.

| Method | Forward ms before / after | Download ms | Hydraulic submissions | Reverse ms |
|---|---:|---:|---:|---:|
| Explicit | 207.9 / 188.5 | 25.35 / 0.42 | 32 / 11 | 531.4 / 541.8 |
| Single-rate diagonal pressure | 247.9 / 232.2 | 25.14 / 0.84 | 64 / 64 | 666.1 / 670.0 |

Two public calls per configuration, with waiting for cooling excluded.
Every prediction and every Manning gradient entry matched exactly.
Each transpose needed 23 more steps. Pressure required 522 iterations
during reverse in both versions. The pressure submissions still include
the convergence check between projection and hydraulic correction.
The slight increases in reverse wall time are included above.

### Sharing the hydraulic update with its derivative

[Two release workers](leaf-action-update.json) on the same 304,552
leaves and accepted clocks. The state between flux exchange and
the last source half-step now comes directly from the primal update.
The tangent also commits the outgoing state. Reverse keeps the
positivity, finite-value, pressure and CFL checks but reads the next
input from its history, so it only needs the final validation reduction.

| 32-step public call in ms | Forward before / after | Reverse before / after | Combined before / after |
|---|---:|---:|---:|
| Explicit | 188.5 / 191.6 | 541.8 / 498.0 | 730.3 / 689.6 |
| Diagonal pressure | 232.2 / 224.2 | 670.0 / 594.9 | 902.2 / 819.1 |

These means include the 23 extra forward steps in reverse. The 522
pressure iterations there did not change. Every prediction and all
304,552 Manning gradients matched on both methods. The explicit
recording cost increased slightly.

For the separate four-step pressure test, update and commit kernel
time fell from 16.05 to 11.24 ms in reverse and 24.72 to 17.47 ms
in tangent. Total kernel time went from 60.22 to 60.76 ms and 61.86
to 63.59 ms respectively, with different clock speeds. The absolute
transpose error was 5.46e-14 or smaller. Only the longer public test
showed a material total improvement.
