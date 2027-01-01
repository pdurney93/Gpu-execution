# Production execution architecture

## Contract

The production implementation is [finite-volume](native/rust/vulkan-solver/README.md).
Its independent Cargo workspace uses ash and validated SPIR-V. The root
Cargo workspace supports [optional general Warp import](platform/architecture.md).
The architectures do not exchange device pointers. No compiler or CPU
fallback is selected by the direct client.

1. DarcyWarp dev builds Cartesian or layered operators. MF6 workspaces
   and prepared .dw files use the same stress translator, source ledger,
   output and checkpoint loop. Its solvers/shared_diffusion.py maps
   active, prescribed and free rows, harmonic faces, package rates,
   storage, yield, reach records and sensitivities. Unknowns are packed
   in x-fastest order. Separate gross rates preserve cancellation.
2. [The Python client](platform/python/gpu_execution/finite_volume.py)
   streams a bounded DWVK frame per compatible schedule. It passes
   contiguous array views directly to the worker without a temporary
   file or a second full archive in memory. File inputs remain available
   for replay. A rejected rebind drains the frame before accepting more
   requests. The Rust equivalent
   is Grid::encode_with in src/diffusion.rs. Both use the decoder in
   src/model.rs and src/schedule.rs. The native session owns one device,
   graph, buffers and pipelines. Rebind validates all addresses, layouts,
   signed adjacency and aliases. Changed topology needs a fresh plan.
3. src/lib.rs and src/engine.rs execute packed V-cycle preconditioning,
   two-pass modified Gram-Schmidt FGMRES with distinct V and Z, true
   residual checks, damping and backtracking. Preserve the full FP64
   path. Ordered subgroup reductions are capability-selected with a
   shared-memory alternative. Retain physical and local gates. A small
   global residual cannot certify a weak or disconnected component.
4. The application uses point smoothing for the measured static case,
   vertical lines on multilayer storage or mobility plans, and restart
   8 for chains or 24 otherwise unless explicitly selected. A single wet
   steady drain plane at its switches can use directed continuation and
   a compensated retry. Explicit head pairs preserve the low field and
   drain classification. Unsupported controls fail explicitly.
5. Session.run restores the physical initial field once per schedule.
   A transient step consumes the previous accepted endpoint. A steady
   step drops storage coupling. DarcyWarp dev 0b6f0c2 sizes MF6 schedules
   from expanded plane and stream bytes within 128 MiB. Once the plan
   reports a device memory budget, it also bounds batches by remaining
   headroom and the storage buffer range. Topology and barrier changes
   still split schedules. On the GTX 1050, all 302 output fields in the
   mixed steady/transient fixture matched an 11-batch replay exactly.
   Session.trajectory retrieves the packed history and requested derivative
   planes in one response. Production device mode reads physical_accepted
   and failed_local_rows from the final physical reduction. Additional
   audits are scheduled on request or for an uncertified endpoint.
   Audits and checkpoint publication remain chronological. Device work can finish ahead of published output.
6. For shared log-K, half resistance determines the harmonic face
   derivative. src/sensitivity.rs runs chronological tangents and reverse
   storage coupling. Weights are inverse standard deviations in half the
   weighted squared error. Rolling mode skips tangent and individual
   source gradients. Session.differentiate changes seeds on an accepted
   trajectory. Rebind and solve again for changed physical parameters.
   Use the qualified 1e-12 derivative target for sensitive applications.
   The attempted 1e-13 target stagnated. Never relax true residual checks.

## Capability and integration status

| Capability | Public path and qualification |
|---|---|
| Static confined and layered NPF | DarcyWarp create_solver with dim=3 and device="vulkan:0". The confined dim=2 API binds transmissivity to a unit-thickness layer. The 2D unconfined Picard driver reuses a direct FGMRES plan for frozen transmissivity and storage. The nonlinear update and period balance still run on the host. |
| Storage, yield, convertible, wetting and drying | Native scheduled mobility and DarcyWarp solve_transient_npf. Test active dry transitions separately for new package combinations. |
| Prescribed, forcing, GHB, DRN, RIV, reducing WEL, EVT | Repeated exchanges retain entry order. Scheduled GHB or confined storage can restrain a component without CHD. Each period must qualify. Steady river-only components require a positive lower bound on total inflow below all river beds. A single connected confined component without prescribed heads uses the mean current restraint on device. |
| Groundwater forward settings | Session accepts client-supplied head, flow, steady and transient linear targets and work limits with or without streams, including directed drains. An opt-in precision stall rejection allows a client to restart a steady drain plane with compensated heads. IMS and derivative plans have separate controls. |
| MF6 histories and restart | Raw and prepared input, chronological HDS, checkpoint and audit. Tested Freyberg, interrupted four-step resume, regional 1503 and compensated 1504. Routed forward plans support two-term GHB heads and a previous storage remainder in the hydrology build. The stage shader reads the initial low field in free DIS order. |
| Vertical pass-through | State 3 skips excluded layers in vertical line solves. Horizontal coarsening stops if one aggregate would acquire multiple neighbours on either vertical face. |
| Streams | Rectangular and tabulated active and prescribed stages in chains or acyclic networks with scheduled splits and diversions. Multiple reaches can share a free cell. Results retain package order. Prescribed and active stages support supply-limited evaporation. Kinematic storage carries both endpoint discharges on device. Detached reaches use zero bed exchange. Inactive receivers skip allocation. Tabulated geometry uses a dedicated pipeline variant. Standalone rectangular kinematic networks of at least 32 reaches use parallel tiles with exact inlet checks. The settings receipt reports parallel_wave. |
| Coupled forward controls | Session accepts routed_flow for groundwater with surface exchange. The same recorded FGMRES and V-cycle serve routed and prescribed stages. Point smoothing updates diagonal restraints after each physical evaluation. Verified on the first Sagehen steady step. |
| MF6 UZF | DWVK000M transfers live seed and terminal prefixes, retains trial planes on device and exports every step’s fluxes. Beyond 4096 soils, a recorded device scan gathers terminal prefixes into a retired trial plane before bulk download. Equal-length prefixes up to eight four-value rows can use a lossless column reply. The worker retains the original seed for transactional rebinding. DWVK000L accepts rectangular resident seeds. DWVK000K retains full intermediate histories for independent audits. Both evaluate ordered soil chains, kinematic waves, unsaturated and groundwater ET, seepage, local and downstream Jacobian actions and ordered boundary and soil mover supplies on the GPU. Tested with rectangular SFR, LAK and changing rights. Mixed kinematic storage carries the previous accepted inlet and outlet. Transfer rates are held fixed in the Krylov action and recomputed for every nonlinear trial. Reports maximum absolute groundwater residual. No soil adjoint. |
| MF6 LAK | DWVK000J runs horizontal and vertical contacts with transient storage, tables and a shared matrix-free stage response. GTX 1050 checks cover lak-p01, lak-p02, ordered transfers between rectangular stream chains and lakes, internal outlets, rebind, two aquifers and rejected lake closure. Period rebinds verify contact order and row destinations against the installed lists for lakes, streams and soils before changing the device state. Reports maximum absolute groundwater residual. No lake adjoint. |
| Calibration | DarcyWarp solve and solve_transient_npf with npf_vulkan_calibration, then differentiate_vulkan. Harmonic shared log-K, source tangents and reverse gradients. Native NPFLinearization uses Session.solve_linearized for matrix-free physical actions on a step or a complete trajectory. The host maps physical fields, including stream controls and observations. The GPU propagates storage coupling and routed derivatives for rectangular and tabulated networks, including both Courant regimes and the prior inlet and outlet flows. Checkpointed actions use device-local copies across compatible rebinds. For non-routed linearized models up to two million sites and 64 MiB, Session compares all non-face inputs against an immutable copy. A conductivity update sends just the three positive faces. Plan::try_rebind_faces rebuilds both orientations and the row scale, including the vertical-line reference weights. Changed link connectivity requires full component validation. Dry endpoints use restricted directions in DarcyWarp. Steady directed drain planes support native tangent and transpose actions on the unshifted physical operator, including paired heads. The directed layout requires a full coefficient rebind. Reject ambiguous active-set switches. |
| Stationary solute | DarcyWarp TransportSolver selects the direct FP64 SSPRK2 or implicit plan on vulkan:0. Supports MUSCL and upwind, prescribed flows, full sparse dispersion stencils, donor limiting, source accounts, snapshots and point observations. |
| Transient solute | TransientTransportSolver uses the same FP64 kernels on wet SSPRK2 steps. For a common positive water-volume ratio on a fully wet normal stencil, Transport.proportional retains the original dispersion coefficients and offsets. SSPRK2 scales each face at evaluation. Backward Euler uses tr_scale before assembly so every Krylov action reads that same endpoint. Otherwise bind both stages with Transport.stage. Retain accepted mass and concentration, copy both on device for interval rollback. DarcyWarp aligns both stages with the resident stencil, growing the plan only when new columns require it. |
| Implicit solute | Backward Euler with upwind uses Transport.endpoint, tr_assemble and the FP64 scalar matrix action in vector.comp. Right Jacobi shares the flow KrylovGraph, true residual and recorded correction. Upload a fixed stencil once or a single endpoint per trial. Store inventory in isolated dry cells. DarcyWarp selects this step at wet/dry events, including under SSPRK2, and handles timestep rejection. |
| Heat | Native HeatSolver and DarcyHeat bind an orthogonal face stencil through gpu_execution.transport.Heat. heat.glsl assembles a signed temperature increment, phase storage, thermal dispersion, harmonic conduction, upwind or implicit limited advection, prescribed flux and temperature, and gross supply and withdrawal. The scalar Krylov graph solves the increment. Check the heat budget in watts before accepting. Save and restore temperature and water on device. |
| FloodWarp | Use Surface in surface.rs and surface.comp for full SWE on uniform and graded rectangular grids. The graded pipeline reads an immutable FP64 axis table for slope increments, CFL, fluxes and volume accounting. Surface.from_floodwarp imports initial and in-progress Hancock states including adaptive, MC and minmod limiting, directional CFL and geometric or continuously damped timestep controls. The same shader specializes these choices at plan construction. Only directional CFL allocates two per-block signal maxima. Use Surface.run(record_clock=True) to obtain the exact start time and duration of each accepted trial. A 4096-step device ring is drained in blocks, with no rejected proposals in the history. Manning, fixed-knot rainfall rates, spatial multipliers and existing exponential infiltration fields can be rebound on a live plan. Device checkpoints restore these controls with the accepted fields. The worker checks water inventory before resuming and preserves the proposal, clock, peak, rain, infiltration, face and gross boundary histories. See the [matched cases and limitations](platform/results/surface-gtx1050/README.md). The local-inertia oracle covers different equations. |

## Evidence and reproduction

See [the original release receipts](platform/results/finite-volume-gtx1050/README.md)
for the 0.494 s primary, 0.0687 s dry history, 0.704 s Freyberg and
0.421 s transient line warm medians. The 59.43 s and 122.98 s regional
values are single cold runs. The [application measurements](platform/results/darcy-consolidation/README.md)
give settings and separate cold stage timings. Use the direct installation
instructions in README.md. For a change to the worker protocol, run
platform/test_finite_volume.py with FINITE_VOLUME_BIN set to the physical
release worker. Run DarcyWarp tests/test_shared_diffusion.py in its FP64
environment. The complete release test command is
`bash platform/check-finite-volume.sh device`. The old regional identity
driver requires external historical data. New application checks use dev's
own translation and independent reference.

### FloodWarp dispatch

FloodWarp dev calls the direct worker through create_overland_solver,
create_model and RunConfig with device="vulkan:0". The Python model owns
input validation and durable checkpoint identity. The direct worker
owns every hydraulic update. Return timestep bins and the next proposal
for native restart. Collect cumulative discharge and gross water ledgers
only on request. Warp transport stage receipts and hydraulic derivatives
are still separate capabilities.

Use dense row bounds for broad storms and narrow horizontal bands. For
sparse columns the source pass marks 8 by 32 tiles and the four edges
where positive depth or rain can reach another tile. Include prescribed
stages even on initially dry land. sw_queue emits tile IDs and two Vulkan
indirect dispatch counts. Predict, flux, donor and commit consume them
without a host decision. The first trial covers all tiles. Retain old
work until an accepted clearing pass resets stale face discharges.
Rejected trials never advance volumes or cumulative water ledgers.

On a uniform grid the direct worker supports velocity or discharge
extrapolation and characteristic stage faces. The latter takes the outgoing
invariant from the interior, clips to a sonic outlet and rejects inflow
that needs additional prescribed momentum. Explicit steps also support
constant free-face reconstruction and low-Froude HLL. Nondefault laws
use the high bits of the limiter word so older workers fail closed.
The tangent and transpose share the boundary Jacobian in `stageTrace`
and the normal pressure correction gradient in `surface_linear.glsl`.

### Uniform Hancock gravity projection

FloodWarp owns the selection criteria in `hancock_pressure.py` and
`hancock_local.py`. The direct implementation in `surface_gravity.glsl`
and `surface_band.glsl` uses the same FP64 Hancock reconstruction, source,
donor and accepted commit shaders as explicit execution. The worker modes
`--surface-gravity` and `--surface-local` require square cells, adaptive
limiting and the legacy CFL policy. Their `-tiles` variants also use the
indirect work list for screening, prediction, faces and correction. The prepared response
identifies both options. Older workers must reject these commands.

The screen compares the attainable gravity-wave gain to four, with a
Froude veto. The local option permits a five-cell halo around a small
exposed region, with a wet-neighbour guard and a capacity of one quarter
of active cells. The GPU packs the band, advances ten Hancock substeps
against the exterior and averages both sides of each interface flux.
The interior and band share one donor budget and one acceptance decision.
Band scratch aliases inactive pressure vectors only between screening and
assembly. Keep the horizontal dilation plane separate from packed records.

East and north weights define the symmetric positive definite operator
I + L. The inverse diagonal, right hand side and first Jacobi iterate
share a pass. A bounded Chebyshev recurrence uses 14, 32 or 40 iterations
according to the diagonal bound. During assembly the GPU collects
16-row segments touching a pressure link. When less than half the rows
are covered, polynomial sweeps visit only these segments. Identity rows
are solved exactly during assembly. The full residual is still tested.
See the [corridor measurements](platform/results/surface-gtx1050/pressure-corridor.json).
Small or stiff cases can use a single
workgroup diagonal PCG solve with at most 200 iterations. The solver
starts from zero and tests the true squared residual against
`1.01 * max(1e-24 * cells, 1e-18 * dot(b,b))`. Failure halves the trial
limit. Only accepted trials update water, momentum, peaks and ledgers.
Fixed-clock trials enforce the same limits. They can change hydraulic
branches under perturbation and do not provide hydraulic derivatives.

Linearized raster plans advertise `surface_direction_ranges` and
`surface_bed_control`. A new tangent clears the device derivative
planes and uploads just the provided fields, merging consecutive spans.
An empty direction clears previous tangents and reverse seeds. Older
workers retain their full direction protocol. A linearized checkpoint
also saves the bed (eight additional bytes per cell). Replacing bed
elevations leaves depth, momentum, domain and prescribed stage unchanged.
Ordinary forward plans keep their original checkpoint size.

For several sparse observation times, use `Surface.reverse_steps` with
`observations` in increasing endpoint order (one through the number of
accepted steps). Each item pairs a step with the ordinary seed rows.
The adapter coalesces duplicate gauges at a given time. The worker
validates sorted offsets and injects each weight immediately before
reversing that step, including across checkpoint cuts. It reuses the
clock buffer after the short forward reconstruction. At most 4,063
coalesced entries fit a request. FloodWarp partitions longer series
and uses the single-time path for large individual outputs. Both paths
enforce CFL and clock checks during reconstruction. Only public replay
downloads timestep histograms.

The raster worker fuses tape writes into accepted commits. Its last
contiguous series from a live checkpoint can supply the last reverse
block even if the accepted interval crosses several 4,096-step clock
transfers. The host keeps exact clock pairs from the earliest relevant
live checkpoint. The maximum length of one reverse request is 2²⁴ steps.
No past hydraulic fields are needed on the host.
The key includes the checkpoint slot and exact sequence of start times
and accepted durations. A release, control rebind or intervening replay
invalidates reuse. Restore breaks recording continuity. Derivatives still
recompute each hydraulic trial with its original clock and convergence
checks. A failed step never writes the tape.

A recorded reverse command handles at most 16 states. The circular
history has a separate 64 MiB budget. By default it holds at least one
and up to 4,096 states of depth, momenta and cumulative infiltration.
For long histories on small meshes, a larger step limit can use the
remaining budget. Both adaptive and fixed forwards rotate through the
same device slots. Reconstruction uses the same bounded clock transfers
and checks the entire accepted prefix before reusing a suffix.
Saving another checkpoint marks a cut on this clock. It preserves states
on either side that still fit. Each cut must match the original live
slot and the exact accepted clock segment. Reverse commands visit
consecutive windows from last to first, applying observation weights at
the local step and mapping the input state back to its circular slot.
Set `DW_VK_SURFACE_TAPE_STEPS` to limit the retained count, or
`DW_VK_SURFACE_TAPE_MIB` before creating a worker to choose a different
budget. The allocation per stored step is 32 bytes per raster cell,
including masked cells. Read the actual count in `surface_tape_steps`.
For longer trajectories both native workers use the binomial checkpoint
split in `native/rust/surface-cpu/src/linear/binomial.rs`. Vulkan splits
at tape block boundaries and iterates the prefix so recursion is bounded
by the number of scratch checkpoints.

### Differentiating an accepted pressure solve

`Surface.pressure_jvp(rhs=..., east=..., north=...)` and
`Surface.pressure_vjp(delta)` use the resident matrix after a projected
final timestep. They differentiate the converged solve at fixed topology
and clock. For A u = b, solve A du = db − dA u. For a cotangent z solve
A w = z, return w for b, and return −(w_i − w_j)(u_i − u_j) for each
positive link. Absent links are fixed. These are operator actions for the
assembled pressure system. For dense trajectories, `--surface-linear-gravity`
additionally differentiates the hydraulic assembly, sources, correction
and momentum transport. The global screen and trial kernels are shared
between ordinary execution and reverse recomputation. The converged
pressure equation supplies the tangent and transpose solves in
`shaders/surface_projected.glsl`. Conditioning on the recorded clock and
executed branches excludes derivatives of the switching decisions.
For a dense uniform local plan, `--surface-linear-local` also runs
`shaders/surface_band_actions.glsl`. Record the ten pre-update states
and actual slope choices for the active substeps of a single macro
interval. Its derivative reconstructs traces at the short clock.
Interior pressure gets the directional derivative of the averaged
interface discharge. The transpose distributes the cotangent of the
mean flux and bed force to all ten substeps. Accumulate frozen exterior
trace and stencil contributions before the ordinary macro pullback.
Slot, state, limiter and scratch storage together occupy
`8 * (n + 76 * floor(active/4))` additional bytes independent of history.
Allocate this only for a local linearized plan. Signed refined grids
remain forward-only on Vulkan.

Both actions reuse forward pressure dispatches and a relative true
residual test. Each command buffer is recorded on first use. Face scratch
holds directions and the original RHS, with the primal increment in the
inactive mask plane. Restore both originals before returning. The worker
returns derivative planes and the residual fraction only. A diagnostic
`pressure_system()` read retrieves five planes for independent checks.
An explicit endpoint, a control replacement or a checkpoint restore
invalidates the graph. Recompute the projected step before taking more
derivatives. Graphs are scratch, never part of an accepted checkpoint.

### Transfer accounting

Session.take_transfers() consumes the staged upload and download byte counts
and wall times on completed worker replies. It requires no extra submission.
The counters include host copies and fenced queue waits. The per-step
download_bytes in the solve report covers the much smaller inline scalar
reports. Keep those bytes and worker pipe writes separate. DarcyWarp
records bulk transfers at the requesting step and publishes them for
individual native adjoint actions. Older workers omit these counters.

## Retired routes

| Archive tag | Commit | Reason |
|---|---|---|
| archive/standalone-gpu-platform | b46a93c | Starting point and physical benchmark receipts |
| archive/cubecl-static | 1527845 | Superseded static example, frozen FGMRES driver and Cartesian translator. Similar throughput on static cases did not justify maintaining a second groundwater solver. |
| archive/legacy-applications | 5b04ed0 | Old dw-core, dw-gpu, dw-cli, dw-coupling and Vulkan probe. The direct context already descends from the probe. DarcyWarp owns CPU flow. Independent soil, sparse transport and local-inertia checks survive under native/reference. |

The commit IDs remain reachable from main. Archive tags were created
locally and verified by git bundle. Remote tag publication and deletion
of the old heads still require Git credentials. The two feature/rust
heads are ancestors of main. The agent-push-cheap and agent-push-eff-host
patches were included through earlier squash merges. Confirm tips before
retirement. Preserve JSON receipts and original numerical data.

The 954 ms debug importer run was a compatibility check. The portable
compiler retains general kernels and transactional replay. It never
selects an application solver. The static high-contrast experiment and
the four-step dry vertical-line experiment have different equations.
Avoid using either to predict the other.

### Accepted-step replay in FloodWarp

Surface.run(record_clock=True) returns FP64 start and duration pairs for accepted steps.
Surface.replay_steps(schedule) reuses the existing clock allocation in blocks of
up to 4,096 pairs. Each block uses the same 16-trial device commands and physical
balance gate as adaptive execution. Only the proposal is replaced. The midpoint
CFL, forcing knots and exact device clock remain mandatory. Invalid schedules
cannot silently shorten a step. Restore the device checkpoint after a failed block.
The last accepted CFL proposal, duration histogram, gross ledger and cumulative
face volumes survive replay. An older worker reports no surface_replay_steps
capacity and must be upgraded before sending binary clock data.

Lincoln-Environmental/floodwarp dev uses these blocks to reevaluate hydraulic
observations with changed controls from the initial checkpoint. Forward perturbations
can read gauges directly. To differentiate a perturbation, checkpoint the new
initial state and use `Surface.replay_steps(schedule, retain=True)` on a
linearized plan advertising `surface_record_replay`. This writes accepted states
to the same bounded tape as the adaptive forward. A VJP can reuse them only for
the matching checkpoint and clock. Ordinary replay and tangent calls do not
publish a new tape. Never reuse intermediate checkpoints from different controls.
The timestep schedule is fixed. Reconstruction, limiters and pressure decisions
are evaluated at the replacement state and differentiated on that branch.

Surface.set_stage_levels accepts signed elevations at existing knots on
either axis. The worker advertises surface_stage_controls. Device slots
include the mutable elevations and exclude immutable time grids. With a
different grid the caller must prepare a new plan. Static face stages and
time series are distinct controls. The series takes precedence on its axis.

Surface.set_initial_state updates depth and both momentum components at
time zero. It uses the same compensated storage integral as preparation,
including graded cell areas, and resets the peak to the new depth. Restore
an initial slot before each trial. The worker checks the accepted device
clock and rejects attempts to change an evolved state. The ordinary
forward path incurs no extra device transfers.

For a direct surface plan, call `take_transfers()` after preparation,
each control trial and each requested output. It reads and resets host
counters from the normal replies. Staged copies include forcing, clocks,
statistics and gauge samples. Bytes exclude inline progress and device
checkpoints. Transfer times include fences and overlap the enclosing
call times. An older worker returns an empty mapping. A current worker
with no intervening transfers returns zero counters.

### Installed software Vulkan integration

On Linux with both wheels installed, run `bash platform/check-lavapipe.sh`
from the source tree. The test selects Mesa explicitly using
`DW_VK_PCI=lavapipe` and the Lavapipe ICD alone. This selector requires a
CPU-type Vulkan adapter named llvmpipe. Normal discovery still requires a
physical GPU. The test verifies the bundled direct executable and compares
accepted Hancock states and face transfers with native FloodWarp CPU.
It exercises unsaturated supply, stage knots, changing controls, rollback,
prescribed clocks and sparse gauges. Use the physical receipts for timing.
Both workflows record the tested peer SHA and local SHA in their job summary.

### Signed hydraulic faces

FloodWarp's local grids supply integer-tick geometry, side coverage, skew
and ordered subface lengths to `gpu_execution.leaf.LeafSurface`. The direct
release worker's `--surface-leaf` session retains the graph, fields, signed
volume ledger and rollback buffers. `src/leaf.rs` records batches on the
same Vulkan engine as raster hydrology. `shaders/leaf.comp` gathers each
subface with opposite signs on the adjacent cells. It shares source,
drag and contact flux arithmetic in `surface_physics.glsl` with the raster
solver. No mesh resampling is involved.

Compact execution seeds every positive film, moving cell, rainfall source,
stage and prescribed inflow. Count both stencil rings for scheduling.
The guarded trial updates seeds and first-ring cells whose bed rise
from a seed is at most 1.1 times its depth. Other stencil cells have
zero state, zero source, zero slopes and unit donor factors. If any
reconstructed face sends mass across the cut, cancel the trial on the
device before modifying the clock or ledger. Retry with both rings.
Water reaching the outer ring then invalidates the lists before the
next proposal. Lists are
also refreshed on forcing changes and after 128 steps. Dense dispatch is
used above half coverage. Only accepted trials modify accumulated volumes.
A failed interval restores the incoming state and previous volume ledger.
Run the installed FloodWarp split-interface and wet-front tests with
`FLOODWARP_VULKAN=1` on Lavapipe or physical Vulkan.

Local pressure uses the same signed graph. The model supplies the immutable
LeafCycle row maps, signed subface IDs, aggregates and transpose transfers.
`src/leaf_pressure.rs` validates dimensions and packs the maps.
`shaders/leaf_pressure.glsl` builds the changing link weights and applies
the symmetric area-plus-weighted-incidence operator. Smooth subcritical
subfaces use projected water and momentum. Steep jumps and wet fronts
keep contact HLL. Diagonal or symmetric V-cycle PCG runs in groups of
nine iterations, with indirect dispatch disabled on convergence. A pending
solve continues before another hydraulic proposal. The limit remains 200.
The final squared volume residual must be finite and at most 1.01 times
the larger of 1e-18 times squared load and 1e-24 times the row count
times the square of min(1, minimum selected area). Failure aborts the
interval. Set DW_VK_PROFILE=1 for per-kernel timestamp totals per batch.

For two-rate grids, `leaf_subcycle.rs` records the outer and inner passes.
Slow neighbours retain their predicted midpoint and a remaining donor
budget. The fast side integrates the mass flux, both momentum components
and both bed corrections. A failed outer signal restores fast states and
totals before retry. Face volumes enter the interval ledger only after
the last accepted substep. The single-step transport receipt still takes
one common hydraulic step.

With automatic switching enabled, evaluate the same two-ring footprint
as FloodWarp at a common time. Enter projected flow above 1/8 coverage
and stay there until coverage falls to 1/10 or below. Check for recession
every 32 common steps, bypass polling for domain-wide rain, and reconsider
compact lists at the moving front or after 128 steps. Only a count and
the schedule decision cross the device boundary during review. Manual
pressure, subcycling and sparse explicit modes remain selectable.

For refined grids the default inner proposal comes from the cell rates.
The optional `subcycle_predictor="face"` uses 95% of the previous accepted
reconstructed face bound when that bound is stricter. A clipped endpoint
does not become the predictor. The bound lives in device scratch for one
interval, is restored on outer rollback and is discarded at output. Both
modes check every trial against all reconstructed signals and the coarse
interface limit. The predictor can change temporal error.

For an opt-in measured Vulkan survey, use `switch_policy="measured"`
with `auto_switch=True`. Both resident workers compile the scheduling
logic from `native/rust/surface-cpu/src/leaf/policy.rs`. This module
contains only timing and method selection. Vulkan continues to execute
every hydraulic step on the selected adapter. The default policy
remains `"hydraulic"`.

On a wide footprint the GPU measures two accepted common steps of each
available method. Try packed two-rate and explicit subcycling if a mask
exists, then single-rate packed pressure and explicit steps (compact below
50% footprint, otherwise dense). Charge the elapsed time from list
construction to acceptance including switches, pressure work, rejected
trials and synchronisation. Decisions use elapsed time per simulated
second. Hold the incumbent unless a challenger is at least 12% cheaper.
Reconsider after 192 steps, a sustained 50% increase in unit cost or an
occupancy change. Short intervals may end before the survey is complete.
Each call starts a new survey. Timings influence the executed trajectory.
Use fixed hydraulic methods when a reproducible schedule is required.
Inspect `method_samples` for the accepted durations and measured costs.
The interval ledger and checkpoint transaction span all candidates.

Leaf plans keep owned copies of the last source and boundary inputs.
Value checks cover in-place writes as well as the public setters. New
direct workers advertise `control_planes` and accept independent FP64
rain, sink and exterior boundary updates. Steady input needs no rebind
or worker synchronisation. A manual full replacement invalidates the
comparison cache. Older workers continue to accept complete bindings.

#### Routed infiltration on uniform terrain

`routed_contact_infiltration=True` recovers unmet constant infiltration
after conservative routing. For half-step duration h, sink r and first
uptake U, the second rate is r + max(0, r − U/h). The water available
after routing still caps the uptake. This option is inactive in cells
with exponential losses. The tangent and reverse kernels include the
dependence on U. Zero rates at user rainfall knots still delimit steps
and permit resident rebinds and checkpoint restoration.

#### Signed-grid observation windows

`LeafSurface.advance_gauges` sends the output intervals and packed
plane offsets once. `Leaf::windows` reuses the accepted step loop and
`Engine::gather` to sample depth, both momenta, four accounting totals
and signed face volume. The first window clears the face ledger, and
subsequent windows retain it while restarting the same CFL and automatic
mode checks as a normal output. The complete host mirror is returned
only at the last endpoint. One device checkpoint protects all windows
against a late failure. The wire contract bounds both the window count
(65,536) and total sampled values (8,388,608) per call. FloodWarp owns
the forcing changes and absolute time conversion.

#### Hydraulic links in structured Hancock

FloodWarp supplies validated openings, pump records, curves, enabled flags
and initial ledgers. The Rust CPU and direct Vulkan workers share the
surface header extension (bit 7). The Vulkan worker validates the records
and builds signed endpoint adjacency in descending sill order once in
`surface_links.rs`. Setup returns `surface_links` and `surface_pumps`.

`surface_links.glsl` saves endpoint peaks before commit. After the second
source half-step four kernels evaluate requested discharges, limit outgoing
and incoming volumes, post each accepted transfer once and update state and
peaks once per endpoint. `surface_pumps.glsl` takes a common intake snapshot
and applies fixed, head-dependent and screw pump controls after the passive
transfers. External pump export enters the water balance independently.
Rejected trials skip all transfers. Checkpoints retain both ledgers and
pump controls. These pipelines are absent for models without structures.
Pump derivatives are unsupported.

Within the single-workgroup pressure PCG kernel, neighbour direction reads
require coherent buffer access as well as a buffer memory barrier and
workgroup rendezvous. Leaving out the qualifier produced stale directions
and spurious 200-iteration failures on Pascal despite passing on Lavapipe.

Linearized dense plans add twelve continuous opening controls and signed
last-step volume and discharge observations. `surface_link_actions.glsl`
uses the same energy losses, submergence, capacity and binding donor
prefix as the primal. Each incidence stores its own contribution. Endpoint
gathers avoid floating atomics. Reverse steps recompute the post-source
state at endpoints only, then apply the transfer transpose before the
ordinary hydraulic and pressure pullbacks. Additional device storage
scales with links and endpoints, independently of the number of steps.
The bounded tape remains unchanged. Checkpoints include geometry, order,
last accepted volumes and logs. `opening_controls` replaces continuous
fields, including any required ordering change. Types, cells and check
valves stay fixed. The action conditions on the current signed ordering
and all executed branches. It excludes the derivative of switching.

### Hydraulic elevation gauges

A worker advertising `surface_bed_gauges` accepts sparse bed samples after
the existing cell, face and opening planes. Their values belong to the
current device state. This matters for terrain trials and checkpoint
restoration. FloodWarp uses two aligned sets of addresses for water level,
so depth and bed travel in the same call. The tangent uses the same pair
and the reverse seed table coalesces repeated addresses. A fixed offset
for the initial terrain is appropriate only when elevations stay fixed.

### Signed-grid pressure and timing surveys

In the one-level pressure plan, assembly and vector update form the
Jacobi vector and reduce both rᵀr and rᵀz in one pass. The first
controls convergence and the second determines PCG coefficients.
The true-residual acceptance pass remains independent. Prolongation
scratch holds partial sums only when there are no coarse levels.
Multilevel plans keep the original V-cycle and Krylov schedule.

A measured switching survey belongs to the full advance, including
every sparse observation interval. Both native workers retain the
samples across those intervals. A new request starts a fresh survey.
Timing history is not a hydraulic checkpoint variable.

Workers advertising `leaf_fast_cap` accept `fast-cap seconds` on a
subcycled plan. The channel timestep takes the minimum of the
hydraulic proposal (including the face predictor or retry), this cap
and the remaining outer interval. The outer proposal and conservative
interface ledger are unchanged. This limits only the fast steps.
Small caps can take every inner step below the projection threshold.

### Signed-grid derivative plans

The direct wheel uses `gpu_execution.leaf.LeafSurface.from_floodwarp`
with `action_capacity=(step_limit, sample_count)`. The CPU and Vulkan
workers use the same observation codes, absolute continuous controls
and plane batching in `platform/python/gpu_execution/leaf.py`.
Preparation is opt-in. Ordinary signed-grid plans allocate no derivative
workspace and compile no derivative pipelines at runtime.

`src/leaf/actions.rs` records one single-rate trajectory, including
the accepted dt after all retries. Each observation group ends an adaptive
window. The root snapshot includes h, hu, hv, cumulative source and
boundary accounting, terrain, friction, rates and external values.
Every action restores it before applying absolute trial planes. A
fixed replay enforces cell and face CFL and the primal positivity
guard. A failed trial cannot become the next trial's starting state.
Eight-step and single-step commands reuse the nonlinear source, slope,
Riemann, donor and update passes. Reverse recomputation uses the same
binomial split rule as the Rust CPU worker with bounded GPU checkpoints
of h, hu and hv. Cumulative observation seeds pass through unchanged.

When the worker advertises `leaf_selected_gradients`, the optional
third word of `leaf-vjp` is an eight-bit output mask in plane order
(h, hu, hv, bed, Manning, rainfall, infiltration, external boundary).
The worker combines adjacent requested planes for download. An omitted
mask requests the original complete reply. The final reverse dispatch
checks finiteness of every gradient plane before commit, including
omitted controls. FloodWarp must include the external boundary pullback
when mapping Manning coefficients at normal-depth boundaries.

`shaders/leaf_actions.glsl` differentiates both split exchanges,
quarter-interval drag, skew corrections, slope caps and the signed
update. `leaf_face_actions.glsl` differentiates hydrostatic cuts,
inlet discharge, stage and normal-depth ratings, face limiting and
volume. `surface_partials.glsl` holds the contact flux and source
partials shared with rectangular Hancock. Each face writes two
disjoint reverse records. A cell collects all signed incidences,
including split subfaces, and uses the opposite incidence's weight to
transpose reconstruction. No floating point atomics or global Jacobian
are required.

For a packed pressure graph the direct worker also prepares
`shaders/leaf_projected.glsl`. With signed incidence B and positive
cell areas, the accepted system is A x = b for
A = diag(area) + Bᵀ diag(weight) B. Projected faces and ordinary
Riemann faces both contribute to b. The tangent solves
A dx = db − Bᵀ diag(dweight) B x. The transpose reuses A and returns
the load and weight contributions to the predictor, including the
coarse/fine offsets. Both actions preserve the accepted correction
and reuse the primal inverse diagonal or complete V-cycle. There is
no derivative through the number of Krylov iterations. The worker
checks the recomputed residual for every solve and continues PCG
in nine-iteration blocks without repeating hydraulic updates. Projected
steps use separate submissions for the primal solve, derivative solve
and hydraulic finish. Solve counts include primal recomputation.
Multirate signed meshes and method selection remain forward only.
A fixed trial may change the projected face set. Each derivative
holds the trial's branch choices and accepted clock fixed.

Signed-grid plans use the structured worker's history limits
`DW_VK_SURFACE_TAPE_MIB` (64 by default) and
`DW_VK_SURFACE_TAPE_STEPS` (4096 by default). The ring stores three
FP64 planes per entry and always has room for one state. The clock
uses a separate eight bytes per permitted step. An adaptive recording,
successful fixed trial or tangent sweep fills the ring. Reuse on the
next transpose requires an exact match of all bound control planes.
A failed action or partial overwrite invalidates the remembered tail.
Only the missing prefix is replayed. Binomial checkpoint splits use
units of complete history blocks. A sorted table maps accepted step
numbers to sparse observations. On fixed forward and tangent sweeps
the device stores the requested entries after each commit. The host
reads the contiguous results once. On reverse sweeps the same space
holds the combined seeds for each unique address. Recomputing a
missing prefix never overwrites those seeds. Explicit commands
handle up to eight steps per submission across observation times.
Projected commands preserve their pressure checks at each solve.
The budget of optional checkpoint slots is independent
of the ring size. The hydraulic batch counter excludes resets, sparse
readback and control transfers.

The standalone source archive includes the Rust CPU tree because
the native workers share pure scheduling code. The direct workflow
builds the two finite-volume feature configurations and the direct
wheel from the exported tree. The portable wheel still embeds only
the five compiler and runtime crates.

### Compact signed pressure

With fixed single-rate gravity, `sparse=True` on the public local solver
uses the same device lists and escape test as explicit FV2. Immutable
pressure rows keep their own dispatch sizes. The list rebuild clears
obsolete fluxes and pressure weights outside the active region. Both
traces must be wet for projection. An excluded dry cell can therefore
receive water only across a face checked by the ordinary escape guard.
Continuation blocks retain the original list, coefficients and trial
while PCG finishes. They do not rebuild lists or commit provisional flux.
The dense hydraulic dispatch remains available when the two-ring footprint
covers half the grid. See [matched windows](platform/results/surface-gtx1050/leaf-compact-pressure.json).

### Signed rollback and reverse traffic

Every advance already saves water, cumulative totals and the signed
face ledger in a single transaction slot. Keep that slot live after
success for a possible downstream rejection. An undo consumes it. The
next advance or a replacement state releases it before reuse. Host
backups still protect the public clock and arrays. State edits after
undo must trigger a rebind. The negotiated `state-fields` request
sends conservative and budget arrays directly without joining them.

In the signed transpose, skip a dry trace only when both midpoint
depths are exactly zero and the hydraulic law is interior, wall or free.
The producer and gather apply the same predicate. Positive films,
stages, inlets and rating boundaries still run. Limiter pullbacks only
read slope seeds between wet neighbours. Preserve source and loss
derivatives even for otherwise isolated cells.

For a signed single-rate calibration trial, workers advertising
`leaf_forward_roots` take a checkpoint budget on `leaf-replay`. After
reserving the circular tape for the final steps, save the rightmost
cuts of the existing binomial replay tree on the forward pass. Each
cut stores only the three conservative state planes. During reverse,
consume the tail first, then walk the cuts backwards, releasing each
finished slot to earlier intervals. The trajectory fixes geometry,
boundary kinds and the accepted clock. The old cuts require exactly
the same complete replacement fields and budget. A new trial, tangent
or failed action discards them. See the [32-step measurements](platform/results/surface-gtx1050/leaf-forward-checkpoints.json).
