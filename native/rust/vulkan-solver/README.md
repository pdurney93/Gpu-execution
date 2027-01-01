# Direct Vulkan finite volumes

This independent Cargo workspace provides a Rust library and a thin file
driver. Its only Rust dependency is ash. It shares neither compiler state
nor buffers with the Warp importer or CubeCL. DarcyWarp selects this path on Vulkan. The checked compiler has its own
transactional guarantees.

## Build and test

Use a recent stable Rust with slice::as_chunks, glslangValidator and
spirv-val. Run these commands here. Omit the feature for ordinary diffusion.
The second test command requires a Vulkan 1.2 adapter with shaderFloat64,
robustBufferAccess, six storage bindings and 256 threads per workgroup.

```sh
cargo test --locked --release
cargo test --locked --release --features hydrology -- --include-ignored --test-threads=1
cargo build --locked --release --features hydrology
```

## From Rust

Add a path dependency on package `finite-volume`. The library is
`gpu_execution_fvm`. A stationary three-site bar with a unit source
and two equal conductances has temperature 0.5 at its centre.

```rust
use gpu_execution_fvm::{Grid, Period, Result};

fn main() -> Result<()> {
    let grid = Grid {
        shape: [3, 1, 1],
        state: &[2, 1, 2],
        initial: &[0.; 3],
        faces: [&[1., 1., 0.], &[0.; 3], &[0.; 3]],
        mobility: None,
    };
    let steps = [Period {
        prescribed: &[0., 0.],
        source: &[1.],
        ..Default::default()
    }];
    let mut plan = grid.plan(&steps, 24, false, "")?;
    let report = plan.run()?;
    assert!((plan.field(0)?[0] - 0.5).abs() < 1e-10);
    println!("{:?}", report);
    Ok(())
}
```

Use positive face conductances and zero missing faces. Free and prescribed
arrays use their own increasing x-fastest order. The scheduled problem
balances diffusion, capacity times the increment divided by dt, linear
transfer and local one-sided or limited exchanges against net inflow.
An explicit steady period breaks storage coupling. A transient period
uses the last accepted field, or the initial field at step zero. Supply
gross rates separately when a net inflow hides cancellation. Tests in
`tests/api.rs` include switching and independent endpoint calculations.

## Execution contract

The plan owns buffers, recorded commands, descriptors and pipelines.
A run restores the original field, executes all periods, then any requested
tangent and reverse sweeps. Endpoints remain on the device until requested.
A failed solve invalidates exports. Use rebind for compatible changes.
The slice constructor stages a temporary host payload. Prefer Plan::load
for very large files. Independent physical qualification remains the
calling application's responsibility.

Static inputs require a prescribed neighbour in every positive-face
component. Scheduled components without one must have a positive linear
transfer or confined transient storage in each period. Convertible
capacity and switching exchanges cannot certify that restraint. A steady
step cannot borrow a previous storage anchor. The optional hydrology feature adds
upstream saturation, integrated storage and yield, the directed plane
extension and routed chain exchanges. The latter two have separate
grounding checks and are accessible with Grid::plan_with. It does not implement
a general package translator. It cannot guarantee convergence on arbitrary
nonlinear inputs or provide the production sparse recovery stack.

Two ordered modified Gram-Schmidt passes, separate V and Z, true
residual checks, backtracking, physical gates and device Galerkin assembly
are retained. The strict default is FP64. The automatic reduction chooses
the ordered subgroup path only with suitable capabilities and otherwise
uses shared memory. The optional tree order and reduced Z precision
change arithmetic. Vertical segmented lines require multiple layers.

## Existing files and Python callers

```sh
target/release/finite-volume INPUT OUTPUT 24 2 auto
```

The driver emits settings then JSON lines for a cold run and two warm
runs, and saves the last result. Set DW_VK_PCI to select a device.
DW_VK_LINES=1 selects vertical lines. Pass the executable with --binary
to the independent Python audit drivers linked in [ORIGIN.md](ORIGIN.md).
No Python, CUDA or Warp runtime participates in the numerical loop.

Plan::from_bytes and Plan::load share the validated little-endian decoder.
The default supports static DWVK0001, scheduled 2 and 3, derivative 4
and scheduled derivative 8 and 9. The hydrology feature adds 5, 6, 7,
A and B. All formats preserve original free-row order on output.
Plan::write_results also emits the low term when enabled, routed
exchanges and derivative planes in the source format. See the pinned
[format and numerical guide](https://github.com/pdurney93/DarcyWarp/blob/b057a7c39c8f848f413b7e23cb7627b64393756e/vulkan/README.md).

## Repeated fits and sensitivities

Grid::calibration accepts a static log diffusivity direction, three
positive half-resistance planes and one Observation per period. Use
harmonic faces without barriers. Each face derivative with respect to
its own log diffusivity is c²r. The prescribed side is held fixed.
A steady step disconnects the derivative history. Exact switches can
make the local derivative undefined and fail the sweep.

StepReport::loss holds one half the sum of squared errors after weighting
by inverse sigma at this endpoint. Sum across time. Request
Plan::endpoint_derivatives for a tangent and source gradient per endpoint,
or Plan::log_gradient for the static gradient accumulated by the GPU.
DW_VK_GRADIENT_ONLY=1 keeps one rolling adjoint and the static gradient
and omits endpoint derivatives. The analytical calibration test shows
the full series including the reverse storage term.

Plan::rebind accepts the output of Grid::encode or Grid::encode_calibration.
It decodes and checks a replacement on the CPU. Only matching signed
adjacency, row order, hierarchy offsets, deduplicated field addresses,
period kinds, derivative layouts and shader choices can reuse the graph.
A mismatch leaves the old plan intact. A transfer error disables the
plan. A successful update invalidates every endpoint and the next run
reassembles factors. Independent slots stay separate if their values become equal.
If one shared plane splits into distinct values, build a fresh plan. Rebinding saves pipeline creation and recording, but
currently rebuilds the host maps and uploads the numerical inputs.

## Persistent Python session

For a prepared input, add the repository's platform directory to
PYTHONPATH. The client in [finite_volume.py](../../../platform/finite_volume.py)
uses only the Python standard library. Build the optional hydrology feature
for inputs containing nonlinear mobility, routing or directed planes.

```python
from finite_volume import Session

with Session("target/release/finite-volume", "series.input", restart=24) as solver:
    reports = solver.run()
    last = solver.field(solver.settings["steps"] - 1)
    solver.rebind("updated.input")
    updated = solver.run()
```

The child owns one device plan until context exit. It accepts a complete
solve per request, including any derivative sweeps. Reports are JSON.
Fields cross the pipe as little-endian FP64 only on explicit request and
arrive as Python arrays. Session.log_gradient and endpoint_derivatives
expose shared calibration results. The client supports one caller at a
time. Closing the pipe releases the child and its Vulkan resources.

Run the end-to-end check from this directory with

```sh
FINITE_VOLUME_BIN="$PWD/target/release/finite-volume" python ../../../platform/test_finite_volume.py
```


## Channels and drain planes

With the hydrology feature, Analysis::Routed accepts a slice of reach
arrays, one per period, alongside Grid::mobility. The chain starts at
a root and follows consecutive reaches. Multiple reaches on a free row
are gathered by one groundwater invocation. For confluences or splits
use Analysis::Network or set connections in each Python period. Supply
fixed (source, destination, fraction) triples in topological order.
The DWVK000C frame adds an edge count and (u32, u32, f64) triples after
the reach count. Mark the first reach of each independent component as
root. Each component owns its discharge writes. The reverse sweep uses
the transposed adjacency. Simple chains keep their DWVK0007 encoding.

Rectangular kinematic schedules with at least 32 reaches use one workgroup
per component unless mixed with lake or soil records. The worker reports
`parallel_wave` in its plan settings. Set `DW_VK_SERIAL_WAVE=1` before
creating a plan for the ordered reference. Tiles of 256 lanes predict
inlet corrections by scanning affine maps. Every committed lane solves
the original hydraulic equations and passes an exact inlet equality
check against all upstream discharges, in allocation order. At a switch
the verified prefix advances by at least one reach per correction.
The accepted previous time level remains read-only. Specify a Picard
limit via channel_evaporation even for zero potential evaporation when
exchange requires multiple iterations.

For active-stage evaporation use Analysis::Surface or channel_evaporation.
The DWVK000D frame has the same edge table (zero edges for a chain).
After each period's reach block, append pairs of FP64 values in reach order
giving maximum volumetric loss and the Picard iteration limit. Zero loss
retains the ordinary depth solve. The worker couples the wetted width to
Manning depth, caps evaporation at supply and rejects an unconverged root.
Prescribed reaches retain the existing fixed loss in their reach record.
Use the bed conductance and the full Manning discharge coefficient.
Changing the number of reaches or moving a reach to a new row requires
a new plan. The solver checks permanent restraint independently of
storage and stream exchange even if all variable horizontal faces dry.
Diversions remain outside this path. Plan::channel_state retrieves per-reach values for one step.
Session.channel_state returns the same data as a flat reach-major array.

Analysis::Drain accepts the initial shift, typical saturated principal
and displacement cap derived from the grid, material and layer geometry.
This is the existing one-layer steady continuation method for initially
wet sites at drain switches. A shift cannot qualify an ungrounded
solution. Use DW_VK_HEAD_PAIR=1 before plan creation for compensated
iterates. Retrieve the correction with Plan::low_field or Session.low_field
and keep both terms for switch classification. The typed examples in
tests/api.rs exercise both extensions without a prepared model file.

## New observations on an accepted trajectory

For a shared calibration series call Plan::differentiate or
Session.differentiate after a successful run. This replaces only the
log parameter direction, source directions, observations and weights.
The forward parameters, forcing, time steps and accepted states stay
fixed. A new physical parameter value still requires rebind and run.
The last supplied directions and observations remain active on replay.

```python
with Session(binary, calibration_file, lines=True) as solver:
    solver.run()
    reports = solver.differentiate(log_direction, observations)
    gradient = solver.log_gradient()
```

Each Python observation is a triple of free-row arrays containing the
source direction, target and inverse sigma for one endpoint. The request
runs complete tangent and reverse sweeps, or just the reverse sweep
when gradient_only=True. No forward solve occurs. The GPU still rebuilds
the local branch and factors from the stored endpoints and checks each
true residual. Invalid input leaves the previous solution available.
A failed derivative solve invalidates exports until a new complete run.

The tangent and adjoint true-residual target defaults to 1e-11 relative
to the initial norm. For more sensitive objectives, set
DW_VK_TIGHT_DERIVATIVES=1 before creating the plan to select 1e-12.
This changes only the derivative linear systems. The setting is reported
as derivative_rtol and is fixed for the lifetime of the recordings.
Retain the independent transpose and finite-difference checks. Tighter
residual targets can cost extra iterations or trigger stagnation.

From the repository root run `bash platform/check-finite-volume.sh host`
to build and test both feature sets. Add `device` in place of `host` for
GPU tests and the persistent Python session. The shader toolchain is
required for both. The direct workspace is also in the standalone source
export, separate from the five-crate compatibility workspace.

### Withdrawal and evaporation records

Ordinary mobility schedules accept smooth reducing withdrawals and
segmented groundwater evaporation. Use Exchange::SmoothWithdrawal or
Exchange::Evaporation in Rust. Python exchanges use free-row ordered
records (row, a, b, c, kind). Kind 2 takes positive withdrawal, upper
and lower heads. Kind 3 takes maximum rate, surface and extinction
depth. Follow it on the same row with kind 4 (surface fraction, internal
knot count, zero) and that many kind 5 records (fractional depth,
fractional rate, zero). Depth fractions increase strictly within (0, 1).
The decoder validates record ownership before device submission.
The shared boundary evaluator includes the flux, absolute rate and
derivative at each trial head. Exact EVT switches invalidate derivatives.
DarcyWarp independently checks the separate package budgets.

### Linearized solves on demand

For ordinary, routed or steady directed schedules, Session(..., linearize=True) records the existing
tangent and adjoint commands with one in-place FP64 vector per step.
Run and verify the primal once. Session.solve_linearized(forcing,
transpose=True) applies the inverse transpose to a chronological
(steps, free rows) array of physical head seeds. Omit transpose for
the tangent. Both calls return chronological solutions and residual
reports in sweep order. A steady period cuts temporal coupling.
The Rust equivalent is DW_VK_LINEARIZE=1 and Plan::solve_linearized.
No target reconstruction or extra forward solve is needed. The original
harmonic log-K calibration route still performs its fused parameter
gradient and can retain only one rolling reverse vector.

For DWVK0006 the accepted steady head is resident. Reevaluate the physical
face slopes there, preserving any low part of the head. Clear the Newton
continuation shift and initial drain opening rule. For a column, sum its
outgoing slopes and external restraint on the diagonal. The transpose
exchanges each off-diagonal with the opposite face contribution before
row scaling. Both actions reuse the directed hierarchy as a right
preconditioner for FGMRES with true residual checks. An exact drain
switch or a tied donor with unequal saturations rejects differentiation.
The rolling log-K input format does not apply to this plane. Use
Session.solve_linearized for native parameter and observation maps.

For routed models call Session.bind_channel_partials after each accepted
forward run. Supply (steps, reaches, 4) FP64 partials in routed order
for ordinary channels or nine columns for kinematic storage.
The first four columns are stream gain with respect to head and inlet, then
downstream discharge with respect to head and inlet. DarcyWarp computes
these physical derivatives once from accepted depths and hydraulic data.
The derivative stage replaces the local forward approximation with this
analytical diagonal. channel_action in shaders/physics/stream.comp walks
each group in the chosen direction for every matrix action and true
residual. The transpose propagates downstream loads upstream. The
forward routing, accepted exchanges and archive are unchanged. The
Rust API is Plan::bind_channels. New forward runs invalidate the binding.

### Prescribed-stage chains

Reach::fixed_stage encodes a prescribed depth and potential volumetric
evaporation in the Manning and tolerance fields with zero iterations.
The shader caps exchange by the supply remaining after evaporation.
Depleted fixed reaches dry, cancel evaporation and lose their full
supply. Positive iteration counts retain the original hydraulic law.

The direct client selects prescribed_stage only for the audited
DarcyWarp profile. All stages must be fixed. The parameter binds the
same 2e-6 relative criterion to global and local checks with 1e-6 m
head tolerance. A permanently connected graph without prescribed heads
can share GHB conductance per cell. The loader proves connectivity
through vertical and confined faces and binds that lower bound per step.
A changing layout or restraint invalidates recorded addresses and values.
The application independently checks each actual wet component, fluxes
and storage at its accepted heads.

For strict prescribed-stage FGMRES the default relative inner target
is 1e-5. Pass `stage_linear_tolerance=0.0003` to a prescribed-stage
Session or set `DW_VK_STAGE_LINEAR_TOLERANCE=0.0003` before starting
a DarcyWarp forward process. Explicit Session settings take precedence.
Use a fresh session when changing the target. The environment override
is ignored for IMS, linearized and non-prescribed sessions. The client
checks the worker's FP64 setting at startup and rejects an unsupported
override. The recorded metrics dispatch multiplies the initial scaled
residual norm by the selected factor. This leaves the true residual
verification, Newton line search and physical acceptance gates intact.

### Implicit thermal advection

Transport::prepare_heat uses upwind advection. Transport::prepare_tvd
takes HeatLimiter with a Krylov restart length, a positive Newton update
budget and a strongest-inflow flag. The Python Heat binding takes
advection="tvd" for directional reconstruction or "mf6_tvd" for strongest
inflow. The worker retains the temperature increment separately from the
old state. It evaluates one limited correction per face, applies its
analytic Jacobian in the recorded FGMRES graph and preconditions with two
upwind Jacobi sweeps. Backtracking halves the update at most eleven times.
The nonlinear residual must reach 1e-11 times the larger of one watt and
the initial norm. Read report[18] for accepted Newton updates. Check the
energy budget before calling accept. A failed trial preserves both fields.

### Independent first storage head

The initial field selects the first numerical iterate. With no other
input, it also supplies the old storage head. For an independent datum
use Grid::encode_with_previous or a Python first period with transient
set to true and previous in free DIS order. Stress period kind 2 adds
this FP64 plane immediately after the exchange count. It is valid only
for the first period. Subsequent periods use the accepted resident head.
Derivative replay stages continue to restore the archived endpoint.

### Resident channel storage

Use Analysis::Kinematic or set channel_storage on every period. DWVK000E
extends the evaporation frame with six FP64 values per ordered reach.
These are length, width, time step, temporal weight, previous inlet and
previous outlet. A zero time step selects steady routing. The first step
uses the supplied checkpoint. Further steps read the previous accepted
inlet and outlet directly from the resident endpoint table. Steady and
fixed-stage reaches preserve the old inlet and advance the outlet.

The wave_route and wave_slope pipelines use physics/wave.glsl. Ordinary
stream schedules omit both. For Courant above one, only the upstream
area contributes to storage. At or below one, both endpoint areas and
the weighted flow differences enter the continuity equation. The
exchange iteration must also converge. Positive release adds water to
the stream. Each step appends three values per reach after the existing
five-column table. Session.channel_storage and Plan::channel_storage
expose checkpoint inlet, release and Courant. Session.trajectory bundles
both tables with the heads. See test_kinematic_storage_replay.

Kinematic linearization appends the exchange slopes with respect to
previous inlet and outlet, the downstream discharge slopes in the same
order, and a flag for advancing the inlet. In src/sensitivity.rs the
channel_memory sweep applies adjacent discharge sensitivities to the
source before each linear solve, then saves the complete response for
the next step. Its transpose walks both time and the network backwards.
No endpoint discharges cross the process boundary during these solves.
test_kinematic_channel_transpose checks both actions against a dense
three-step matrix on the device, including repeated use.

### Scheduled splits and diversions

Analysis::Allocation or a Python period with allocations uses DWVK000F
for surface routing and DWVK000G with kinematic storage. In these frames
each connections triple holds the ordered source, target and rule code.
The period appends one FP64 setting per edge after the reach, evaporation
and optional storage records. Use the same topology and order each step.
The rates, thresholds and ordinary split weights can change.

Each source applies diversions in input order to its remaining outlet.
EXCESS (1) takes flow above a threshold. FRACTION (2) takes a fraction
of the remainder. THRESHOLD (3) takes the entire requested rate if
available. UPTO (4) takes the smaller of request and available flow.
Ordinary fractions (0) share the final remainder and must sum to one
when present. Any unallocated remainder leaves the network. The same
shader evaluates slopes on the accepted outlet for tangent and
transpose actions. Fixed networks retain compact FP64 weights.

The allocation value -1 disables a receiver edge for one period. Skip it
before applying diversion priorities or normalizing ordinary fractions.
An inactive reach has zero supply, bed exchange and prescribed depth.
A hydraulically detached reach retains its active rating law with zero
bed coefficient. Neither contributes a groundwater residual or slope.

### Saved native trajectory actions

Session.checkpoint_linearized() retains a completed linearization in
device memory. Pass its result to Session.solve_linearized through
checkpoint and release it with close(). Plan::checkpoint_linearized,
solve_checkpoint and release_linearized implement the corresponding
Rust operations. A saved action temporarily swaps the physical inputs,
accepted field history, exchanges and channel derivatives. The latest
forward result remains public. A single step aliases its live head buffer.
A longer schedule uses a packed archive following the forcing. Do not
copy the Krylov vectors or reseed a saved step by replaying the primal.

Each live slot holds the saved fields. Applying a saved operator needs
one extra scratch slot. The worker recycles released slots in the same
device pool used by transport plans. memory_bytes gives the payload
size per slot. Use one resident schedule when the complete trajectory is
available. An incompatible replacement plan must retain its old worker
until the last reference is released. Session.retire handles that case.

### Tabulated sections

Grid::encode_sections accepts Analysis::Allocation with ordered station,
height and roughness multiplier triples for each reach per step. In
Python pass channel_sections in each period. Use an empty row for a
rectangular channel. DWVK000H and DWVK000I carry a maximum point count
after the topology and append reach offsets and padded station triples to
each period, with I also carrying kinematic storage. For tabulated rows
supply the bed coefficient, Manning factor and active evaporation per
unit width. Fixed stages keep their integrated evaporation rate.

The section pipelines use physics/section.glsl for wetted area,
perimeter, exposed width and roughness-weighted conveyance. Vertical
walls enter the adjacent slice. A bracketed inversion interpolates the
last interval to preserve the wave speed probe. In wave.glsl the
downstream depth directly determines outlet flow, storage and midpoint
exchange on the selected Courant branch. Use the continuity bound and
the depth tolerance together. Repeated inverse rating solves inside the
old discharge loop took most of the transient runtime. Keep the ordinary
rectangular specialization for models without tables.

### Optional IMS stopping tests for groundwater

The default worker keeps its strict physical convergence and local row
checks. A groundwater client may supply the Python Session argument
`ims=(outer_change, inner_change, residual, norm, outer_limit, inner_limit)`.
The adapter resolves inherited values before creating the worker. The
session sets DW_VK_IMS only on its child. Use a fresh session to change
settings. The norm codes 0 through 4 are infinity, STRICT, L2NORM_RCLOSE,
RELATIVE_RCLOSE and L2NORM_RELATIVE_RCLOSE in MODFLOW 6.8.2 order.

The recorded graph obtains the last inner increment from the triangular
factor and the same Z vectors used for the correction. The difference
between the two consecutive least squares solutions solves R dy = e_k g_k.
Its maximum absolute head change can trigger an early true residual check.
The verification kernel removes the row scaling before reduction. The
worker requires a full Newton update within the outer change limit and
positive inner closure. The report exposes ims_closed, ims_outer_change,
ims_inner_change and ims_inner_residual. The separate physical_accepted
and failed_local_rows fields still describe strict physical checks.
Continue to qualify water budgets independently. Restart policy, inexact
intermediate solves and the underlying numerical algorithm remain native.

### Prescribed-stage closure experiments

For independent qualification, a forward prescribed-stage Session accepts
an optional five-value `stage_closure` tuple. Supply the head-equivalent RMS
limit, relative flow limit, absolute RMS flow limit, absolute local flow limit
and steady linear forcing, in that order. Use `stage_linear_tolerance` for
transient forcing. The worker records the resolved limits in its startup
receipt. This option excludes IMS and sensitivities. It changes stopping
checks on the device and leaves the physical operator intact. Omit both
options for the production defaults. Independently audit experimental results.

### Stream mover allocations

Scheduled stream edges also support mover EXCESS (5), FACTOR (6),
THRESHOLD (7) and UPTO (8). All active diversion rights (1–4) precede
mover rights for a given source. FACTOR takes the lesser of remaining
supply and the requested fraction of supply immediately after diversion.
The other three rules use remaining supply. Ordinary edges distribute
the remainder. The recorded forward and linearized sweeps use the same
device allocation function. This covers directed acyclic stream edges.
Lake, unsaturated zone and drain endpoints require separate integration.

## Repeated groundwater plans

On Linux the worker caches the Vulkan driver's pipeline binaries under
`$XDG_CACHE_HOME/gpu-execution` or `~/.cache/gpu-execution`. Override
`DW_VK_PIPELINE_CACHE` with a trusted local directory or set it to `0` to
disable persistence. The key includes the vendor, adapter, driver version,
cache UUID, host word size, selected shader bytes and specialization values.
The worker checks the Vulkan header, bounded length and checksum before
reuse. Keep the directory private. The checksum detects accidental damage.
Files are atomically replaced and disposable. Model inputs never enter them.
The setup receipt includes `pipeline_cache_read_bytes` and
`pipeline_cache_write_bytes`. Lookup and publication count toward setup.

Compact soil schedules reuse an initialized host buffer on alternate
period replacements. The current schedule remains available until the
candidate passes every geometry, connectivity and forcing check. Constant
FP64 column blocks expand by copying complete row patterns. A changed
mobility datum still uploads the changed geometry. Only the exact latest
accepted wave export qualifies for a device-local seed copy.
