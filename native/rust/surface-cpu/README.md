# Resident Rust CPU surface worker

This separate locked workspace needs neither Vulkan, shader tools nor a GPU.
From the repository root, run the following commands with a stable Rust toolchain.

```sh
GPU_EXECUTION_NATIVE_WHEEL=cpu python -m pip install .
python -I platform/test_surface_cpu.py
```

From a FloodWarp Python 3.14 environment, add the FloodWarp checkout to
PYTHONPATH for the channel and pressure qualification cases.

```sh
PYTHONPATH=../FloodWarp python platform/check_surface_cpu.py
```

CpuSurface shares the Surface input validation and binary options frame,
accepted clock, gauges, durable fields and checkpoint protocol. A worker
owns one fixed Rayon pool. Set threads=1 for deterministic qualification.
The storage layout gives each padded cell its west and south face. Static
row spans include high-side boundary faces. Positive films, rain, stage
faces and their neighbours reactivate compact segments. Retired segments
clear both state buffers. CFL rejections leave the accepted state untouched.
Restore a checkpoint after a failed interval. Confirm the actual backend
and allocation in plan.settings. The five phase_s values in plan.metrics()
cover split sources, prediction and screening, faces and gravity, donor
budgets, and the final hydraulic update. The pressure timers are subsets.
On large dense explicit trials, `sweep_s` separately times prediction,
faces and provisional correction where the worker runs them together.
The original five timers only include work outside that combined pass.

Uniform square adaptive Hancock accepts implicit_gravity=True. The standard
FloodWarp physical screen still selects full explicit steps at fast or
exposed cells. Set local_switching=True for the bounded ten-substep band.
The pressure operator is symmetric with a unit storage term. Select
pressure_layout="dense", "packed" or "auto" and pressure_solver="pcg" or
"chebyshev". Packed rows omit only disconnected zero-RHS identities.
The polynomial path uses PCG beyond the approved spectral range. Check
the true residual on every trial. The pressure_jvp and pressure_vjp
methods differentiate the last accepted linear system on its fixed
graph. Rebinds, restores and explicit steps invalidate this system.

The hydraulic kernels adapt FloodWarp by Lincoln Agritech Ltd and Patrick
Durney under AGPL-3.0-only. See the source headers and native notices.

## Reproduce the locality measurements

Run the coherent wet-fraction pairs in the installed environment. To test
the explicit worker, install rasterio and unpack FloodWarp's verified
Orton Bradley v0.1.0 archive first. Use Python's safe path option so the
platform directory cannot shadow rasterio's affine dependency.

```sh
python -I platform/profile_surface_cpu.py
PYTHONPATH=../FloodWarp python -P platform/profile_surface_cpu.py --orton orton_bradley_v0.1.0
```

The single-output profiling interval differs from the three-output Orton
Bradley timing protocol. The early five-pass pipeline tested on b7d3ec7
was slower than whole passes. The current three-stage row sweep follows
the fused donor check and vectorised contact solver. See the
[paired timings](../../../platform/results/surface-cpu/streaming.json).

The predictor and contact fluxes operate on four adjacent interior faces
or cells at a time with AVX2 on x86-64 or two NEON vectors on little-endian
AArch64. Runtime detection retains a scalar path on other processors.
Both entry points test their results against scalar wet-front stencils.

## Refined grids

LeafSurface.from_floodwarp binds the oriented local face graph and the
original reconstruction moments. The resident worker runs explicit
Hancock with signed gathers, inlet and normal-depth closures, finite
supply losses and an expanding active halo. A complete interval returns
the conservative state, ledger and work counters. The face_volumes
request reads signed integrated volumes for that interval. A failed
interval restores the previous accepted state and face ledger. Call
`undo_interval()` once after a successful interval to return to its
start. Use `take_transfers()` to read and reset the counts of numeric
arrays sent or received over the worker pipe. This excludes command
strings, headers and scalar replies. Sampling requests count separately.

Local pressure uses the prepared FloodWarp row order, static aggregates,
and diagonal or symmetric multigrid preconditioning. A supplied fast-cell
mask enables two rates with one owner for each crossing face. The optional
face predictor carries a reconstructed limit across substeps within one
output interval. Measured scheduling times accepted hydraulic steps
including all trial and reconstruction costs. The shared policy in
`src/leaf/policy.rs` is also used by the direct Vulkan worker. Preserve
the default hydraulic schedule for reproducibility.

## Structured derivatives

Request `linearize=True` when preparing a dense structured model.
`set_direction`, `replay_steps` and `gauges` implement accepted-clock
tangent observations. Use `begin_reverse`, `seed_reverse`, `reverse_steps`
and `gradient` for the transpose. The pressure actions differentiate
the link weights, provisional mass flux, right hand side, corrected
velocity and both hydrostatic offsets. They use the same symmetric
operator for the transpose. The explicit band records ten local states
per selected cell for one hydraulic step. Its reverse sweeps propagate
the time-averaged face seeds and bed force into all neighbouring traces.
No band tape is reserved by a forward-only model. Decisions about the
clock, links, limiter and band membership are held fixed.

The release checks exercise both outcomes of the pressure screen and
compare directional derivatives with a small perturbation on the same
clock. Run `cargo test --release --locked` here for policy tests.

Use `set_bed(bed_elevation=z)` on a linearized plan for bed trials at
fixed conservative state. Resident checkpoints share the bed and parameter
arrays until a setter changes them. Direction uploads transmit just the
requested planes and clear all other seeds. Large explicit reverse passes
calculate independent local transposes in worker strips. Shared neighbours
and stage curve contributions accumulate in a fixed geometric order.

The structured worker also accepts constant free outflow reconstruction,
discharge and characteristic stage treatments, and the optional low-Froude
HLL pressure correction. The local mesh retains its own signed boundary
definitions. Invalid characteristic inflow data fail the interval.

A small linearized structured pressure worker can retain at most 16 prior
states in a 4 MiB cache. It starts recording only at a fresh checkpoint
on a clock request or a retained fixed replay. Rejected states never
enter the cache. Only the same live checkpoint and an exact clock prefix
can reuse these states. Other requests use ordinary binomial replay.
The cache holds no pressure matrices or intermediate stage derivatives.

For a history of sparse observations, pass `observations` to
`reverse_steps` as increasing pairs of accepted step number and rows of
the same form as `seed_reverse`. A step number is one-based within the
supplied clock. Up to 1,048,576 coalesced observations fit in a call.
The worker injects each group once, on reversal of the observed step.
Temporary checkpoints store depth, momentum, soil history and both
integrated face volumes. The checkpoint budget determines the binomial
split. With no scratch slot the worker recomputes prefixes from the root.
A successful reverse finishes at the root. FloodWarp restores the live
endpoint around each trajectory evaluation.

To measure logical streaming throughput independently of hydraulics, run
`cargo run --locked --release --example traffic -- 4` here. Each pass
reads two 128 MiB planes and writes a third. This is a reference for
large sequential transfers. It does not count physical memory traffic
from the hydraulic solver.

## Local observations

The signed graph exposes `advance_gauges` through the common leaf API.
Depth, hu, hv and accumulated source or boundary volumes use cell indices.
Signed face volumes use oriented face indices and accumulate across
the observation windows in one request. A single saved state and volume
array are reused for transaction rollback. The maximum step count covers
the whole request, including earlier successful windows.

For fixed-clock single-rate explicit or pressure derivatives, call `record_observations`
on an independent LeafSurface. The worker becomes dedicated to this
trajectory. Use `fixed_action` with optional replacement control planes,
a tangent direction or reverse weights. Pass `gradients=["manning"]` on a reverse
request to read only the requested planes. All planes are still validated.
The method must remain fixed.
Local subcycling and automatic switching are unavailable in this mode. Gauge volumes accumulate from the start
of recording. The supplied checkpoint count excludes the initial state.
The replay rebuilds active cells and faces after every control change
or state restore, and updates support at the wet front between steps.
Even an isolated dry cell can contribute a rainfall or infiltration
derivative. Such ledgers use the same fixed supply and demand branches
as the full stencil.

For a pressure trajectory the worker records the accepted clock with a
fixed pressure mask. It reassembles coefficients
during replay. The provisional mass rate, momentum diffusion, jump, depth
and conductance all contribute to the derivative. The tangent load includes
the divergence of explicit boundary fluxes and the change to the matrix
applied to the converged increment. The transpose uses the same symmetric
packed system. Both reuse the prepared aggregates, PCG workspace and
residual check. Pressure counts in action reports include the derivative
solves. The reported action memory excludes the forward worker.

## Structures

FloodWarp supplies validated opening and pump rows on initial binding.
The CPU worker evaluates these after acceptance of the surface fluxes.
It limits shared passive links in descending sill order, resolves pump
switches and piecewise lift curves, and records volumes separately from
the surface faces. Only external pump outflow enters the domain balance.
Endpoint cells and their neighbours remain eligible on compact runs.
Checkpoints include all switch flags and cumulative transfer records.
Passive links support fixed-clock actions, last-step volume and discharge
gauges and transactional updates to the twelve continuous opening fields.
Only the binding head or prefix limit is differentiated at each endpoint.
The absolute geometry is shared by reference between unchanged checkpoints.
Models with pumps support forward execution only.

The signed-grid API accepts `separate_fields()` when the worker advertises
`leaf_separate_fields`. Both advance and gauge calls then return contiguous
(n, 3) hydraulic and (n, 4) accounting arrays backed by the same reply.
Interleaved output remains the default for direct LeafSurface users.
FloodWarp uses separate fields with a compatible worker. The worker also
accepts changed rainfall, infiltration and boundary planes independently.
Changing forcing, uploading state or rolling back a gauge window forces a
full support check. Otherwise the worker checks for changes in the
previous active set, including the receiving fringe. Identical membership
allows reuse of the sorted indices across output windows.

For a fixed single-rate pressure plan, `sparse=True` on either `advance`
or `advance_gauges` packs work around the pressure rows, wet cells and
active boundary and rainfall inputs. This covers every load and matrix
coefficient even if an entire pressure component is dry. An initial
scan follows each change to the mask, forcing or input state. The
receiver ring must be rebuilt before a newly wet cell can send water.
Use the dense default when the pressure mask fills the domain. Pressure
trajectories use this same compact support automatically. Derivatives
keep the original full output and control addresses.

For repeated optimisation trials, supply the same nonzero `checkpoints`
argument to the forward and immediately following reverse `fixed_action`.
The forward pass saves the rightmost binomial splits as it advances.
The reverse consumes these states once. A different clock, changed
control bits, omitted plane, failed trial or different slot budget
prevents reuse. Each call still sets absolute replacement controls.

## Bounded structured replay

For explicit trajectories without structures, set `SURFACE_CPU_TAPE_MIB`
before preparing a linearised worker to reserve an optional memory
budget for accepted inputs. The default is zero. Set
`SURFACE_CPU_TAPE_STRIDE` to retain every Nth input, starting with the
first input at each observation checkpoint. The default stride is one.
The reported `surface_tape_bytes` includes the clock and interval index.
External checkpoints, the derivative workspace and binomial scratch
remain separate. Read `surface_tape_steps` for maximum contiguous
coverage. A partial final group at each checkpoint consumes one frame.

Only the same checkpoint and an identical accepted prefix may reuse a
record. The reverse reconstructs hydraulic stencils at least once per
step, using binomial replay between retained inputs. When the clock
exceeds the retained prefix it uses ordinary checkpoint replay. Release
unused roots promptly. Gravity trajectories keep their independent
small cache. Neither option stores branch derivatives for the timestep
controller or permits a trial to exceed the hydraulic CFL.

For two-rate signed grids, `LeafSurface.set_maximum_substep(seconds)`
sets an optional accuracy limit on the fast mesh. It can only reduce
the fast step and leaves the outer clock, CFL gates, positivity limits
and rejection checks in force. In an automatic schedule the limit only
applies while subcycling. Select a fixed subcycled method when studying
the influence of this limit.

## Installing an archived release

The Ubuntu job builds from the Python source distribution, inspects the
installed executable's dynamic libraries and runs the numerical checks
outside the checkout. Desktop jobs build from the repository directly.
The optional release workflow uploads platform wheels for 14 days.
Extract the matching artifact and install its wheel with
`python -m pip install path/to/file.whl`. Use a clean environment for
each native backend. On older Linux systems, build from source if the
host C library predates the version reported by the wheel job.
The CPU worker needs neither a Rust toolchain nor shader tools at runtime.
