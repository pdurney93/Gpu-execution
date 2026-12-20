# Native DarcyWarp and hydraulic coupling

This experimental path uses the sources in `native/`. It needs the
Rust extension and the Python dependencies listed below. The example uses
DarcyWarp's existing transport package. No NVIDIA Warp import or installation
is needed in this process. An external producer may have its own dependencies.

## Run from a checkout

Use a current stable Rust toolchain and Python 3.12. Run the commands
from `native/` to keep the sources on the Python path. The ordinary package
installation still includes the legacy Warp backend.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.8,<2' numpy scipy pandas nvtx 'pytest>=9'
maturin develop --locked -m rust/dw-python/Cargo.toml --features vulkan
python -m examples.native_coupling --device cpu
python -m examples.native_catchment --device cpu --steps 3
python -m examples.native_coupling --device arc --output accepted.npz
bash rust/check-native.sh arc
```

Omit `--features vulkan` for a CPU-only build. See the [device guide](rust_gpu.md)
for other features, FP64 requirements and driver probes. A software Vulkan
adapter is explicitly selected with `vulkan-software`. No physical GPU has
been used to qualify this code. The Python tests skip when the native extension
is absent, so check the example as well.

### Install outside the checkout

For a local installation without Warp, use a dedicated virtual environment
and build a pair of wheels from this Git checkout. The build script uses
Python 3.11 or newer, Git, Rust, pip and maturin. From `native/` run

```bash
python -m venv .venv-native
source .venv-native/bin/activate
python -m pip install 'maturin>=1.8,<2'
python rust/build-native-wheels.py --features vulkan
python -m pip install rust/target/native-wheels/*.whl
python -m pip check
python -I examples/native_catchment.py --device cpu
```

The first wheel contains the native extension for this Python ABI and
platform. The second, `DarcyWarp-native`, provides the Python API and
depends on that extension. Install both together. The Python namespace
is shared with the ordinary `DarcyWarp` distribution, so keep them in
separate environments. The native wheel includes the legacy modules for
source compatibility. Calling a legacy Warp backend still needs Warp.
Examples, data and tests remain in the checkout. Rebuild for each new
Python ABI, platform or device feature set. Use `--features cpu` for a
CPU-only build and `--release` to enable release optimizations. For
multiple builds use separate output directories with `--out`.

### Check against live MODFLOW 6

The [optional transient test](../tests/test_native_mf6_gpu.py) runs without
Warp. Use Python 3.12 with the extension and put the project's pinned
[MODFLOW 6.6.2 executable](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/.github/workflows/rust-cpu.yml) on `PATH`.
From `native/` run

```bash
python -m pip install flopy 'pytest>=9'
DW_TEST_DEVICE=arc python -m pytest -q -rs tests/test_native_mf6_gpu.py
```

Look for two passes. The test skips if the reference executable, FloPy
or the extension is missing. It checks the executable digest before use.
The model has spatial recharge, two fixed-head edges, duplicate well
entries and two unequal periods with reversed well rates. Both Picard
and semismooth Newton passed on CPU and software Vulkan at both endpoints.
The maximum absolute tolerances are 1e-8 m for heads, 1e-7 m³/day for
storage and fixed-head rates and 1e-12 m³/day for wells and total recharge.

## Which interfaces are covered

| Consumer or producer | Working interface | Limits |
| --- | --- | --- |
| DarcyWarp | `create_solver(dim=2, backend="rust-native", device=...)`, `build_from_fields`, `solve`, update methods, WEL, GHB, fixed-conductance DRN/RIV and accepted water receipts | Square uniform cells. No SFR routing on this path. |
| RichardsWarp | `richardswarp_interval` and the v1 grid and flow payloads. Native top-down arrays and integrated face volumes. An independent native Richards solver can produce the same packet. | Orthogonal grids aligned to integer subdivisions of each groundwater cell. The theta-based conversion requires zero specific storage. |
| FloodWarp | `floodwarp_interval`, explicit or cumulative face volumes, finite-volume surface reservoir, live checkpoint replay and returned depth | One co-located coarse layer. No SGS or structures. A predictor excludes the new groundwater exchange. |
| SHANZ | [Published DarcyWarp contact contract](https://github.com/pdurney93/DarcyWarp/blob/3fe45a5a70655c2936896448fbb075e9f2c324b7/DARCY_WARP_PACKAGE/solvers/SHANZ_COUPLING.md), production secant settings, bounded contact, accepted DRN/RIV rates and replay from previous heads | Picard intervals and semismooth Newton with an active set. The private scheduler and coastal hot start remain unverified. |

Only personal and public sources were used. The interfaces do not establish
end-to-end execution of private applications. An external producer can supply its own
Richards or surface flow solution. Supplying integrated
volumes avoids reconstructing fluxes from endpoint rates.

## Direct groundwater calls

```python
import numpy as np
from DARCY_WARP_PACKAGE import create_solver

shape = (13, 17)
m = create_solver(dim=2, ny=shape[0], nx=shape[1], dx=1.,
                  backend="rust-native", device="cpu")
m.build_from_fields(10., .001, np.ones(shape), np.zeros(shape), 0.)
m.enable_water_receipts()
previous = np.full(shape, 2.)
head, info = m.solve(formulation="unconfined", K_field=1., zbot_field=0.,
                     ztop_field=5., sy=.25, ss=0., transient=True, dt=1.,
                     initial_head=previous, head_prev=previous)
receipt = m.accepted_water_receipt(head=head, info=info)
print(head.mean(), info["compute"], np.abs(receipt.cell_residual_rate).max())
```

Here time is in days, heads and widths in metres, recharge in m/day and
well entries in m³/day. Positive wells inject. Positive DRN, RIV and contact
discharge leaves groundwater. Unconfined Sy and Ss are scalar and use
exact nonlinear storage by default. For Picard, `storage_reference="previous_period"` freezes both coefficients at the accepted previous head. Confined `storage_coeff` can be a field. The
accepted water receipt retains the physical storage change and separate
gross sources. An imposed contact is accounted as a reaction with storage,
separately from genuine constant-head cells.

For [layered 3D flow, channel coupling and adjoints](rust_gpu.md#layered-3d-darcywarp),
use the existing `build_from_layers` API with `dim=3`. The hydraulic packet
session in this guide currently couples to a 2D water table.

The native 2D solver uses V-FCG by default. Select `v`, `v-fcg`, `k` or
`k-fcg` explicitly if needed. `solver="unconfined_picard_kcycle"` uses V-FCG.
`solver="unconfined_semismooth_newton_kcycle"` and `solver="newton-gmres"`
select the Rust semismooth Newton solver. The Jacobian includes the derivatives
of saturated flow, exact storage and general-head exchange. The linear solver
is diagonally preconditioned restarted GMRES. The historical selector does
not imply the legacy K-cycle preconditioner. Set
`newton_fallback_to_picard=False` to require Newton convergence. With the
default enabled, selected numerical breakdowns can retry Picard from the
same history on the requested device. Check `profile`, `newton_fallback_used`
and `newton_failure_reason` in the returned information.

For an ordinary Picard interval use `transient=True` and
`use_device_transient_fast_path=True`. Supply the accepted head as
`head_prev`. An explicit initial guess must agree with it. A failed strict
Picard solve retries with a shorter step, down to `adaptive_dt_min_fraction`
of the original duration. The solver uses the full outer iteration limit at
the minimum and requires physical closure for every accepted step. Check
`adaptive_dt_substep_dts` and `adaptive_dt_rejected_trials`. Rates in
`budget_summary` and face and storage arrays are time averages. Accepted
DRN and RIV accessors return the endpoint rates. With water recording enabled,
a split interval returns `accepted_water_receipts` in order. Only single
steps support `accepted_water_receipt(head=head, info=info)`.

The native scheduler accepts `production_secant_sy_settings()`. It implements
the step limit, shrink and growth controls. Other inherited scheduler options
such as Warp's early shrink and iteration extension heuristics appear in
`warp_profile_defaults` and must retain their published defaults.

The [contact helper](../DARCY_WARP_PACKAGE/solvers/surface_contact_2d.py)
accepts the published argument names. For finite supply `b` it enforces
`h <= stage`, `q >= -b` and `(stage - h) * (q + b) = 0`. A dry cell
defaults to zero supply. Each active-set attempt starts from the same
physical history. Transient contact requires an explicit `head_prev`. The
caller schedules contact and external packet intervals. These are indivisible
so the producer and groundwater clocks stay aligned.

### Repeat a spatial recharge interval

The public `TransientUnconfinedSession` entry point accepts a native
2D model. Continuing from the direct groundwater example, run

```python
from DARCY_WARP_PACKAGE.solvers.transient_unconfined import TransientUnconfinedSession

period = TransientUnconfinedSession(
    model=m, k_field=1., zbot_field=0., ztop_field=5., sy=.25, ss=0.,
    reuse_model=True,
)
rain = np.where(m.free, .001, 0.)
head, info = period.advance(head_prev=previous, recharge_rate_m_per_day=rain, dt=1.)
trial, _ = period.advance(head_prev=previous, recharge_rate_m_per_day=2*rain, dt=1.)
replay, _ = period.advance(head_prev=previous, recharge_rate_m_per_day=rain, dt=1.)
np.testing.assert_allclose(head, replay, rtol=0, atol=1e-10)
```

The caller chooses which result to accept. Each call takes a full head
grid, spatial recharge in m/day and a duration in days. Recharge must
be zero on inactive and prescribed-head cells. The model's original
recharge is restored on return or error. An optional
`accepted_substep_callback(head=..., duration_days=...)` receives a copy
after each successful internal step. Buffer callback results until the
whole period succeeds and the caller accepts it.

The Rust engine owns the compute workspace. A rebuild or a change in
static boundaries requires a new session. For gated DRN and RIV use the
Newton interface. The session reports substep durations and retry counts,
device work and physical errors. Warp graph handles and internal buffer
pointers are specific to the original engine.

## Replay stress periods

`model.solve_transient_2d_unconfined` accepts scalar recharge per period
or `source_fields_per_period`, `bc_values_per_period`, `wel_rates` and
either a scalar duration or one duration per period. For example, after
building the model above, run

```python
heads, history = m.solve_transient_2d_unconfined(
    initial_head=previous, k_field=1., zbot_field=0., ztop_field=5.,
    sy=.25, ss=0., dt=[1., .5], recharge_rates=[.001, -.0005],
    wel_rates=[[((2, 3), .001)], None],
    solve_controls={"use_device_transient_fast_path": True},
)
for step in history["water_receipt_steps"]:
    water = m.accepted_water_receipt(head=step["head"], info=step)
    print(step["start_time"], step["end_time"], water.storage_uptake_rate.sum())
```

Adaptive Picard starts at the accepted head and counts the first linear
update toward the retry budget. Newton histories can set
`experimental_max_dt` to cap substep length. Set `save_diagnostics=True`
for full per-area storage arrays. With `allow_unaccepted_transient_period=True`
and `return_info=True`, numerical nonconvergence can return a failed last
period for diagnosis. Its head is the last accepted head, it has no receipt,
and `accepted_periods` and `accepted_time` exclude that period. SFR, FAS
and legacy Warp-specific scheduling remain outside this 2D history path.

## Coupled transport

Use `CoupledTransportSolver(grids, backend="rust-native", device="arc")`
or another native device. The shared implicit solute matrix includes all
active domains and inter-domain donor links. Its [FP64 sparse solve](rust_gpu.md#general-sparse-equations)
runs through the same Rust backend. The host assembles the matrix, recovers
face fluxes, checks the mass ledger and handles rollback. The native path
accepts `auto` or `diagonal` preconditioning. The default NumPy transport
backend remains available. Without Warp its automatic preconditioner uses
diagonal scaling.

## Exchange and rollback

See [the runnable example](../examples/native_coupling.py) and
[transaction tests](../tests/test_native_hydraulic_coupling.py).

* Create a `HydraulicSession` with a built model, initial heads, start time
  and optional horizontal origin. Use seconds for every packet and the
  session clock. `trial` converts elapsed seconds to DarcyWarp days once.
* Give `trial` a `(grid, interval)` pair for each producer. Each member can
  also be its `transport_payload()` mapping. All packets must be continuous
  in time, geometry and water inventory. A changing sign on the same face
  requires separate chronological intervals.
* Richards bottom leakage is positive downward in native top-down order.
  Sum actual m³ per parent, divide by area and elapsed days for recharge.
  Opposing fine flows keep distinct solute donors. If baseline recharge is
  nonzero, choose `recharge_mode="add"` or `"replace"`.
* Surface predictors give available volumes after horizontal transport and
  other sources. On the contact mask, wet end volume equals
  `area * max(head - bed, 0)`. A dry surface can supply only the predictor's
  available water. The surface volume change enters groundwater with the
  opposite sign. Use `trial.surface_volume_end_m3 / dx**2` for corrected
  depth. For a manual packet handoff the driver owns application of this field and any momentum change. The live helper below replays the full FloodWarp step.
* If FloodWarp extraction and return already include Richards top exchange,
  set `link_soil_surface=True`. The session replaces these gross sources and
  the Richards top face with one set of shared links. Direct groundwater
  contact then requires an explicit mask. Remaining surface injections use
  the supplied external concentration.
* `accept(trial)` commits the head, clock and producer inventories.
  `reject(trial)` discards them. `checkpoint()` and `restore(state)` cover
  the hydraulic session. Checkpoint external solvers and transport separately
  when rolling back a previously committed interval. Stale trials are refused.
  Rebuilding the groundwater grid requires a new session. A failed rebuild
  leaves the existing fields intact.
* `accept_with_transport` advances the coupled solute ledger before
  committing water. Supply actual mobile groundwater inventories in m³ with
  shape `(1, ny, nx)`. Their change must equal accepted storage. Their
  absolute values cannot in general be inferred from Sy or Ss. On failure
  the trial remains pending. Retry or reject it. To manage the solute
  step yourself, pass `trial.transport_intervals(...)` and `trial.exchanges`
  together to `CoupledTransportSolver.advance`.

## Check against a separate public FloodWarp installation

With [FloodWarp 0.3.0](https://github.com/Lincoln-Environmental/floodwarp/tree/5d1410dd4d3a2985ca587dcd7e5bcb051dcbaf6f)
installed in its own Python 3.14 environment, use its interpreter for the
first command only. Run the second with the native DarcyWarp environment.

```bash
/path/to/floodwarp-venv/bin/python examples/floodwarp_predictor.py surface.npz --method fv1_hancock
python -m examples.native_coupling --predictor surface.npz --device cpu --output accepted.npz
```

The producer runs one closed-domain step with a local depth perturbation,
no rain or infiltration. It snapshots cumulative diagnostic arrays before
the step because CPU arrays can share solver storage. The consumer reads
the numeric NPZ without pickle. It checks the water and solute budgets and
optionally saves corrected depths, heads and concentrations. This is a
single-step handoff. It leaves the evolved FloodWarp process untouched.

The public CPU producer was exercised with `fv1_hancock`, `fv1`, `li` and
`fv2`. The native consumer ran on Mesa software Vulkan. In all four tests
the absolute closed water error was below 6 × 10⁻¹⁵ m³. The tests use
synthetic Richards fields and the published DarcyWarp contact contract.

## Run a complete native catchment without Warp

[The closed catchment](../examples/native_catchment.py) advances a 7 × 9
surface, three unequal soil layers, a 2D unconfined aquifer and a dissolved
tracer. It exercises all four compute paths in one Python process. Run

```bash
python -m examples.native_catchment --device arc --steps 100 --compare-cpu --report arc.json
```

For a quick test use three steps first. The example checks for FP64 and
device work in all four components. With `--compare-cpu` it repeats the
same run on the host and checks every final depth, face discharge, soil
pressure head, groundwater head and concentration in the three domains.
The comparison fails for a maximum absolute difference greater than 1e-8
in any field, in that field's units. The JSON file records the device,
adapter and driver when available, conservation errors and the differences
from CPU. It is written after both runs finish, including on a tolerance
failure. Use a new report path for each card.

On both Rust CPU and software Vulkan, 100 steps of 0.05 s gave a maximum
absolute water error of 8.53 × 10⁻¹⁴ m³ and maximum stepwise relative solute
error of 1.96 × 10⁻¹². The short test checks transfers and inventories.
These numbers measure numerical conservation on synthetic inputs. They
do not qualify a catchment calibration or GPU performance.

The example prescribes infiltration, uses the last accepted water table
to set the pressure at the bottom of the soil and transfers both upward
and downward leakage to the aquifer. These are sequential updates with
one-step lag at the lower soil boundary. A new soil pressure becomes
the next input only after the surface, groundwater and tracer commit.

### Native soil producer

`DARCY_WARP_PACKAGE.solvers.native_richards.RichardsSoil` implements an
independent mixed-form Richards equation with van Genuchten retention,
Mualem relative permeability (pore connectivity 0.5), harmonic face
conductance and modified Picard iterations. It uses backward Euler with
no compressible storage. Surface and lateral integration units are metres
and seconds. The grid is fully active and orthogonal with no-flow sides.
The lower boundary accepts unit-gradient drainage, a pressure head or
a specified flux. Flux is positive downwards and pressure head is relative
to the boundary face.

Construct the solver with `grid`, `theta_r`, `theta_s`, `alpha` (1/m),
`n`, `ks` (m/s) and `device`. Coefficients are scalars or complete top-down
3D fields. Call `step(pressure_head, start_time=..., end_time=..., top_flux=...)`.
The pressure input is top-down. Specify physical `zmax` and `zmin`
concentrations for boundary inflows. The returned `step.packet` can be
passed as `richards` to a hydraulic trial. Its public interval uses upward
z. Reversing the layer order and the vertical sign occurs once at that
boundary. The nonlinear solve, water-balance check and packet validation
must all succeed. A failed trial leaves the supplied pressure intact.

The public interchange can also receive accepted external volumes from
other schemes, including BDF2. This implementation does not assert
numerical equivalence to private RichardsWarp or use private source code.

## Run surface flow without Warp

For a coarse masked grid with closed edges use the Rust local-inertia solver
with the same public source, depth, face-volume, stepping and checkpoint
methods used by the live adapter. The example below continues from the
groundwater model built in the direct example above.

```python
from DARCY_WARP_PACKAGE.solvers.native_surface import LocalInertialSurface
from DARCY_WARP_PACKAGE.floodwarp_coupling import advance_floodwarp
from DARCY_WARP_PACKAGE.hydraulic_coupling import HydraulicSession

surface = LocalInertialSurface(
    ny=m.ny, nx=m.nx, dx=m.dx, dy=m.dx, active_mask=m.active_host,
    bed_elevation=1.71, manning_n=.035, device=m.device,
)
surface.set_water_depth(depth=.30)
water = HydraulicSession(m, initial_head=2.)
step = advance_floodwarp(
    session=water, surface=surface, grid=water.groundwater_grid,
    surface_bed=1.71, remaining_time=.05,
    solve_arguments=dict(K_field=1., zbot_field=0., ztop_field=5., sy=.25),
)
print(surface.compute, step.trial.head.mean())
```

The single-step solver accepts rectangular cells. Direct coupling requires
the same square grid as the groundwater solver. The host applies prescribed
rain, other input and capped infiltration in m/s. The device handles
staggered momentum, vector Manning friction, donor limiting and continuity.
Each step returns actual integrated net and absolute volume diagnostics via
`get_cumulative_face_volumes()`. The native solver enforces a gravity-wave
CFL bound even on explicit fixed steps. It has no local timestepping, open
edges, structures, Green-Ampt law or subgrid mode. The public FV solvers
remain available through the external adapter.

Native FP64 friction uses the exponent 7/3. To reproduce the observed
FloodWarp 0.3.0 and Warp 1.17 reference coefficient, specify
`floodwarp_exponent=True` (2.3333332538604736, evaluated in FP64).
In that mode, 25 fixed steps on an 11 × 17 uneven bed with variable
roughness, rainfall, infiltration and inactive cells matched public CPU
FloodWarp to within 1e-12 for depths, discharges and cumulative volumes.
Both the Rust CPU and Mesa software Vulkan versions were checked.

## Advance a running public FloodWarp solver

For live coupling install the extension in the Python 3.14 environment with
public FloodWarp 0.3.0, its Warp dependency and the Python dependencies at
the top of this guide. Run from `native/`.

```bash
maturin develop --locked -m rust/dw-python/Cargo.toml --features vulkan
DW_TEST_DEVICE=vulkan-software python -m pytest -q rust/tests/test_live_floodwarp.py
```

[The integration test](../rust/tests/test_live_floodwarp.py) is a complete
example. With `surface` initialized and the grids and clocks aligned, each
call advances one CFL-limited step. All surface times are seconds.

```python
from DARCY_WARP_PACKAGE.floodwarp_coupling import advance_floodwarp

step = advance_floodwarp(
    session=water, surface=surface, grid=grid, surface_bed=bed,
    remaining_time=0.05,
    solve_arguments=dict(K_field=1., zbot_field=0., ztop_field=5., sy=0.25),
)
print(step.trial.end_time, step.iterations)
```

The adapter owns the public rain and infiltration rate fields. Supply their
background values on every call in m/s, including zeros. The live surface
receives groundwater return through rain and groundwater withdrawal through
infiltration. Its built-in source counters include these exchanges. Use
`step.trial.exchanges` for the shared ledger. Each correction starts at the
same checkpoint and uses the new horizontal face volumes. FloodWarp evolves
momentum, wetting and source accounting. The driver requires unmodified
source amounts and a common duration. A failed correction or failed solute
step restores the surface and discards the groundwater trial.

Use a coarse, globally stepped domain without additional source laws,
structures or open boundaries. Enable cumulative face volumes for LI.
External Richards packets must match the actual interval. For transport
pass the transport solver and a `groundwater_inventory(head)` function that
returns the physical mobile water in m³ per cell, shaped `(1, ny, nx)`.

The public `li`, `fv1`, `fv1_hancock` and `fv2` solvers passed live CPU
tests with both CPU and software Vulkan groundwater and solute solves. Each
case rejected two trials, then completed three steps with signed exchange
in both directions. The closed water and relative solute errors stayed
below 1e-10 m³ and 1e-10 respectively. This test uses Warp in FloodWarp.
The separate numeric packet interface keeps Warp out of the native process.

## Optional Warp comparison

In a separate test environment that also has NVIDIA Warp installed, run
`DARCY_FLOAT=float64 DW_TEST_DEVICE=vulkan-software python -m pytest -q rust/tests/test_warp_parity.py`
to compare native heads, storage, horizontal fluxes and external rates with
DarcyWarp's Warp CPU solver on a heterogeneous grid. Choose `arc` on that
hardware. The comparison covers a semismooth Newton solve with a river and
a frozen-storage Picard solve. Warp is only used as the reference here.
