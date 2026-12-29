# Rust CPU solver

> Historical qualification at or before 5b04ed0. The application crates
> and their commands were retired in ffb541d. Use the
> [DarcyWarp CLI and direct worker](../../README.md) for current runs.

> This reference describes the original CPU project. For this checkout,
> start in `native/` and follow the [GPU guide](rust_gpu.md). Historical
> tools and benchmarks link to the original personal fork.

## Native 2D solver

Build with a recent stable Rust toolchain, Cargo and a system linker.
The workspace defaults to [dw-core](../rust/dw-core) and
[dw-cli](../rust/dw-cli). Python, NumPy, Warp, a GPU and an installed MF6
executable are unnecessary for the following commands.

```bash
cd rust
cargo build --release --locked
cargo test --release --locked
f=../tests/fixtures/unconfined_2d/truth_1000x1000.npz.lzma
target/release/dw "$f" --threads 4 --check --output heads.npy
target/release/dw "$f" --threads 4 --hclose 1e-6 --check
target/release/dw "$f" --threads 4 --cycle v --check
target/release/dw "$f" --threads 4 --cycle v-input --check
target/release/dw "$f" --threads 4 --cycle k --check
```

The executable handles square-cell, single-layer confined and unconfined flow with
spatial conductivity, fixed and general heads, impermeable inactive cells
and recharge. A schedule adds backward Euler time steps with uniform
recharge per period. Every step starts from the previous accepted heads.

For confined flow, select `Controls::confined()` in Rust or set the NPZ
`formulation` field to `confined`. The solver uses the full thickness
`b = top - bottom`, transmissivity `K b` and storage coefficient `Ss b`.
It allows pressure heads above the aquifer top and retains the fixed
transmissivity below that elevation. Use zero specific yield. Each step
requires linear convergence and an independent water check. The tuned
linear tolerances are `rel_tol=1e-11`, `abs_tol_min=1e-9` and
`dh_rms_tol=1e-7`. The CLI records zero Picard iterations for this mode.

For unconfined flow, the solver recomputes saturated thickness and the
specific yield and elastic storage secants at each Picard iterate. The
storage integral is split at the base and top of the aquifer. Steady
connected regions need a fixed head or positive general-head conductance.
Positive storage can anchor a transient region. At a storage
contact, a recharge or withdrawal that moves the head back into the layer
activates the one-sided specific-yield derivative. The final water check
still uses the exact storage change. The minimum saturated thickness
regularises transmissivity. It does not implement MF6 wetting and drying.

Use the [Rust API](../rust/dw-core/src/kcycle/unconfined.rs) to supply
in-memory arrays, including spatially variable recharge each time step.
`Model::solve` runs a steady problem and `Model::solve_step` takes the
previous heads in `initial_head`. Use `Model::solve_with` and `Conditions`
for optional storage and `GeneralHead` data. A positive factor on a free
cell multiplies the current transmissivity. A zero factor disables the
boundary. `Controls::default()` selects the tuned V-FCG solver, as does
the CLI. Use `Controls::input_defaults()` for the untuned starting values
with FCG disabled. Run inside `dw_core::worker_pool(n)?.install(...)`
to use multiple threads. The CLI defaults to the available CPU count capped
at four. The separate layered solver and its adjoint already have their
own multigrid implementation.

### Solver profiles

| CLI option | Multigrid | Nonlinear and linear controls |
| --- | --- | --- |
| `--cycle v-fcg` (default) | Flexible conjugate gradients with one V-cycle per direction | Tuned CPU V with two pre-sweeps and two post-sweeps in reverse order |
| `--cycle v` | One recursive visit per level with transpose restriction and bilinear prolongation | Tuned CPU profile below |
| `--cycle v-input` | Same V-cycle | Use the input solver settings and untuned defaults |
| `--cycle k` | Classic two-visit K-cycle with a Krylov correction | Use the input solver settings and untuned defaults |
| `--cycle k-fcg` | Flexible conjugate gradients with a classic K-cycle preconditioner | Input controls with reversed post-sweep weights |

The tuned V profiles use up to six levels, at least 64 cells and at least
four cells in each direction on the coarser grids, 30 coarse PCG iterations,
two Chebyshev pre-sweeps and a spectral interval of [0.1, 2]. The plain
`v` profile takes three steady or two transient post-sweeps. Both profiles
check every two cycles. Picard starts
with unit relaxation and a ceiling of one. The step cap and rejection
rules still apply. Both profiles override the input smoother and retain the convergence
tolerances. The optional
`--hclose` sets the maximum outer head-change tolerance in model units. Use
`v-input` for an explicit damping or smoothing choice. The fixture's
`solver_type` describes the original run. The CLI selects the cycle.

The accelerated profiles solve a zero-boundary correction problem with
the current residual. Each new direction is orthogonalised against the
previous one in the energy inner product. A new Picard linearisation
restarts this process. Fixed-size dot-product blocks are summed in index
order for repeatability across worker counts. The solver reuses grid
topology and work arrays and updates the operator at every linearisation.

With six or fewer rows or columns the first coarse grid would be too
narrow. All profiles use a banded Cholesky solve for the head correction
on these grids. The CLI counts these in `band_solves`, separately from
multigrid `cycles`. The nonlinear relaxation settings still apply.

Each multigrid linear solve checks its true residual and head changes on
the fine grid. An inexact inner solve can supply a Picard update under the head
change or head-equivalent residual rules. The final update must pass
`hclose`, the inner usability check and an independent flux calculation
with the updated transmissivity and storage. The maximum absolute cell
residual divided by its diagonal must be at most `min(hclose, 1e-6)`.
Every candidate also has to close the water budget for each cell, each
connected region of free cells and the model as a whole. These checks
run with or without `--check`. The allowed absolute residual is
`flow_atol + flow_rtol * scale`. By default `flow_atol` is 1e-8 in model
volume per unit time and `flow_rtol` is 1e-6. The cell scale is the sum of
absolute rates across faces, sources, storage and general-head boundaries.
The regional and global scales use the mean of gross external inflow and
outflow, including storage. Internal transfers cancel. Set the tolerances
in `solve_settings` to suit the model units. The CLI reports the largest
residual-to-limit ratios as `max_cell_ratio`, `max_component_ratio` and
`max_budget_ratio`. Each must be at most one. See the [CPU results](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/review/results.md).

### Model files and output

The driver reads C-order NPZ files, optionally XZ-compressed as
`.npz.lzma` or `.npz.xz`, with a 4 GiB unwrapped archive limit.
The checked-in steady fixtures are ready to run. All spatial fields
have shape `[ny, nx]`. Store metadata as scalar arrays.

| Inputs | Names and types |
| --- | --- |
| Both modes | Int32 masks `active`, `bc_mask` with values 0 or 1. FP64 `bc_values`, `k_field`, `bottom`, `top`, `initial_head` |
| Formulation | Unicode scalar `formulation` set to `confined` or `unconfined`. Required for schedules. Omission on a steady archive selects unconfined flow. |
| Steady | FP64 `rhs_recharge` in length per time. Unicode JSON `constructor_settings` containing `nx`, `ny`, `dx` |
| Transient | Int32 `nx`, `ny`, `n_periods`. FP64 `dx` and `ss`. FP64 `sy` is required for unconfined flow and zero or omitted for confined flow. FP64 `dt_days` is a positive scalar or a vector of `n_periods` positive durations. FP64 vector `recharge_rates` of length `n_periods` in length per day |
| General head | One Int32 `gh_mask` or `ghb_mask` with matching FP64 `_head` and `_width` arrays |
| Optional | Unicode JSON `solve_settings` as in the steady fixtures, optionally including `flow_atol` and `flow_rtol` |
| Only for `--check` | FP64 reference `heads` or `heads_per_period`. These arrays are read after solving |

For steady general heads, use one consistent prefix and a positive width
on each marked free cell. The conductance equals transmissivity times
`width * dx / (top - bottom)`. As in the steady MF6 comparison builder,
a prescribed head takes precedence where a mask crosses a fixed end.
For a transient schedule, active general heads require the Unicode
`ghb_conductance_mode` value `mf6_fixed_point` and positive FP64
`ghb_alpha` and `ghb_aq_thickness` scalars. The factor is then
`ghb_alpha * width * dx / ghb_aq_thickness`. The solver recomputes
conductance from its own heads on every iteration. Mixed aliases, invalid
geometry, inconsistent masks and unsupported boundary laws are errors.
The CLI reports the applied `ghb_cells` count and signed net
`mean_ghb_rate`, positive into the aquifer. Active input, prescribed,
calculated and checked reference heads must be finite with magnitude
below 1e20.

The presence of `recharge_rates` selects the transient reader. For an
existing regional validation archive run the following from `rust/`.

```bash
target/release/dw /path/to/mf6_transient_heads.npz.lzma --threads 4 --check --output weekly.npy
```

`--output` creates a new FP64 NPY file of shape `[ny, nx]` or
`[n_periods, ny, nx]`. The driver fails on a pre-existing output path,
invalid input, nonconvergence or a requested reference comparison with
any active head error over 0.001 m. No reference file is needed for a
normal solve. Standard output is JSON with elapsed seconds for loading,
solution, checking, writing and the total. Solution time includes worker
creation, initialization, hierarchy construction, nonlinear updates and
budget evaluation. Gross rates count signed free-cell recharge, boundary
faces, general-head flows and storage exchange. Positive `sy_rate` and `ss_rate` mean water
entering storage. The signed discrepancy is 100 times net inflow divided
by mean gross flow. The CLI reports both the cumulative discrepancy and
the worst absolute period discrepancy.

The native reader covers the two formats above. General MF6 and legacy
input files, the broader development packages and the optional Python
bindings use the separate workflow below.


## Run a dev workflow on the CPU

The development API can compile DarcyWarp numerical kernels to Rust. It uses
the same input files, package interactions, time stepping, acceptance tests
and returned models as the dev branch. Start in a Python environment with
a stable Rust toolchain and system linker on `PATH`. For example, from
the repository root on Linux with Rust 1.88 or later and Cargo, run

```bash
python -m pip install -e '.[test]'
python -m pip install --no-deps ./rust/dw-python
DARCY_FLOAT=float64 DARCYWARP_CPU_BACKEND=rust DARCYWARP_CPU_THREADS=4 python your_model.py
```

Pass `device="cpu"` in the model. Restart the Python process after
rebuilding the extension. Set the environment before importing DarcyWarp.
Rust models constructed by `create_solver` use up to four available CPU
workers from 62,500 grid cells upwards with the current extension. Smaller
models and compiler-only installations use one. An explicit `threads`
argument takes precedence over an enclosing `rust_cpu` scope, followed
by `DARCYWARP_CPU_THREADS`. The standalone context manager still defaults
to one worker. Single-worker kernel compilation requires `rustc` 1.77
or later. Multiple workers require the current `darcywarp_rust` extension.
The environment switch routes DarcyWarp's CPU kernel
submissions through Rust, including submissions by the imported model drivers.
Existing NumPy reference implementations keep their explicit selection.
The default device on some model classes is CUDA. The Rust option leaves
GPU launches on Warp.

To confine the change to a workflow in one Python context, enter the scope
before constructing the solver. Keep it active through any generator
iteration, accepted water replay, adjoints and checkpoint operations.

```python
from DARCY_WARP_PACKAGE import rust_cpu, run_sfr2
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

with rust_cpu(threads=4) as submissions:
    run_mf6_model("model", "results", device="cpu", precision="float64")
    for step in run_sfr2("legacy/case.nam", device="cpu"):
        print(step.head.shape)
print(submissions.most_common(5))
print(submissions.parallel)
```

These two driver calls illustrate independent inputs. Use the one that
matches the model. The counter records kernel submissions, including
commands prepared for replay. A cached graph can execute a recorded
command many times. Use a fresh model when switching execution modes
because a captured graph retains its original function pointers and worker
settings. After the scope exits, `submissions.parallel` reports completed
direct, ordered and transpose batches and the total number of logical lanes
in them. The counts include graph replays and concurrent work on the same
process-wide pool. Dedicated layered models have their own pools.

| Entry point | CPU execution |
| --- | --- |
| `with rust_cpu():` or `DARCYWARP_CPU_BACKEND=rust` | Run existing dev API calls and import workflows with Rust kernels. Explicit NumPy references stay on NumPy. |
| `create_solver(dim=2, backend="rust", device="cpu", ...)` | Dev 2D API including PCG, K-cycle, V-FCG, Picard, semismooth Newton and FAS |
| `create_solver(dim=3, backend="rust-dev", device="cpu", ...)` | Dev 3D API including Cartesian and layered flow, package updates, water receipts and full dev stream routing. Supply `nz` and `dz`. For layered NPF pass `implementation="fast", formulation="mf6_6_6_2_npf"`. |
| `TransportSolver`, `TransientTransportSolver`, `CoupledTransportSolver`, `ParticleTracker`, `ChannelParticleTracker`, `RandomWalkTransportSolver` | Pass `backend="rust", device="cpu"` to use their Rust kernels. The default in these constructors is NumPy. |
| `create_solver(dim=3, backend="rust", device="cpu", ...)` | Preserves the dedicated multithreaded layered FP64 extension by default. Explicit legacy, classic or Chebyshev selection uses the dev API. |
| `dw-core` in Cargo | Standalone layered FP64, calibration and integrated hydrology APIs described below |

Pass `threads=4` on any of the Rust model or transport constructors above.
An explicit count takes precedence over a surrounding `rust_cpu` context,
then `DARCYWARP_CPU_THREADS`, then one. A solver retains its selection for
subsequent calls. The hydraulic linearization inherits its model’s Rust selection. For a mixed
workflow, the process or context switch also covers components created
separately from a model, such as a local solver or heat transport. The [coupled tests](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/rust/tests/test_dev.py)
show constructor arguments, analytical head checks and accepted fluxes.

### Run the matching 2D V-FCG algorithm on Warp CPU

For a 2D FP64 CPU model built with the generic `create_solver` default,
`model.solve(...)` selects tuned V-FCG on eligible grids for both
confined and unconfined flow. This applies to both Warp and Rust.
The [confined and transient benchmarks](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/storage/README.md)
include comparisons against signed MF6 face flows and storage rates.
Rebuild the Rust extension to use the native storage operator. Older
extensions fall back to generated kernels for transient steps. For Picard
solves, the Python API manages the outer iteration and independent water
check. The standalone Rust executable does both natively.

To request the [measured settings](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/warp_comparison/README.md)
explicitly on Warp, use `device="cpu"`, `backend="warp"` and
`DARCY_FLOAT=float64` and pass the following options.

```python
from DARCY_WARP_PACKAGE.solvers.warp_v_fcg import v_fcg_options

options = v_fcg_options()
head, info = model.solve(
    formulation="unconfined", K_field=k, zbot_field=bottom, ztop_field=top,
    initial_head=initial_head, **options,
)
assert info["converged"] and info["physical_period_balance"]["accepted"]
print(info["linear_solver_type"], info["outer_iterations"], info["v_fcg_cycles"])
```

`inner_implementation="v-fcg"` alone selects the new inner solver and
retains the other caller settings. The helper also sets the hierarchy,
Chebyshev bounds, coarse PCG steps, relaxation, startup and check frequency
to the standalone profile. It returns a fresh dictionary on each call.
The Warp kernels use transpose restriction, bilinear prolongation and
reversed post-smoothing. They restart flexible CG whenever transmissivity
changes. The final water check includes a maximum head-equivalent residual
of `min(hclose, 1e-6)`. The automatic selection applies to the generic
Picard route. The caller's explicit controls take precedence. Request
`inner_implementation="classic"` or `"fast"` for the original K-cycle
paths. Explicit solve-time solver names also retain their original routes.
If a caller supplies a head-change cap without a startup mode, the
first capped update starts from the initial heads. Request
`unconfined_startup_mode="confined_pre_solve"` to precede it with a
linear solve.

For fixed transmissivity, use `implementation="v-fcg"` or the full
`v_fcg_options(confined=True)` profile. For a transient Picard step, use
`v_fcg_options(transient=True)` to start from the accepted previous heads.
The default host `solve_transient_2d_unconfined` history applies the
same choice per period. Explicit device profiles retain their existing
controls and adaptive stepping.

The transient operator adds `storage_coeff * dx**2 / dt` to the diagonal
and multiplies that contribution by `head_prev` for the right-hand side.
The two fields are recomputed for every Picard secant. Fixed and inactive
cells contribute zero storage. The coarser grids sum the diagonal over each
aggregate and solve for corrections. Only the fine grid receives previous
heads. Closed components require a positive storage term or a head datum.

The profile requires at least one free cell, at least seven cells along
each axis and positive active transmissivity. The generic 2D CPU route
retains its existing alternatives for general heads, strips and explicit
backend choices. CUDA selections are unchanged. Host preparation can
use NumPy alone with
`DARCYWARP_PREP=numpy`. The Warp solve does not require the Rust extension.
For layered NPF, the packed Galerkin V-cycle and the dense vertical-line
V or K preconditioners have their [own controls](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/docs/3D_CARTESIAN_NPF.md).

### What is compiled

The [compiler](../DARCY_WARP_PACKAGE/_rust/lower.py) uses the resolved
annotations and syntax trees of the package's existing kernel definitions.
It emits ordinary Rust functions, loops and arithmetic for those equations.
The [runtime](../DARCY_WARP_PACKAGE/_rust/runtime.py) calls `rustc` on
first use and reuses the compiled libraries. Source and binaries are
stored in `dw-rust` under the configured Warp kernel cache. The cache key
includes generated source, compiler version, target and compiler options.
Use a private writable kernel cache. Only install trusted model code.
Separate cold compilation from warm solver measurements.

The CPU engine handles strided Warp arrays and checks layout at compile
time and indices at run time. A captured CPU iteration replays the Rust
function through Warp's CPU command stream. The [scheduler](../DARCY_WARP_PACKAGE/_rust/ownership.py)
checks which cells or columns each lane can write. It also checks actual
array addresses and strides at launch and replay. Direct updates use
disjoint slices. For shared outputs the workers calculate contributions in
batches of up to 65,536 lanes, then apply them in the original order. This
retains the order of roundoff in sums and of repeated scatter writes. The [transpose implementation](../DARCY_WARP_PACKAGE/_rust/reverse.rs)
differentiates one local FP64 stencil at a time for the explicit dev
tangent maps. It accumulates repeated inputs and propagates seeds without
writing the primal arrays. Existing numerical acceptance and mass-balance
criteria apply unchanged.

Python still coordinates input, validation, model assembly, iteration and
output. This execution mode needs the pinned Warp 1.17.0 array, type and
graph APIs. It retains external library operations, including third-party
linear algebra and array utilities. It does not support arbitrary user
kernels, generic Warp Tape differentiation or exporting Rust CPU graphs.
An unsupported DarcyWarp kernel raises an error. There is no retry of that
kernel using Warp.

The same development packages are available at every worker count. The
[executor](../DARCY_WARP_PACKAGE/_rust/parallel.rs) reuses a Rayon pool
per requested size. Launches below 2,048 lanes per worker, unproven buffer
overlaps, non-contiguous views and dependency chains use serial Rust.
A small model may never reach a parallel launch. More threads can cost
time for small domains and models dominated by reductions. Use the
[threaded verification](rust_dev_validation.md#multiple-cpu-workers)
to distinguish kernel coverage from measured speed.

### Verify the development API

```bash
DARCYWARP_CPU_THREADS=4 bash rust/check-dev.sh -m 'not regional_parity'
DARCYWARP_CPU_THREADS=4 bash rust/check-dev.sh -m regional_parity
DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1 python -m rust.bench_dev --size 1000 --threads 4
```

The [paired comparison](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/rust/bench_dev.py) warms the kernel cache on a
100 × 100 grid, then times each fresh model's solve on identical saved
inputs. It checks convergence, active heads against MF6, byte equality of
the full head arrays and the nonlinear iteration count. Add
`--compare-kernels` to compare the batched classic FP64 K-cycle against
the original generated kernels. The extension caches faces for one linear
solve, recreates them when the operator changes and returns to the driver
at the existing fine-grid checks. `submissions.native_cycles` counts
these cycles. Set `DARCYWARP_RUST_KCYCLE=kernels` to bypass batching.
FP32, incompatible layouts and captured commands retain their original path.

The [inventory check](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/rust/check_kernels.py) asks rustc to type-check
each discovered kernel in FP32 and FP64 configurations with representative
overloads. The numerical tests separately exercise actual specializations,
budgets, head errors, replay and derivatives. The regional suite uses
MF6 6.6.2 on `PATH` and writes multi-gigabyte reference data under
`DARCY_WARP_PACKAGE/data/working_tests/`. CUDA-specific assertions require
a separate GPU run. See the [verification record](rust_dev_validation.md).

## Dedicated FP64 extension and standalone library

The [original plan](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/docs/rust_cpu_plan.md) and [run records](../benchmark_results/rust_cpu/)
describe the optimized layered implementation.

### CPU threads in the dedicated layered solver

Rust layered models follow the same worker selection as the 2D API.
Set `threads=1` for serial execution or an explicit worker count to
override it. The model and its replay workspaces share a Rayon pool.
For ensembles, count the threads used by all concurrent workers against
the available physical cores or CPU quota.

Large K replacements, dot products, red-black smoothing, restriction
stencils, PCG updates and FGMRES projections use this team. Threaded
nonsymmetric solves with at least 65,536 free rows can also use a
shared 24-byte-per-row face index for forward and transpose actions.
The index is allocated on first use. The serial path needs no extra index.
Reduction blocks and per-row face order are independent of the worker count.

Conductance links are reused while K is unchanged. Storage and boundary
derivatives still refresh the multigrid diagonal. Nonlinear residuals,
component checks, parameter-gradient accumulation and the separate
Python acceptance audit still include serial work. See the
[native timing and memory audit](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/efficiency/README.md)
and the [earlier end-to-end measurements](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/audit.md).

## Install the optional Python extension

Use Python 3.10 or later and a current stable Rust toolchain with Cargo
(Rust 1.88 or later for slice chunking). In an activated virtual environment
at the root of the `feature/rust-cpu` checkout, run

```bash
python -m pip install . ./rust/dw-python
```

Installing just `.` keeps the existing Python package and requires no Rust
compiler. The extension builds separately with maturin. Python still imports
the Warp dependency for existing model types and reference checks. A CUDA
device is optional. The Rust crates build against the committed Cargo lock
file and public dependencies.

The numerical library runs without Python. Try the
[five-cell calibration](../rust/dw-core/examples/five_cells.rs) directly.

```bash
cd rust
cargo run --release --locked -p dw-core --example five_cells
```

After pulling changes to this branch, rebuild the extension with
`python -m pip install --no-deps ./rust/dw-python` and restart any Python
process that loaded the old extension. The adapter and extension share a
version-specific calling convention.

## Native model setup

You can use the same setup code from Cargo or through `build_from_layers`.
The [five-cell example](../rust/dw-core/examples/five_cells.rs) constructs
the model and its stresses entirely in Rust. Run `cargo doc --no-deps -p dw-core`
from `rust/` to browse the library API locally.

| Rust entry point | What it prepares |
| --- | --- |
| [`Model::from_layers`](../rust/dw-core/src/setup.rs) | Layer interfaces, active, prescribed and pass-through masks, three K axes, barrier faces, red and black rows and the first active receiver in each column |
| `Model::boundary` and `Model::stress_table` | Checked dense fields, stable sparse entry order, reducing wells and segmented EVT |
| `Model::prepare_period` | Scalar or cell storage, previous heads, stream links and split fractions, signed cell and well rates, recharge and gross throughput |
| [`Model::march`](../rust/dw-core/src/sequence.rs) | A sequence of variable timesteps, source multipliers, recharge and well schedules with channel storage carried forward |
| `Model::exchanges` and `Model::forcing_transpose` | Accepted face fluxes, prescribed and general-head exchanges, residuals and the transpose of the well and recharge map |
| `Model::update_log_k` and `Prior::combine` | Conductivities relative to the original model and a weighted log-parameter penalty and gradient |
| [`Terrain::from_dem`](../rust/dw-core/src/terrain.rs) | Limited terrain slopes, residual relief, storage breakpoints, native sills, Manning coefficients and one-way outlets |
| [`Projection::new`](../rust/dw-core/src/projection.rs) | Overlap weights between rectilinear grids, recharge volumes, their transpose and the root-zone clearance check |

Dimensions and cell coordinates use zero-based layer, row, column order.
Supply three full conductivity slices in x, y, z order to `from_layers`.
A `Period` takes volumetric cell rates in `rhs`, depth rates in `depth`,
flattened coordinate triples in `wells` and one signed volumetric rate per
entry in `rates`. Scalar fields have length one. Positive timestep lengths
require a previous head. Use `prepare_period` then `solve` for a single period.

Python retains owned inputs for the independent audit. It handles array
shapes, exact binary checks before casting, public entry formats, and
existing package objects. The default audit separately reconstructs signed
and gross sources and the recharge map, compares them cell by cell, then
evaluates the independent physical residual. Numeric updates validate only
the affected fields. Changing the grid or masks requires a rebuild.

### Optional Rust preparation for Warp

Keep `backend="warp"` to run the Warp solver. The same extension can prepare
its host arrays before the CPU or CUDA solve. The choice is independent of
`DARCYWARP_CPU_BACKEND`.

| `DARCYWARP_PREP` | Host setup |
| --- | --- |
| `auto` (default) | Use the Rust builders if the installed extension includes them. Otherwise use NumPy. |
| `rust` | Require the updated extension. An absent or older extension raises an import error when setup is requested. |
| `numpy` | Use the original builders for comparison or troubleshooting. |

Rust prepares the FP64 planar inverse diagonal and coarse fields, layered
DIS face pairs, recharge receivers, NPF neighbour tables and packed
multigrid rows, colours and parent indices. Warp retains the solve and
device allocation. Python validates inputs, builds layer geometry and
identifies pass-through endpoints. The original builders still handle
unsupported input layouts, FP32 planar fields, width-only general heads
and layered faces needing extended exponent range in all modes.

From the repository root, after installing the extension, run

```bash
DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1 python -m rust.bench_warp_setup --output warp_setup.json
python -m pytest -q rust/tests/test_warp_prepare.py
```

These are median wall times from [seven paired runs](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/warp_setup.json)
on a shared AMD EPYC 9V74 CPU with a four-core quota, Python 3.12.14,
NumPy 2.3.1, Warp 1.17.0 and a release build of the extension. Each mode
had one warm-up and ran first on alternating repetitions. Construction
includes the solver object and its build call. Updating K uses an existing
layered model. The timings exclude input generation and the first solve,
including any hierarchy work deferred to that solve.

| Warp CPU operation | NumPy | Rust | Speedup |
| --- | ---: | ---: | ---: |
| Build a 1,000 × 1,000 planar grid | 147.2 ms | 70.4 ms | 2.09× |
| Build a 5 × 448 × 448 layered grid | 368.7 ms | 214.5 ms | 1.72× |
| Replace the three conductivity fields | 290.9 ms | 134.7 ms | 2.16× |

The comparisons in `test_warp_prepare.py` cover array values, signed source
cancellation, inactive and fixed receivers, unequal cell widths, skipped
layers, and independently checked heads after K changes. CUDA timings and
device parity still require GPU hardware.

## Solve and calibrate

This example computes the loss for two observations of the same cell.
It returns the head field, diagnostics and derivative with respect to one
log conductivity multiplier per cell.

```python
import numpy as np
from DARCY_WARP_PACKAGE import create_solver

shape = (1, 1, 5)
with create_solver(dim=3, backend="rust", device="cpu", threads=1,
                   nz=1, ny=1, nx=5, dx=1.0) as m:
    m.build_from_layers(
        z_interfaces=np.broadcast_to([[[1.]], [[0.]]], (2, 1, 5)),
        kx_field=1., ky_field=1., kz_field=1., active=True,
        bc_mask=np.array([[[1, 0, 0, 0, 1]]]),
        bc_values=np.array([[[1., 0., 0., 0., 0.]]]),
    )
    loss, grad, h, info = m.log_k_objective(
        np.zeros(shape), [(2, 0., 1.), (2, 0., 2.)], prior_weight=0.1,
        acceptance_mode="independent",
    )
    np.testing.assert_allclose(h.ravel(), [1., .75, .5, .25, 0.])
    np.testing.assert_allclose([loss, grad.flat[0]], [.625, 5/32])
    assert info["independent_acceptance"]["independent_accepted"]
    print(m.budget()["flux"][..., 0])
```

The control multiplies all three original conductivities by `exp(z)` on
every evaluation. It always uses the fields from the last build. The loss is
half the sum of squared weighted errors plus half the squared norm of
`prior_weight * z`. Observations use zero-based, C-order flat indices, a
target and an inverse standard deviation. The optimizer can use any
parameterisation by applying its own pullback to the returned gradient.
`log_k_gradient` evaluates the data term at the accepted state.

### Inputs, signs and state

* Arrays use (layer, row, column). Interfaces have one additional layer.
  Scalar values broadcast to a field. For rectangular cells specify
  `dx` per column and `dy` per row. Use consistent length and time units.
* `rhs` and individual WEL entries are volumes per time, positive into
  the aquifer. Areal `R_field` has units of length per time. It reaches the
  uppermost active cell after multiplication by column area. Repeated well
  entries retain their identity even when signed rates cancel.
* `solve()` returns heads and diagnostics. The layered Rust default,
  `acceptance_mode="native"`, checks physical convergence inside Rust.
  Set `acceptance_mode="independent"` for a second evaluation using the
  DarcyWarp physical reference. Check `info["independent_audit_performed"]`
  before reading the optional `info["independent_acceptance"]` report. All timings reported
  for checked forward solves include independent acceptance. The setup
  benchmark explicitly times a native zero-iteration solve separately.
* `budget()` returns rates. Positive `flux[..., 0:3]` runs toward increasing
  column, row and layer index, respectively. A vertical pass-through exchange
  is stored on its upper cell. Positive `storage` means accumulation.
  `chd` is injection by fixed heads. Positive `ghb`, `drn`, `riv`,
  `reducing_wel` and `evt` are outward. `residual` is the signed net inflow
  on free cells. `recharge` and `wel` are already in `source`.
* `update_K_fields`, `update_recharge`, `update_wel_entries`, `update_rhs`
  and other parameter changes invalidate bound derivatives and budgets.
  Rebuild for a new grid or mask. A failed solve on unchanged inputs
  preserves the accepted state. An input update invalidates that state
  until the next accepted solve. Save the old controls when using a line
  search. A failed coupled interval rolls back the complete session.
* Confined symmetric systems use PCG on unscaled free rows with a symmetric
  red-black multigrid cycle and a true scaled residual check. Nonlinear flow,
  long vertical connections and stream coupling use FGMRES with backtracking
  Newton updates. Diagnostics expose iteration counts, trials, physical RMS,
  the worst residual, relative cell imbalance, head correction and timing.
  The optional `polish_fraction` requests further residual reduction after
  acceptance. It cannot admit a step that failed the specified tolerances.
  Ungrounded components fail explicitly, including balanced singular systems.

### Tangent, adjoint and transient history

After an accepted solve, `op = m.linearize()` binds the physical Jacobian.
`op.jvp(direction)` applies the tangent and `op.vjp(head_weights, fields=...)`
applies the transpose. `op.action(seeds, fields, reverse=True)` accepts
simultaneous head and flux seeds. The derivatives include the direct
dependence of output flows on parameters. A previous solve's operator becomes
stale on update or acceptance. Call `op.refresh()` after the next solve.
`op.restore(op.checkpoint())` replays on separate native storage. Checkpoints
belong to the creating model and conductivity version. The Rust core also
checks that identity on restore, even when a constant head would satisfy
both the original and modified operators. A replay workspace shares immutable
geometry, conductivities and face data until a conductivity update. It owns
its own solver state and multigrid scratch space.

| Field | Meaning and array layout |
| --- | --- |
| `conductivity`, `flux` | Cell shape plus a final x, y, z coordinate |
| `source`, `fixed`, `ghb_head`, `ghb_conductance`, `ss`, `sy`, `previous` | Cell-shaped inputs |
| `recharge`, `wel` | Areal depth rate on the horizontal grid and signed rate per well, respectively |
| `stress` | Controls in DRN, RIV, reducing WEL, EVT order. Four slots per record, one output rate per record |
| `hfb` | One control per horizontal barrier |
| `head`, `ghb` | Cell-shaped outputs |
| `sfr` | Per-reach controls in order of inflow, lateral, rain, bed K, Manning n, old upstream and old downstream discharge. Outputs are depth, outflow, gain from the aquifer and inflow |

Stress controls use (conductance, elevation) for drains, (conductance,
stage, bottom) for rivers, (maximum, lower, upper) for reducing wells and
(maximum, surface, extinction depth, surface fraction) for EVT. Unused
slots are zero. Internal EVT knots are fixed. The forward stream report
adds numerical release and Courant number to the four differentiable
columns. Reach order follows the public network.

Use `solve_transient_npf` for a sequence of positive step lengths, optional
RHS factors, separate recharge, WEL and reach schedules and a starting head.
It returns each accepted head and the period diagnostics. With the default
`acceptance_mode="native"` and no `sfr_forcing` override, a single extension
call advances the whole schedule. That path holds stream inputs fixed, carries stored endpoint
discharges between periods and rolls the entire run back on failure. The
stepwise path for independent checks or changing SFR inputs retains the
last individually accepted step. Source factors multiply only the base
cell RHS. Recharge and signed well rates are applied separately.

An individual
`solve(transient=True, head_prev=..., dt=..., ss=..., sy=...)` also defines
a template for the bounded-memory trajectory objective.

```python
# With a built model m and previous head h0
m.solve(transient=True, dt=.25, head_prev=h0, ss=1.e-5, sy=.15)
out = m.history_gradient(
    [(.25, 1.), (.5, .75), (.25, 1.2)],
    [(0, 2, 8.1, 2.), (2, 2, 8.2, 2.)], block=2
)
print(out["cost"], out["gradient"]["source_factors"], out["replayed"])
```

This reduced objective starts from the template's **previous** head and
channel state. Each pair contains duration and a multiplier on the **entire
assembled volumetric source**, including signed wells and recharge. Other
controls stay fixed. The general schedule driver applies `source_factors`
only to its separate RHS. Use the per-step operator for arbitrary changing
packages, as in the [Freyberg inverse](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/freyberg/adjoint.py).
Observation tuples prepend the zero-based step. Gradients include shared
physical fields, initial heads, initial channel endpoints and each source
multiplier. The native objective saves block starts, replays each step once
and reverses windows of snapshots. The reverse pass uses the final state
of each replayed window directly. A block length near the square root of the
step count limits retained states. Its internal steps use native residual
checks. Tests compare them with independently audited forward histories.

## Coupled recharge and demand

Use the existing [integrated model](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/docs/integrated_hydrology.md) with
`Session(..., backend="rust", threads=1)`. The example runs from the checkout.

```python
from examples.integrated_hydrology import experiment
from examples.integrated_uncertainty import compare

s = experiment(backend="rust", storage=1.)
result = s.delay_gradient([(10, 0, 12., 2.), (11, 1, 11.45, .75)])
print(result["gradient"])  # loss derivative per day of delay at each soil pixel
for step in s.run():
    print(step.start, step.land.recharge.sum(), step.budget.residual)
for summary in compare(count=8, seed=137, backend="rust", workers=2):
    print(summary)
```

A Rust session shares its groundwater pool with the terrain and irrigation
calculations. On large domains, surface levels, face fluxes, soil updates
and allocation across different wells can run concurrently. CFL limits,
water transfers and priority groups keep their original summation order.
`workers` in an ensemble counts concurrent realisations. `threads` sets the
worker count within each Rust session. Budget for both when combining them.

Rust computes the subgrid kinematic-wave fluxes, donor-limited run-on,
infiltration, evaporation, soil stores, percolation, delayed drainage,
irrigation request, allocation and groundwater exchange. The Rust backend
builds terrain from the original DEM and reuses the same conservative
overlap weights for recharge and its adjoint. NumPy terrain and SciPy
weights are prepared on demand for reference use. Python supplies the
timeline, crop, weather and soil inputs, feedback iteration, independent
ledgers, restart files, ensemble orchestration and optimisation. Coupled interval transfers are volumes in m³. Surface steps
use seconds, soil parameters use mm and days, aquifer rates use m³/day.

`delay_gradient` leaves the session at its starting time. It differentiates
the accepted exponential drainage update on the native soil grid and applies
the transpose of the recharge projection and the coupled aquifer and stream
adjoint. It counts rate-capped drainage and rejects vadose capacity limits,
drainage switches, adaptive retries and head-dependent delivery. It retains
a snapshot per observed interval through the final observation. Use paired
ensembles for these feedback paths, discrete irrigation triggers, quotas,
wetting transitions and other unqualified land controls.

## Standalone library coverage limits

The dedicated layered entry point supports the fast layered `mf6_6_6_2_npf` formulation.
It handles confined and convertible cells, anisotropy, nonuniform widths,
inactive and pass-through cells, HFB, fixed and general heads, wells,
drains, rivers, segmented EVT and acyclic stream routing. Each stream
package can contain either active reaches or prescribed stages throughout
(`reach_status=-1` for every reach). Active reaches use a bracketed
implicit root. Prescribed stages require no channel storage. Groundwater
exchange uses the wetted bed conductance and the head clipped at the bed
bottom. Losing reaches can exhaust their supply. In that case the reach
reports zero depth and zero discharge, and its exchange is limited to the
available inflow. Both modes exclude diversions and in-channel evaporation.
Gradients are local to the selected physical branches. Stage is a prescribed
input outside the seven differentiable stream controls.

For layered models with prescribed stages the native FGMRES preconditioner
uses a vertical line V-cycle. It coarsens the horizontal directions, refreshes
the face conductances at each Newton iterate and includes the donor derivative
on the diagonal. Other models retain the cached saturated hierarchy. For Rust
struct literals use `Channels.fixed_stage` with one stage per reach in public
order, or `None` for the active routing mode. The corresponding `Reach`
field is an optional scalar. Rebuild the Python extension before using this
input. See the [Hāwea runner](https://github.com/Lincoln-Environmental/DarcyWarp/blob/hawea-mf6-adjoint/benchmark_results/hawea/run_rust.py).

For 2D features outside the native solver, legacy formulations, complex stream networks,
refinement, transport, heat and particle tracking, use the dev workflow
above. The standalone library has a smaller API.
See the [validation commands and limits](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/README.md)
before using the results in a calibration.
