> Historical notes for archive/cubecl-static (1527845). The active solver is documented in [direct finite volumes](../rust/vulkan-solver/README.md). Commands below refer to that archive.

> Historical qualification at or before 5b04ed0. The application crates
> and their commands were retired in ffb541d. Use the
> [DarcyWarp CLI and direct worker](../../README.md) for current runs.

# Experimental native Rust GPU backend

The native 2D solver can run FP64 multigrid through Vulkan, CUDA or
ROCm. [CubeCL](https://github.com/tracel-ai/cubecl) compiles the same
Rust kernels for the selected device at run time. The executable needs
neither Python nor NVIDIA Warp.
The existing CPU build stays the default and has no GPU runtime dependency.

## Try a model

Use a current stable Rust toolchain, a system linker, and a Vulkan driver
with shader double precision and CubeCL native SPIR-V support. From
`native/` run

```bash
cd rust
cargo build --release --locked -p dw-cli --features vulkan
target/release/dw --list-vulkan
target/release/dw --probe vulkan
f=../tests/fixtures/unconfined_2d/truth_50x50.npz.lzma
target/release/dw "$f" --device vulkan --threads 4 --check
target/release/dw "$f" --device cpu --threads 4 --check
```

The first build compiles a sizeable shader compiler stack. The first solve
also compiles kernels for the selected adapter. The same binary accepts
[the native NPZ and NPZ.lzma inputs](rust_cpu.md#native-2d-solver),
including steady and transient confined and unconfined problems, inactive
cells, prescribed heads and general-head conditions. `--output heads.npy`
writes the same FP64 data as the CPU command. `--check` requires saved
reference heads. Independent physical acceptance checks run even without it.

| Device option | Execution |
| --- | --- |
| `cpu` (default) | Existing native Rust solver |
| `arc` | Intel Arc via Vulkan, preferring a discrete FP64-capable adapter |
| `vulkan` | Hardware Vulkan adapter with shader FP64 |
| `cuda` | NVIDIA CUDA runtime, first visible device |
| `rocm` | AMD HIP runtime, first visible device |
| `vulkan-software` | Explicit CPU Vulkan adapter such as Mesa lavapipe, for correctness tests |

The Vulkan path targets compatible NVIDIA, AMD and Intel drivers on
Linux and Windows. CubeCL needs Vulkan buffer device addresses and the
Vulkan memory model with device scope in addition to shader FP64. There is no
FP32 fallback or Apple target. On a multi-adapter machine, CubeCL accepts
a selector such as `CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(1)'`.
Check the adapter name in the output. A missing driver, unsupported
device or failed kernel ends the run. Use `--device cpu` to run on the host.

### Intel Arc and FP64

Use the same `--features vulkan` build. From `rust/` run

```bash
target/release/dw --list-vulkan
target/release/dw --probe arc
target/release/dw ../tests/fixtures/unconfined_2d/truth_50x50.npz.lzma --device arc --check
DW_TEST_FULL=1 bash check-gpu.sh arc
```

Look for `intel_arc: true` and `shader_float64: true` in the adapter
list. The selector checks Intel's vendor ID (0x8086) and looks for
Arc, DG2 or BMG in the driver name. It prefers discrete cards and verifies
the actual adapter again at startup. A system with a different brand of
discrete GPU can still use an integrated Arc. If the driver uses a
different name, check its identity in the list and use the explicit
`CUBECL_WGPU_DEFAULT_DEVICE` selector with `--device vulkan`.

Here FP64 means double-precision floating-point arithmetic. A 64-bit
operating system or integer support alone is insufficient. Opening a GPU
runtime dispatches a small kernel that divides 1 ± 2⁻⁴⁰ by 2 and checks
both results exactly after readback. The standalone probe reports
`"fp64_probe":true` on success. It tests precision and the driver path.
The model tests check the multigrid kernels and water balance.

* **Arc B-series (Battlemage)** has hardware FP64 in
  [Mesa's Xe2 device definitions](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/intel/dev/intel_device_info.c).
  Check that the installed Vulkan driver exposes it.
* **Arc A-series (Alchemist)** can require driver emulation. Some Linux
  [Mesa ANV drivers](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/intel/vulkan/anv_physical_device.c)
  offer an optional [software FP64 setting](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/intel/vulkan/anv_drirc_gen.py).
  To test it for one invocation use
  `fp64_workaround_enabled=true target/release/dw --probe arc`.
  Apply that same environment setting to the list, solve and test commands
  if needed. Emulation can be slow. The application never enables it
  automatically.

The driver may expose the same capability for native and emulated FP64.
If the capability is missing or the probe fails, the Arc solve stops.
Physical Arc hardware has yet to be tested.

### Optional native vendor builds

On a compute node with a CUDA or ROCm driver, build the corresponding
Cargo feature and select it explicitly. For example, from `rust/` run

```bash
cargo build --locked --release -p dw-cli --features cuda
target/release/dw --probe cuda
f=../tests/fixtures/unconfined_2d/truth_50x50.npz.lzma
target/release/dw "$f" --device cuda --check
```

For AMD use `--features rocm` and `--device rocm`. Features can be
combined, for example `--features cuda,rocm`. The native vendor runtimes
add a C++ build step and CubeCL's LLVM bundle download. Use `--locked`
to keep the compatible LLVM bindings in the workspace lockfile. The Vulkan-only
build does not need the vendor SDKs. To control device visibility use the
vendor's environment variables, such as `CUDA_VISIBLE_DEVICES` or
`ROCR_VISIBLE_DEVICES`. The combined CUDA and ROCm binary was built
on Linux x86-64 and tested for missing drivers. The offline tests below
exercise compilation. Driver loading and kernel execution still require
physical hardware validation.

## What runs where

The host assembles the fine operator, coarsens the grid and uploads
each frozen system. The GPU performs the weighted sweeps, five-point
stencil products, residuals, restriction, prolongation and coarse PCG.
It also computes the second K-cycle visit and energy correction, and
the flexible conjugate gradient directions and reductions where selected.
All five [solver profiles](rust_cpu.md#solver-profiles) share the CPU
profile settings, including the existing rounding of smoothing weights.
The reduction order differs across backends. Compare numerical tolerances
and fluxes when checking agreement.

Within a frozen solve the device keeps all levels and Krylov vectors
between convergence checks. At each check the host reads the fine
solution, rejects altered boundaries or non-finite values, and recomputes
the fine residual in Rust. The host retains nonlinear relaxation, storage
updates, stopping criteria and water accounting. Each new linearisation
reloads the operator and resets the search direction. Grids with six or
fewer cells in either dimension use the existing CPU band solver.

The CLI records the requested `device`, worker and device setup including
the precision probe in `init_s`, and the timed solve (including remaining
first-use compilation and data transfers) in `solve_s`. The `gpu` object
records the adapter, runtime, Vulkan driver when available, precision,
number of frozen systems uploaded and completed batches. It is null on
CPU runs. A band-only solve reports zero GPU batches. `--threads` controls
host workers.

## Reuse with another model

[CycleBackend](../rust/dw-core/src/kcycle/backend.rs) accepts a hierarchy
of symmetric five-point stencils, an initial vector, a right-hand side
and cycle settings. There are no groundwater data structures in that
interface. Each level gives a row width, free-row mask, diagonal, and
nonnegative east and south weights. A free equation uses the diagonal
times the unknown minus the weighted neighbours. Supply zero weights on
the exterior. Each successive dimension is half the previous one,
rounded up. Non-free fine values come from the initial vector, and
coarse corrections have homogeneous boundaries.

Call `Gpu::begin` once per operator or RHS change and `Gpu::advance` for
each batch, with the `CycleBackend` trait in scope. The caller owns
convergence and validation. See the [manufactured Poisson test](../rust/dw-gpu/tests/compute.rs)
for direct use, or pass `Some(&mut gpu)` to `Model::solve_on` for native
groundwater acceptance checks. The [native Python solver and hydraulic coupling](native_coupling.md) use
the same backend. For layered flow see the sparse path below.

### Surface flow

The [native local-inertia solver](native_coupling.md#run-surface-flow-without-warp)
also uses `dw-gpu`. Rust callers supply post-source depth, bed, squared
Manning n and two planes of normal discharge to `dw_core::surface::LocalInertia`.
Its `advance(Some(&mut gpu))` method runs three checked passes followed by
independent host cell balances. `advance(None)` uses the CPU reference.

### Richards flow

The [native soil producer](native_coupling.md#native-soil-producer) accepts
dense top-down fields in `dw_core::richards::Soil`. It uses the sparse
backend below for every modified Picard pressure correction. Constitutive
updates, matrix assembly, line search and checks on the actual retention
change and integrated face volumes remain in host Rust.

### General sparse equations

[System](../rust/dw-core/src/sparse.rs) in `dw_core::sparse` accepts
a square FP64 matrix in compressed sparse row (CSR) format. Use zero-based
int32 offsets and column indices, a nonzero diagonal in each row and finite
vectors. Duplicate entries are summed. Supply a right-hand side, an initial
guess and `Controls`. Call `System::solve` for host execution or
`Gpu::solve_sparse` with `SparseBackend` in scope. The Python extension
exposes `darcywarp_rust.NativeCompute(device, threads).solve_csr(offsets,
columns, values, rhs, initial)` for flat contiguous NumPy arrays.

Restarted GMRES uses diagonal right preconditioning and two passes of
modified Gram-Schmidt. The GPU keeps the matrix, basis and solution vector.
Sparse products, updates and block reductions run on the selected device.
The host reads partial sums during orthogonalisation, solves the small
triangular system and checks the true residual at every restart. These
synchronisations can be expensive. No speedup has been established.
An exact initial guess needs no dispatch. A failed solve returns an error
without publishing a candidate solution.

### Layered 3D DarcyWarp

Use `create_solver(dim=3, backend="rust-native", device="arc", ...)` with
the existing [layered NPF API](rust_cpu.md). The general sparse backend
solves the packed groundwater Jacobian and its transpose. The host retains
the flow laws, river and drain switches, sources, channel routing, Newton
line search, preconditioner scaling and convergence checks. An auxiliary
unknown per reach carries upstream discharge through the linear solve.
The host independently reapplies the original Jacobian with these variables
eliminated. A failed check rejects the update. Replay workspaces share
the selected device and keep separate physical states.

`backend="rust-native", device="cpu"` selects the same sparse algorithm
for host testing. The previous `backend="rust", device="cpu"` path retains
its PCG and multigrid-preconditioned FGMRES algorithms. Diagonal scaling
can require many iterations on difficult layered problems. Device memory
depends on both nonzero count and restart size. Inspect `info["compute"]`
for the actual target and Krylov iterations. A converged initial state can
require zero linear solves.

The integrated model accepts `Session(..., backend="rust-native", device="arc")`.
It uses the new backend for groundwater linear solves and their adjoints.
Land, soil and irrigation work stays on the Rust CPU backend. For a synthetic
example, run this from `native/` after [building the Python extension](native_coupling.md).

```python
from examples.integrated_hydrology import experiment

simulation = experiment(backend="rust-native", device="cpu")
for step in simulation.run():
    print(step.seconds, step.budget.residual)
```

## Verification

### Compile kernels without a GPU

Building the CLI compiles the host code. These tests also compile all
24 device kernel variants with representative device properties. They
run without a driver. From `native/` run

```bash
cd rust
cargo test --locked -p dw-gpu --features vulkan --lib offline
# Also check the binary modules if SPIRV-Tools is on PATH
DW_SPIRV_VAL=1 cargo test --locked -p dw-gpu --features vulkan --lib offline
# Optional vendor toolchains
cargo test --locked -p dw-gpu --features cuda,rocm --lib offline
```

The tests check for the Float64 capability in Vulkan SPIR-V, FP64
instructions in NVIDIA PTX (sm_80) and double precision in LLVM IR plus
an AMDGPU code object (gfx90a). These checks passed on Linux x86-64.
They cannot establish numerical accuracy or throughput on a card.

### Run the numerical tests

The following commands run from `native/`. They require no
Python packages or live MODFLOW installation. The Rust tests that need
a driver are ignored by default. The script explicitly enables them.

```bash
# On a physical GPU
bash rust/check-gpu.sh vulkan
# Select arc, cuda or rocm to test a specific vendor.

# On a Linux CPU with a Vulkan loader and mesa-vulkan-drivers
DW_TEST_FULL=1 bash rust/check-gpu.sh vulkan-software
```

The script compares the CPU and selected device head arrays to within 1e-7 m
and also checks both against saved MF6 heads to within 1e-3 m.
It covers all five profiles at 50 × 50. Set `DW_TEST_FULL=1` on
either command to include a 1,000 × 1,000 V-FCG solve. Use `DW_TEST_LARGE=1`
to add the 3,000 × 3,000 two-axis dispatch case. Allow several GB of host
memory and a longer run for this optional test. The suite also exercises
a manufactured screened Poisson equation, an exactly zero residual,
odd and even boundaries, disconnected regions, a 1,000-fold conductivity
contrast, general heads, transient operator changes and a two-period storage history
with an analytic solution. Negative tests
cover bad stencils, failed readback, stalled iterations and changes to
prescribed values. Run the host tests separately with
`cargo test --manifest-path rust/Cargo.toml --locked --workspace`.

### Software Vulkan results

These are correctness checks on Debian 13 x86-64 with Mesa lavapipe
25.0.7 (llvmpipe, LLVM 19.1.7), CubeCL 0.11.4 and Rust 1.100.1.
The CLI used four host workers and the saved
[unconfined fixtures](../tests/fixtures/unconfined_2d). The differences
are maximum absolute head differences in metres. The last two columns
give the maximum cell and model budget ratios relative to the allowed
error. Each must be at most one. All component checks passed too.

| Grid | Profile | Cycles | Batches | vs Rust CPU (m) | vs MF6 (m) | Cell ratio | Budget ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50² | v-fcg | 66 | 33 | 7.95808e-13 | 4.42656e-06 | 6.69974e-03 | 4.88218e-03 |
| 50² | k-fcg | 128 | 128 | 1.62004e-12 | 1.02966e-05 | 3.27848e-02 | 8.73411e-02 |
| 50² | v | 92 | 46 | 1.05160e-12 | 4.42620e-06 | 6.69895e-03 | 4.88122e-03 |
| 50² | k | 253 | 253 | 4.26326e-13 | 1.01609e-05 | 4.14967e-02 | 9.20819e-02 |
| 50² | v-input | 178 | 178 | 8.81073e-13 | 1.02227e-05 | 3.30044e-02 | 8.68380e-02 |
| 1000² | v-fcg | 70 | 35 | 2.00089e-11 | 9.04787e-06 | 1.22950e-02 | 4.30856e-04 |
| 3000² | v-fcg | 118 | 59 | 7.56017e-11 | 6.62592e-07 | 1.62025e-02 | 1.59691e-03 |

The 50² cases used a debug build, the 1000² case agreed in debug and
release, and the 3000² case used release. At 128 lanes per workgroup,
nine million cells require more than 65,535 groups. This case exercised
dispatch across two axes and compared every output cell.

The driver ran the actual SPIR-V on the CPU. Hardware compatibility,
speedup, memory limits and the best GPU cycle profile remain unmeasured.
Start with a small model on each target card. Record its driver, profile,
cycles, budget ratios and head errors before comparing timings. For a
larger stress case see the [high-contrast comparison plan](rust_dev_validation.md#gpu-cycle-comparison).

### Implementation limits

The coarse PCG kernel uses a single workgroup and is intended for small
bottom grids. A shallow hierarchy with a large bottom grid can leave
most of the GPU idle. Readback at each convergence check and the host
operator refresh can also dominate small or rapidly changing solves.

CubeCL 0.11.4 generated an invalid SPIR-V workgroup pointer for a shared
FP64 slice during development. The reduction now uses disjoint storage
buffer regions with explicit barriers. All 24 generated SPIR-V variants
passed `spirv-val --target-env vulkan1.3`. Recheck the generated modules
and rerun the numerical tests when changing the pinned compiler version.

### FP64 dot products and projection

Rust callers can allocate a `gpu_execution::reduction::TiledDot` workspace
once per vector length. `dot(x, y, result)` writes one scalar. For a squared
norm pass the same vector twice. `project(w, basis, next, coefficient, result)`
updates w by fused multiply-add with the negative coefficient. It writes the
dot product of the updated vector with `Some(next)`, or its squared norm
with `None`. Pass references, including mutable references to w and result.
Chain calls by alternating two one-element buffers. All operands must
belong to the same device. Shape checks precede any update.

The CPU and Vulkan paths use an explicit order. Zero-pad each 256-term
tile and reduce eight groups of 32 with strides 16, 8, 4, 2 and 1. Keep
eight FP64 partials per tile. Each of 256 final lanes adds tiles 256 apart
in ascending order, adding the eight partials in each tile left to right.
Reduce the final lanes by the same tree and eight-way ordered sum.
A fixed 32-wide subgroup can exchange values by shuffle. A shared-memory
implementation reproduces the order on other supported Vulkan devices.
On the shuffle path an integer exclusive scan gives each invocation its
rank. One invocation per subgroup claims a disjoint 32-entry slice with
a shared integer counter. The slice determines both the source rows and
the partial slot, so scheduling cannot permute the FP64 operations.
This avoids an invalid SubgroupId member decoration in CubeCL 0.11.4.
The cancellation fixture exercises both trees on the GTX 1050.
A product or projection uses two dispatches and no host scalar transfers.
It has its own rounding contract. Checked Warp kernels and existing Rust
reductions retain their previous order and do not select this path.

Run the cancellation test and a steady allocation benchmark with a
physical FP64 adapter. Replace the index after checking device selection.

```sh
DW_TEST_DEVICE=vulkan:0 cargo test -p gpu-execution --features vulkan --lib \
  projection_matches_cpu -- --ignored
cargo run -p gpu-execution --release --features vulkan --example tiled_dot -- vulkan:0 1000003 20
```

### Packed FP64 operator and fused product

`PackedStencil::new(&device, &order, &links)` validates the static
logical-to-packed row permutation and signed neighbour IDs before upload.
For n rows and k directions, the neighbour of packed row t in direction
j is `links[j*n+t]`. A value of -1 omits the edge. A value of -2
represents a homogeneous exterior correction. Opposite edges can have
different weights. Rebuild the object if topology or permutation changes.

`PackedStencil::with_prescribed` accepts a count of distinct exterior
sites. Encode site p as `-2-p`. The constructor checks every signed
index against the supplied count. All these sites have zero correction.
Physical kernels can look up the actual values through `links()` and
normalization kernels can reuse `order()`. Both are read-only borrows
of the uploaded buffers. Keep the stencil alive through graph replay.
The original constructor still rejects indices below -2.

Supply one buffer with k planes of weights, a diagonal shift plane and a
divisor plane in packed order. These values can change on device between
calls. The caller owns finite-value and nonzero-divisor checks. For each
edge accumulate weight times centre then subtract weight times neighbour
as ordered FP64 fused operations. An exterior edge contributes only the
centre term. Finish with the diagonal shift times the centre and divide
by the supplied scale. `apply` transforms a packed input to logical order.
`apply_dot` uses the same result in registers to form a dot with a logical
vector. It accepts the reusable `TiledDot` workspace and a one-element
result buffer. Two dispatches produce both outputs. These typed routines
are independent of the checked Warp compiler and its packet ordering.

`residual_norm_squared` takes the same packed input but a logical RHS
in place of the dot partner. It writes the true residual `b - A*x` in
logical order and returns its squared norm in slot zero. The remaining
slots are preserved. On Vulkan the row kernel also supplies the first
reduction stage, avoiding an action buffer pass and a second residual
read. The stopping decision remains with the caller.

The example consumes a small binary interchange format. Write the eight
ASCII bytes `FP64ELL1`, n and k as little-endian u32, the n permutation
and k*n link entries as little-endian i32, then the following little-endian
FP64 arrays in sequence. Supply (k+2)*n coefficients, n packed inputs,
n logical dot partners, n expected logical results and the expected
scalar. The example checks every bit after each timed sample and
alternates fused and separate products. Use an FP64 Vulkan device.

```sh
cargo run --release --locked -p gpu-execution --features vulkan \
    --example packed_stencil -- vulkan:0 input.ell 20
python platform/benchmark_packed_product.py input.ell cuda.json --repeat 20
```

The optional Python control needs NVIDIA Warp and a CUDA device. It
captures one operator and one reduction. Both timers include one final
wait. Neither timed interval includes upload, download or verification.

### Frozen two-colour V-cycles

`TwoColourCycle::new(&device, &levels, bottom_pairs)` validates a
preassembled bipartite hierarchy, uploads coefficients and allocates
all work vectors. `apply(&rhs, &mut x)` starts from a zero correction,
overwrites x and performs no host readback. Reuse the plan when the
right hand side changes. Rebuild after any matrix or transfer change.
The API supports CPU and physical Vulkan targets.

Pack the first colour before the second. For each row subtract weighted
neighbour values from the diagonal product. Direction-major links must
connect opposite colours or equal -1 for an absent neighbour. A
prescribed value contributes through the diagonal and right hand side.
The constructor rejects same-colour edges, invalid diagonals, missing
or duplicate children and out-of-range indices. The caller supplies
the Galerkin coefficients and selects the transfer gains.

Each level sweeps red then black. The final black rows satisfy their
equations, so only red residuals enter the ordered aggregate sum.
The restriction input consists of planes of child indices, one entry
per coarse row with -1 padding. The constructor inverts this map for
prolongation. Apply the scaled correction to red rows and sweep black
then red. The bottom level initializes red and runs the requested
number of black/red pairs. This algorithm assumes exactly this colour
and sweep order. It is independent of the Warp importer.

For an FP64RB01 file from the [native test](https://github.com/pdurney93/DarcyWarp/blob/97b669cad14bd7a62370f140fe3c5f2aabab666f/vulkan/README.md#exporting-a-matched-operator-probe)
use the following controls. The example requires the relative infinity
error of the complete correction to be at most 1e-12 and exact replay
within each backend. It reports bit differences between backends.
This stage check does not establish nonlinear convergence.

```sh
cargo run --release --locked -p gpu-execution --features vulkan \
    --example two_colour -- vulkan:0 first.rb 20
python platform/benchmark_two_colour.py first.rb cuda.json --repeat 20
```

### Ordered projection passes

`TiledDot::dot` and `PackedStencil::apply_dot` write element zero of
a nonempty result vector. Use this to seed `TiledDot::project_passes`
with the dot of the current vector and the first basis vector. Supply
an ordered basis, a positive pass count and room for
`passes * basis.len() + 1` FP64 values. Each update forms the next
dot after its own fused subtraction, including at pass boundaries.
The last product is the squared norm. The prefix contains all
coefficients in pass order. Extra slots are untouched.

This explicitly selected operation validates all dimensions and device
sessions up front. It avoids a scalar readback per projection and leaves
the order of the two-stage tree unchanged. Summing pass contributions
and choosing stopping and recovery policy remain the caller's job.

### Integrated linear comparison

The `flexible` example takes a common file prefix for FP64ELL1
(`.ell`), FP64RB01 (`.rb`) and FP64FS01 (`.fs`) and solves the
complete equation using the shared API. The [native exporter](https://github.com/pdurney93/DarcyWarp/blob/09d6bbf56e433ab57471b843107e3ed800a5b8c9/vulkan/README.md#exporting-a-matched-operator-probe)
creates all three in one invocation.

```sh
cargo run --release --locked -p gpu-execution --features vulkan \
    --example flexible -- vulkan:0 /tmp/first 6
```

The operator and preconditioner are frozen. V and Z are distinct,
their resident columns allocated on first use. A column runs two
modified Gram-Schmidt passes. The host consumes the completed column
for FP64 Givens rotations and stopping. Back substitution precedes
correction accumulation. The solver explicitly recomputes the true
residual after each correction, tightens a misleading estimate and
checks stagnation and iteration limits. Reference vectors never
supply the initial guess or determine when to stop. After timing, a
separate host face-difference evaluation checks the norm against the
same absolute target. The example also checks column and restart
counts, relative infinity error of the correction and bitwise replay.
This benchmark isolates a preassembled linear equation. The checked
interpreter, model preprocessing, nonlinear globalization and physical
acceptance are outside this interval.

Run the matching conditional CUDA graph with Warp 1.17 and a checkout
of DarcyWarp dev on the Python import path. For example, from this
repository's root, after creating the three files on the same device,

```sh
PYTHONPATH=/path/to/DarcyWarp DARCY_FLOAT=float64 \
  python platform/benchmark_flexible.py /tmp/first /tmp/control.json --repeat 6
```

This invokes DarcyWarp's `RestartedFGMRES3D` with the fixture adapters
from the packed product and two-colour controls. Normalization scatters
the scaled RHS directly into the fine level and the cycle writes into
Z. The true residual action shares the product kernel and discards its
partial sums. DarcyWarp recomputes the true residual with its own
reduction. The graph includes initial residual calculation, both
orthogonalisation passes, rotations, restart decisions and the final
copy. The timer includes the synchronization to read the scalar report.
Exclude round zero for setup and capture. The script rejects fallback,
skipped second passes, mismatched iteration counts, a failed independent
host residual and nonrepeatable output. The recorded CUDA pool high
water includes setup. This comparison uses the production graph logic
with frozen coefficient buffers and no model assembly.

For paired timings append one of the following arguments to the Rust
`flexible` command. Each round restores the zero correction and alternates
the order with ordinary dispatch. The executable independently checks
both corrections and requires bitwise repeatability across modes.

| Argument | Execution |
|---|---|
| `fused` | Fuse the explicit residual and squared norm at the end of each block. |
| `replay` | Record the V-cycle, product and two passes for each warmed column on Vulkan. |
| `batch2`, `batch4` | Prepare two or four columns per readback. |
| `replay4` | Reuse recorded groups of up to four columns on Vulkan. |

The first vector of a batch is normalized outside capture. Later
vectors consume the previous device norm and save the ordered FP64
products to disjoint ranges. A batch never crosses a restart or the
remaining work limit. The host processes the products in order and
stops at the first accepted estimate or breakdown. Extra columns can
only modify private scratch and unused basis slots. They do not enter
the correction. This requires the frozen, stateless preconditioner in
this example. A stateful or adaptive preconditioner could observe the
extra work and must use single columns unless it implements rollback.

The first ordinary solve determines the required basis extent. Recorded
batches round that extent up within the restart. Capture time is reported
separately. Buffers, including all coarse levels, are retained in one
workspace on a single client and stream. Rebuild it when replacing an
operand, topology or device. Shorter final batches fall back to ordinary
dispatch. The JSON records actual dispatched columns as `launched` and
accepted columns as `iterations`. Replay counts include only complete
recorded groups. This uses CubeCL command replay through the shared
runtime. It does not use the separate ash implementation.

### Complete steady diffusion example

The `diffusion` mode of `flexible` solves a static, masked, scalar
diffusion problem from the original Cartesian input. The standalone
executable uses the shared Vulkan device, FP64 products, packed operator,
two-colour cycle and command replay. It has no dependency on CUDA,
Python, a separate Vulkan solver or a frozen solution. For example, with
an input from the DarcyWarp native fixture exporter,

```sh
cargo run --release --locked -p gpu-execution --features vulkan \
    --example flexible -- vulkan:0 /tmp/input 3 diffusion /tmp/heads 24 4
```

The two optional numbers are the restart length (default 24) and the
maximum columns per batch (1, 2 or 4, default 1). All modes accumulate
four accepted corrections per pass in the original order. This consumes only
accepted Z columns and uses single-vector updates for the remainder.
The executable alternates ordinary dispatch and recorded batches,
requires bitwise identical solutions, and writes one little-endian FP64
value per free site in original linear order.

The input begins with `DWVK0001`, three little-endian u32 dimensions
(x fastest), and a byte per site (0 absent, 1 free, 2 prescribed). Six
full little-endian FP64 fields follow in order. They are the initial
field including prescribed values, net source, principal diagonal and
three positive-direction conductances. Flux equals conductance times
the difference of endpoint values. A missing face must carry zero
conductance. Every connected component of positive free-to-free
conductances must touch a positive prescribed face.

Rust builds the compact colour maps, validates the diagonal and
assembles the Galerkin hierarchy **on the CPU**. All eight corners
contribute to coefficient sums. Only the four red corners contribute
to restriction after the black sweep. Each face keeps a signed link
for physical differences. The correction uses zero exterior values.
The preparation runs once per input. Rebuild after changing geometry,
coefficients or boundary data. This example has no variable
conductances, storage, moving boundary switches or recovery solver.

Each outer step evaluates physical rows, throughflow, local balance
and the scaled RHS on device. The host checks the reduced scalars and
accepts a trial only on physical convergence or strict merit decrease.
A shortened step always starts from the last accepted field. The cap
is 50, with at most 20 trials. FGMRES must meet a recomputed residual
of 1% of the starting norm for each correction. Final acceptance
requires all local gates, equivalent RMS at most 1e-6 and either
physical RMS at most 1e-12 or relative imbalance at most 1e-11.
Failure exits with an error. No physical audit uses the correction
stencil as a substitute for the flux calculation.

For matched trials build the release example and the separate DarcyWarp
native binary. In a Python environment with the DarcyWarp dependencies
run the following from the platform repository root.

```sh
export GPU_EXECUTION_FLEXIBLE=/path/to/release/examples/flexible
python platform/test_diffusion.py
DARCY_FLOAT=float64 DARCYWARP_PREP=numpy python platform/benchmark_diffusion.py \
    /path/to/DarcyWarp /tmp/comparison.json --case primary --repeat 3 \
    --shared "$GPU_EXECUTION_FLEXIBLE" --native /path/to/dw-vulkan
```

Use the feature/native-vulkan checkout for the controls. Select
`--case restart` for high contrast. The driver checks original CUDA
iteration counts, every true residual, endpoint agreement and the
independent physical audit. `--independent-only` omits the CUDA
comparison. The controls and shared executable run sequentially.
Exclude round zero for first-use pipelines, basis growth and capture.
Shared `setup_ns` includes `setup_cpu_ns`, uploads and workspace
creation. It excludes opening the device. Warm `wall_ns` starts after
restoration and ends after synchronization. It includes the Rust
Hessenberg work, line search and physical decisions. The repeated
solution readback and bit comparison are outside the numerical timer.
Peak logical buffer counts exclude driver pools and command storage.

For a regression run with the same input and expected arithmetic,
replace `--native /path/to/dw-vulkan` with
`--baseline platform/results/reductions-gtx1050/diffusion-primary.json`.
The driver re-exports the fixture and checks its hash, the existing
iterative graph control, every true residual, iteration counts and the
new independent physical audit. Output must match the verified shared
heads byte for byte. Only new shared timings are recorded. Use fresh
controls when the algorithm or arithmetic changes.
