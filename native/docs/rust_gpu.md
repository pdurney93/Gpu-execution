# Experimental native Rust GPU backend

The native 2D solver can run FP64 multigrid on a Vulkan compute device.
[CubeCL](https://github.com/tracel-ai/cubecl) compiles the Rust kernels
to SPIR-V at run time. The executable needs neither Python nor NVIDIA Warp.
The existing CPU build stays the default and has no GPU runtime dependency.

## Try a model

Use a current stable Rust toolchain, a system linker, and a Vulkan driver
with shader double precision and CubeCL native SPIR-V support. From the
repository root run

```bash
cd rust
cargo build --release --locked -p dw-cli --features vulkan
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
| `vulkan` | Hardware Vulkan adapter with native FP64 |
| `vulkan-software` | Explicit CPU Vulkan adapter such as Mesa lavapipe, for correctness tests |

The hardware path targets compatible NVIDIA, AMD and Intel drivers on
Linux and Windows. Device capabilities determine support. There is no
FP32 fallback or Apple target. On a multi-adapter machine, CubeCL accepts
a selector such as `CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(1)'`.
Check the adapter name in the output. A missing driver, unsupported
device or failed kernel ends the run. Use `--device cpu` to run on the host.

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

The CLI records the requested `device`, worker and device setup in
`init_s`, and the timed solve (including first-use compilation and data
transfers) in `solve_s`. The `gpu` object records the adapter, driver, precision,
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
convergence and validation. See the [manufactured Poisson test](../rust/dw-gpu/tests/vulkan.rs)
for direct use, or pass `Some(&mut gpu)` to `Model::solve_on` for native
groundwater acceptance checks. Layered 3D flow, routing, adjoints and
the Python extension are outside this experimental path.

## Verification

The following commands run from the repository root. They require no
Python packages or live MODFLOW installation. The Rust tests that need
a driver are ignored by default. The script explicitly enables them.

```bash
# On a physical GPU
bash rust/check-gpu.sh vulkan

# On a Linux CPU with a Vulkan loader and mesa-vulkan-drivers
DW_TEST_FULL=1 bash rust/check-gpu.sh vulkan-software
```

The script compares the CPU and Vulkan head arrays to within 1e-7 m
and also checks both against saved MF6 heads to within 1e-3 m.
It covers all five profiles at 50 × 50. Set `DW_TEST_FULL=1` on
either command to include a 1,000 × 1,000 V-FCG solve. It also exercises
a manufactured screened Poisson equation, an exactly zero residual,
odd and even boundaries, disconnected regions, a 1,000-fold conductivity
contrast, general heads and transient operator changes. Negative tests
cover bad stencils, failed readback, stalled iterations and changes to
prescribed values. Run the host tests separately with
`cargo test --manifest-path rust/Cargo.toml --locked --workspace`.

### Software Vulkan results

These are correctness checks on Debian 13 x86-64 with Mesa lavapipe
25.0.7 (llvmpipe, LLVM 19.1.7), CubeCL 0.11.4 and Rust 1.100.1.
The debug CLI used four host workers and the saved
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
buffer regions with explicit barriers. The resulting V-FCG and K-FCG
shader variants from the 50² runs passed `spirv-val` after reassembly
of CubeCL's logged SPIR-V with `spirv-as --target-env vulkan1.3`.
Recheck the generated modules and rerun the numerical tests when changing
the pinned compiler version.
