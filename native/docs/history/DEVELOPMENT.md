# Execution engine development log

## Starting point

The fast-forward from `d54d8e6` to `37d28af` on main retained 21 commits.
The baseline importer generated 215 functions out of 1,370 top-level kernel
definitions with `WARP_FLOAT=f64` at the following dev revisions.

| Production package | Revision | Translated | Top-level kernels |
|---|---|---:|---:|
| DarcyWarp | 10ce6aef75b41f269d7f4dff00efab61d30a47b2 | 110 | 461 |
| RichardsWarp | c33641ce4f9fc1166476f0b906fe3c7b56762791 | 49 | 365 |
| floodwarp | 702f1b1e577822534adecbacc3862561b2f753ef | 55 | 513 |
| SHANZ | 45a41d0f4faad6367f81224555ad6398aaac9c81 | 1 | 31 |

These counts use the importable packages, excluding repository examples and
tests. Vendored copies count in their respective packages. All four generated
crates passed CPU type checking. Vulkan type checking failed on constant
receivers for floating-point maximum in two crates. The original DarcyWarp
confined PCG case (17 by 13 cells, 100 m spacing, T = 50, R = 0.00025)
converged in 39 iterations on Warp 1.17 CPU. The initial converted build
stopped at the NaN check during diagonal setup.

## Inventory

Run `WARP_FLOAT=f64 cargo run --locked -p warp-import -- inventory PACKAGE report.json --build cpu`.
Use a fresh path per build. The sibling `report.crate` contains generated
source and must remain with the original project's permitted users. The JSON
includes per-definition status, direct call dependencies, annotations,
registration sites and operation counts. Nested and custom kernel decorators
are reported separately from ordinary top-level declarations. Dynamic Python
can register more functions at runtime. Static detection cannot enumerate every
possible specialization. Null denotes unmeasured evidence. Compiling the
entire generated crate does not prove device dispatch or numerical agreement.

## First automatically translated model

Inventory commit `92d329b` counts 463, 365, 529 and 31 production kernels
respectively (1,388 total). These include two nested and 16 custom definitions.
215 compiled in four CPU crates. The initial inventory reported two host-only
parse errors for Python 3.14 exception lists. The updated inventory handles
simple bare name lists without modifying the source.

After adding floating classification, comparison promotion, scalar read/write
and vector declarations, the PCG iteration count matched but maximum head
error was 0.87446 m. A writable NumPy CPU staging view was losing recharge.
The bridge now reconciles escaped CPU views at operation boundaries.
The unmodified PCG model then ran through ten distinct automatic translations.
Both Rust CPU and Mesa lavapipe Vulkan converged at iteration 39 with
maximum absolute head error 1.71e-13 m, RMS 6.23e-14 m and relative L2
3.89e-16. The maximum difference over the full residual history was
2.73e-12. The timing harness retains the model's tolerance and also requires
the same iteration count and a close match to the reference fields.

Set `DARCYWARP_ROOT` to the trusted checkout, `WARP_REFERENCE_PYTHON` to a
Python executable with Warp 1.17 and `WARP_TEST_PYTHON` to one with model
dependencies. Both must have NumPy. Run on Linux from this repository.

```bash
DW_TEST_DEVICE=vulkan-software WARP_RESULTS=outputs/pcg \
  cargo test --locked --release -p warp-import --test production -- --ignored --nocapture
```

The test writes reference and converted JSON, launch counts, timings, error
metrics, the reference state and a project-specific extension into the output
directory. Keep outputs local. Select cpu or arc for the other test targets.

## Resident storage and reductions

Added raw device allocation, typed fills, same-session range copies, zero-length
logical storage and a bounded, exact-size scratch pool. The pool retains up to
32 released allocations or 256 MiB per session. Call `Device::trim_scratch`
to release them. `Device::stats` and `wp.device_stats(device)` report logical
allocation bytes (including retained scratch), peak, data transfers, dispatches
and syncs. They exclude driver memory, scalar bindings and setup probes.

The 32-way fixed tree uses coalesced reads and avoids native floating atomics
and a CubeCL 0.11.4 workgroup pointer lowering problem. For 1,033 values the
tree needs three dispatches including the final accumulator. Nine additional
reductions reused 18 scratch buffers and performed no new allocations, transfers
or synchronizations on Mesa software Vulkan. Signed and unsigned integer OR,
negative maxima, infinity, NaN, initial accumulator values, empty inputs and
partial copies are covered. The tree changes rounding order. Scalar reductions
still use a full map buffer and do not handle arbitrary atomic scatter.

## Packed arrays and multiple source roots

`1c9d8f8` changed PCG's reduction order. The software Vulkan run still used
39 iterations. Maximum head error was 2.56e-13 m. The 239 scratch hits,
80 readbacks (including convergence and residual monitoring) and 43,720
peak logical bytes are for the 17 by 13 case with history enabled.

The initial packed regression used an unchanged production FGMRES module,
31 rows out of 73, an empty mask and a nonempty mask. Gather, scatter and
masked copy matched on Warp CPU, native CPU and software Vulkan. Packed maps
are checked before use. Validation reads a device map once per applicable
version, and writes invalidate cached checks. Duplicate scatter destinations,
negative indices and out-of-range indices fail before any stores. Arbitrary
computed scatter destinations remain unsupported.

Use `warp-import build FILE OUT_DIR vulkan --also FILE2 --also DIR3`
to make one registry from disjoint projects. Importing native declarations
never runs CUDA snippets. The optional linear module can construct an operator.
Calling its external BiCGSTAB solver raises an unsupported-operation error.

## Cross-project differential check

`f0ee09c` built an isolated extension from five source modules. The
same synthetic input sequence ran ten original dev kernels from four
projects in each interpreter. Four surface kernels supplied scaled rain,
predicted depths, a scalar maximum and per-cell peaks. The coupling kernel
shared the surface source buffers. Two subsurface kernels mixed concentrations
and advanced a time increment. Three groundwater kernels gathered, scattered
and masked the packed values. Five repeated source intervals on a 7 by 11
grid and a 31-row packed map gave zero maximum difference in all 12 checked
arrays on both CPU and software Vulkan versus Warp CPU. This is a selected
kernel sequence. It does not establish full solver support in the other
three packages.

## Adapter selection

`vulkan:N` selects the Nth non-CPU Vulkan adapter. Software requires
`vulkan-software`. The generic device checks FP32, storage bindings and
workgroup size at setup. The first FP64 binding or kernel requires FP64
capabilities and a successful arithmetic probe. The native hydrology backend
requires FP64 and storage barriers when opened. An advertised type can still
be emulated by the driver. Free VRAM is unavailable through the current
adapter API and reported as null. Device limits, available memory and the
32-bit per-buffer byte range all constrain large grids.

## Helper resolution and first release run

The extension now resolves a whole source module, including local constants,
array aliases, typed scalar helper overloads and nested pure calls.
The generated code forms the registry key. A test confirms that editing a
helper invalidates the extension. CPU and Mesa executed the same helper
test. The adapter report from `ad4e3bd` identified only Mesa software
Vulkan, with a 128 MiB storage binding limit.

A single release solve and sync of the 221-cell confined problem took
0.335 s with Warp CPU, 0.156 s with Rust CPU and 1.262 s with Mesa
software Vulkan. All converged in 39 iterations. The runs included first
dispatch and concurrent build load. These figures are diagnostic only.

## Structure bindings

After `5245cc3`, aggregate CPU builds succeeded for 152, 63, 68 and
3 kernels respectively (286 of 1,388). Local `wp.struct` parameters
now flatten accessed fields in declaration order with typed read/write
bindings. Scalar and array fields, including an uninitialised unused field,
passed the isolated Python test on both CPU and Mesa. Imported or nested
structs and arrays of structs remain unsupported.

## Independent grids and multigrid

`afb1a45` added structure bindings. Buffers now carry optional row-major
shapes. Direct writes must cover every launch axis, while inputs can have
different ranks and shapes. The source is responsible for guarding dynamic
neighbour reads. The launcher checks rank, owner and direct extents.
Thread-indexed writes cannot also read neighbours from the same binding.
Integer division follows Warp's native signed truncation. Local names
assigned on both sides of a branch can be used after the branch.

The original confined K-cycle solver ran with three levels (221, 63 and 20
cells), PCG fallback disabled, and the original stopping criteria. All
21 distinct kernels dispatched. Warp CPU, Rust CPU and Mesa took 36 cycles.
The largest head difference from Warp was 1.706e-13 on both Rust backends.
Head RMS error was 4.354e-14 and relative L2 error was 2.715e-16. The largest
residual history difference was 1.104e-12. Mesa recorded 9,615 dispatches,
2,050 scratch hits and 76 readbacks, including the model's convergence
checks. The external production regression exercises both confined solvers.

## Portable execution plans

`f8387ac` brought CPU builds to 177 + 86 + 95 + 4 = 362. All four
generated projects separately passed Vulkan cargo check. A shared Cargo
target directory had initially reused metadata between conversions. The
checks were repeated after touching each generated root and confirming
all four source paths in Cargo output. Generated package names now include
a source fingerprint while the library name stays stable.

`ScopedCapture`, `capture_launch`, `capture_if`, recorded launch commands,
copy, assignment, fill and zero operations passed isolated CPU and software
Vulkan tests. Replay submits the saved commands in order without running
the Python branch callbacks again. Conditions require a host decision and
one integer readback (4 bytes measured). This is a Rust submission plan.
It does not provide device-controlled indirect dispatch. Allocate buffers
before capture. Host reads and explicit sync inside capture are rejected.

## Specialisation and device control

After `1880ef3`, generic arrays can use FP32 or FP64 storage. Their
specialisations count as one definition. Overload selection checks actual
array types. Device bounds, guarded continue and break, while loops and
short-circuit guards passed CPU and Mesa tests. Each source now has one
line index. The build reports static translation time separately.

The seven-module differential sequence checked 32 arrays on Rust CPU and
Mesa against Warp CPU. Every maximum and RMS error was zero. The two added
FGMRES kernels used both precisions and both empty and nonempty masks.
Six original RichardsWarp Krylov kernels used one structure. Its solution
buffer was passed to SHANZ's relaxation step. The surface tests included
different x and y face shapes, free and closed boundaries and scalar control.
The four CPU aggregate builds reached 203 + 100 + 110 + 4 = 417 of 1,388.
This counts compilation only. The suite exercises selected paths in each
project, with two full solver runs in DarcyWarp.

## NumPy transfers and views

`e919d33` added both generic specialisations. The optional host now
uses contiguous byte transfers through already-locked bytemuck and PyO3
instead of constructing a Python number per element. Reshape, flatten and
contiguous views share storage and writable CPU mirrors. The host test
checks unchanged allocation and transfer counters, C-order byte strides,
sliced NumPy input, write propagation and alias protection. CPU and Mesa
passed. Arbitrary strided device slices are still unsupported.
`--test projects` reproduces the external 32-array differential check.

## Package dependencies

After `0b1b4cd`, the importer resolves direct package-local imports of
constants, array aliases, helpers and structures. Static translation and
runtime matching both use the resolver. The macro and build script track
the dependency paths. Tests changed an imported value alone and verified
stale-code rejection on Rust CPU and Mesa. Wildcards, dynamic imports,
Python search path hooks and transitive dependencies are outside this
resolver. The inventory records direct source dependencies.

## Convertible flow components and unconfined solve

`ecf1522` linked package declarations. Pure helper projections now
support local fixed vectors, multiple results and swaps. Row tables support
bounded columns and optional dense or packed indices. Duplicate writes and
negative or out-of-range rows fail before launch. The eight-module differential
test exercised 26 kernels. It checked 47 arrays including flux, conductance,
both derivatives, storage and tangent across dense and packed layouts.
The Rust CPU and Mesa arrays matched Warp CPU exactly.

The unmodified unconfined Picard K-cycle backend solved a 9 by 7 aquifer
with heads 25 and 24 m at the sides, zero bottom, K = 2 and R = 0.0001.
Both strict Picard and production acceptance passed after 10 outer iterations
with fallback disabled. Maximum head error was 1.422e-14, RMS 5.854e-15
and relative L2 2.380e-16 on both Rust backends. A separate 300 to 0 m
steep-gradient case with sloping bottom did not converge in 40 outer
iterations on the original Warp CPU solver. It is excluded from passes.
These solve tests do not establish full packed NPF or SFR solver support.

## Clean release measurements at 0b1b4cd

A fresh detached checkout built the importer in 45.59 s and the
Vulkan extension in 423.99 s using cached dependencies. Static discovery
and translation took 0.918 s of the latter. Single-process runs used
Python 3.14 with NumPy and the extension first on the import path for
the converted builds. Each timed run used a fresh interpreter. Times
include first dispatch. No other builds were running during the solves.

| 17 by 13 grid | Warp CPU | Rust CPU | Mesa software Vulkan |
|---|---:|---:|---:|
| PCG solve and sync (s) | 0.203 | 0.088 | 0.948 |
| PCG end to end (s) | 3.109 | 1.737 | 2.964 |
| K-cycle solve and sync (s) | 0.372 | 0.124 | 2.604 |
| K-cycle end to end (s) | 2.837 | 1.897 | 4.482 |

These timings are small-fixture diagnostics. They cannot establish a
hardware speedup. Production validation also uses a separate interpreter
without NVIDIA Warp installed.

## Interleaved vector arrays

After `003cd45`, the CPU inventory reached 215 + 115 + 118 + 6 = 454.
The next change added fixed-width vector arrays, constant component
access and checked row-major linearisation. A source array used to derive
a linear write must exactly match the launch grid. The Python test checks
FP32 pairs and copies with offsets in vector units. All five kernels in
the local-inertial coupling module ran, including a wet/dry cell pack,
face pack and both unpack operations. The cross-project test now covers
30 original kernels and 54 arrays. All were identical to the CPU oracle on
Rust CPU and Mesa. A depth and face-discharge round trip also passed.

## Logical tiles

`a0eca9e` added vector storage. The next pass recognised matched scalar
and tile stores and single-tile finalizers. A Rust invocation folds a
logical tile in lane order. Only converged, independent contributions with
explicit widths are supported. Nonpositive or partial tile launches fail.
The original mixed energy pair ran with width one in Warp CPU and width
eight in Rust CPU and Mesa. Both FP32 and FP64 inputs accumulated in FP64,
with a partially filled last span. No allocations, host transfers or sync
events occurred across either launch pair. An initial shape error in the
finalizer was fixed by checking the output after the fold. The 60-array
comparison passed on both backends. This ordered implementation has no
subgroup acceleration.

## Reduction dispatches

After `51629fc`, map kernels write an identity per lane before guarded
contributions, saving the temporary fill dispatch. Constant accumulator
indices support independent sum, subtraction, minimum, maximum and integer
OR channels, including several channels on one buffer. The importer still
rejects a consumed atomic return value, dynamic addresses and conflicting
operations on the same slot. CPU and lavapipe tests include out-of-bounds
indices, a masked three-slot reduction and non-finite values. The three
original groundwater cases passed on Mesa again. Confined PCG fell from
762 to 641 dispatches at the same 39 iterations.

## Measured execution

At `7a45091`, all four CPU crates built (233, 118, 127 and 10). All
four also passed Cargo checking with Vulkan enabled. These are build
checks. Shader execution is measured separately.

The two opt-in differential tests now record module, symbol, launch count
and a checksum of the resolved translation. Combine their converted JSON
outputs with a fresh package inventory using
`warp-import evidence package.json measured.json run1.json run2.json`.
Use the package directory, not its repository root, when creating the
inventory. The tool rejects changed translations, ambiguous declarations
and zero counts. Input must come from trusted test runs. FNV-1a is only a
change detector. The dispatcher compares the full translation. Validation
means the enclosing test passed. Each entry records the scope and device.
Null means no evidence. For example, both CPU and Mesa ran the same six
SHANZ functions in the 60-array test. Only six of ten compiled functions
had numerical run evidence. The cross-project test now traces both energy
launches too, bringing the trace to 32 distinct source kernels.

## Forward helpers and native intrinsics

Following `198c02b`, nested helpers can receive arrays and forward accessed
struct fields. Array access checks extend across helper calls. Returning
helpers are restricted to pure expressions and local computation. A
fallthrough procedure can write arrays. A hidden in-place neighbour write
is rejected. Nested struct members and arbitrary mutation remain unsupported.

The portable `wp.func_native` replacement mechanism recognizes only an
explicit forward host return. A zero-argument signed integer literal and a
single argument returned unchanged with matching type are supported.
A CUDA block using `#ifdef __CUDA_ARCH__` may have the host return in
its else branch or following its closing directive. The source is parsed
as data. There is no C++ execution, differentiation or inferred barrier.
The host branch must express the intended portable semantics. A width
return of one and identity reduction implement ordered single-lane
reductions when the application selects the non-CUDA launch shape. The
SFR barrier has no portable host return and remains unsupported.

All 23 FloodWarp vector kernels compiled. Its unmodified vector operations
ran on 1,031 entries with FP32, mixed and FP64 accumulation. Weighted
dots and norms matched Warp CPU. Five graph replays per precision caused
no new allocations, transfers or synchronization. The comparison now
includes 55 original kernels and 69 output arrays, all identical on
both Rust CPU and Mesa for these inputs. Only directly launched kernels
count in the trace.

## Portable FP64 math

After `17d9ce3`, four CPU crates built 239, 124, 131 and 11 definitions.
The standard GLSL extended instructions for logarithm, exponential and
power have no FP64 signature. The new FP64 shader path scales by powers
of two, uses an odd series for log and a reduced exponential series.
The CPU entry points use Rust's native functions. This is approximate
math. The differential test exercises 279 input pairs, including negative
bases, signed zeros, infinities, NaNs and exponent limits. It exposed a
CubeCL boolean comparison lowering failure and early overflow near
exp(709.78). Both are fixed. Maximum observed relative errors on Mesa for
log, exp, power and log2 were 1.58e-16, 6.96e-14, 8.22e-15 and 2.19e-16
respectively. These are sample results, not global bounds. No floating
point type is narrowed. True subnormal support still depends on the driver.

Added coverage for tuple annotations, pure helper loops and explicit
boolean comparison control flow. The original RichardsWarp NMPFA material
base and old storage functions ran for four materials and 11 pressures
per material. Rust CPU matched the Warp reference. The maximum Mesa
differences were 2.22e-16 and 5.55e-17 respectively. Saturated values
also passed the analytic check. The original ParFlow residual assembly
conserved the signed periodic face fluxes exactly. Both NPF relaxation
kernels and the initial inlet, correction and repair counter from SFR
passed on both targets. These test their constituent operations, leaving
full routing and full Richards solves unverified.

## Nonlinear cell and face calculations

`80617f3` introduced FP64 functions. Subsequent vector forwarding and
nested reads enabled a periodic 4 by 3 by 2 RichardsWarp sequence with
72 oriented fluxes. It checks constitutive properties, storage, transfers,
residual and Jacobian action. The CPU matched exactly and the maximum
absolute difference on Mesa was 8.88e-16. The paired face contributions
cancelled within 1e-14. The first Mesa process took over 120 seconds
including compilation. Tuple projections still duplicate helper work.
SFR composition and sparse upstream accumulation matched exactly.

A control array can now supply read-only literal slots and receive
reductions into different slots. A minimum length check precedes dispatch.
Shared read/accumulate addresses and dynamic writes are rejected. Scalar
updates of several fixed offsets require a single invocation. Tests of
the original FloodWarp forcing clock, FV1 source intervals, CFL, combined
rainfall and infiltration, draining factor, FV2 directional bound and
trial validation matched exactly on both backends. The input includes
dry and inactive cells, stage boundaries and a post-storm recession step.

## Finishing flood timesteps

After `96bd97f`, signed 64-bit buffers, scalar arguments, reductions,
strides and NumPy transfers gained independent capability checks.
Single-invocation kernels can update an integer bin whose bounds follow
from a literal clamp. The launcher checks the full bin span. Boolean casts
and mixed literal/device conditional operands now use explicit types.
A version-gated CUDA intrinsic may return one explicitly named scalar
argument on the host, including in a multi-argument declaration.

FP64 trace-based CFL, both timestep finalizers, and the FV2 predictor
ran against Warp 1.17 CPU. Both converted targets passed 21 field
comparisons, including counters above 2^34, a rejected trial with no
time advance and an accepted trial. The standalone memory test validates
a two-level signed 64-bit reduction after a fill and device copy. This
does not remove the current 32-bit limit on addressable buffer bytes.

## Multi-result helper cost

At `34acc3e`, consuming all lanes of a helper could duplicate the
entire expression per component. The compiler now infers all result
types across branches and evaluates a destructured call once. A
regression test writes one increment and returns two related values.
Individual projections still require purity. Generated source for the
RichardsWarp ParFlow cell and transfer kernels shrank from 131,392 and
128,514 bytes to 16,405 and 15,911. A new first-process debug diagnostic
on Mesa took 16.60 s for the same inputs and comparisons, after over 120 s
before the change. All nine outputs retained the previous error values.
This includes JIT and process startup. It is not a steady-state benchmark.

## Flood timesteps and nested control flow

At `3f59e5a`, the aggregate CPU builds reached 270/463 DarcyWarp,
161/365 RichardsWarp, 205/529 FloodWarp and 11/31 SHANZ kernels
(647/1,388). All four generated crates passed a separate Vulkan
`cargo check`. A combined test traced 79 distinct production kernels
and compared 109 arrays. Rust CPU matched Warp CPU exactly. On Mesa
the largest absolute difference was 8.89e-16 or less, with maximum
per-field RMS 1.58e-16 and relative L2 1.83e-16 or less.

Vector arithmetic now uses component temporaries for simultaneous
updates, including in-place addition and subtraction. Inlined procedures
can return to their caller. Nested value-returning conditionals follow
the enclosing continuation. When an ordinary scalar write already
constrains the kernel to a single invocation, subsequent atomics on a
new destination execute in program order. Helper exits inside loops
remain restricted. Negative tests reject mixed widths, element types,
ambiguous vector products and in-place neighbour updates.

Tested real source recording, face limiting and volume accounting, FV1
leaf momentum and error counters, plus FV2 Hancock setup, midpoint
sampling, knot clipping and invalid times. All 41 outputs in this flood
sequence passed against Warp CPU. The maximum difference was zero on
Rust CPU and 1.31e-18 or less on Mesa. The three automatically converted
groundwater cases still pass. These are small numerical tests. Only
the groundwater cases run the actual model solver to convergence.

## Flood fluxes and conservative updates

After `f9617b1`, added named helper arguments, definite assignment
under a repeated scalar predicate, and bounded histogram reductions.
The latter require a unique local helper whose return lanes have a
small finite range on every path. Invalidations and bounds checks
prevent an unknown lane silently dropping an update. A sentinel test
of a floating accumulator against zero may coexist with accumulation
only when every read is that guard and all additions are nonnegative
literals inside the guard. Eleven translation tests and CPU Clippy pass.

For seven flux modes in both directions, including HLL, all 35 flux,
pressure and diagnostic arrays matched Warp CPU on Rust CPU and
lavapipe. A synthetic driver then chained the original FV1 kernels
on 7 × 5 cells through three accepted timesteps with mixed boundaries,
rain, infiltration and friction. Absolute mass imbalance was below
1e-14 on each step. Maximum state differences were zero on Rust CPU
and 6.51e-19 or less on software Vulkan. The last state matched
exactly. This exercises the production numerical sequence under test
orchestration. Application-level flood model loading remains separate.

## Complete dense flood simulations and loop replay

Starting at `035622a`, the full unmodified FloodWarp FullSWESolver
exposed an optional diagnostic buffer. Integer launch options can now
select an automatically compiled path with no histogram dispatches,
temporary maps or padding. The general entry retains the full checks.
The preload API accepts a block-size hint. Recorded while loops accept
callbacks or recorded bodies and can be interrupted. Condition reads
still cost a four-byte transfer per decision on Vulkan.

The unmodified solver ran 8 steps to 0.5 s on 7 × 11 cells with a dry
front, an inactive obstruction, rainfall and infiltration. State and
timestep statistics were identical to Warp CPU on Rust CPU. Maximum
state difference on lavapipe was 2.78e-17 or less. Water residual was
zero. A second case, a still lake with a dry shoreline, matched exactly
on both backends. CPU conditional graph execution of the first case
also matched Warp's CPU graph. These cases use dense FV1 contact HLL.

A Rust opt-in trace now records successful nonempty invocations on
the selected device, including each actual replay. Empty launches,
captured commands that never run and skipped branches are excluded.
The tests synchronize and compare outputs before claiming validation.

## More FV1 options

After `d6f56eb`, fixed-trip loop indices can select vector components,
including in helper calls, when the entire range and literal offset fit.
Writes update individual scalar registers. Out-of-range, mutated and
unproven selectors fail. All 13 full shallow-water kernels now translate.

The original dense solver also passed star contact HLL, HLLC with flux
counts, a prescribed characteristic stage and limited-linear bed
reconstruction. The stage case took 17 steps. Each other case took 8.
Rust CPU matched the Warp CPU states exactly. Maximum state error on
lavapipe was at most 2.78e-17 across these four runs. The largest
absolute water residual was 7.11e-15 m³ or less. The comparisons include
timestep counts, histograms and summary statistics, cumulative face
volumes, peak depths, soil and the full final conservative state.

## Cross-package wells and row maps

At `9a5ad24`, the CPU inventory compiled 274 DarcyWarp, 165 RichardsWarp,
217 FloodWarp and 12 SHANZ kernels (668 of 1,388). The new optional
`WARP_IMPORT_ROOTS` search list takes absolute package directories.
Build and decoration resolve the same explicit roots. A regression
checks that changing a foreign helper changes generated code.
A local assigned once from a row map can forward the map to helpers.
Vector scatters check uniqueness and bounds in logical vectors.

With the additional roots, 15 of 31 SHANZ kernels translated in an
audit. Tested well screen capacity, pressure tracking, sink addition
and routed supply initialization against Warp CPU. Six arrays matched
exactly on CPU and lavapipe. Duplicate screen rows failed before
mutation. The synthetic extension tests rejected repeated and out-of-
range vector rows on both devices. This is partial coupling coverage.

## Byte masks

After `44b86ce`, added native `u8` storage, arithmetic capability
checks, Python uint8 arrays with byte strides, and explicit casts.
Byte atomics are rejected. On Rust CPU and lavapipe, seven bytes
including 0, 127 and 255 survived NumPy input, masking, fill, bitwise
XOR, device copy and readback. The non-word-multiple size checks
alignment handling. Kernels requiring bytes fail explicitly on
adapters missing 8-bit arithmetic or storage.

## Segmented contact routing

At `41a3fe0`, CPU builds reached 284/463 DarcyWarp, 176/365
RichardsWarp, 219/529 FloodWarp and 15/31 SHANZ (694/1,388),
with the RichardsWarp and FloodWarp package roots set. All four built.
The next addition recognizes segmented access through monotonically
increasing offsets and a row-ID list. Checks include empty segments,
endpoints, output bounds, and unique destinations for every write.
Validation is cached until a map changes. A warm test confirmed no
repeat readback, and invalid maps failed before dispatch.

SHANZ routed contact supply across seven contacts and four surface
cells conserved the available amount per cell. Both pooling modes
passed, including an inactive byte flag and withdrawal-limited cells.
All 14 arrays matched Warp CPU exactly on Rust CPU and Mesa. This
test covers the exchange kernels, not a complete coupled solve.

## Resident benchmark

After `84a05e0`, the combined reference sequence executed 92 distinct
kernels from 18 original modules and checked 192 arrays. All values
matched exactly on Rust CPU. Maximum absolute difference on lavapipe
was 8.88e-16, largest RMS 1.57e-16 and largest defined relative L2
1.83e-16. The sequence includes readbacks for validation.

The [resident benchmark](../../../native/docs/benchmark.md) measures a separate
workload with a checked row permutation, masked squared norm and
reusable reduction buffers. Debug smoke tests on 1,031 elements passed
in all three precision modes on CPU and lavapipe.

## Transitive device imports

After `39b7d1a`, the importer follows device references through up to
12 levels of explicitly scoped modules. Shared dependencies use one
declaration identity. Cyclic back-edges remain unresolved. Both PyO3
host runs passed on Rust CPU and lavapipe. Editing a second-level
helper without a rebuild correctly failed with a stale source error.

## Shared gather and scatter validation

Release measurements of `39b7d1a` on 10,000,001 rows found two
cold readbacks of the same map. The measured three-iteration batches
had zero allocations or host transfers, with one final fence.
Steady milliseconds per iteration on CPU were 73.1 FP32, 81.0 mixed
and 109.2 FP64. On Mesa they were 172.9, 254.9 and 279.4. Only FP32
rounded the reference total (absolute difference 0.5625). FP64 used
442,580,716 tracked bytes. This is a software driver on a shared CPU.

The launcher now validates writes first and caches the actual bound.
A CPU and Vulkan regression checks one cold map readback on Vulkan,
zero warm readbacks, shorter inputs and duplicate destinations. Vector
outputs also support an optional map with dense fallback.

## Custom decorators and FV2 reconstruction

Following `d1584a2`, added recognition of wrappers around `wp.kernel`
and a returned named array overload. A metadata attribute on this
overload can refer to other layouts. Unsupported alternate layouts
remain unavailable. A helper selecting a dense index or a packed row
must match the checked control flow. Other additions cover vector
equality, length and dot products, sign including zero, integer
shifts, exact binary scaling thresholds and native boolean literals.

FloodWarp FV2 now translates nine of 22 definitions, including two
previously undispatched custom registrations. On 9 by 7 cells, inverse
depth and both axes of the MUSCL slope reconstruction passed dense,
packed and packed mixed-predictor comparisons. Seven arrays matched
Warp CPU exactly on Rust CPU, with largest absolute error 1.39e-17 on
lavapipe. Unselected rows remained zero. The alternate tile layout,
atomic scheduling and a full Hancock step remain open.

## Thermal and solute operators

At `e2911a1`, RichardsWarp heat and solute kernels built, but bulk
conductivity rejected an unused empty retention field. Launch checks
now recognize reads dominated by a uniform integer comparison. Enabling
a missing input fails. A second guard or an unconditional use restores
the ordinary length requirement.

On a 6 by 3 by 2 closed grid with reversing flow, each retention variant
passed 25 comparisons including TVD heat corrections and Jacobian actions,
solute concentration, flux, limiter factors, Euler and blend sensitivities.
The largest absolute difference was zero on CPU and 1.74e-18 on Mesa.
Closed-grid heat residual and Jacobian sums, and solute increment balance,
were below 1e-14. The two retention modes also agreed with the analytical
conductivity. These are operator tests. Full thermal and solute solvers
remain unverified.

## Reproducibility and coverage

At `4959a93`, all 687 package files parsed. CPU builds included
285 DarcyWarp, 180 RichardsWarp, 226 FloodWarp and 17 SHANZ kernels
(708/1,388 total). These are compiled counts. Actual dispatch and
validation require matching run evidence. See the
[compatibility guide](../../../native/docs/warp_compatibility.md) for commands.

The release benchmark of `d1584a2` confirmed one cold map readback on
Mesa at both problem sizes. At 10,000,001 rows this halves initial map
traffic from 80,000,008 to 40,000,004 bytes. Timings and memory counters
are in the [benchmark guide](../../../native/docs/benchmark.md).

## Specialization, budget rows and compensated sums

After `3fa61f3`, explicit `dtype=Any` annotations specialize in FP32 and
FP64, including casts via the array's dtype. Table writes can use a
checked scalar row offset plus the thread index. Tests reject negative,
overflowing and out-of-range offsets. All 33 definitions in the three
RichardsWarp transport backend modules compiled with Vulkan enabled,
along with 23 original vector operations.

A narrow differential check caught a 1.40e-14 disagreement in the
near-zero mass residual despite identical FP64 concentrations. A
256-term cancellation test confirmed that Mesa lost the compensated
correction, returning 1e16 instead of 1e16 + 256. For the adjacent
add and correction idiom the compiler now classifies the rounded
intermediate and canonicalizes NaN before subtracting. On CPU and
Mesa, scalar and vector cancellation, NaN and infinity tests passed.
The original statistics kernel recovered the exact expected sum.
Both explicit and implicit model comparisons then passed unchanged
at rtol 1e-14 and atol 1e-15. Test the same rounding case on hardware.

## RichardsWarp transport models

On top of `19a99b9`, original `TransportSolver` and
`TransientTransportSolver` ran on 17 by 5 by 4 cells. Five stationary
and three changing-flow cases used 33 original kernels on each
backend. Each accepted eight steps with no retrials. Both backward
Euler cases took 80 linear iterations with diagonal preconditioning.
SSPRK2 covered FP32 storage with FP64 reductions and FP64 storage.
The transient packets changed storage, reversed both horizontal flow
directions and switched from injection to extraction.

All snapshots, step times, mass histories, observations, budgets,
iteration counts and transient inventories agreed exactly with Warp
CPU on Rust CPU and lavapipe. Maximum absolute mass residuals were
5.17e-7 with mixed storage, 6.0e-15 with explicit FP64 and 1.11e-10
with implicit FP64. These are model residuals. The reference has the
same values. Run with `cargo test --locked -p warp-import --test
transport -- --ignored --nocapture` and the documented environment.

### Nested state and column budgets after 8e0c158

Follow typed child records through imports and positional or named
helper calls. Each reachable scalar or array becomes one binding.
Column-parallel writers may own multiple rows of a table. Check
nonnegative row selections and both extents before dispatch and
reject mixed row and column writes.

The SHANZ audit reached 19 of 31 translated definitions. The original
top exchange and aquifer accumulation kernels ran on a 37-column,
four-layer fixture through the original budget manager, including trial
step rollback, three flux modes and nested temporal state. Seven arrays
were identical to Warp CPU on both Rust CPU and lavapipe. The signed
interface history balanced inflow and outflow to 3e-16 per column.
This covers exchange accounting, with synthetic flux inputs.

### Per-invocation scalar copies after a74e89c

Support reassignment of FP32 and FP64 parameters without changing other
invocations. Keep integer launch bounds and row selectors immutable.
Nonnegative constant range starts can index vector components. The host
tests cover alternating branches, helper argument copies and vector
updates on both targets. SHANZ now translates 21 of 31 definitions.
One remaining call supplies eight arguments to a nine-argument helper
with no default in the reviewed FloodWarp revision. It fails explicitly.

### Typed storage views after be91853

`array.view(dtype=...)` supports equal-sized elements sharing an
allocation. A Vulkan reinterpretation takes over the same typed handle.
The memory tests round-trip signed zero, infinity and a NaN payload.
The Python test stores 61 integer pairs through a view of doubles.
Vulkan recorded no additional allocation, transfer or synchronization
in that launch. Both targets passed the NumPy, copy and fill checks.
CPU type changes copy bytes into aligned storage. Simultaneous
incompatible read-only layouts on one buffer remain unsupported.

### Hancock midpoint after ec9ec1a

Compile finite, infinite and NaN predicates across vector components,
in-place scaling of checked mapped vectors, integer argument copies in
helpers and reductions whose slots exist only at selected control
array lengths. The fused and separate original FloodWarp predictors
and face limiter now run alongside slope and inverse reconstruction.
All 46 arrays in three dense, packed and mixed predictor cases matched
Warp CPU exactly on Rust CPU. Lavapipe maximum absolute error was
5.56e-17. This exercises midpoint prediction and limiting in isolation.

### Batched schedules after f11f572

Normalize an explicit partition into one invocation per logical item.
Check the selected typed overload, CPU chunk and clipped end, device
unit stride, active-row map, worker count and optional second block
extent. Invalid launches failed before writes in CPU and software
Vulkan integration tests. Reassigned helper inputs and constants use
typed registers across compile-time and runtime conditionals.

All three original Hancock predictor variants now run. The adaptive
case differed from Warp CPU by at most 5.56e-17 on lavapipe. Also ran
the original split and ranged source passes with Manning drag,
rainfall, infiltration, inactive cells and optional second-stage
receipts. Dense and reversed packed layouts included an incomplete
batch on 513 cells. The source fields agreed exactly on Rust CPU and
within 4.34e-19 on lavapipe. Depth plus soil storage balanced supply
to 2e-16 per cell. These runs do not yet advance the complete FV2 model.

### Opt-in ordered atomics after a212ed0

The standard inventory at a212ed0 compiled 312 DarcyWarp, 215
RichardsWarp, 276 FloodWarp and 21 SHANZ definitions (824 of 1,388).
All four generated crates passed Vulkan type checking.

With `WARP_ORDERED=1`, only a failed standard translation can select
an ordered atomic implementation. Report the mode in inventory and
execution evidence. Preserve old values, dynamic collisions and
bounded reservations. Dynamic checks incur one error readback.
One device invocation processes increasing indices. A nested loop
with early breaks caused a lavapipe error, so per-item guards now
handle early exits. This path is for small validation cases.

On 391 cells, the original shock flags, donor budget and Euler update
ran in this mode. Parallel face limiting followed the budget. Both
backends selected the same 132 donors in the same order as Warp CPU.
CPU matched all seven fields exactly. Maximum error on lavapipe was
1.12e-16. Depth stayed nonnegative and closed-grid volume agreed to
5e-14 with both empty and populated donor counters.

### FV2 and MUSCL after 6842310

Typed helpers can take literal defaults. The importer checks immutable
axis selectors, scalar-conditional packed inputs and ordered updates of
multidimensional histograms. The alternate face schedule requires an
empty tile list, enforced at launch and reported in the kernel registry.
The bridge supplies vector component metadata for checkpoints.

A 7 by 11 moving front passed eight steps with rain and infiltration
using the original FV2, MUSCL Euler and noncompact Hancock classes with
ordered mode enabled. Maximum state differences from Warp CPU on
lavapipe were 4.24e-16, 5.09e-16 and 4.52e-16 respectively. The mixed
Hancock option differed by 4.44e-10. That case failed the additional
FP64 comparison screen. FV2's budget residual differed by one ULP of
total storage (3.56e-15), exceeding a 1e-15 absolute comparison screen.
Both budget residuals were below 4e-14 m³. The still-water lake
remained exactly stationary. These are preliminary comparisons.

Both FV2 RK2 and MUSCL Euler passed FloodWarp's unmodified
test_fv2_oracle_and_restart on Rust CPU, including sparse restart.
The software Vulkan run reached the last depth check and required
the additional readback module in the build. This path uses the
serial reference mode for some operations. The following correctness
review takes priority over expanding these scenarios.

### Vulkan build and adapter selection after bed25da

Reproduced E0063 in the mock adapter and the host harness passing
vulkan:0 to the build command. The exact Vulkan plus Warp test check
now succeeds. All five extension harnesses and the CLI use the same
validated backend selector. The indexed smoke test built the extension
and reached the expected driver error on this host with zero hardware
adapters. Software remains an explicit choice.

### Write ownership and batch dependencies after 540e981

Reproduced all three unsafe translations. Warp 1.17 CPU gave [20, 10]
for the mutated tile index and [1, 2, 3, 4, 5] for the batch counter.
The old translation gave [10, 20] and five ones. Inspection confirmed
the unpacked grid index wrote every invocation to element zero.

The importer now tracks bindings, element mutations and control exits
on the AST per lexical scope. An index proof requires a dominating,
immutable definition. All three unsafe variants fail translation.
Ordered schedule prefixes run once per original worker, preserving
snapshot reads across partial CPU batches. Five ownership tests,
20 translation tests and the extension tests on Rust CPU and lavapipe
passed. The extension test covers a five-item group, a partial group,
a skipped item and a mutable control observed at worker entry.

### Logical tile extents after 1e54ec6

Reproduced the standalone panic on input element 4 of a 128-item
launch with tile width 32 and four stored values. The common Rust
launcher checks logical inputs and maps first and validates reduced
outputs before submitting either backend. The importer test passed
on Rust CPU and lavapipe, covering short inputs, short outputs,
bad last-row indices, overflowing extents and valid duplicate reads.
Invalid calls left the output sentinels unchanged. Model-specific
data-dependent neighbour validity remains the caller's responsibility.

### Launch argument lifetime after 8218a2e

Reproduced a command switching an FP32 overload to FP64 and a graph
following a later reassignment to a structure field. Warp 1.17 CPU
retained the old command after the invalid edit. A mutable command saw
structure changes up to launch. A graph retained the array identities and
scalar fields read at capture.

The generated registry supplies a common typed binding description.
Direct launch, command creation and transactional edits validate ranks,
precision, dimensions, target, block width and write aliases. Execution
retains Rust launcher checks for storage and dynamic index data. Typed
structure bindings are packed at graph capture. The host suite passed on
Rust CPU and lavapipe, including partial set_params, command edits,
nested graph replay and changing contents of a captured buffer.

### Discovery consistency after 8cee039

Before this change both strict audit and strict conversion exited zero
with one translated definition in a module containing two kernels.
A shared discovery pass now retains unsupported nested, class, async,
aliased and custom kernel declarations. Strict audit, conversion and
extension build rejected the original fixture, identifying factory.inner.
A broader five-definition fixture reports one translation in each path.
The registry also rejects nested functions shadowing compiled names.

The Vulkan, Warp and Python enabled workspace at 8cee039 passed 101 tests
with 17 opt-in tests excluded. Device-specific tests run separately.

### Comparison evidence after a36e12f

Reproduced an aggregate of one validated translation from a failing
Vulkan run and a passing CPU run. Schema 3 records separate runs with
source and engine revisions, target, precision, variant, mode and test
scope. A failed comparison remains visible in either input order.
Model and sequence passes count separately from isolated kernel checks.
An extension trace now synchronizes before reporting completion. CPU
and lavapipe host tests passed, including two precision specializations
of a generic function. The 12 selected device tests on lavapipe passed
with SPIR-V validation enabled for the offline shaders. This machine
exposes no physical adapter.

### Checked scalar programs after 2b94545

The original FGMRES module on DarcyWarp dev started at 9/16 translations.
13 now build, including the rotations, back substitution, restart
finalization and column norm. A control program with no thread identity
may use checked sequential indexing. A one-item launcher enforces the
contract. Dynamic coordinates are checked per axis and updates are staged
until the device reports success. This conservative path copies writable
buffers and reads a four-byte status, so use it for small control arrays.
No ordered atomic fallback is involved.

Compared six original kernels in sequence against Warp 1.17 CPU. Two
rotations, reverse solve, happy and singular breakdowns, nonfinite values,
restart and stagnation all matched exactly on Rust CPU and lavapipe.
An oversized launch, a negative column and a late invalid matrix index
were rejected with all control arrays unchanged. The opt-in differential
test is warp-import --test fgmres with DARCYWARP_ROOT, WARP_RESULTS,
WARP_REFERENCE_PYTHON, WARP_TEST_PYTHON and DW_TEST_DEVICE.

### All 16 FGMRES kernels after 9b9e353

Added exclusive thread-zero scalar updates and typed range partitions.
Each group owns a disjoint interval and each lane a separate residue.
Launchers validate the original input extent, optional masks, positive
stride, span arithmetic and selected column before any update. Only an
unconditional tile store using the thread divided by width accepts an
incomplete final tile. Paired scalar and tile stores still require full
groups. Scalar CPU paths use width one even with a GPU block hint.

The original module builds 16/16 without ordered execution. The new
differential suite used 100,003 grid cells, 66,669 packed rows, masks and
empty masks, FP32 and FP64 correction storage, non-divisible spans and
widths 1, 32 and 256. All measured outputs matched exactly on Rust CPU
and lavapipe. Inputs are binary fractions to isolate mapping errors.
Warp CPU executes tile stores one lane at a time, so wider tile partials
are compared to its original block sums and width-one projection.
Short fields and masks, bad column selectors, zero and overflowing spans
failed without changing outputs. This covers kernel operations, with the
original full solver and preconditioner still separate milestones.

### Contiguous correction-basis rows after 385bc8e

The host can now retain individual leading rows and contiguous intervals
of a shared array. A persistent binding copies only the selected interval
on device when an unaligned offset would otherwise be needed. Overlapping
writer intervals are rejected. CPU aliases share their NumPy mirror.
The extension suite passed on CPU and lavapipe, including negative and
nested row selection, two graph replays without GPU host transfers and
failed overlap and stride checks. Selecting a new row allocates a binding,
so create it before capture. Arbitrary strided device slices are unsupported.

Some hosts check the exact Warp API version while importing optional
optimizer classes. The extension reports the targeted 1.17.0 API version
and exposes its Rust identity and own package version separately. Private
GMRES symbols support importing an alternative solver in the same module.
Constructing that optimizer or calling its private functions raises
NotImplementedError. Conditional graph support means Rust plan replay
with a host predicate check.

### Device map proofs after fc3754b

Replaced full GPU map and offset readbacks with parallel integer bitset,
range and monotonicity checks. One u32 reports an exclusive bound or
failure. A second device pass can verify that an in-place update reads no
other selected writer. Cache tokens include the adjacency version, shape
and row version. Validation dispatches are a subset of total dispatches.
Rejected requests may run validation, but do not launch the requested
numerical operation or modify its outputs.

The CPU and lavapipe memory suite passed. A 100,003-item permutation
needed 4 bytes of readback on a cold validation and zero on a cache hit.
Separate mutations to either the map or the links invalidated the proof.
Repeated destinations, out-of-range rows, nonmonotone segment offsets,
neighbour conflicts and empty selections were exercised.

### Packed multigrid after 42a470c

A table loop may split columns into read and write bands. An indirect
reader cannot touch a different row in a written band. The launcher
checks selected row IDs, adjacent table widths and negative sentinels.
Mapped relaxation retains a parallel launch with a validated independent
set. Both intrinsic and helper-based loads are tracked.

The packed module builds 12/12 with ordered mode enabled. Two accumulation
kernels use that reference path. The original one-layer and three-layer
row-major Galerkin and symmetry tests passed on Rust CPU. The integrated
FGMRES test now also constructs original packed hierarchies on 1×21×31
and 3×15×21 inputs and checks two V cycles including symmetry and positive
quadratic forms. Eight kernels ran per case. Rust CPU reproduced Warp CPU
exactly, with maximum absolute error 2.22e-16 on lavapipe. The optimizer
guard and array hints now support CUDA availability checks, target-specific
empty_like and default stream synchronization. Host copies are synchronous,
so pinned=True on CPU is an allocation hint with no page-lock guarantee.

### Original packed convertible groundwater solves after 857cc8b

The importer now handles fixed local vectors, helper-returned values with
a single evaluation, disjoint folded metric groups with validated spans,
strided partial finalizers, mixed Boolean guards and guarded empty optional
index buffers. CPU and lavapipe host regressions passed. The opt-in
warp-import packed integration test builds an extension from four original
modules and runs the original Python model with no Warp installation in
the converted interpreter. Numerical control stays in the original model.

Five cases passed against Warp 1.17 CPU on each backend, including two
459-cell confined solves (one with five restarts), two analytically checked
dry starts and a 273-cell layered convertible solve. Linear iteration counts
were 26, 26, 6, 5 and 54. Every true residual met its original target and
all five independent balance checks passed. Signed imbalances and iteration
counts agreed exactly. Largest head difference was 0 on Rust CPU and
1.78e-15 m on lavapipe. Maximum true residual difference was 6.56e-16.
A separate captured lavapipe run completed five graph solves with five
restarts and matching heads. The test includes that sixth scenario.
Captured predicates still use host decisions. Four scatter kernels still
ran through the serial reference implementation in these comparisons.

### Scans and reservations after d8a3f17

Buffer<i32>::exclusive_scan computes stable exclusive offsets for
nonnegative sizes. compact_indices appends to an existing list in input
order. Both reduce contiguous groups of up to 32 elements recursively
and expand offsets back down the tree. They check one scalar total before
writing caller storage. reserve_add uses native device integer fetch-add
and returns each prior value. Its scheduling order may vary, so tests
check for a disjoint, gap-free partition with the right final counter.

Both backends passed 100,003-element tests, nonzero initial counts,
capacity errors, INT32 overflow, negative lengths, empty input, all-zero
masks and partial groups. The scan read four bytes on lavapipe. A second
scan of the same length reused all temporary storage. The native atomic
path also checks the starting count. No inter-workgroup spinlocks.

### Stable converted append after 6bb82ca

The importer recognizes a single unit ticket immediately consumed by a
scalar or vector store, including a shared count at the front of an inline
list. Syntax-tree use counts exclude any observable ticket or other counter
use. Shape queries are immutable. An invocation emits a flag and payload.
Parallel block prefix offsets then place records in input order. Existing
count and other output slots survive, including on capacity errors. Extra
outputs are staged until capacity validation. An empty optional counter
permits zero reservations only.

The CPU and lavapipe Python extension passed both forms, including a
side-output rollback after an inline list overflow. Eight unsafe variants
were rejected by standard compilation. Native tests included 100,003
two-column FP64 records. FloodWarp donor_budget now translates in
standard mode. The ordered implementation remains available for other
cases. These are functional checks, with no physical GPU measurement.

### Stable grouped scatter indices after 9f65216

A device histogram, exclusive scan and atomic reservation tickets build a
reverse index for direct and projected row IDs. Each 32-entry run ranks
its invocation IDs. Longer collisions merge adjacent runs using parallel
binary searches. The index is cached against both input versions. Empty
bins retain zero length and negative sentinels require explicit opt-in.

The direct and projected grouping tests passed on CPU and lavapipe. One
case used 100,003 inputs and 1,741 bins, including a bin of over 36,000
entries. The GPU build read eight bytes after selector validation, then
zero bytes and zero dispatches on a cache hit. Invalid keys, invalid
selectors, version changes and repeated indices were checked separately.

### Four-project comparisons on 9f65216

122 kernel records and 324 output fields passed on CPU and software
Vulkan at rtol 1e-14 and atol 1e-15. Maximum absolute differences were
zero and 8.88e-16 respectively. Flood donor compaction used standard mode.
These are sequence checks, not independent per-kernel validation.

Two test defects surfaced. SHANZ rejection tests assumed zero dispatches
including validation. They now require zero non-validation dispatches and
compare all eight mutable outputs with their snapshots. CPU numpy views
of two mixed-precision flood slope arrays were later overwritten by a
predictor. Copying at collection changed just those two oracle fields by
7.45e-9 and 3.73e-9. Both now pass against the correct snapshots. The
rounding reproducer passed on both targets. The sequence report retains
failed field names and metrics before raising on a failed comparison.

### All-standard packed groundwater after 3b551a9

Dynamic atomics now group by immutable map, optionally with a selected
row list. The importer uses tracked definition identities and column
bands. Each group owns the destination and visits members in original
launch order. A unit INT32 counter checks overflow before any updates.
A hot bin can still serialize that single row. Ordinary writes retain
their separate injectivity requirements. CPU and lavapipe both passed
4,099-element cancellation and prior-value checks, indirect rows, invalid
keys, integer overflow, a valid permutation and a rejected duplicate
side scatter.

The packed multigrid source translates 12/12 in standard mode. The four
previously ordered accumulation kernels in the original FGMRES cases now
use grouped execution. The packed model regression explicitly disables
ordered mode and checks every traced launch. All six cases passed on
each backend with 6,707 CPU and 6,742 software Vulkan kernel calls.
True residual differences stayed below 6.56e-16. Maximum head differences
were zero and 1.78e-15 m, and signed water imbalance differences were zero.
The lavapipe graph case completed five graph solves with five restarts.
These are numerical results on a software adapter.

### Fused Warp reduction channels after f4c2259

The importer identifies reduction slots, re-lowers item-local return
paths, and combines each lane's contributions in local accumulators.
All channels use the same map pass. The first temporary per channel
holds ceil(n/32) elements. The resulting arithmetic order matches the
prior coalesced tree. Inputs and ordinary mutable outputs keep their
logical size checks. Single-invocation controls and unsupported loop
exits retain the separate path. Generated reduction_channel parameters
make the chosen layout explicit.

CPU and lavapipe tests matched the old tree bit for bit with FP32 input,
FP64 sum, sum of squares, min and max, masked exits, helper calls,
short buffers and lengths 1, 31, 32, 33, 1025 and 100003. A 31×13 case
checked INT32 OR, conditional counts and full-sized coordinate stores.
The Python extension passed both targets. Device::configure_scratch and
wp.configure_scratch set per-session byte and entry limits. Defaults
remain 256 MiB and 32 entries. Tests exercised eviction while another
lease was live, disabled caching and allocation accounting.

### Vulkan conditional plans after 14209db

Captured direct 1D launches now use device-prepared indirect grids where
the binding contract establishes the extents. All required counts for
both branches are prepared before either arm runs. Overlapping arguments,
views, copies, fills and complex validation keep host decisions. Evidence
tracing deliberately keeps exact host decisions too. Indirect submissions
and predicate preparation have separate counters.

On lavapipe, two if replays with an in-body predicate change read zero
bytes from the device. A 17-step countdown submitted 24 bodies in three
groups of eight. It read 12 bytes for host termination decisions. Short
loops may pay for extra inactive submissions. A separate native test
retained the grid generator and indirect dispatch in a CubeCL graph,
replayed it seven times on the same stream and observed exactly three
enabled updates. The WGPU backend re-encodes dispatches from retained
state. The compatibility extension still submits from a Rust plan. These
tests establish functionality only.

### Guarded boundary selections

A read through an immutable integer loaded at the current thread can
use a negative boundary sentinel inside a dominating nonnegative guard.
Both scalar and vector inputs check the selected prefix against their
own record counts. Outside the guard ordinary unsigned bounds apply.
The host extension tests exercise an invalid unused suffix, a longer
launch, short scalar and vector inputs and reuse after the branch.
Rust CPU and software Vulkan rejected the invalid launches without
modifying the destination.

Before this change the first original RichardsWarp ParFlow terrain
test rejected an exterior face as a missing row. Five original
formulation tests now pass on Warp 1.17 CPU, Rust CPU and lavapipe.
They cover gradients, nonplanar infiltration refinement, seepage,
patched values, pressure history, donor reversal and Jacobian products.
This exercises the residual and action, with no nonlinear solver claim.

### Strided column ownership and oriented connectivity

The importer can now prove a worker owns all levels of its column
through both sweeps of a line solve. It checks immutable height, stride,
loop induction and row definitions in the AST, including branch guards
for reads of the previous level. Launchers reject overlapping columns,
truncated rows or tables and overflow before launch. Signed one-based
connectivity is validated against each scalar and vector record count.
The Vulkan check returns one word and retains its proof until mutation.

All seven original ParFlow kernels in RichardsWarp at c33641ce now
translate and compile in standard mode. The opt-in warp-import flow test
replays five original tests and checks the factor and solve pair for 35,
67 and 393 unknowns. Rust CPU and Mesa llvmpipe matched Warp 1.17 CPU
solutions exactly. Maximum absolute dense matrix residual was 8.89e-16
(rounded up). Both rejected 24 malformed launches including invalid
signed indices, overwritten maps and short coefficient buffers. The
separate CUDA KINSOL bridge remains outside this result.

### Native unsigned 16-bit arguments

Warp uint16 arrays and scalars retain their two-byte representation.
CubeCL must advertise both unsigned 16-bit arithmetic and storage for
an accelerator launch. Device descriptors expose supports_uint16.
The extension test used seven odd-length entries including 32768 and
65535 on Rust CPU and lavapipe, with bitwise operations, casts, copies,
fill and NumPy stride checks. Narrow atomic reductions remain rejected.

### Vector fields in helper results

The importer represents each return member by its scalar type and
width. It checks annotated and conditional returns, binds the whole
right side before tuple swaps and preserves existing vector arguments
on early returns. Component-wise multiplication and division accept
matching floating vectors. A Python module-level float constructed
from an integer multiple of NumPy binary64 epsilon retains its precision.

A new five-record comparison checked two vector returns alongside a
scalar, early returns and a tuple swap on Rust CPU and software Vulkan.
The importer rejects conflicting lane counts, precision and annotations.
The original structured RichardsWarp storage, reference density and
atmospheric update stages now translate. Execution of a full column
requires more kernels.

### Multidimensional vector records and re-exported helpers

The compiler records a vector grid's logical axes separately from its
scalar width. Workers can permute launch axes and loop over bounded
additional axes. All reads and writes of a written grid must agree on
the worker axes. The standalone Buffer::reshape_records API, CPU and
device launchers and Python argument checks enforce the logical shape.
Transposed 7 by 3 vector records and a 4 by 7 by 3 result passed on CPU
and lavapipe. Six invalid launches preserved the destination. Six unsafe
write patterns failed importer regression tests.

A helper reached through another module retains its declaring scope.
The original RichardsWarp 3-test column trace exercises 46 distinct
kernels in 423 Warp launches. The current standard translation covers
all five compact flat-donor stages. A successful model comparison still
requires boundary search, convergence and additional packed stages.

### Shared transpose views

Checked rectangular gathers and scatters now support one to three axes
and up to four scalars per record. Each device copy uses one dispatch.
A transposed view shares its original allocation and stages into a
persistent contiguous buffer for kernel access. The Python API exposes
the logical strides, separate contiguous copies and shared NumPy CPU
views. Potentially overlapping write intervals are conservatively
rejected, including some disjoint interleaved columns.

CPU and Mesa passed a 3D vector permutation, zero through a nested
slice, inverse permutation and two graph replays through a transposed
destination with no H2D or D2H traffic during replay. Native tests also
check padded strided writes, empty extents, overflow and overlap.

### Nested record defaults and optional history

The Python struct decorator gives each record its own zero-initialized
numeric fields, vectors and nested instances. Array fields default to
None. The original column model now reaches the first boundary search
after constructing its workspace and evaluating material storage on CPU.
Nested launch-scalar predicates retain both conditions on optional input
arrays. Tests on Rust CPU and Mesa accepted missing disabled history,
rejected both missing and truncated enabled history before any output
change and verified independent mutable defaults. The same defaults were
checked against Warp 1.17 CPU.

### Strided helper loops and local vector mutation

Immutable kernel parameters passed into helpers and checked array
dimensions can supply a positive range step. Zero and negative steps
are rejected before dispatch. Bounded column loops also accept a
nonnegative literal shift. Returning helpers use private copies of
vector components. Calls that edit a vector in a procedure or in an
expanded batch still fail conservatively. A first implementation also
accepted a mutating batch procedure, caught by the ownership regression
and fixed before commit. All 39 active importer tests passed. The fresh
host comparison matched all three Warp CPU output pairs on Rust CPU
and Mesa, including edits to fixed and selected components.

### Returning from a loop inside a helper

Returning a scalar, projected component or mixed tuple from a helper
loop now stores the typed result and exits all enclosing loops in that
helper. The caller continues. The importer requires a final fallback
return and keeps iteration-local continue flags separate from the exit
flag. Nine inputs checked early exits, fallthrough, skipped iterations
and a vector plus boolean return on both Rust CPU and software Vulkan.
The 39 active importer tests and the CPU workspace Clippy check passed.

A separate Warp 1.17 CPU trace of three original RichardsWarp nonlinear
flow tests recorded 423 launches of 46 distinct kernels. All three
reference cases passed. This trace guides the next integration tests,
including which kernels are required for failure recovery.

### Segmented component selection

An immutable byte map can select a component through multiple helper
calls. The compiler carries the original offset and row bindings through
immutable helper arguments and checks a uniform segment guard before
requiring its optional storage. Fixed nonnegative table columns also
support division by a positive constant. A changed selector map costs
one four-byte validation readback on Mesa, with zero bytes on reuse.
Both backends matched Warp 1.17 CPU on five scattered values and a 3 × 3
table, including an empty middle segment. Missing storage, duplicate
IDs, invalidated selectors and short table rows left both outputs intact.
40 active importer tests passed.

Of the 46 kernels in the nonlinear column traces, 38 now translate in
standard mode. Ten related modules build 70 out of 102 definitions
together for Rust CPU and software Vulkan. The full solve still stops
at boundary selection. These build counts exclude numerical validation.

### Signed short records and isolated nonlinear stages

The extension now handles int16 arrays and vec2s, vec3s and vec4s
records, including strided copies and typed views. The backend checks
signed 16-bit buffer and arithmetic support independently. Seven pairs
from −32768 to 32767 matched Warp CPU exactly on both backends after
packing, widening and subtracting. Both Rust CPU preconditioner freeze
replays now import successfully and match every captured array.

Eight other isolated first launches from the original column tests
compared every buffer before and after a converted call. CPU matched
exactly. On Mesa the five residual and Jacobian-vector outputs matched
exactly and the largest absolute material-stage difference was
5.684342e−14, within rtol 1e−13 and atol 1e−14. These were isolated
replays of original inputs, with no replacement of an intermediate
calculation inside a converted solve.

### Split records and partial layers

A unique top-level tuple unpacking can divide a worker into quotient and
remainder coordinates. Both must come from the same immutable positive
stride. Array shapes are checked for the partial final layer. A writable
record must keep the same coordinate ordering for every access. A shared
input may still need separate cell and column extents. Tests cover eleven
records, four columns, five rejected launches and six invalid source
variations on top of the previous ownership cases. Both backend extension
tests and all 41 active importer tests passed.

39 of 46 traced column kernels translate in standard mode. Replaying
the first assembly and freeze launches from the saturated and unsaturated
cases gave exact matches on all four snapshots on both CPU and Mesa.

### Parallel line updates from selected columns

The sweep proof now accepts an immutable list of selected columns and
a local descending layer. It follows layer and column arguments through
helpers. A peer read requires a dominating nonnegative test and a checked
adjacency table. Device-side validation rejects a duplicate writer or a
read of a different selected column. The cache distinguishes optional
links from mandatory links, even on the same buffers.

Both backends matched the original saturated and unsaturated relaxation
launches exactly. A separate five-layer, seven-column replay also matched
Warp CPU on all 35 values. Both backends rejected five invalid selections
or changed links before mutation. All 42 importer tests, CPU and Mesa
memory tests and strict Clippy checks passed. The ten-module build now
contains 72 of 102 definitions, including 40 of the 46 traced kernels.

### Bounded auxiliary reductions

An ordinary shifted output is checked against the offset plus the launch
length. For extra results derived from a small integer helper, a new
analysis evaluates the resolved helper's integer assignments and branches
over up to 64 worker IDs. It requires immutable bindings, a nonnegative
guard, a disjoint output prefix and unique owners. The resulting wrapper
enforces the proven domain and every required extent. The original
numerical code remains parallel. Seven invalid launch layouts and nine
source mutations were rejected. All 43 importer tests passed.

The original two convergence modules built 10 of 10 definitions together.
First-launch replays of both finalizers from all three nonlinear reference
cases matched exactly on CPU and Mesa. Standard translation covers 42 of
the 46 traced kernels. The four remaining kernels are the seed calculation,
boundary search, flux from the selection and boundary Jacobian action.

### Bounded stack and adaptive quadrature

A local vector may now contain up to 32 entries. For a helper returning
from a loop, integer bounds propagate through literal increments, exits
and branch joins until the loop header is stable. Unknown mutations or
a nonconverging proof invalidate the entire counter analysis. Ten unsafe
stack variants failed translation. All 44 active importer tests passed.
Rust CPU and Mesa matched Warp on 12 tree traversals and the measured
precision of double vector literals, float expressions widened after an
operation, and NaN. Both first-launch seed snapshots matched exactly.

The one-cell seed test does not call the adaptive integral. The separate
ignored flow test `adaptive_integral_and_derivatives` builds a wrapper
around the original helper and compares 17 pressure pairs. All 51 values
were finite. CPU matched exactly. Maximum absolute differences on Mesa
were 2.78e−17, 5.56e−17 and 1.78e−15 for the integral and two derivatives,
respectively, within rtol 1e−13 and atol 1e−14. Standard translation
covers 43 of 46 traced kernels. Boundary search, flux and its derivative
are the remaining three.

### Checked parallel execution for dynamic addressing

Added a small shared instruction format, verifier and CPU and CubeCL
evaluators. Each logical invocation has private registers and a program
counter. Seven storage bindings accommodate many mixed-type arguments.
This path needs FP64, stages arrays on their existing device, and uses
more memory and dispatches than directly compiled code. It currently
has a limit of 1,024 dispatches of 4,096 instructions each. A status
and completion count are read after each dispatch.

For every updated scalar, an atomic writer claim allows repeated writes
by one invocation. Other readers use immutable snapshots. Reader extrema
are checked after all writers finish. Integer atomic add and max use
separate scratch storage. Invalid accesses, arithmetic, conflicting
readers or writers and instruction-limit failures discard all changes
before commit. Rust CPU and Mesa passed the 137-worker permutation,
five rollback tests, 3,179-iteration resumed loop, NaN and infinity,
axis and conversion checks. The verifier rejected twelve malformed
instruction streams. This is a runtime prerequisite only and adds no
entries to standard or ordered compatibility counts.

### Opt-in checked translation

`WARP_CHECKED=1` tries typed instruction lowering after direct modes and
any explicitly requested ordered fallback. Keep `WARP_ORDERED=0` to run
only standard and checked programs. Audit, conversion, build, registration,
inventory and traces distinguish `checked_parallel`. Verified CPU and
Mesa on 137 vector records distributed over 17 workers. The tests cover
tuple swaps, dynamic loops, value records, a default argument, matrix
multiplication, same-worker repeated writes, invalid indices, duplicate
writers, zero stride, input/output aliases and rollback. Eight invalid
program variants failed translation.

All 46 kernels from the three RichardsWarp Newton tests now translate,
43 standard and 3 checked. Eight first-launch replays of boundary search,
boundary flux and directional derivatives matched Warp 1.17 CPU exactly
on Rust CPU and Mesa, comparing 354 array snapshots per backend. Several
snapshots have no changed outputs. These are isolated comparisons only.
The initial full-suite run failed all three tests at a later convergence
helper because the host rejected an unset nested array behind a disabled
flag. No complete solve is credited at this checkpoint.

### Guarded inputs to strided helper loops

The failing convergence kernel reads an unset nested array only when
two launch flags permit it. Both Warp and the extension default that
field to None. The importer now propagates an immutable scalar or a
checked product of two launch dimensions as the logical read extent.
Conflicting uses invalidate the optional binding. CPU and Mesa host
tests cover both disabled combinations, the full 15-element table on
four workers, missing and short tables, negative dimensions and overflow.
Six changes to index, guard or assignment invalidate the proof.

All three original Newton tests passed unchanged on the CPU-only Rust
extension. The separate `--test newton` driver selects the device and
observes 22 top-level array fields after each test. CPU matched Warp
exactly after 423 launches, 376 standard and 47 checked. Saturated
pressure was 0.46944444444444444 in one iteration. The failure path
restored the entry state exactly. Unsaturated pressure reached
−0.9876606400809405 in four iterations with an independent budget error
of 3.31e−15 m³. These are one-cell column tests with an FP32 Krylov
basis in the two successful solves.

### Column solve on Mesa and adaptive flood restarts

Mesa ran the same three RichardsWarp Newton scenarios, including 376
standard and 47 checked launches. Saturated and rollback outputs matched
exactly. Unsaturated results differed by at most 2.23e−16 across the
22 final state arrays, with a budget error of 3.33e−15 m³. The debug
saturated run including initial setup took 175.14 seconds on software
Vulkan. These timings are unsuitable for hardware performance estimates.

Added a typed host intrinsic for adding two declared floating inputs and
reused the restricted host grammar for checked calls. Arbitrary native
statements and expressions are rejected. The checked evaluator also
supports discarded int32 atomic OR and vector finite/NaN checks. All 46
active importer tests and the explicit CPU and software Vulkan dynamic
record tests passed, including three initialized flag words with 137
contending workers.

The external `flood` test now includes `adaptive_restart`. With ordered
and checked modes enabled, the original 8 × 15 adaptive fixture passed
on both devices for MUSCL–Euler, FV2–RK2, Hancock and low-Froude Hancock.
It checks conservative state and soil against an independent first step
(rtol 2e−13 and atol 2e−14), exact dense/sparse checkpoint continuation,
face volumes, nonnegative depth and absolute residual below 2e−12.
Ordered launches were 282, 550, 188 and 188 respectively on each device.
Each Hancock scenario used 94 checked launches. This result includes
serial reference execution and is not an acceleration benchmark.

### Parallel checked floating reductions

Checked FP64 add, min and max with unused return values use bounded
per-worker packets. Up to 32 events use one leader per destination.
Larger sets use the stable inverse index and a segmented 32-way tree.
Homogeneous updates are allowed on a slot. Mixing operators, a normal
store or a read of that slot causes rollback. Other slots may still
be accessed through the same array. Each tick with floating operations
reads 12 status bytes plus any grouping metadata. It reserves 17 extra
double registers per worker. A hot row is folded in parallel. The sum
can have a different rounding order from the sequential CPU reference.

On CPU and Mesa, 1, 4, 5 and 1,037 workers each submitted nine adds and
two extrema into six initialized bins. All sums and extrema were exact.
Conflicting operations, reads, writes and incompatible storage were
rejected without publishing results. Ordered mode off translates 21 of
22 FV2 definitions including seven checked kernels. CPU MUSCL–Euler
passed. RK2 stopped at an input/output alias, addressed separately.

### Checked aliases and fully parallel flood restart traces

The original RK2 orchestration intentionally reuses an intermediate
array for its destination. Exact checked aliases now share the staged
owner, immutable snapshot and conflict checks. Distinct overlapping
windows, multiple writers and aliases of isolated integer atomics are
rejected. On Rust CPU and Mesa an in-place permutation of 137 records
saw its own preceding writes. A cross-worker variant failed with the
original storage intact.

All four original adaptive flood oracle and restart tests passed with
`WARP_CHECKED=1 WARP_ORDERED=0` and the original tolerances on CPU and
software Vulkan. Launch counts across the four were 1,786 standard CPU,
1,794 standard Mesa and 1,396 checked per backend. Ordered count zero.
Some source kernels group several cells per worker on the CPU scheduling
path. Counts alone say nothing about occupancy or speed. One further
reproducer for standard code with two argument names for the same array
found that snapshotting could hide a preceding write.

### In-place reads in standard kernels

A reversed three-row store followed by an increment through a second
binding of the same buffer returned [3, 2, 1] on Rust CPU. Warp 1.17
returned [6, 4, 2]. The input snapshot taken before dispatch made the
first store invisible to the read. The importer now tracks the order of
reads and writes through helper arguments and both loop bodies and
conditions. Eligible scalar kernels get an additional specialization
using the validated writable layout. Ambiguous overlaps fail binding or
command editing before any store.

The host extension tests passed on CPU and Mesa with 59 translated
kernels. They check the reversed rows through capture, a helper reading
across three iterations, a while condition, alternate disjoint bindings
and rejection when source and destination workers differ. The compiler
suite also checks the case where a packed loop reads before its first
write. A safe in-place version must check that read against the same
injective map as the store.

### Coupled rainfall rejection, withdrawal and BDF2 replay on Rust CPU

The first surface trial reached an unsupported sparse face helper at
launch 21. Reusing definite-assignment facts under an unchanged scalar
inequality fixed that rejection. The checked and standard paths now
share this proof, with explicit invalidation for rebinding either
operand. All nine sparse FV1 definitions translate with checked mode.
One further kernel among 70 exercised by the Warp CPU run needed a
by-value vector. It now takes typed scalar components on the Rust side.
Warp CPU accepted vectors, NumPy arrays, tuples and lists of the correct
length, including FP32 inputs to a three-component FP64 parameter.
Recorded command edits and capture have separate tests.

Subsequent trials exposed empty scalar and vector geometry inputs, an
unset temporal history field and a missing chronology table. A direct
load under a length guard can accept an empty array, but any nonempty
input must still cover the requested extent. The checked interpreter
represents an unset scalar-array field as an empty array with ordinary
bounds checks. A guarded column table can be absent only when no row
is selected. The compiler derives this from the actual condition and
immutable scalar binding, and validates edits and table widths.
The 62-kernel host harness and five-kernel checked harness passed on
Rust CPU and lavapipe. The importer suite passed 50 tests.

The new external `coupled` test builds one extension from 18 modules
across the three read-only projects. The case factory is observed to
compare paired state after the original tests. On Rust CPU, rainfall
rejection and retry and finite supply with complete momentum withdrawal
each matched 23 fields exactly. The original BDF2 failure, restoration
and two subsequent replays matched 30 fields, including temporal and
forcing arrays. The respective cumulative mass defects were 6.74e-14,
-1.91e-19 and -1.63e-12 cubic metres. In total 69,002 standard and
8,583 checked launches ran, with no ordered execution. These are
single-column tests. Building the selected modules produced 123
translations and 18 unused unsupported definitions.

### Checked register lifetimes

The compiler now checks instructions before allocation and after
renumbering. It follows incoming uses back through the control-flow
graph, including loop latches, and keeps contiguous local components for
dynamic indexing. A bounded traversal falls back to a private slot when
its work budget is exhausted. Across 20 checked programs in the selected
coupled build, the sum of register counts fell from 54,617 to 2,180.
The maximum per worker fell from 17,480 to 459. These are scalar slot
counts, excluding the program counter, staging and metadata.

The reference and compacted instruction streams produced the same exact
results over 137 workers, two paths, 1,031 loop iterations and dynamic
component selection on CPU and software Vulkan. All three coupled CPU
scenarios remained exact. The first clean coupled Vulkan run stopped on
a GPU-only FloodWarp readback helper missed by the CPU-derived module
list. The test now includes that module explicitly. The registers example
compares original and compact allocation with identical arithmetic and
reports measured buffer peaks and transfers separately.

### Bounded register storage for checked programs

The CPU reuses one private register bank. Vulkan executes windows of
workers sized for 32 MiB of program counters, registers and pending
reduction packets. All windows share source snapshots, staged results
and global worker IDs. A regression uses 65,518 registers per worker and
273 workers. The five Vulkan dispatch windows include a partial last
window. The test verified the exact FP64 sum and all destinations on
Rust CPU and Mesa. An out-of-range access and an overlap with worker zero
in the last window each left both caller outputs intact.

The first run exposed a lost preflight check for extremely large launches.
The three high reduction tags are now reserved explicitly before dispatch.
The checked test and Vulkan Clippy pass. The release comparison before
windowing is recorded in native/docs/benchmark.md.

### Scalar types, optional arrays and checked clamp

Warp 1.17 CPU probes confirmed that builtin int and float mean int32 and
float32 in array declarations. The bridge had passed both classes straight
to NumPy and selected 64-bit storage on this host. Builtin array, vector,
matrix and size queries now share the same normalization. Explicit NumPy
dtypes preserve their width.

Conditional lowering accepts i32 zero and nonzero tests. A bare rank-one
array length proves nonempty storage inside its true arm. Standard and
checked-parallel execution on CPU and Mesa agreed with the Warp probe
for empty and populated weights, signed zeros, infinities, NaN, negative
and positive flags and a permuted destination. The checked path now
supports scalar clamp. The two selected DarcyWarp adjoint files translate
8/8 and 2/2 respectively with checked execution enabled. This is static
coverage, separate from model comparisons.

### Generic array precision in checked kernels

A type query on a named array element at constant zero indices now
checks rank and element width. Checked programs compile distinct static
FP32 and FP64 variants and keep overload checks at launch. The nine-kernel
Python integration test passed on Rust CPU and Mesa, including a 3 × 5 × 7
generic accumulation, a direct 3D kernel, wrong precisions, an excessive
worker count and a zero divisor. At this point the 19 original DarcyWarp
3D kernels all translate with checked mode enabled. The first transient
run still needed a host dot product on CPU and rejected a guarded empty
barrier table on Mesa. Neither failed run is counted as model validation.

### Optional row tables

The original packed derivative case supplies an empty 0 × 3 table under
a row-count test. A direct read-only table may now have zero rows when
every use is dominated by that test. Offset views, writes and unguarded
reads still require full dimensions. An eleven-kernel CPU and Mesa build
exercised the new rule. A short table, a nonempty row count with zero
columns, a partially missing last row and a missing mandatory table
all failed without changing the destination.

### Device array utilities and companion inputs

The bridge exposes array_inner and array_sum through warp.utils. They
use the same Rust FP32 and FP64 kernels on both backends. A 32-way
first pass combines products without a full array of contributions.
Capture stores the array handles, axis and prefix count for replay. A
persistent CPU NumPy output view receives updates immediately.

The first Mesa shader failed CubeCL validation on an accumulator initialized
by a cast. Seeding each nonempty group from the first element fixed this.
The native axis test passed a 100,003-element dot product, a 100,002-element
prefix, vector sums and inner products along an axis, and empty input
handling on CPU and Mesa. The warm call used no additional allocations
or host transfers. The Python CPU tests also cover all three dimensions,
a transposed input, shape errors, overlap and three graph replays.

A rank-one zero-length test can guard a companion array. The generated
wrapper checks the companion on every launch where the guard is active.
The original packed balance kernel needs this rule when a whole pair of
optional inputs is empty.

### Multidimensional checked dispatch

Hidden read-only stride arguments retain the trailing extents of 2D and
3D launches. Global worker IDs still drive read and write ownership.
A 14-kernel CPU and Mesa extension verified an indirect 2D rotation,
a 3D structure input with a pruned member, a recorded command resized
from 3 × 5 × 11 to 2 × 3 × 7 and rollback on each invalid axis. The
same tests verified the new axis sums, inner products and three graph
replays in both precisions on both devices. Direct and checked programs
remain separate modes in the trace.

### Coupled replay with an unchanged deadline

The clean e511a34 build exercised three original coupled cases. On Mesa
the first cold rain trial failed the Newton deadline. On retry, rain and
finite withdrawal each matched 23 Warp CPU fields exactly. BDF2 passed
the original rollback and replay assertions but accepted five intervals
instead of four. Its cumulative infiltration differed by 1.49387768e-6
m³. This cross-backend comparison failed. The original run did not log
rejection causes, so a deadline is a possible explanation.

A separate BDF2 warm-up hit the original 120 s limit twice, then completed
one interval in 63.44 s. With a fresh test model the four accepted intervals
ended at 0.01, 0.02, 0.03 and 0.04 s. The maximum difference from Warp
CPU over 30 fields was 5.4211e-20, with a cumulative mass defect of
−1.63095622e-12 m³. Mesa executed 68,141 standard and 8,360 checked
launches for this case in 338.82 s. No ordered fallback was used.
The optional WARP_COUPLED_WARMUP=1 test mode exercises a separate model
before the measured cases. The harness records its time and any failed
attempts, accepted times and rejection reasons. No numerical or wall-clock
limits are changed.

### Guarded variable-length row reads

The importer recognises a read-only range between adjacent endpoints of a
stable row map under a scalar launch predicate. It checks the extra endpoint
and each referenced table extent through the existing device index summary
before the first output store. A disabled term may omit both buffers only
when their reads are dominated by the same guard. A positive typed scalar
may also guard a direct storage term. The 15-kernel extension regression
passed on Rust CPU and Mesa software Vulkan, including an empty disabled
pair, short data, negative endpoints and invalidation on a changed map.
The original transient packed test now reaches the independent dense solve.
That comparison still needs precision-alias and in-place binding support.

### In-place residuals, mixed defaults and scalar tile paths

The alias analysis keeps the union of writes for storage permissions and
back edges and uses reaching stores for snapshot hazards. Only a proven
kernel exit can remove stores at a join. A helper return does not exit its
caller. The module cache includes the observed precision, re-translates a
mixed module and requires the exact compiled identity for each kernel.
An immutable boolean may disable a direct input requirement. Paired
collectives can select their explicit width-one path on any device while
carrying a larger host block hint. The effective width is frozen for replay
even without a hint. Unpaired collectives still require matching dimensions.

Twenty-kernel CPU and Mesa extension checks passed. Cases include changing
a module default between two declarations, FP32/FP64 in-place rows, command
edits with an invalid active table and a changed tile width. Branch tests
retain hazards after a conditional exit and after either arm can write.

### Rectangular views and capacity

Measured Warp 1.17 CPU array capacity on dense, sliced, transposed and vector
arrays. It is the leading dimension times the leading byte stride. A
5×3 FP64 array reports 120 bytes, its transpose 24, and alternate rows 144.
This value describes the view for host accounting. Bounds and overlap checks
use the actual allocation and reachable address interval. Positive-step
tuples, columns, integer axes and nested views share the existing device
gather/scatter path. Negative strides remain unsupported. Extension checks
passed on Rust CPU and Mesa Vulkan, including writes through a column and
alternate rows, out-of-range axes and a transposed subview.

### Shared helpers and stream routing

If inline checked translation exceeds the existing 131,072 instruction or
register budget, retry with shared helper bodies. Specialise by declaration,
numeric shape, known integer values and exact storage identity. Each worker
keeps its own caller selector. Static returns are visible to the verifier
and register allocator. A later call cannot overwrite an earlier result.
Two routing kernels that exceeded the budget now use 4,029 and 3,819
instructions with 480 and 472 allocated registers respectively.

Added typed local record vectors, one-time unconditional array field
binding, scalar power and FP64 vector atomics through checked component
offsets. A checked rank-one scalar buffer whose length is queried can be
absent. Its length is zero and any actual access fails before commit.
Twenty-three-kernel extension checks passed on Rust CPU and Mesa Vulkan
including an eight-level call tree, conflicting writes, null output and
1,031 workers each submitting twelve FP64 additions across seven rows.

The original DarcyWarp stream history test now runs 38 distinct kernels,
with individual, contiguous, split and restored steps. All 36 observed
arrays agreed with Warp 1.17 CPU at the original absolute 1e-9 tolerance.
Rust CPU was exact (878 standard, 518 checked launches). Mesa software
Vulkan reached 3.56e-15 maximum absolute error (832 standard, 588 checked).
Both used zero ordered launches. The routing module translates 12/14 with
checked execution. A native barrier and a separate sampling kernel remain.

### Bounded device reuse for checked dispatch

Checked launches lease immutable instruction words, binding metadata and
the literal/scalar prefix from the existing device pool. Match complete
bit patterns including signed zeros. These leases cannot be confused with
writable scratch and share the configurable byte and entry limits. Each
idle image also has a host comparison copy. Device counters exclude
host copies. CPU copies directly to its scratch bank.

On a 37-item software Vulkan probe a cold launch performed 3 uploads
(144 bytes) with 8 logical allocations. Repeating it needed zero uploads
and zero allocations, with 8 pool hits. Changing +0 to -0 uploaded just
16 bytes. Editing a same-length instruction array uploaded 96 bytes.
Disabling scratch retention restored the initial costs and left zero
idle entries. The native checked suite passed on CPU and Mesa Vulkan.

### Custom vector records and host-side arithmetic

Support named vector arrays up to 32 scalar lanes in checked programs,
including helper arguments, rank-two columns, positive-step views and axis
reductions. Record width participates in shape, ABI and replay checks.
The extension now exposes host scalar min/max, abs, exponential, logarithm,
square root, rounding and floating predicates. Direct Warp 1.17 probes
confirmed FP32 rounding of Python floats, FP64 results for typed values,
first-operand signed-zero ties and single-NaN handling in min/max.

The 25-kernel suite passed on CPU and software Vulkan for wide vectors,
invalid columns and signed-zero cases. The original three diversion cases
also passed on both devices at 1e-13 absolute tolerance and exact total
outflow. The tabular sampling kernel now translates, taking the routing
module to 13/14. The level barrier still needs explicit synchronisation.

### Parallel sweeps over vertical columns

A syntax-tree analysis proves a unique horizontal coordinate pair for
each worker and bounds forward and reverse layer scans. Reads one step
off the current cell require a dominating boundary check. The analysis
recognises short-circuit disjunctions and a coefficient zeroed on the
edge before a positive test. Stores stay in the current cell. Mutable
arrays cannot supply horizontal neighbours. Generated wrappers check
the full grid shape, layer count, worker count and signed offset range
before dispatch. Unsupported helper effects fail translation.

The standard importer now covers 19/19 definitions in DarcyWarp's 3D
kernel module. Fifteen mutations of valid sweeps failed translation.
The 26-kernel extension passed on CPU and software Vulkan, including
FP32 and FP64 cumulative sums in both directions on 1, 105 and 459
cells and preservation of both outputs on eight invalid launch variants.
The first 36-field stream restart comparison moved 308 launches from
checked execution to standard on each backend with the same results.

### Independent partial outputs

Recognise a sum or subtraction into `tid // span` for an immutable positive
span. Each physical worker owns one partial, starts with its existing
value and applies the masked additions in logical input order. Multiple
outputs share the pass. Work within a segment is sequential, so this
mapping benefits from many segments. It uses no contribution array or
cross-workgroup synchronisation. A new proof recognises the row-major
3D inverse with a dominating size guard. Check all three dimensions and
the product before dispatch. Unproven shifts still require checked mode.

The 28-kernel CPU and Mesa extension suite passed, including 100,003
FP32 and FP64 inputs with spans 1, 17, 256 and 100,019. Both destinations
matched independent indexed NumPy updates exactly on repeated launches.
Volume cases included truncated, exact and padded launches. Thirteen
invalid mapping mutations failed standard translation. The FP64 3D face
module now translates 7/10 definitions in standard mode, including both
the masked dot partials and the head residual norm.

### Reusable checked programs

Generated code now retains the immutable instruction and literal slices
in a Rust `checked::Program`. Validate every instruction on first use and
cache the verified argument layouts and floating reduction destinations
with the program. Publication is thread-safe. Every caller still checks
the layout, shapes, device, aliases, scalar values and dynamic accesses.
The raw slice API constructs a fresh program, so mutating a slice between
calls cannot leave a stale proof.

Rust CPU and software Vulkan replay tests rejected incompatible ranks,
record widths, argument counts, storage permissions, devices, short
arrays and invalid overlapping bindings. A failed first verification
did not block a later valid request. The 28-kernel generated extension
passed on CPU. The registers example now has `reverify` and `retained`
modes for the same guarded program with 32,768 conditional additions.

### Ownership memory and status transfers

When verified instructions never read mutable storage and there are no
aliases or floating packets, a single 32-bit writer ID suffices for each
staged scalar. This saves eight bytes per staged scalar and retains the
duplicate-writer check. Reader tracking is restored when the caller
rebinds an input to the same output. On Vulkan, the last worker window
queues global reader validation before reading status. The validation
shader only reports conflicts on a completed successful quantum.

The native CPU and software Vulkan suites passed. The 139-worker alias
test switched from legal out-of-place reversal to conflicting in-place
reversal, then legal identity reads with and without aliasing. One
eight-byte readback per Mesa launch covered both completion and errors.
Only the two aliased calls issued an extra validation kernel. Failed
results stayed private. Existing multi-window conflict and packet
reduction tests also passed.

### Stream and groundwater histories on 6ee46a7

The original four-period stream history, split and checkpoint test passed.
Across 36 arrays the maximum absolute error against Warp 1.17 CPU was
zero on Rust CPU and 3.55e-15 on Mesa. Each used 210 checked launches
and 1,186 or 1,210 standard launches, respectively. All 35 additional
routing scenarios passed on all three runtimes. Rust CPU used 16,382
standard and 1,244 checked launches. Mesa used 16,359 and 1,057.
Neither case used ordered execution.

The original 459-cell masked steady and transient case exercises a
packed multigrid hierarchy, three time steps, conductivity rebinding,
directional responses, restore and a dense rerun. Eleven reported
Krylov choices include the six period records. Default Rust CPU matched
Warp CPU to 2.78e-17 maximum across nine arrays with 48,125 standard
launches. For matching FGMRES runs, CPU matched exactly and Mesa differed
by at most 1.78e-15. Both three-period histories matched exactly. All
52,139 Rust CPU and 52,644 Mesa launches used standard mode. The last
543 converted partial sums cut Mesa dispatches from 78,417 to 62,670,
synchronisations from 3,818 to 1,646 and allocations from 3,343 to 2,242.

The initial default GPU versus CPU comparison failed the additional
1e-10 absolute / 1e-12 relative thresholds on two fields despite passing
all original assertions. The CPU default automatically chooses PCG for
the symmetric packed problem. Repeating with the public FGMRES option
on Warp CPU alone reproduces both differences, up to 3.90618e-10.
Keep these failed controls in the reports. The method-matched comparisons
use unchanged thresholds. The test selects devices and the CPU method
through the host interface. It leaves the production sources untouched.

### Controlled conversion outputs from c73eb0fe

All four upstream dev references still match the starting table. This
host exposes Mesa llvmpipe 25.0.7 with shaderFloat64 and no hardware
adapter. Inventory reports and converted crates now use exclusive
creation. Extension updates use a private temporary file and verify the
marker and destination before publishing. Cargo runs from the engine
checkout, rejects multiline source paths in build directives and starts
generated projects with the workspace lockfile. The importer suite passed
57 tests, including failed rebuilds, prior files and symlink cases.

### Dependency review after 073f000

cargo-audit 0.23.0 with RustSec advisory-db at
`c5d0516f42507460e57f18636b3dccc07e4344cb` found two PyO3 and six
ZIP advisories. The CLI reads named NPZ members in memory with encryption
disabled. The reported ZIP extraction and encryption paths are unused.
Updated PyO3 to 0.29.3 and ZIP to 9.10.0, keeping the ABI3 bridge and
only the flate2/zlib-rs deflate backend. The new lock has zero reported
vulnerabilities. Eight maintenance warnings remain for transitive chrono,
paste and six UNIC crates through Turso, CubeCL and RustPython. Reproduce
with `cargo audit` against a current database. All eight CLI tests and
the 62-kernel extension regression passed on CPU and software Vulkan.

### Checked ownership and staging after 9b87256

All checked bindings now share one 32-bit tag per staged scalar. Negative
worker IDs denote sole readers, zero denotes shared reads and positive
IDs denote writers or reduction operators. A second reader checks for
intervening writes before reading. Aliases must bind a real input to
a real update. Owners span the full launch and a failed claim discards
all staged results. This removes the extra mutable snapshot, copy and
reader validation kernel. CPU and Mesa passed repeated shared reads,
early and late conflicting writers across three register windows,
aliased reversal, packet reduction conflicts and the 28-kernel extension.

On llvmpipe the debug `registers vulkan-software compact` example verified
50,003 exact results. Three warm launches fell from 27 to 24 dispatches,
1,200,096 to 24 device-copy bytes and 4,204,516 to 3,804,492 peak logical
bytes. Both used zero new allocations and 24 readback bytes. Elapsed
times were 0.103 and 0.108 seconds, with no demonstrated speedup.

### Structural dimensions and integer magnitude

Static conversion folds bounded integer products, sums, differences and
bit masks, plus exact integer-to-float module constants. A single integer
definition used as a named vector length is available inside device code.
Dynamic and overflowing expressions stay unsupported. The multiresolution
exchange acceptance module now translates 4/4. Checked integer absolute
value unlocks the RichardsWarp line solve helpers. Standard and checked
integer magnitude preserve Warp 1.17 CPU's INT_MIN result, including in
debug builds. The 30-kernel CPU and Mesa extension checks passed.

### Guarded storage and inactive reductions

The two-cell SHANZ exchange case exposed four binding errors. Compiled
segmented reads now check the second immutable index map while the uniform
gate is active. Direct scalar outputs with the same uniform guard on every
access may be absent when inactive. A disabled reduction no longer demands
a per-worker counter. Checked struct fields preserve the vector type on a
missing binding and reject any actual access transactionally.

The 34-kernel CPU and software Vulkan bridge tests passed, including stale
and negative indices, active missing fields and short outputs. Both original
mixed exchange restart variants and the ledger and shared-pool controls
passed on Rust CPU with ordered fallback disabled. Active link validation
conservatively checks the entire map, including unused entries.

### Original restart and exchange acceptance

The FloodWarp adaptive test now runs Warp CPU first and compares the
original dense and sparse restart cases through 24 steps. Rust CPU was
exact for Hancock, low-Froude Hancock, RK2 and MUSCL Euler. The largest
final state error on llvmpipe was 2.23e-16 or less. All residual magnitudes
were below 3e-14. Original assertions and tolerances are intact. The
report separates factory time, initialization or restart, cold and
subsequent solver calls, device counters and process high-water RSS.

The SHANZ tests now run two groundwater cells per surface cell with host
or device supply, failed correction rollback, simultaneous infiltration
and exfiltration, checkpoint reload and continuation. Both Rust CPU
runs matched Warp CPU exactly across 22 fields, including the correction
schedule and step sizes. Cumulative mass defect was -2.115e-16 m³.
The three original column comparisons also matched exactly, including
30 fields in BDF2 replay. Model tests require finite compared states and
nonempty parallel traces. A checked kernel can become standard without
invalidating the science test. The explicit reference controls remain
separate.

### Measured scratch policy

The original Hancock test on llvmpipe exposed repeated eviction of
immutable instructions, shape tables and reusable buffers. With 128
entries instead of 32 and the same 256 MiB byte limit, a dense 20-step
continuation made 102 logical allocations instead of 1,400. Host uploads
fell from 1,800,784 bytes to 144. The sparse continuation made 100
allocations and uploaded 144 bytes. The full case's peak logical storage
grew from 745,852 to 1,012,296 bytes. Dense solver time was 0.555 vs
0.512 seconds in single debug observations. Dispatches (3,841), readbacks
(8,160 bytes) and synchronizations (621) were unchanged. The allocation
and transfer counts motivated the new default. Both limits remain
configurable and zero disables retention. Device uploads now also avoid
an intermediate host vector copy when given a borrowed slice.

### Captured binding reuse and aliases

Frozen invocations retain a storage plan for the captured array objects.
Changing a command or rebinding its struct makes a new plan. Replays
refresh host views, activate typed storage and recheck launch constraints.
Checked inputs with exactly the same storage, shape and dtype as a writer
can use its staged data directly. The low-level Binding enum adds Alias
for an input without storage. A missing, duplicate or non-writable owner
is an error. Normal generated Rust kernel signatures are unchanged.

In the debug replay probe, 30,000 one-element CPU graph launches took
0.142 s vs 0.276 s. Three warm checked replays on 100,003 elements on
llvmpipe removed three allocations, reduced device copies from 2,400,144
to 72 bytes and dispatches from 27 to 24. Peak logical bytes fell from
8,800,944 to 8,000,920. No elapsed-time improvement was established for
the checked workload. CPU and Mesa passed native checked, host and
checked extension tests, including command edits, conflicts and rollback.

### Launch limits and Krylov controls

Reject empty launch ranks, check raw and retyped byte lengths, avoid
truncation when deriving a dispatch grid and allow zero groups without
dividing by zero. The sole runtime unsafe block documents its allocation
and handle lifetime invariants. CPU and Mesa dispatch tests passed.

All 15 FGMRES and packed-cycle comparisons now run with ordered fallback
disabled. Finite checks exempt exactly four intentional NaN positions
verified against Warp CPU, including the negative squared norm. The
largest packed-cycle difference on Mesa was 2.23e-16 or less.

### Hardware and original-model acceptance from e01043c

Added a selector-checked Bash runner and two optional original-model
comparisons. RichardsWarp steady recharge and hydrostatic columns at 8 and
16 layers matched Warp CPU exactly on Rust CPU and Mesa across 16 fields.
For SHANZ mixed resolution, cold software pipeline compilation exceeded
the original deadline. A separate warm-up allowed both device and host
supply tests to pass unchanged, including checkpoint continuation.
Maximum field error was 1.33e-23 or less across 22 fields per test.

The original 100,000-cell confined solve matched 749 PCG iterations and
the full residual history, with maximum head error 3.43e-11 m or less.
At 1M cells Mesa reached 2,585 iterations with max head difference
1.74e-8 m, inside the agreed 1e-7 m scale-case cap but outside the
small-case allclose diagnostic. Initial rho was 751531795.7230159 for
sequential Warp CPU accumulation versus 751531795.7229947 for the
32-way Rust tree on both targets, also the math.fsum result. This
identifies an early rounding difference. The full cause remains open.

### Host staging and checked record arrays

CPU `wp.array(copy=False)` now retains compatible writable contiguous
NumPy memory through the safe mirror, including slices and graph replay.
Conflicting launches through separately wrapped overlapping NumPy storage
fail before dispatch. Unsupported alias layouts fail explicitly. Annotation
rank is bounded before allocating shape metadata. CPU and Mesa passed the
62-kernel bridge tests. Checked struct fields now allow missing matrices
and volumes. Active access to a missing matrix rolled back all writes on
both backends. The original DarcyWarp river case then reached a separate
problem with postponed scalar annotations.

### Guarded vector grids and postponed struct annotations

Look up deferred scalar, vector and record names without evaluating
annotation strings. A guarded flattened vector read can omit storage
when disabled. Validate the last padded record and int32 address range
on the active path. The 63-kernel host tests passed on CPU and Mesa.
All three mobile-geometry subtests from DarcyWarp now passed their
original assertions on Warp CPU, Rust CPU and Mesa, including the
transient semismooth Newton river case with retained storage and fluxes.

### Precision-specific generic arrays and receipt coverage

Keep the existing dual-precision ABI when possible. Otherwise try each
fixed generic dtype with the usual safety checks. The bridge rejects
incompatible buffers. A 106-definition DarcyWarp subset gained five
translations, including the face storage operator. CPU and software
Vulkan passed the 65-kernel host suite and all 14 original 2D water
receipt assertions. The expanded production test also compares every
numeric receipt array and package rate with Warp CPU. Two cases have
no kernel traffic, three only fill or copy. Keep those controls separate
from the nine solver paths, which include upstream experimental FAS.

### Paired numerical reductions

A release probe with two independent sums and 100,003 inputs took seven
dispatches. Fusing corresponding levels on the accelerator reduced that
to four with the same per-channel 32-way order, no extra transfers and
50,832 → 51,648 scratch bytes. FP64 cancellation results matched the
separate trees bitwise. CPU retains sequential reuse of one workspace.
The release fusion suite passed on Rust CPU and llvmpipe, including
FP32, uneven extents and invalid lengths. Timings are diagnostic only.

### Physical dispatch selection from ceb8301

The 100,000-cell PCG solve retained 749 iterations and the same maximum
head and history errors on Mesa. Pairing reduced solve dispatches from
13,510 to 11,257 with 816 extra peak logical bytes. Inventory with ordered
off reached 427/463 DarcyWarp, 332/365 RichardsWarp, 406/529 FloodWarp
and 26/31 SHANZ CPU builds and Vulkan type checks.

CubeCL 0.11.4 has device-local tuning sets, profiling and graph support.
Application buffers cannot safely be replayed for candidate selection.
Generated direct kernels now accept bounded Vulkan workgroups, 2D and
3D tiles, and 1/2/4 items per thread on eligible one-dimensional bodies.
Keep early exits, ordered paths, grouped ownership and materialized
indirect grids within their original execution constraints. Odd sizes,
partial tiles, edited conditions, FP64 and CPU-only imports passed. These
checks used software Vulkan. No physical optimum has been inferred.

### Contention-aware timings

Record CPU service, scheduler wait, VM-wide steal and quota throttling
alongside raw elapsed time. Estimates account for overlapping worker
delays and bound the correction by measured service. A two-worker test
covers overlapping waits, missing samples and unadjusted hardware timing.
The original 100k-cell CPU oracle used 3.190 CPU seconds over 3.204 s
elapsed with 13.9 ms runnable delay and 1% VM-wide steal.

### Device profiles

Load bounded versioned data by hardware identity, driver, compiler and
source fingerprint. Direct launches look up a kernel or family by rank,
size and precision. Missing and incompatible profiles preserve the
generic launch. Software devices have a separate namespace. Tests cover
locked incremental updates, invalid choices, stale identity, symlinks,
foreign files, odd shapes and indirect dispatch.

### Explicit calibration and automatic dispatch

Added Rust device discovery, bounded searches, kernel-specific disposable
trials, resident CPU and Vulkan comparisons and a JSON CLI. Classified
grouped writes can vary the number of rows per workgroup only. Preserve
source order within each destination. LLVMPipe checked 24 small workload
classes in 4.61 s with exact agreement. A fresh process reused all 24 in
0.004 s and applied three alternate strategies. Separate tests covered
an imported increment, per-kernel persistence, reset and live inputs.
This measures dispatch selection on a software adapter only.

### Model timing and optional host controls

The Python bridge exposes the Rust device probe, profile, incremental tune,
reset and benchmark. Tested the FP64 reduction path, cache reuse and
invalid filters on Mesa. `accept-vulkan.sh --calibrate` adds the portable
comparison. Model reports include solve-only wall and CPU time, estimated
contention, validation status and measured launch overrides.

Release `926c18b`, 3 llvmpipe threads, FP64 PCG from zero heads, 100k
cells and 749 iterations. Warp CPU, Rust CPU and Mesa wall times were
3.204/2.354/2.094 s. Service-bounded estimates were 3.190/2.335/2.028 s.
Both conversions matched heads within 3.43e-11 m. The original Canterbury
stage-two 100 m case with sea precedence reached 70 cycles on all three
paths, active heads within 7.96e-13 m and discrepancy about -5.48e-6%.
Keep this optional control failed. Two net budget fields differed by
4.85e-8 m³/day on flows near 1.38e7 m³/day. No budget tolerance changed.

### Imported helper diagnostics

Both lowerings now check required, duplicate and unknown arguments with
one static binder. SHANZ's stationary diagnostic passes eight arguments
to the current nine-argument FloodWarp water exchange helper. Report the
missing `dry` parameter and keep the kernel unsupported. Tested 32
translation and checked-path cases and verified the actual diagnostic.

### Packed unsigned connectivity

Checked programs now support unsigned 32-bit masks, logical shifts and
bit-preserving signed conversions. Keep full width in the FP64 register
bank and reject invalid counts before committing writes. CPU, Mesa,
the dynamic bridge and rollback tests passed, including high-bit words
and 137 reversed indices. A source scan gained seven RichardsWarp
translations (339/365), including coarse relations and the transpose.
That count does not establish full solver execution.

### RichardsWarp rolling terrain and multilevel actions

Lower checked comparison chains with single evaluation and short circuiting.
Bound private vectors and matrices by the 255-component instruction
encoding. Keep the 32-lane public array bound. Empty one-dimensional
int64 arrays can guard dead instrumentation paths. Enforce the empty
binding on every call and reject actual int64 loads in this specialization.
Tested a nonempty counter above 2^60 and invalid local rows without writes.

The dev scan now translates 343/365 RichardsWarp kernels. Its original
rolling terrain test passed independent Galerkin and vertical block
checks. All three level matrices and all three vertical solutions matched
Warp CPU exactly on Rust CPU and Mesa. The trace had nine standard and
nine checked definitions. The two flux stages require empty search
counters. This small heterogeneous case is a correctness check only.

### Checked execution on long-running terrain workers

Profiled two synchronized rolling terrain setups in one process. On the
warm pass internal flux used 297 separate status reads. After two short
probes, batch up to 16 ticks while retaining sticky errors, per-lane
termination, cumulative completion checks, staging and the existing
instruction cap. Packet reductions still drain every tick.

On Mesa, internal flux went from 622 dispatches and 297 reads to 355 and
23. Its warm elapsed time went from 0.311 to 0.204 s, whole warm setup
from 0.400 to 0.292 s. Single diagnostic runs with synchronization after
each launch, including scheduler delays. No cold compilation benefit
established. Six terrain arrays remained exact. CPU and software Vulkan
tests covered long loops, a fault inside a batch and rollback.

### Launch shape coverage

The first release profile changed 14 of 40 paired calibration workloads
and zero launches in the two groundwater solves. The majority of measured
alternatives used two elements per lane, previously restricted to rank
one. Allow disjoint linear lanes over 2D and 3D grids as a separate
alternative to tiling. Retain one item per lane for early exits, reductions
with mapped outputs, grouped writes and indirect launches. Add the shared
IR to profile invalidation. Software Vulkan scheduling, import, indirect,
grouping, fusion and dispatch tests passed, including a 37 by 23 Warp
grid and 5 by 11 by 19 field with partial four-item groups.

### Preserve intermediate precision, vector copies and signed orientation

The Warp CPU probe returned +1 for integer sign at zero and preserved
the original vector when a copy was mutated. Implement int32 sign in
both paths and checked vector copies with lane-wise conversion. Resolve
stable module decimals, distinguishing explicit double literals from
ordinary FP32 arithmetic. Fold finite NumPy single-precision constants
only through recognized constructors and typed arithmetic.

A new test caught a numerical issue on Mesa in both standard and checked
kernels. Widening a narrowed 0.44 kept the original value instead of
0.4399999976158142. Observe the FP32 result by classifying NaNs at the
conversion boundary. CPU and Mesa now agree exactly on the round trip,
including half-way cases. All 28 translation and six checked tests passed.
Source scans reached 428 DarcyWarp, 344 RichardsWarp and 413 FloodWarp
kernels, including wave routing, geometry screening and two Hancock
endpoint operators. Arrays of structures still block link requests.

The bf6a787 release calibration on llvmpipe took 44.30 s for 94 classes.
18 of 40 paired benchmarks used different launches with exact outputs.
Three resident FP64 affine launches on 1,000,003 items took 8.78 ms
generic and 6.23 ms selected. The two full groundwater cases still chose
generic strategies. No whole-solver tuning gain established.

### DarcyWarp native SFR2 wave history

Included the original wetting, wave merging, checkpoint, rising water
table and tabulated section checks in the history runner. The receipt
requires benchmark_results/sfr_mf662_audit from the DarcyWarp tree.
On ccf66c0, all 13 routing calls passed. Compared 117 arrays with Warp
CPU, including the full wave history and five budget terms. Maximum
absolute differences were zero on Rust CPU and 1.67e-15 on Mesa. The
original maximum compartment residual of 1.043e-6 was reproduced.
All three kernel definitions ran in checked parallel mode. This is
sequence evidence, separate from a full watershed run.

### Unsigned repair masks and structure signatures

Checked uint32 OR uses the same resident 32-bit atomic bank with a
bit-preserving copy. Restrict the new binding to OR, reject mixed reads
and writes and commit only on success. Checked tests exercise bit 31,
329 colliding updates and failure rollback. Unused structure
arguments can retain their host positions without binding fields.
Added public enum variants Access::AtomicBits and Binding::AtomicBits,
which may require updates to exhaustive matches.

All 115 selected terrain definitions translated in a combined extension.
The original cached vs uncached face and Jacobian test passed on Warp
CPU. Rust CPU encountered the checked instruction bound in the second
packed search. No numerical pass claimed for this case.

### Reuse conditional grids across captured loop iterations

Vulkan IndirectPlan holds two packed count buffers and one immutable
shape list for multiple launch extents. A single predicate dispatch
refreshes both branches. Recheck aliases and shapes on entry to each
Python replay. GPU_EXECUTION_INDIRECT=off selects host decisions.
Tracing retains exact decisions. No change to graph capture eligibility
or spatial local stepping. No driver command-buffer reuse claimed.

A 4,097-step captured loop (513 values plus one countdown) issued
4,104 predicate dispatches and three warm scratch hits, previously
8,208 and 16,416. Termination still read 2,052 bytes. Mesa elapsed time
was 1.182 to 0.885 s, CPU service 1.574 to 1.141 s and estimated
uncontended time 1.157 to 0.802 s. A single step showed no time
benefit. Four indirect tests and the Python host suite passed with
positive, zero and negative flags, partial groups and the override.

### Rolling face fluxes and Jacobian parity

A diagnostic CPU run showed one worker completing four packed searches
just beyond 1,024 resume ticks. Keep the original limit. Forward private
copies within a basic block, invalidate on direct and dynamic lane writes,
then discard unobserved copies, literals and thread IDs. Verify before
and after remapping branch targets. Keep floating atomic packet schedules
unchanged. The search stream shrank from 5,370 to 4,465 instructions.

All 54 observed fields from the original three-state cached/direct operator
test now pass. Maximum absolute difference from Warp CPU was zero on Rust
CPU and 4.44e-15 on Mesa. Six standard and 17 checked definitions ran.
This small operator test includes preparation and observations. End-to-end
elapsed times were 0.088 s Warp CPU, 1.724 s Rust CPU and 13.201 s Mesa.
All checked tests passed, including loop backedges, invalid dead operands
and vector overwrites. Removed a redundant selector match in grid setup.

### Two-pass sum fusion and contention controls

The 100k, 1M and Canterbury release solves at bf6a787 selected no alternative
launches. On 1M FP64 cells, Warp CPU, Rust CPU and three-worker Mesa took
107.063, 120.423 and 56.778 s elapsed. Estimated uncontended durations
were 106.884, 120.155 and 55.181 s. Mesa consumed 144.857 CPU seconds.
All ran 2,585 iterations. The converted head difference was 1.74e-8 m.
The history control remains red at 5.99e-10. Preserve the original limits.

Try folding the last two levels of a sum into the single output lane when
33 through 128 inputs remain. Preserve the exact 32-way tree, accumulator
and slot. The new SumTail and PairTail tuning families use separate FP32
and FP64 measurements. Disabled, indirect and uncalibrated launches keep
the generic path. Boundary and cancellation tests on Mesa gave identical
bits with four dispatches reduced to two for the two operations together.
The first FP64 paired calibration selected fusion at 90 vs 116 microseconds
including resets. The scalar calibration retained its generic plan.

### Profiled model execution and timing coverage

Release 818bc77 calibrated 98 classes in 44.05 s on three-worker
llvmpipe. Forty-five changed strategy and 23 of 44 benchmark comparisons
applied alternative launches. All compared outputs matched Rust CPU.
The 100k PCG solve used 10,506 vs 11,257 Vulkan dispatches but elapsed
time rose from 1.919 to 1.986 s. Canterbury changed 57,461 launches,
8.429 to 8.025 s elapsed and 7.907 to 7.577 s estimated. At 1M the
profile changed 23,271 launches and took 58.294 s elapsed, estimated
56.925 s. No consistent whole-solver speedup. The Canterbury net-budget
and 1M history differences remained unchanged.

Share Linux timing diagnostics across the original confined and convertible
solvers, packed FGMRES, transport, FV1 and dense/sparse restart calls.
Newton, terrain operators and coupled tests report whole workflow timing.
Keep raw time, aggregate process CPU and contention estimates distinct.
The new calibration guide covers device identity, overrides, cache reuse,
application integration and search limits.

### Numerical record arrays and dense hydraulic structures

Support copied rank-one numerical records in the checked path. Preserve
dtype and declaration order with immutable typed columns. Reject mixed
records, out-of-range integers, unsupported field layouts, unequal
column lengths and writes. Bad indices on graph replay leave outputs
unchanged. Added FP64 acos with half-angle range reduction and checked
log2. CPU and Mesa passed the boundary sweep and 40-kernel bridge checks.

The dense leg of FloodWarp's shared-donor case rejected its excessive
trial and reproduced the uninterrupted continuation after restart.
The partially full circular link exercised acos. All 91 arrays and step
records matched Warp CPU on Rust CPU and differed by at most 6.21e-25
on Mesa. Final residual was 4.44e-16. Tile scheduling remains separate.

### Production acceptance checks

Fixed a shadowed group name that skipped the mixed-resolution SHANZ
schedule and correction assertions. Both supply paths matched Warp CPU
through both exchange directions, with 25 fields exact on Rust CPU and
maximum difference 1.33e-23 on Mesa. The three coupled controls share
one freshly built registry. The packed reference now initializes Warp
before synchronization. Included packed FGMRES and terrain flow tests in
the hardware suite. Both passed on CPU and Mesa, including graph restart
and the 393-layer line solve.

### Tuning short dispatches and captured loops

Profiles now separate up to 128 workers and tune how often eligible
device-predicated loops read the condition back. Replaying a 37-step
loop with batch 16 instead of eight reduced host polls from five to
three at a cost of eight extra inactive bodies. All six batch sizes
preserved the result on Mesa. The smallest exhaustive trial kept eight.
Profile isolation, generated launch, indirect and Python replay tests
passed. This changes no eligibility rules for model graph capture.

### Process CPU and contention in native reports

Added Linux process CPU seconds and estimated loss to the Rust tuning
and benchmark windows, including cold and resident batches. Use the
already locked rustix process clock for a CPU service floor that includes
workers that exit. Physical GPU timings remain unadjusted. Six native
tests, the CPU-only example build and a 100,003-element CPU run passed.

### Krylov workspace lifetime

RichardsWarp could not promote its Krylov basis to FP64. Its solver uses a
weak reference to prove the old array has no remaining Python owners before
allocating a replacement. Enabled PyO3 weak references on the bridge array
and tested both retained and released ownership. The original promotion,
checkpoint restore to FP32, and replay now pass on Rust CPU, matching the
Warp CPU state, step schedule and work counts. No solver changes.

### Release calibration and availability

At e414fdd, llvmpipe with three workers and one BLAS thread calibrated
111 choices in 49.35 s. Forty-six differed from generic. A later invocation
reused all entries in 6.8 ms. All 55 paired native comparisons agreed
exactly and 20 changed strategy. That correctness run shared CPU with a
test. The solver measurements below ran separately, without other builds.

Each cell gives elapsed / estimated uncontended / process CPU seconds.
The latter can exceed elapsed time. Retain the measured scheduler delays,
guest-wide steal and quota counters. The adjusted value is an estimate.
The original Warp 1.17 controls and comparable earlier Rust CPU controls
(Canterbury 926c18b and million-cell bf6a787) were reused.

| Solve | Warp CPU | Rust CPU | Software Vulkan generic | Software Vulkan profile |
|---|---|---|---|---|
| 100k PCG | 3.430 / 3.400 / 3.400 | 2.330 / 2.318 / 2.318 | 2.359 / 2.281 / 4.700 | 2.261 / 2.209 / 4.606 |
| Canterbury | 9.701 / 9.664 / 9.664 | 9.803 / 9.766 / 9.766 | 9.192 / 8.557 / 24.561 | 8.551 / 8.010 / 23.153 |
| 1M PCG | 107.063 / 106.884 / 106.884 | 120.423 / 120.155 / 120.155 | 55.522 / 54.461 / 143.864 | 56.018 / 54.816 / 144.644 |

PCG used identical zero heads. The 749-iteration comparison passed
(maximum head difference 3.42e-11 m). The 2,585-iteration case met
the head limit at 1.74e-8 m but missed the history check at 5.99e-10.
Both Canterbury runs used the archived model top and took 70 cycles.
Two net budget terms differed from Warp CPU by 4.84e-8 m³/day.
The maximum head difference was 7.96e-13 m. Preserve both strict failures.
Tuning removed 749, 3,500 and zero dispatches respectively. There was
no consistent solver gain. These timings say nothing about physical GPUs.

### Preserving cancellation and FP64 range reduction

Mesa simplified (1 + x) − 1 to x at x = 2⁻⁵⁴ and folded the split
log(2) products in exponential range reduction. An explicit FMA alone
did not restore precision. Observe the intermediate using its sign and
magnitude before cancelling a term. Extend the previous adjacent Kahan
pattern to nested expressions, helper returns, scalar and vector locals,
branches and augmented assignments. No application names enter the rule.

Correct the exact reduced mantissa difference in log. In a million-point
near-one Vulkan sweep, exact matches to host ln increased from 648,071
to 926,879 with no remaining two-ulp differences. Peak relative exp
error in the math regression fell from 6.95e-14 to 2.09e-16. Host and
Mesa rounding, math and local importer tests passed. An isolated storage
calculation matched the source after guarding cancellation. A ten-step
test still diverged at step three before fixing the exp range reduction.

### Concurrent conversion

Two importers can share a Cargo target and generate different registries
under one cdylib name. Cargo releases its own lock before the caller
copies that file. Hold a separate target lock from before build through
atomic publication. Resolve the configured target with locked, no-deps
metadata in the engine directory. Tests check lock contention, separate
targets, symlinks and preservation of the prior module. This coordinates
warp-import processes. Direct builds of warp-compat require a separate
target while importing.

### RichardsWarp transient acceptance and dispatch evidence

At 176cb52 the nine original backward Euler and BDF2 cases passed
770 fields per backend. Rust CPU matched Warp CPU exactly. The maximum
software Vulkan error in nonlinear storage fell from 8.97e-14 to
6.94e-18. Drainage was exact. Check schedules, weights and work counts
exactly, other floats at the existing 1e-13 relative and 1e-14 absolute
limits, and all states for finiteness. The tests include rejected loads,
forcing, precision promotion, contact history, rollback and replay.

Include those cases in --models. Time each successful advance separately,
including synchronization. Preserve independent comparisons after a
failure and emit process CPU, wait and contention estimates in TSV and
JSON. Add a revision-matched inventory join with an explicit exclusion
list for fixtures and cross-algorithm controls.

### Local vector scales and remaining application timings

Evaluate a matching scalar once before scaling or dividing a local
floating vector. This covers aliases such as v *= v[0] and unblocks
RichardsWarp root storage derivatives. The original three-layer root
problem passed the analytical exponential profile and dry demand limit.
Compare 21 fields including derivatives for a permuted mixture of dry,
unsaturated and saturated cells. Rust CPU was exact and Mesa differed
by at most 3.55e-15. All five kernels ran in standard parallel mode.

Instrument the older packed cycles, Krylov controls, tridiagonal solves,
terrain, routing, exchange and history drivers. Keep distinct timing
rows for all 35 routing cases. Exclude duplicate cross-solver control
measurements. Local importer tests and all 15 Warp CPU reference timing
records for Krylov and packed cycles passed.

### Release checks at 9559c21

Started at c73eb0fe. The four dev tips at the top of this log still
match upstream. With FP64 aliases, checked enabled and ordered disabled,
all 1,220 translations built on CPU and type-checked on Vulkan. Use
model-evidence.sh for actual dispatches and comparisons per device.

| Package | Parsed / discovered | Standard parallel | Single | Checked | Translated |
|---|---:|---:|---:|---:|---:|
| DarcyWarp | 463 / 463 | 334 | 28 | 66 | 428 |
| RichardsWarp | 365 / 365 | 237 | 19 | 91 | 347 |
| FloodWarp | 529 / 529 | 251 | 66 | 102 | 419 |
| SHANZ | 31 / 31 | 22 | 0 | 4 | 26 |

The separate ordered scan used 18, 2, 26 and 0 ordered definitions.
Some replace checked variants. FloodWarp local FV1 now translates
`_update` and promotes `_accept` to standard parallel. Local time stepping
still needs independent verification.

Isolated solver seconds after contention adjustment, same settings
as the previous scale table. Warp CPU controls use the same saved
inputs and histories. All converted runs used 9559c21. See benchmark.md
for the estimator, CPU service, timing scopes and hardware command.

| Case | Warp CPU | Rust CPU | llvmpipe generic | llvmpipe profile |
|---|---:|---:|---:|---:|
| 100k PCG | 3.400 | 2.619 | 2.025 | 2.006 |
| Canterbury K-cycle | 9.664 | 10.024 | 8.192 | 7.471 |
| 1M PCG | 106.884 | 109.034 | 56.230 | 57.104 |

Only 100k passed every limit. The two previous strict misses and
iteration counts were unchanged. The profile changed 5,996, 57,024 and
18,099 launches respectively. Only 100k reduced dispatches, from
11,257 to 10,506. Calibration took 48.98 s for 111 workload classes.
All 55 independent batches matched CPU. Eighteen changed strategy,
including one slower FP64 stencil at 999,991 elements. No general speedup
or physical GPU measurement follows from this run.

The release suite passed 37 native tests, 14 application test groups
and the standalone columns, operators and scale checks. There were
472 measured intervals over 95 cases. The two method-specific CPU
controls have no Vulkan row. No ordered execution was accepted.

| Package | Rust CPU dispatched | Software Vulkan dispatched | Vulkan isolated / sequence / model | Vulkan model scenarios passed |
|---|---:|---:|---:|---:|
| DarcyWarp | 151 | 148 | 5 / 22 / 144 | 25 |
| RichardsWarp | 130 | 130 | 0 / 47 / 96 | 25 |
| FloodWarp | 43 | 44 | 0 / 1 / 44 | 16 |
| SHANZ | 9 | 9 | 0 / 5 / 9 | 5 |

Counts overlap. Vulkan counts definitions reaching a shader, including
shared checked programs. Sequences and models show participation.
Adding Canterbury and million-cell PCG raised the DarcyWarp Vulkan
count to 149. The two failures involve 24 definitions and reduce its
model-validated count to 121. The separate FGMRES versus PCG control
is excluded. Matched FGMRES history differed by at most 1.78e-15.
No physical GPU or complete catchment workflow was verified.

### Input-order CPU reference

A first diagnostic changed only the final fold and left a nonzero error
in the first dot product. The generated map had already summed 32 items
per partial. Materializing one contribution per logical worker and
adding in index order from the existing accumulator eliminated the
differences in both PCG histories, both head fields and the Canterbury
budget. The diagnostic ran 749 and 2,585 PCG iterations and 70 K-cycles.
This isolates reduction order in these cases. Keep the production checks
and the parallel implementation intact.

Expose the diagnostic through --cpu-reference-sums, a CPU-only build
option. Preserve it through precision specialization and alias variants.
Trace every launch from these modules and reject it from production
evidence. Thirty translation tests, six evidence and publication tests
and two CPU fusion tests passed. The CLI rejected a Vulkan request.

The first CPU diagnostic wrapper omitted the Canterbury boundary-policy
argument. Pass the output directory before sea_precedence for this driver.
The corrected run reproduced all 70 cycles, heads, residual and budget.

### Adaptive confirmation

An FP64 stencil candidate won calibration but took 12.91 ms against
10.09 ms generic for a separate three-launch batch. A targeted isolated
check reversed the result at 7.92 versus 10.31 ms. Confirm short wins
with a longer synchronized comparison before persisting them. Only
repeatable built-in cases that cleared both existing screens are eligible.
Keep single-launch trials unchanged, cap growth at four times the
original count and validate each result. Reject incomplete searches.

Fresh llvmpipe calibration took 51.00 s for 557 configurations in
111 classes. The longer check ran 35 times and restored the generic
plan four times. Forty-one classes selected other schedules. The large
FP64 stencil kept the generic plan. No numerical mismatches occurred.
The corrected CPU diagnostic script completed all three scale cases
and reported exact fields and histories separately.

### Calibrated release and paired reports

At b7fbd0a all four dev tips, diagnostics and 1,220 translation IDs
matched the previous inventory. The revised profile changed 2,996,
32,350 and 7,755 launches on the three isolated software Vulkan solves.

| Case | Wall s | Estimated uncontended s | CPU s | Dispatches | Fences |
|---|---:|---:|---:|---:|---:|
| 100k PCG | 1.951 | 1.923 | 4.052 | 10,508 | 1,501 |
| Canterbury | 8.240 | 7.681 | 22.448 | 122,315 | 33 |
| 1M PCG | 57.566 | 56.104 | 148.098 | 38,798 | 5,173 |

Only 100k passed every limit. The same histories and budget terms
missed the strict checks. The 1M timing is close to generic. All 55
calibration benchmark comparisons matched CPU bitwise, 17 used changed
schedules. A 20M FP32 resident batch needed no new allocations or host
transfers after setup. The 128 MiB binding limit excluded 20M FP64
and mixed on this adapter.

Passed 39 release engine tests, 136 default and 150 combined-feature
workspace tests, the isolated host test and a CUDA/ROCm type check.
Cargo audit found zero vulnerabilities and eight unmaintained warnings
with advisory DB c5d0516f. No physical adapter was available.

Add matched-methods.csv to model acceptance. Verified all 472 intervals
in 158 rows against the separate records. Reject duplicate timings and
conflicting scopes, split different settings and preserve missing values.

### Scalar readback scheduling

Profiling the 100k solve showed 1,501 synchronizations, mostly for a
one-element flag followed by a one-element residual. Use CubeCL's
multi-buffer read after a repeated pair and an independent measured win
for the precision. Cache only the second value until consumed or any
mutable storage access. Use weak references to the backing storage.
The fallback stays separate, and paired_readbacks counts actual pairs.

On llvmpipe, 2,000 isolated pairs fell from 220 to 123 ms estimated
uncontended. With generic launches, forced pairing cut the PCG fences
to 754 at a cost of eight unused bytes on the final iteration. All
100,000 heads and 750 history entries matched the separate reads bit
for bit. The two orders of the comparison gave separate/paired estimates
of 1.765/2.153 s and 2.203/2.093 s. No consistent solver speedup.
Host tests covered replay, alias writes and overrides. The tuner tests
cover FP32 and FP64 contents, counters and invalid profile geometries.

### Release verification at 8a29099

The four dev revisions at the top of this log were unchanged. Rebuilt
and Vulkan-checked every supported definition. All translation IDs and
diagnostics matched 9559c21. All 40 native tests and 14 application groups
passed, followed by the standalone model controls. The report step used
a relative path after changing directories. Locate the filter from the
checkout root and rerun that step on the saved measurements. Verified
all 472 intervals in 158 matched rows, including 215 solver windows.
Short intervals lacked enough scheduler data for 43 estimates.

llvmpipe calibration tested 561 configurations in 113 classes over
50.44 s. It changed 46 schedules and reverted nine during extended
confirmation. Reusing all choices took 5.7 ms. All 57 separate batch
comparisons matched CPU exactly. Twenty-one changed strategy. One tiny
graph was slower. For 64 paired FP64 reads the generic and selected
batches took 4.89 and 2.53 ms adjusted, with 129 and 65 fences.
RustSec 6fe4086e reported zero vulnerabilities and eight unmaintained
warnings for the unchanged lockfile.

| Solver on llvmpipe | Wall s | Estimated s | CPU s | Paired reads | Fences |
|---|---:|---:|---:|---:|---:|
| 100k PCG | 1.918 | 1.864 | 3.968 | 748 | 754 |
| Canterbury | 8.366 | 7.674 | 22.196 | 0 | 33 |
| 1M PCG | 58.984 | 57.717 | 149.198 | 2,584 | 2,590 |

The fresh 100k Warp CPU and Rust CPU solves took 3.227 and 2.552 s
adjusted. The Warp inputs and reference histories matched the archived
arrays exactly. The other two Vulkan runs reused their saved references
and retained both prior comparison failures. The profile kept generic
launches on Canterbury. Fewer readback fences did not improve 1M time.

### Checked updates with sparse floating-point atomics

The original 20-step Hancock restart made 540 device reads. Of those,
520 occurred inside launches and 200 inside the Euler update. Its
checked program rarely produced floating-point updates, yet the host
read every tick to check whether it needed to apply one.

Batch empty ticks. A nonempty packet records the tick and maximum lane
width together. Later dispatches in that batch leave all lanes and
packet storage intact until the host drains the packet. Preserve the
instruction limit, sticky errors, ownership checks and reduction order.
A forced-generic release comparison saved 100 fences and 1,200 bytes
per layout for 20 additional dispatches. All seven arrays, restart,
steps and both budgets matched bitwise or exactly.

CPU and software Vulkan tests covered delayed updates in 137 workers,
a full packet followed by a ninth contribution and a subsequent bad
index. The device cancellation test distinguishes time order from
merged lane order. Isolated the existing duplicate-writer test from
a simultaneous read/write fault that could take diagnostic precedence.
Both still require an error and intact outputs.

### Release validation at 468cf55

Starting from c73eb0fe on main, retained the upstream dev revisions
listed above. All 1,388 production definitions, translation IDs and
diagnostics matched 8a29099. CPU-built and Vulkan-checked 1,220.
The standard suite dispatched 331 definitions on llvmpipe with no
ordered launches. Five had isolated kernel comparisons. The remaining
evidence is at sequence or workflow level.

Passed 136 default and 150 combined-feature workspace tests, the
isolated host test, 40 release engine tests, all 14 model test groups
and the standalone controls. CUDA and ROCm passed type checking only.
Physical validation remains pending.

Mesa tested 561 candidates in 113 classes over 54.05 s. Reuse took
4.7 ms. All 57 independent batch comparisons matched Rust CPU bitwise.
Seventeen changed execution. Twelve had lower adjusted times and two
stencils had higher times. Three lacked an estimate.

| Current software Vulkan solve | Wall s | Estimated s | CPU s | Dispatches | Fences |
|---|---:|---:|---:|---:|---:|
| 100k PCG | 1.914 | 1.883 | 3.995 | 10,508 | 754 |
| Canterbury | 8.619 | 8.065 | 23.412 | 122,315 | 33 |
| 1M PCG | 57.785 | 56.550 | 148.852 | 38,798 | 2,590 |

The extended Canterbury budget and 1M residual-history comparisons
still failed at their original limits. The 100k solve passed. All three
met the head criterion. The input-order CPU control remains separate.

With tuning off, isolated 20-step Hancock restarts on 8a29099 and
468cf55 gave adjusted dense times of 251.48 and 269.54 ms and sparse
times of 286.99 and 211.82 ms. All seven fields matched bitwise.
Both layouts went from 541 to 441 fences and 7,520 to 6,320 readback
bytes. Dispatches rose from 3,761 to 3,781. These single measurements
do not establish a hardware speedup.

Reprocessed the saved reports without rerunning models. The expanded
TSV preserved the previous 15 columns and 158 matched rows across 472
intervals, including 215 solves. 45 short windows lacked estimates.
Keep layout setup only once and absolute peaks separate from deltas.

### Hancock scheduling profile after cdc09f0

On the original 8 × 15 adaptive restart, the two face sweeps took 14.26
of 23.81 ms inside instrumented Rust CPU launches. On llvmpipe, faces,
Euler and acceptance dominated. Vulkan received 120 workers for each
ranged launch. The checked importer folded the host predicate, leaving
one worker to process the entire 256-item CPU batch.

Reuse the existing proof of a disjoint span and bind the scheduling
choice on each checked launch. Preserve CPU batching, ordinary native
intrinsics, bounds, ownership and rollback. The 20-step dense and sparse
cases each fell from 3,781 dispatches and 441 waits to 3,101 and 261.
Estimated software Vulkan times with tuning off were 198.06 and
177.43 ms. The original restart passed with maximum state difference
2.22e-16. Seven importer checks passed on CPU and software Vulkan,
including partial batches, packed indices and an invalid write.

### Direct private vector components

Resolve an in-range literal component only inside its basic block.
Invalidate facts at indirect writes. Keep the runtime check for every
other index. Copy removal now also covers floating reductions when
every path is forward-only and fits in one instruction quantum.
Retain the original bank boundaries even with fewer register slots.

The checked face program fell from 3,595 instructions and 193 private
slots to 2,399 and 72. Its 40 instrumented CPU calls fell from 14.26
to 9.00 ms. The 20-step Hancock dense and sparse intervals measured
19.39 and 17.03 ms on Rust CPU, 146.32 and 145.68 ms on llvmpipe
after adjustment. Both changes preserved all seven fields bitwise per
backend against the starting release. The IR, checked engine and
importer suites passed, including packet boundaries and bad indices.

### Bounded device reductions

Short floating packets of 33 to 256 slots now elect a sole writer per key
and reproduce the stable 32-way tree directly. This removes inverse map
construction and count readbacks. Keep the original left fold through
32 and sorted groups above 256. Checked CPU and Mesa tests cover
cancellation at both cutoffs, mixed keys, tail slots, conflicts and resume.
The 20-step cases each fell to 2,401 dispatches and 181 waits. Estimated
llvmpipe times were 111.07 and 114.27 ms. All seven final arrays and
restart and budget checks still matched the baseline per backend.

### Compile checked host arithmetic

For verified programs of 64 to 4,096 instructions and at most 256
registers, emit Rust basic blocks for arithmetic, control flow and
immutable reads. Resolve aliases on every launch. Use the same evaluator
for ownership, mutable access, reductions and uncommon operations. Honor
packet and instruction boundaries exactly. A resumed invocation can
rejoin compiled blocks at the next branch. Other programs retain the
interpreter. Checked CPU and Vulkan suites include an indirect loop with
multiple suspensions and rollback after late indexing and overflow errors.

On the upstream 128 by 80 dense Hancock channel, five FP64 steps took
61.03 ms on CPU, down from 162.47 ms at the starting release. The
original mixed Manning case took 67.60 ms, down from 151.38 ms. Both
matched the Warp CPU fields exactly. The instrumented mixed Euler,
contact flux and acceptance launches fell from 56.6/43.4/30.1 ms to
20.4/18.1/11.1 ms. The small dense and sparse restart intervals measured
8.64 and 6.45 ms. These figures exclude extension build and warm-up.

### Larger upstream channel control

Add the upstream Hancock channel to the adaptive acceptance run and an
optional separate per-call profiler. On 400 by 250 cells and five steps,
estimated uncontented times in milliseconds were Warp CPU 26.55, Rust
CPU 1,495.85 and Mesa 7,039.75 on the starting build. At `9ff547b`
the figures were 23.49, 610.61 and 1,810.82. Device dispatches and waits
fell from 11,660 and 1,630 to 1,261 and 115. Rust CPU agreed exactly
and the largest Mesa difference was 8.88e-16. All three reported
-1.46e-11 m³ residual. Storm intervals remain untested here.
In the 128 by 80 mixed-power control, the default FP32 power operation
first differed in the source pass on Mesa. Maximum state difference
was 6.50e-10 and the strict comparison failed on both old and new builds.

### Mixed precision source pass

The first divergence occurred in the original mixed-power source pass.
For a direct float64 widening of float32 power, retain binary32 arguments
and result, using the portable double approximation internally on the
accelerator before rounding. CPU still uses host powf. Standalone FP32
shaders keep their existing requirements. CPU and device math tests passed.
Both channel sizes now pass with maximum state error 2.78e-17 and exact
x-face volumes on Mesa. Both restart layouts retain the original fields
bitwise per backend. No tolerance changed.

A separate grouped FP64 staging trial saved 240 device dispatches at
100,000 cells but raised estimated elapsed time from 1.81 to 1.90 s.
The paired sparse control also failed to show a benefit. Dropped the trial.

### Share memory checks across compiled and interpreted execution

Extract the read claim and checked store into the evaluator shared with
CubeCL. Host blocks can now access aliases and commit to staging through
these helpers without re-entering the instruction decoder. The mixed
10,240-cell interval fell from 67.60 to 51.05 ms and FP64 from 61.03 to
52.90 ms. Instrumented Euler, contact and acceptance calls fell to
17.2/13.8/9.1 ms. Checked engine and importer tests passed on both
backends and the restart controls remained bitwise unchanged.

### Remove dead copies and specialise proven device loops

Bound backwards liveness to one million block/register pairs and eight
passes. Keep the conservative fallback. Skip forward jump chains, preserving
backedges and guards. Reuse the proven one-item device span to remove
only a redundant final loop test when no other cycle remains and the old
path including that test fits one instruction quantum. Keep the CPU
batch, entry and increment checks, packet grouping and bank windows.
The two face programs dropped to 1,973 and 2,255 instructions. Device
contact and Euler dropped from 1,911 and 594 to 1,233 and 447.

In a paired 100,000-cell FP64 run on the same VM, estimated llvmpipe
time fell from 2.495 to 1.950 s and process CPU from 6.389 to 5.173 s.
Absolute times varied between runs. Per-call profiles confirmed less
CPU time in contact fluxes and Euler. The original channel and restart,
checked CPU and Mesa, and IR tests passed. Added a reduction to the
packed chunk and failed-write regression.

### Checked shader selection

The verification pass now selects one of two CubeCL variants. Keep
the complete numerical evaluator for programs using log, log2, exp,
acos or power. Omit their software FP64 expansions for other programs.
Selection is independent of arrays, scalar values and application.
The 100,000-cell channel took 1.754 s adjusted and 4.655 s process CPU
on Mesa, compared with 1.950 and 5.173 s before selection. The profile
showed lower Euler, contact and acceptance CPU cost. Each selector and
a return to ordinary arithmetic passed on CPU and Mesa. Checked import
and both restart comparisons passed.

### One million active cells

Euler needed a 176,082,136-byte input bank, exceeding the 128 MiB Mesa
binding limit. Pack a whole immutable array into the spare tail of
staging when necessary. Keep mutable and atomic offsets unchanged and
exclude this tail from grouping, ownership and commit. A bounded two-bank
regression exercises exhaustion, rollback and independent atomic storage.

The original 1,250 by 800 FP64 channel passed five steps on all three
methods. Estimated / process CPU seconds were Warp CPU 0.213 / 0.213,
Rust CPU 7.470 / 7.470 and llvmpipe 14.409 / 40.463. Maximum state
difference was 8.33e-17 and all water residuals were zero. Mesa reported
2,485 dispatches, 511 waits, 618 allocations and 1,024,838,392 peak
logical bytes. Each individual array and the total mutable region must
still fit a binding. Whole arrays are placed in argument order.

### Reuse the CPU tag lease

The serial CPU worker now operates directly on its exclusively borrowed
tag storage. Fetch operations preserve prior values, overflow and conflict
semantics. This removes the auxiliary vector and two full traversals.
At one million cells peak host RSS fell from 1,581,128 to 1,549,244 KiB.
Estimated Rust CPU time was 7.135 s with exact Warp agreement. Device
tag operations are unchanged. Both checked execution suites passed.

### Scratch turnover

Under byte pressure evict the oldest entry large enough to cover the
shortfall, otherwise the largest. Preserve entry limits, oldest-first
eviction at the entry cap and the existing byte budget. This keeps small
immutable images and status buffers resident during large allocations.
Memory, fusion, checked and restart tests passed.

For the million-cell solve, Mesa allocations fell from 618 to 186 and
uploads from 121 (503,904 bytes) to 1 (144 bytes). Peak logical bytes
rose from 1,024,838,392 to 1,034,939,552. Rust allocations fell from
276 to 132 and adjusted time from 7.13 to 6.72 s. Peak host RSS rose
from 1,549,244 to 1,635,372 KiB. The benefit on Mesa is allocation and
transfer volume only. Elapsed estimates were 14.41 and 15.51 s.

### Include Hancock in the model comparison tables

Add the original channel to the paired method table with its grid and
precision. Report setup, warm-up, compilation, measured CPU service,
estimated contention, rejected trials and workflow memory independently.
Require a validated timing from all three backends in model acceptance.
A warm-up compilation is part of warm-up time. The diagnostic replay
remains outside the solve interval.

Discarded a further integer and literal specialization. The million-cell
Rust control increased from 6.72 to 7.03 s. Grouping compiled forward
branches also gave inconsistent timings across sizes and increased code
generation. Neither experiment changed the execution path.

Clean engine e139210 passed the default, feature, isolated bridge and
software Vulkan acceptance runs. At the four dev revisions listed under
Starting point above, the inventory compiled and Vulkan type-checked
1,220/1,388 definitions. Traces cover 337 dispatched kernels, 332 with
shader evidence and 300 observed in passing model comparisons. Counts
overlap. No ordered launches or failed comparisons were observed in
this selection. The report check preserved every existing measurement
and produced 475 intervals in 159 matched rows, including the channel.
The two single-solve temporal reports now include their workflow RSS.

### Shrink checked storage and clear full windows in the first dispatch

CPU workers borrow disjoint FP64 inputs. Aliases continue through the
owner's staged, tagged memory. The device allocates the maximum reachable
packet width for bounded forward programs without changing the worker
window. Full windows of at most 128 rows clear their own interleaved
registers before use. Partial windows retain a parallel fill because
the packet base may be unaligned to the last stride.

Against e139210 with tuning off, peak Rust process RSS for the original
million-cell channel fell from 1,635,936 to 1,472,064 KiB. Allocations
fell from 132 to 84. Estimated CPU solve time moved from 7.28 to 6.96 s.
Mesa dispatches fell from 2,485 to 2,041. Waits held at 511 and timings
were close (14.97 and 14.91 s). At 100,000 cells Mesa used 1,201 versus
1,261 dispatches and 240,472,540 versus 248,386,092 peak engine bytes.
CPU and software Vulkan passed the release checked tests, including a
stale bank with two full windows and a three-lane tail. All seven
restart outputs matched their earlier backend results bit for bit.

### Tune checked dispatch width

Replace the evaluator's fixed group size with the existing validated
Vulkan planner. A disposable gather with a conditional and staged output
uses the same checked evaluator. Select by active window size and keep
one worker per lane. Reject incompatible profile geometry, item count
and precision. Reject conditional device handles before staging because
the prior fixed dispatch could execute an inactive branch. Hancock now
reports its solve-specific launch policy.

A dedicated llvmpipe calibration of 31 to 524,287 workers took 2.38 s.
It retained 128 threads at all four sizes and reused all four entries
on the next call. All benchmark outputs matched CPU exactly. Forcing
64 threads changed the checked launch and kept cancellation-sensitive
sums bitwise equal. Multi-item and tiled overrides retained the generic
plan. A disabled indirect branch left its output unchanged.

Discarded private expression reuse. It reduced instruction count but
increased the million-cell solve from 6.96 to 8.09 s on Rust CPU and
14.91 to 15.61 s on llvmpipe, with six more device waits.

### Checked index lists and dynamic face schedules

FloodWarp's optional dynamic Hancock mode needed a checked loop with
an inline atomic append. Reuse the standard reservation proof and stable
scan for one exclusive append of an unchanged 1D worker index. Stage
the other writes. Reject aliases and extra counter, shape or ticket
uses. No changes to model sources or the default schedule.

Release ownership and checked tests passed, including CPU and software
Vulkan rollback on bad capacities, counters, indices and conflicts.
On the upstream 131 × 79 FP64 channel both sparse and dynamic schedules
matched their Warp CPU references over five accepted steps. Rust state
matched exactly and maximum Mesa state error was 8.33e-17. Both water
residuals were zero. Dynamic scheduling cost 2,035 Mesa dispatches
versus 1,493 sparse on this case. Keep schedule selection explicit.

### Confirm checked tuning on a divergent loop

At 3d063ab the 100,003-worker gather favored 256 threads. For the
100,000-cell FP64 Hancock solve that profile changed 48 checked plans.
Adjusted llvmpipe seconds were 1.824 generic, 1.977 checked-only, 1.987
fully calibrated and 2.155 forced to 64. All passed the same numerical
checks. The earlier 256-thread result did not generalize.

Require a material win on a second checked program with eight or
sixteen iterations before publishing a nondefault width. Reuse the
existing search, CPU oracle, reverse-order confirmation and budget.
The new loop matched its analytical result on CPU and llvmpipe.
The explicit 100,003-worker challenge kept 128 over 256. Separately,
fresh checked calibration took 2.50 s, selected 128 in the initial
search at all four sizes and reused all four entries on reload. These
are software measurements. Physical adapter calibration remains open.

### Group contiguous vector lanes in generated Rust CPU blocks

A shared instruction change reduced the 100,000-cell channel time but
regressed the million-cell llvmpipe run from 15.45 to 17.51 s after
contention adjustment. Discarded that experiment. The device evaluator,
bytecode, budget and resume positions are unchanged.

For a proven sequence inside one CPU block, check the complete scalar
range once. Preserve every private register assignment and all per-lane
ownership tags and conversions. Stop grouping on a base register change.
In Vulkan-enabled release builds with tuning off, adjusted Rust CPU times
fell from 606 to 473 ms on 100,000 cells and 6.98 to 6.11 s on one
million. Both FP64 states matched Warp CPU exactly. All seven restart
outputs remained bitwise identical. The checked bridge tests include
multiple writers, an out-of-range row and repeated writes by one worker.

## Production solver qualification from 74e849b

Verified dev heads before running. Use pdurney93/DarcyWarp
`56359d689cfb3d30b9c66357e9f8bade69c1c899` for native comparisons.
Its last two changes select the multilayer line V-cycle and default native
CPU workflows. Retain Lincoln's 10ce6ae corpus for translation regression.
The RichardsWarp, floodwarp and SHANZ dev revisions still match the
Starting point table. No physical adapter is available here.

Original RichardsWarp `validation/nmpfa_reuse/measure.py`, default Warp
CPU with one pinned worker, selected packed red-black vertical lines.
Seven levels run from 5,184 to four columns, eight from 25,600 to four.
The reference reported no compiler events. Each row is one solve or
the sum of fixed intervals. Setup is separate. All physical gates passed.

| Case | Cells | Setup s | Solve wall s | Process CPU s | Newton | Krylov |
|---|---:|---:|---:|---:|---:|---:|
| Slope steady | 103680 | 2.70 | 5.242 | 5.231 | 8 | 90 |
| Flat steady | 103680 | 0.38 | 4.731 | 4.704 | 8 | 113 |
| Seasonal, four BE steps | 103680 | 2.35 | 17.253 | 17.219 | 26 | 270 |
| Pumping, 20 steps including 18 BDF2 | 103680 | 2.70 | 57.111 | 57.005 | 105 | 682 |
| Slope steady | 1024000 | 25.07 | 67.082 | 66.987 | 8 | 122 |

The largest absolute transient budget defect was 4.43e-6 m³ or less.
No rejected steps. At 1,024,000 cells operator and multigrid application
took 16.42 and 14.39 s. These figures establish local Warp controls only.

Extended bridge evidence with the actual execution path, single-worker
counts and optional synchronized timings. Checked Rust blocks can still
resume the interpreter. Seven importer tests and the isolated CPU and
software Vulkan release bridge checks passed, including rollback.

Packed GMRES exposed a binding error. A shared coefficient vector with
17 elements was required to cover all 103,680 workers. For read-only
scalar arrays indexed exclusively by unmodified zero-based range
iterators, validate the scalar bound independently. Mixed access retains
launch coverage. All 31 translation checks passed. Both release bridges
completed a 17-worker projection on two coefficients and rejected a
negative or oversized span with unchanged output. A separate terrain
setup failure in the checked donor search remains open.

### Million-cell V-FCG control

Personal DarcyWarp dev, `bench_cpu.make_case` 1000 by 1000, seed 42,
unchanged initial heads, FP64, six levels and hclose 1e-4 m. Every path
passed the upstream physical audit with eight outer iterations and
112 cycles. The Warp and translated paths used a separate 100 by 100
warm-up. The native rows are standalone CLI timings. CPU and sampled
wait in those rows include process startup and I/O. Build settings differ
between the two Rust workspaces. No claim of a difference between them.

| Method | Solve wall s | CPU s | Run queue s | Max head difference m |
|---|---:|---:|---:|---:|
| Original Warp CPU | 13.129 | 13.11 | 0.017 | reference |
| Fork native Rust, 4 workers | 2.537 | 7.816 | 0.028 | 0 |
| Workspace native Rust, 4 workers | 2.378 | 6.916 | 0.059 | 0 |
| Workspace native software Vulkan | 12.032 | 28.976 | 0.629 | 7.84e-11 |
| Converted Rust CPU, profiled before | 21.805 | 21.760 | 0.045 | 0 |
| Converted Rust CPU, profiled after | 19.503 | 19.407 | 0.096 | 0 |

All nine converted kernels executed as compiled Rust. Dot and coarsest
PCG are single-worker kernels. The 3,369 matrix-free stencil launches
fell from 14.65 to 12.14 s after moving CPU slice binding, length
resolution and output cache invalidation out of the element loop.
The converted CPU loop is still serial. VM steal across all vCPUs
is diagnostic only and cannot be subtracted from an individual solve.

### Original Hancock controls

The channel runner now restores previous tile occupancy after warm-up,
records actual scheduling, counts rejected trials and supports the upstream
three-storm intervals. FP64 Warp CPU, 10 m cells, graph off. Times in
seconds exclude warm-up. Short controls stop before rain begins.

| Cells | Simulated s | Steps / rejects | Dense | Sparse | Dynamic | Tiles | Hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100000 | 3 | 5 / 1 | 0.0237 | 0.0378 | 0.0308 | 0.0115 | 0.0125 |
| 1000000 | 3 | 5 / 1 | 0.245 | 0.245 | 0.294 | 0.094 | 0.103 |
| 100000 | 480 | 662 / 1 | 6.818 | — | — | 4.824 | 4.214 |

All seven storm fingerprints matched across dense, tiles and hybrid.
Process CPU times were 6.794, 4.809 and 4.193 s. Run queue waits were
0.024, 0.015 and 0.020 s. Hybrid selected dense in the second storm.
Each ended with a 1.02e-10 m³ residual and 12916.67 m³ rain. These
controls qualify the original schedules only.

### Compiled control flow for large numerical kernels

The original 103,680-cell flat packed case now reaches physical convergence
through the bridge. The first complete profile identified the 8,827
instruction boundary Jacobian action as the main CPU cost. Lowering
forward edges into labelled Rust blocks across bounded functions retains
staged output, worker ownership, checked integer division, vector bounds,
and the original instruction watchdog. Budget tails and unsupported
individual operations may still enter the evaluator. Multi-quantum
floating-point atomic programs retain the prior path.

| Converted flat CPU | Wall s | Process CPU s | Boundary Jacobian s | Selected boundary s |
|---|---:|---:|---:|---:|
| Profile before | 22.084 | 21.590 | 11.927 | 2.372 |
| Profile after | 7.967 | 7.923 | 2.600 | 0.544 |
| After without launch timing | 8.109 | 8.018 | — | — |

All used 113 Krylov iterations, seven packed levels and red-black
vertical lines. Max head, water-table and boundary flux differences
were zero. Steady balance was 3.55e-15 m³/day. The 126-kernel release
build took 212 s versus 159 s before. This includes intervening CPU
binding changes and shared host load. Prolongation still took 1.34 s
in interpreted execution. The large-program regression passed on CPU
and software Vulkan including late out-of-bounds and overlapping writes.
Only CPU uses the new regions.

Static custom decorators can register an additional typed record for
an Any argument. Follow boolean defaults and forwarded flags in the
declaring scope, including imported helpers. Audit and standalone
conversion enumerate overload entry points separately from the original
definitions. Python binds the compiled implementation by its generated
code and declaring source. Rebinding checks the exact record class.
Both bridges passed valid and lookalike-record tests. The first FloodWarp
build translated 10 of 15 additional FV2 variants. The original tile
schedule reached begin_sources and rejected its missing binary32 power.

### Verified work-list execution

The checked IR can now return an isolated int32 unit reservation and
lower binary32 power and vector lengths. Only the recognized host
reservation grammar is accepted for native declarations. The importer
never executes a native snippet. FV2 now has 22 primary kernels and
15 record overloads translated. The CUDA-only tile ballot is unsupported.

The final three-argument range of a checked kernel may distribute more
than one watchdog interval of work per worker. Continue only on a
recognized range test and increasing integer cursor, positive stride and
a bound no greater than the largest bound allocation. All active lanes
must pass. Retain staging, ownership and packet order. The device reads
the register window only at this slow-path check. All 89 core checks
passed. Both release bridges passed a 300,007-item queue, stalled loop,
zero stride, overflow and short counter rollback.

* The original 35 by 13 Hancock dense, tiles and hybrid schedules
  matched converted CPU exactly. The 100,000-cell tiles and hybrid
  controls now also matched exactly. The latter used 0.465 and 0.489
  process CPU seconds for three simulated seconds, with 0.104 and
  0.132 s of scheduling wait. Both still use single-worker lists.
* The 103,680-cell sloping steady case passed through the seven-level
  packed CPU bridge. Zero head, boundary and water-table differences.
  Eight Newton and 90 Krylov iterations, balance −1.78e-9 m³/day.
  Setup took 17.63 s. The profile measured 43.58 s wall, 36.85 s CPU
  and 6.73 s run-queue wait under load. The largest launch times were
  13.80 s in interior_action_cpu and 8.01 s in evaluate_sides.

**Direct repeated row maps.** Recognise a linear launch split into
layers and an injective row map, optionally followed by a read-only
parent lookup. Check every map, signed address space, strides and slice
lengths before launch. Reject mutable selectors and mixed mappings.
Translation tests and both CPU and software Vulkan rebind, tail and
rollback controls passed. In the full 103,680-cell flat steady packed
solve all 786 prolongation calls became direct Rust. Their synchronised
time fell from 1.343 to 0.029 s. The profiled solve took 7.035 s wall
and 6.906 s process CPU (previously 7.967 and 7.923). All 113 Krylov
iterations, heads, water table and boundary fluxes matched Warp CPU.
A first run measured 0.036 s for prolongation but had no comparison
because flat Warp reports omit the terrain range.

**Hancock scheduling controls.** Include the original tile and hybrid
modules in the adaptive restart build. Original and converted FP64
1250 by 800 channels, three simulated seconds, five accepted steps.
Wall / process CPU / observed run-queue wait, seconds.

| Layout | Warp CPU | Converted CPU |
| --- | --- | --- |
| tiles | 0.094 / 0.094 / 0 | 3.839 / 3.838 / 0.0005 |
| hybrid | 0.103 / 0.103 / 0.0001 | 5.352 / 5.351 / 0.0009 |
| sparse | 0.245 / 0.245 / 0.0001 | 6.794 / 6.500 / 0.294 |
| dynamic | 0.294 / 0.294 / 0.0001 | 10.822 / 10.766 / 0.056 |

Zero differences. In a separate synchronised tile profile, prediction
and acceptance took 0.706 and 0.674 process CPU seconds. The host
chooses a one-worker stride. Those checked work lists are still expensive.

**Original quadtree controls only.** In the upstream checkout run
`python -m benchmarks.floodplain_crest --device cpu --all-phases --methods explicit auto subcycled packed diagonal --output NEW`
and `python -m benchmarks.floodplain_switching --device cpu --methods explicit auto packed --output OTHER`.
Wall / process CPU seconds, 304,552 cells. The first three rows each
span 900 simulated seconds. The last spans eight intervals, 3,600 s.

| Regime | explicit | auto | subcycled | packed | diagonal |
| --- | --- | --- | --- | --- | --- |
| base | 6.74 / 6.71 | 6.45 / 6.40 | 23.59 / 23.53 | 23.68 / 23.63 | 22.79 / 22.71 |
| minor | 190.44 / 189.26 | 33.60 / 33.50 | 49.41 / 49.24 | 39.79 / 39.56 | 32.64 / 32.58 |
| crest | 400.80 / 394.34 | 90.64 / 80.91 | 115.20 / 114.61 | 72.48 / 72.33 | 60.15 / 59.89 |
| wetting and drying | 341.26 / 337.22 | 119.43 / 113.32 | — | 139.48 / 138.01 | — |

Crest automatic and explicit had 9.75 and 6.46 s run-queue delay,
191 and 3,203 steps, and a final maximum depth difference of 0.01426 m.
Each final crest balance residual was below 8e-7 m³. Switching ended
0.001347 m from explicit in maximum depth with a 1.20e-7 m³ residual.
These differences reflect distinct algorithms and schedules. Backend
comparisons must keep the same method.

**Compiled nested gathers.** Verified compact loops can use typed,
immutable Rust input slices, scalarised vector selection and a private
FP64 output copy. Each worker must own its output row. Re-enter the
full checked program with unmodified inputs on non-row mappings,
aliases, excessive work or failed validation. The trace records
`compiled_cpu_rows` only after a successful commit. Test permutation,
collision and late bad gather on CPU and software Vulkan. Both passed.

In the sloping 103,680-cell profile all 114 interior actions took the
new route. Their aggregate wall time fell from 13.80 to 3.17 s.
The full packed solve with direct prolongation and these loops measured
23.30 s wall, 22.65 CPU and 0.64 run-queue wait, compared with the
previous 43.58 / 36.85 / 6.73 s. Setup took 16.39 s separately.
Zero head, water-table and boundary-flux differences, eight Newton
and 90 Krylov iterations. Remaining costs include evaluate_sides
(5.16 s, compiled checked blocks) and boundary_action (2.90 s,
instruction execution). No physical GPU measurement.

**Host view traffic.** The converted 1M V-FCG stencil repeatedly imports
the fine inverse after a NumPy view escapes. Copy an immutable C-order
snapshot straight into CPU storage after checking the exact byte count.
Export from borrowed host storage. This preserves mutation visibility,
index proof invalidation and noncontiguous source handling. No Python
pointer is retained. The isolated host suite and both checked bridges
passed. Same serial driver, warm 200-square input, same million-cell
initial heads. The stencil fell from 12.42 to 7.75 s, total solve from
19.78 to 13.61 s (19.75 to 13.59 CPU, 0.035 to 0.021 s run-queue
delay). All heads match exactly. The isolated stencil timings varied
with load, so use the full solve for comparison.

**Independent output lanes.** The importer can pass one disjoint
mutable element to each CPU worker, with an index assertion, borrowed
read-only inputs and no change to the GPU ABI. No parallel reductions or
serial schedule substitutions. The optional Rayon pool reuses the locked
workspace dependency and caps the request at available CPUs. Keep serial
execution as the default for pinned and embedded hosts. A forked child
does not submit to its parent's pool. Release tests included odd tails,
untouched spare storage and a short input.

Before the NumPy copy change, three workers used 18.63 s wall and
24.63 s CPU vs 19.78 and 19.75 serial, an unattractive trade-off.
After it, the same million-cell solve took 7.627 s wall, 12.384 CPU,
0.211 aggregate scheduler wait (four observed threads) and zero cgroup
throttling. Serial took 13.612 s wall and 13.591 CPU. Identical heads,
eight outer iterations, 112 cycles. The original native Rust CLI
remains faster. This comparison used the automatic importer on CPU.

**Packed workflow acceptance.** Added `native/tests/richards-packed.sh`.
The temporal source is needed for prepare_history at the second
pumping step. Build all 128 kernels including this module. Compared
with the same upstream CPU sources and pressure initialisation,
all five controls reached physical acceptance with zero differences
in head, boundary flux, water table, Newton and Krylov counts.
Times below are the synchronised solver calls, excluding construction.
Each pair is wall / process CPU, seconds. Step sources and reference
bookkeeping explain small differences from the upstream interval clock.

| Case | Warp CPU | Converted CPU | Converted wait | Newton / Krylov |
| --- | --- | --- | --- | --- |
| Flat | 4.73 / 4.70 | 7.04 / 6.91 | 0.13 | 8 / 113 |
| Slope | 5.24 / 5.23 | 23.30 / 22.65 | 0.64 | 8 / 90 |
| Seasonal | 17.00 / 16.97 | 93.42 / 86.46 | 6.95 | 26 / 270 |
| Pumping | 56.98 / 56.88 | 287.91 / 270.00 | 17.92 | 105 / 682 |
| Million | 67.08 / 66.99 | 430.62 / 417.64 | 12.99 | 8 / 122 |

Flat and slope include synchronised kernel profiling. Only slope
used the new typed gather loops. Other rows are earlier direct layer
builds. Seasonal used four backward Euler steps. Pumping accepted 20
steps with 18 BDF2, a forcing restart, no rejections and maximum absolute
independent water defect 4.43e-6 m³ or less. The million case used eight
packed levels. Full software and physical Vulkan solves remain open.

**Bounded large-program compilation.** Weight the existing per-program
compiler ceiling by both register count and instruction length, with
an absolute limit of eight quanta. Keep reduction packets and the
runtime watchdog unchanged. In the 103,680-cell slope control all
114 boundary_action launches moved from interpreted instructions to
compiled Rust blocks. Time for this operation dropped from 2.90 to
1.49 s. The full run was essentially unchanged at 23.53 / 23.04 s
wall / CPU vs 23.30 / 22.65 s. Build took 214 vs 207 s. All fields and
iteration counts matched. Retained for interpreter coverage. No
end-to-end speedup established. The largest remaining cost was
evaluate_sides (6.04 s).

### Hancock pressure and local switching prerequisites

The pressure, local switching, surface pressure, vector and multigrid
modules at floodwarp 702f1b1e now translate 54/54 definitions together
(previously seven gaps). This is source coverage. Runtime trials found
additional host binding and launch restrictions. Lower literal ratios,
static integers, unconditional array aliases and an array-record choice.
Parse a bounded numerical subset of native declarations to checked IR.
No native source is passed to a compiler. Reject unknown syntax and
overlapping restricted bindings. CPU and software Vulkan tests exercised
the counted loop, both record choices, bad indices and rollback.

### Guarded launches and work lists

Prefer checked parallel lowering when a direct constant store would
restrict a thread-indexed program to one invocation, or a scalar
length guard needs an absent array. Missing checked arrays bind as
zero-length buffers. Any access aborts before publication. An
independently indexed read-only mask is nullable only under the proven
length guard. The four global and four local implicit controls now
execute through the original driver on CPU. Every final depth and
momentum field matched Warp exactly. Global pulse used 147 explicit
steps. Local pulse used 15 pressure steps and 150 substeps. Both
rejected one trial. Peak absolute budget residual was 1.46e-10 m³.

The compiled CPU range path verifies one final unit-stride induction,
storage bound, one worker, disjoint bindings and typed writes. A retry
retains the full checked path. Tests include 300,007 entries, duplicate
indices, late failure and zero stride on CPU and software Vulkan. The
1M channel (3 s simulated) matched Warp exactly. Full-copy staging gave
mixed tile / hybrid loop wall times of 3.68 / 3.64 vs 3.28 / 4.88 s
before. Investigate sparse rollback before drawing conclusions.

### Compiled reduction regions and sparse rollback

Large CPU regions now reserve both instruction and reduction capacity
per basic block. If a tick or packet can end within the block, resume at
the original instruction. A regression crosses both boundaries and
checks accumulated sums plus rollback after a late error on CPU and
software Vulkan. With profiling, local pulse faces moved from the
interpreter (4.081 s) to compiled CPU blocks (0.972 s, 150 calls).
Full pulse loop wall / CPU / scheduler wait went from 10.548 / 10.127 /
0.420 to 7.229 / 7.002 / 0.227 s. Fields and switch counts matched.
The new binary also used block-level undo for eligible range kernels.

For irregular single-worker writes, borrow each destination exclusively
and save 128-element blocks on first write. Drop restores touched blocks
on any error. No per-write allocation. Scratch capacity is still linear.
On the serial 1M controls (five accepted steps, three simulated seconds),
tiles wall / process CPU / scheduler wait went from 5.200 / 5.144 / 0.056
to 4.033 / 4.032 / 0.001 s and hybrid from 6.825 / 6.769 / 0.057 to
4.434 / 4.381 / 0.054 s. These compare pre-range execution with compiled
ranges plus undo, not the journal alone. The sum of begin_sources,
end_sources and accept_hancock in separate synchronized profiles fell
from 2.025 to 0.515 CPU seconds for tiles and 2.377 to 0.548 for hybrid.
All compared FP64 fields matched. Excluded the overlapping trials with
2.97 s and 5.75 s of scheduler delay. Host variability is substantial.

### Direct counted stencils

Symbolically verify full batch coverage, bounded offsets, matching
guards and cursor-only writes before generating a pointwise Rust /
CubeCL kernel. Require equal extents, checked int32 arithmetic and
disjoint mutable bindings at launch. Retain checked execution for
short launches and unknown address patterns. Test the real CPU and
software Vulkan paths, including a partial batch, invalid sizes,
wrong guards and a reader of a neighbouring writable value.

On the original local pulse driver the trace confirms 465 direct CPU
Chebyshev calls (0.054 s combined vs 2.290 s in the earlier block run).
The profiled loop took 3.004 s wall, 2.812 s process CPU and 0.193 s
scheduler wait. Warp CPU used 0.465 s wall and 0.296 CPU with 0.175 s
wait. The depth and momentum arrays are identical across all three
pulse policies. Timing samples include different host availability.
No physical GPU qualification.

### Hancock regimes

Use `native/tests/hancock-regimes.sh cpu pulse channel` with
FLOODWARP_ROOT, WARP_REFERENCE_PYTHON and WARP_TEST_PYTHON. Omit the
case list for all nine inputs. The two interpreters are isolated. The
device can also be vulkan-software or vulkan:N. Set WARP_HANCOCK_PROFILE=1
only for a separate synchronized launch profile. The official Hancock
constructor calls this method fv1_hancock. Require that upstream method
and the actual selected schedule, time horizon and switching counts.
The runner preloads modules before measuring CPU contention and retains
the solver's loop_seconds separately.

Earlier dense and tile controls matched all ten original checkpoint
fingerprints. Times below are full upstream loop seconds on this shared
host before compiled CPU range and rollback changes. Use the saved JSON
for contention and memory. Avoid selecting a layout from these alone.

| Case | Cells | Warp dense / tiles | Converted CPU dense / tiles |
| --- | ---: | ---: | ---: |
| localized | 524288 | 2.031 / 0.125 | 35.781 / 12.064 |
| broad_patch | 524288 | 2.486 / 0.392 | 26.691 / 13.580 |
| channel | 1048576 | 1.185 / 0.078 | 19.549 / 12.072 |
| rain | 131072 | 0.204 / 0.160 | 1.423 / 5.021 |
| floodplain | 131072 | 0.991 / 0.921 | 4.763 / 14.889 |

After compiled regions, sparse rollback and stencil dispatch, local
pulse / front / opening / basin_rain took 3.012 / 2.794 / 1.711 / 7.568
s, down from 8.425 / 8.771 / 4.068 / 13.228. Corresponding later
process CPU times were 2.972 / 2.792 / 1.710 / 7.473 s, scheduler
wait 0.040 / 0.002 / 0.001 / 0.096 s. All three final fields matched
Warp exactly. Global basin rain took 6.752 s for 170 pressure steps
with two rejected trials. Default, local and global pulse also passed
through the packaged runner. No physical adapter tested.

### Compact quadtree dispatch

Forward requested names through package-local re-exports. Recognise
guarded tile folds only with an immutable, launch-checked zero or one
width. Wider folds fail explicitly. Permit a reservation counter and
immutable control words in a shared int32 buffer only at statically
disjoint offsets, preserving an immutable snapshot for those reads.
CPU and software Vulkan tests check rejection of a live multi-lane
collective, ambiguous counter reads and rollback on capacity exhaustion.
The local FV1, FV2, pressure and active modules now translate 27/27.
The separate surface readback module translates 3/3.

The full upstream 304,552-cell baseflow explicit Hancock control ran
900 s simulated with the original compact schedule, 14,180 active
cells, 30,508 faces and 1,437 steps. It restored the initial state
exactly after warm-up. All final h, hu and hv values matched the saved
Warp explicit checkpoint. Balance residual 1.16e-9 m³. The profiled
converted CPU loop took 88.170 s wall, 87.163 CPU and 1.007 wait vs
6.71 process CPU on Warp. Of 10,067 engine dispatches, 1,437 each
were advance (35.08 s) and Riemann (33.77 s), both compiled checked
blocks. This timing includes diagnostic per-launch synchronization.

### Exact writable aliases

Two-rate outer face acceptance passes the same FP64 buffer through a
record field and a writable argument in different phases. Resolve
identical checked layouts to one mutable borrow, header, tag range and
commit. Partial overlap, incompatible types, restricted pointers and
atomic ownership remain unsupported. CPU and software Vulkan tests
cover same-worker sequential updates, changing bindings, graph replay
and a conflict that must leave all data unchanged. The real 8 s
diagonal warm-up restored the original state after five substeps and
63 pressure iterations. The 120 s crest checkpoint passed the same
method comparison. The wider local extension builds 81/81 definitions.

### Compiled sparse CPU updates

Generate typed Rust loops for bounded, multi-output FP64 programs with
indirect stores and floating reductions. Reuse the checked ownership
rules on touched blocks and restore every modified buffer on failure.
The original checked implementation handles unsupported control flow,
aliasing and exhausted loop budgets. CPU and software Vulkan tests
exercise non-power-of-two gathers, multiple reductions, late invalid
indices and conflicting access.

On the same 900 s compact baseflow, Riemann time fell from 33.77 to
12.00 s. Whole-loop process CPU fell from 87.16 to 65.29 s, wall from
88.17 to 78.21 s despite 12.92 s of scheduler wait. Allocations fell
from 19 to 12 and peak tracked bytes from 594,973,688 to 555,759,248.
All three fields still matched exactly. Advance remained on compiled
blocks because its read-only base and optional stage output alias.

The full 16 s local pulse on software Vulkan took 224.11 s (154.49
process CPU, 560,980 dispatches, 168,744 syncs). All step counts and
the water budget passed. **Strict field comparison failed** with
maximum depth error 7.88e-14 m and momentum errors 1.29e-12 and
1.13e-12. The original tolerance remains in force.

### Read-only views of sparse writers

Dispatch a layout-identical input view through the mutable owner's
journal and ownership checks. No duplicate borrow or snapshot is
needed. The extension tests cover legal and conflicting reads through
the same view on CPU and software Vulkan. Multiple or incompatible
aliases retain the full checked path.

All 1,437 compact advance launches now use typed CPU code. The 900 s
baseflow took 38.477 s wall, 32.535 process CPU, 5.941 scheduler wait
and 3 timed allocations with peak tracked memory of 497,158,212 bytes.
All three fields were bit identical to the Warp control. Advance used
15.92 s and Riemann 11.36 s in the synchronized profile. The faster
original Warp CPU control still took approximately 6.71 CPU seconds.

### Branch-heavy native CPU paths

Recover local scopes for forward branches instead of nesting every
label at entry. Reject jumps into inner loops and cap simultaneous
scope depth. The same ownership tag implementation now guards typed
uint8 flags, int32 counts and FP64 updates in one transaction. CPU and
software Vulkan extension tests cover bit shifts, a 513-element mixed
work list, rollback and prior checked workflows. A separate compiler
test covers crossing exits and 144 disjoint conditionals.

The 1M channel's 3 s tiles / hybrid control passed with synchronized
profiling. Process CPU fell from 4.032 / 4.381 to 2.894 / 3.681 s.
Wall moved from 4.033 / 4.434 to 3.673 / 4.523 s, including 0.779 /
0.842 s of scheduler wait. The longer 1,048,576-cell narrow channel
tiles case used 4.529 CPU s (previous 9.171), 5.490 wall and 0.961
wait. Dense uniform rain regressed from 1.422 to 1.915 CPU s across
unprofiled and profiled controls. All ten raster schedules passed.
Local pulse, front, opening and basin rain matched all three fields.

### Same-method quadtree acceptance and raster precision

Add the upstream 304,552-cell controls and keep separate checkpoints
per method. Full profiles and instructions are in native/docs/benchmark.md.
The converted CPU reproduced h, hu and hv bit for bit at every endpoint.
The two crest schedules each took 191 steps and 1,164 substeps. They
differ in preconditioner and work. Times are summed solve intervals
in seconds. Columns show wall / process CPU / scheduler wait.

| Control | Warp CPU | Converted CPU | Pressure iterations | Final residual m³ |
| --- | --- | --- | ---: | ---: |
| 900 s crest, diagonal before local scopes | 60.87 / 60.72 / 0.15 | 718.15 / 689.71 / 28.44 | 12965 | 7.87e-7 |
| 900 s crest, diagonal after | same reference | 348.29 / 339.09 / 9.19 | 12965 | 7.87e-7 |
| 900 s crest, packed, 26516 rows, 3 levels | 76.87 / 76.78 / 0.09 | 371.90 / 337.52 / 34.37 | 8282 | 7.87e-7 |
| Switching through 3600 s, 5378 steps | 110.43 / 110.37 / 0.06 | 823.72 / 769.27 / 54.42 | 7149 | 1.20e-7 |

**Precision correction.** Earlier regime results used the original
factory default, mixed Manning depth power. The dedicated channel
already requested FP64. A launch comparison of the pulse located a
first-step difference in 28 cells after end_sources. With explicit
FP64 the full 16 s local control passed on Warp CPU (0.354 s wall),
converted CPU (1.754 s, all fields exact) and software Vulkan (27.937 s,
43.755 process CPU, 23.824 summed wait across 11 threads, queue width
256). Maximum field errors were 1.33e-15 / 3.13e-15 / 2.57e-15 and
balance residual 5.82e-11 m³. The mixed control still fails the strict
assertion. Record and compare actual precision policies before fields.

### Parallel device queues

Upstream's local pressure work list selects unit stride for non-CUDA
devices, serializing predict and advance, and launching two workers
for faces. Recognize independent queue iterations in the allocated
IR, preserving direction, range and indirect accesses. Widen the
stride and launch together with an explicit environment override.
Keep the device predicate truthful. Test semantic exclusions in the IR
and verify a 17-worker, 513-item queue, repeated indices, insufficient
capacity and late failures on the CPU and software Vulkan hosts.

In the full 16 s **mixed** pulse, widening to 256 workers per direction
on llvmpipe changed dispatches 560,980 → 44,792, synchronizations
168,744 → 3,283 and host readback 2,039,632 → 26,632 bytes. Wall time
224.11 → 46.06 s, CPU 154.49 → 49.35 s, summed thread wait
348.46 → 80.55 s. Different host contention and startup effects apply.
The isolated first step regressed from 2.48 to 3.03 s. The two full
mixed runs failed the same 3,798 field comparisons and had the same
maximum errors. The explicit FP64 control passed. Leave widening
opt-in pending wider numerical and physical qualification.

### Batched CPU execution

Compile verified host batches with the hidden CPU predicate, keep
partial tails and respect the original worker order. Admit unit-stride
queues with multiple reduction packets when every pass is bounded,
excluding jumps around the progress check. The CPU compatibility
regression verifies both the selected route and rollback.

On the million-cell FP64 channel, compiling the remaining bounded
queues changed hybrid wall / CPU / runnable wait from 4.523 / 3.681 /
0.842 s to 1.606 / 1.575 / 0.032 s. Tiles changed from 3.673 / 2.894 /
0.779 to 2.782 / 2.644 / 0.138 s. The subsequent host-batch change
passed all nine explicit FP64 default regimes. Localized rainfall
changed from 28.597 / 26.798 / 1.799 to 12.799 / 12.585 / 0.214 s,
connected floodplain from 3.985 / 3.954 / 0.031 to 2.089 / 2.058 /
0.031 s. These are individual runs with different scheduler waits.

### Repeatable native and converted controls

The personal V-FCG runner passed at 316² cells, seed 42. Warp CPU,
fork CLI, workspace CLI, converted CPU and workspace native software
Vulkan all used seven outer iterations and 108 cycles. All CPU heads
were identical. Maximum device difference was 1.09e-11 m. Concurrent
compilation and scheduler contention make this a correctness run.

The packaged 304,552-cell minor flood also passed with 113 accepted
steps and 1,463 explicit substeps over 900 s. The converted checkpoint
matched, residual 4.82e-7 m³. Warp wall / CPU / summed wait were
54.63 / 54.33 / 0.30 s and converted 222.78 / 212.83 / 9.93 s.

### Direct CubeCL work-list compilation

A verified queue can expand basic blocks at shader compilation time.
The direct path removes opcode fetch, register-bank allocation and
tick dispatch from eligible loops. It shares the device ownership and
typed store checks. A failed claim prevents later staged accesses,
and every lane must finish before publication. The accelerator test
covers reverse gathers, partial workgroups, a duplicate location, a
guarded reduction, changing scalar values and late failure.

Opt-in FP64 local pulse on software Vulkan, 16 simulated seconds,
width 256. Each profiled run started from a fresh model after a separate
one-second warm-up. Both passed with maximum error 3.13e-15 and no new
routes after warm-up. In each run advance launched 150 times and
limit_donors 16 times. The larger faces and predict loops still accounted
for 12.62 s of the direct run and require a different lowering.

| Profile | Warm-up wall s | Solve wall / CPU / summed wait s | Advance s | H2D / D2H bytes | Dispatch / sync |
|---|---:|---:|---:|---:|---:|
| Expanded interpreter | 1.514 | 21.821 / 46.571 / 4.721 | 1.733 | 4491928 / 26812 | 44970 / 4887 |
| Direct eligible loops | 2.439 | 20.973 / 36.330 / 16.192 | 1.048 | 2957176 / 25192 | 44649 / 4790 |

Wall differences include different thread contention. The separate
cold direct run took 56.13 s (52.26 CPU, 83.37 summed wait) during a
concurrent build, versus an earlier 27.94 s cold interpreter run.
Keep compilation opt-in pending broader qualification.

### Production validation entry point

Added --production alongside --calibrate, keeping the Lincoln conversion
controls separate. Verified the disposable warm-up and fresh solve on
the FP64 local pulse and uniform rain with Warp and converted CPU. Both
reported no new routes during the measured run. All ten three-second
channel controls passed with identical fields using the batched CPU
extension. At one million cells the fastest of the five schedules was
hybrid for both hosts, Warp 0.123 / 0.123 / <0.001 s and converted
1.844 / 1.813 / 0.031 s (wall / CPU / runnable wait). CPU demand
varied even between equivalent schedules on this shared machine.
The end-to-end physical qualification command remains untested here.

### Typed multidimensional CPU launches

Read the trailing extents on every launch. Compile unsigned masks and
typed uint16 writes, including integer atomic counters and bit sets.
Use a separate undo journal for the isolated atomic bindings. A new
3D regression checks two shapes of 105 items, bit 31, late invalid
scatter, restoration of all four outputs and the committed route.
The initial 59-operation example exposed a small-program cutoff that
kept mask operations interpreted. The regression now passes.

On the 103,680-cell packed slope, evaluate_sides and sample used typed
sparse Rust in all 18 calls each. Synchronized time fell from 6.651 to
1.501 s and 2.950 to 0.526 s respectively. The immediately preceding
checked-block build had substantial scheduler delay. Whole-solve
results are individual profiled observations in seconds.

| Case | Previous wall / CPU / summed wait | New wall / CPU / summed wait | Newton / Krylov |
|---|---:|---:|---:|
| Slope | 28.018 / 24.987 / 3.031 | 14.540 / 14.361 / 0.179 | 8 / 90 |
| Flat | 9.696 / 9.635 / 0.061 | 7.326 / 7.052 / 0.274 | 8 / 113 |

Both retained the upstream packed hierarchy, red-black lines and exact
heads, water tables, boundary fluxes and iteration histories. The best
previous flat run was 7.04 s. The largest remaining slope launch cost
was interior_action_cpu, 3.05 s over 114 calls.

### Prove integer indices through control flow

Forward dataflow intersects signed-register facts across branches and
loop backedges. Indirect lane writes invalidate the affected vector.
For proven integer operands generate checked native integer arithmetic
and one unsigned length comparison per access. Keep the original
floating checks for all other indices. The join, backedge, vector
invalidation and release rollback tests passed.

The packed slope profile changed from 14.540 / 14.361 / 0.179 to
12.261 / 12.028 / 0.233 s wall / CPU / summed runnable wait.
Interior actions went from 3.052 to 1.230 s, evaluate_sides from
1.501 to 0.681 s. Flat took 6.982 / 6.808 / 0.174 s. The seasonal
four-step solve used 32.143 / 31.684 / 0.458 s. Fields, histories
and physical checks matched on all three.

Million-cell FP64 channel, three-second original interval, all five
schedules exact against the same saved Warp controls. Each entry is
wall / process CPU / runnable wait in seconds, rounded to milliseconds.
Different contention and CPU throughput apply to individual runs.

| Layout | Warp CPU | Converted before | Converted signed indices |
|---|---:|---:|---:|
| Dense | .269 / .269 / .000 | 3.158 / 3.136 / .022 | 1.658 / 1.658 / .000 |
| Sparse | .785 / .714 / .071 | 4.051 / 3.939 / .112 | 1.907 / 1.907 / .001 |
| Dynamic | .416 / .416 / .000 | 5.566 / 5.041 / .524 | 2.976 / 2.975 / .000 |
| Tiles | .125 / .125 / .000 | 2.086 / 2.053 / .034 | 1.959 / 1.959 / .000 |
| Hybrid | .123 / .123 / .000 | 1.844 / 1.813 / .031 | 1.212 / 1.212 / .000 |

### Full-domain Orton Bradley input and restart

Verified the FloodWarp v0.1.0 archive against its release checksums.
Upstream release_initial, geometry and forcing_check prepared the
562×422 grid with 140,417 active cells and 111 stage faces. Use the
final qualification Hancock method, including mixed Manning power.
The similarly named Purau installation example is a small LI/FV1 crop.
The other prepared Purau catchment and stage line are separate inputs.

For the opening 600 s, all 7,046.923 m³ of rain infiltrated and the
water balance residual was zero. The Warp CPU control ran continuously.
Converted CPU reloaded at 300 s. State, maxima, infiltration and both
face volumes matched exactly. Warp wall / CPU / runnable wait took
13.710 / 13.697 / 0.013 s, converted 38.880 / 38.627 / 0.254 s.
A second control loaded the original Warp checkpoint at 300 s directly
on converted CPU, again with all final fields identical. These dry
intervals establish neither wet routing nor full-event qualification.

### Bounded nested CPU loops and packed setup

The remaining signed-index CPU controls matched Warp fields and iteration
counts. Pumping (20 steps, 18 BDF2) took 126.906 / 124.194 / 2.713 s
wall / process CPU / runnable wait with maximum water defect 4.424e-6 m³
or less. The eight-level 1,024,000-cell solve took 195.512 / 193.572 /
1.941 s. Both exclude construction.

Profile setup separately, including completion, device and revision
checks. Compile a verified positive-stride outer range with nested loops
into transactional sparse Rust. Check the extent against real storage,
bound the inner work per pass, require an immutable cursor until the
latch, and retry the original schedule on failed guards. Tests include
indirect writes across 64-bit proof words and bypassed latches.

103,680-cell sloping setup fell from 17.941 / 15.660 / 2.279 s to
9.331 / 8.486 / 0.836 s. The side search changed from checked blocks
(12.165 s) to compiled sparse (2.678 s). The profiled full solve took
16.047 / 14.172 / 1.876 s with the same seven levels and 90 Krylov
iterations. Flat took 7.004 / 6.995 / 0.008 s. All field and iteration
differences were zero. This change targets setup. The leading remaining
solve costs were seed_action, finish_sides and boundary_action.

### Direct device queues with FP64 extrema

Compiled queues can fold finite nonzero minima and maxima into 32 keys
in one FP64 binding, with per-lane scratch, a live mask and checked tags.
Keep the original schedule for failed guards and the original order for
sums. On software Vulkan the 513-element, 17-worker transaction test
passed, including key 31, key 32 retry, overlapping output and late
out-of-bounds rollback.

16 s local FP64 Hancock pulse, width 256, synchronized profiling on
software Vulkan. The compact and large shader settings both matched Warp
(maximum absolute field difference below 7e-15). The large shader
compiled all 150 predictor launches and reduced their cumulative time
from 6.02 to 1.73 s. The grouped faces still used interpretation (8.36 s).

| Expansion | Warm-up s | Solve wall / CPU / summed wait s | Dispatch / sync | H2D / D2H bytes |
|---|---:|---:|---:|---:|
| Compact | 2.439 | 20.973 / 36.330 / 16.192 | 44,649 / 4,790 | 2,957,176 / 25,192 |
| Large | 82.531 | 21.540 / 30.101 / 30.296 | 33,474 / 3,629 | 1,240,624 / 18,804 |

Concurrent wait overlaps. These runs show fewer dispatches and transfers,
with no demonstrated whole-solve wall time gain. Keep large compilation
explicit (`GPU_EXECUTION_QUEUE_SHADER=large`). Retain the compact budget
for `1`. Physical Vulkan remains untested.

### Multidimensional stencil control flow

Use the verified structured CPU route for nested multidimensional
programs up to four instruction quanta, excluding grid-stride loops and
floating reduction packets on the longer route. Budget every traversal
by its worst-case ticks. Use per-element journals for substantial
single-output multidimensional stencils. The multi-quantum test checks
both the compiled route and packet exclusion. The 128-kernel Richards
extension build took 8m53s versus 4m57s previously under different load.

Matched 103,680-cell packed Richards CPU profiles, seconds. Each entry
is wall / process CPU / runnable wait. Earlier builds and competing
load differ. All three kept exactly the Warp fields and iteration counts.

| Case | Prior | Structured |
|---|---:|---:|
| Slope setup | 9.331 / 8.486 / .836 | 4.976 / 4.406 / .566 |
| Slope solve | 16.047 / 14.172 / 1.876 | 10.924 / 10.689 / .236 |
| Seasonal solve | 32.143 / 31.684 / .458 | 28.464 / 27.336 / 1.129 |
| Pumping solve | 126.906 / 124.194 / 2.713 | 106.592 / 91.412 / 15.179 |

The sloping solve changed seed_action from 3.152 to .157 s, finish_sides
from 2.428 to .423 s and face_coefficients from 1.141 to .142 s.
Boundary actions still used checked blocks (2.122 s).

### Packed software Vulkan and wet Orton continuation

Both 103,680-cell steady solves passed on llvmpipe with the original
seven-level packed red-black line hierarchy, matching Newton, Krylov
and matvec counts. Maximum head and water table errors were 1.78e-15 m,
boundary flux error at most 7.12e-17. Synchronized profiles include
first use. Flat took 100.19 s with 237 interpreted calls (43.15 s)
and 8,198 direct calls (56.19 s). Slope took 257.44 s, 337.79 CPU,
298.39 summed runnable wait, with 406 interpreted calls (219.94 s)
and 7,000 direct calls (35.95 s). The top slope costs were evaluate_sides
(55.66 s) and interior_action_cpu (55.49 s). The latter ran on Vulkan
because upstream selects that kernel on a non-CUDA device.

The hardware runner now retains an independently checked disposable
Richards solve before reconstructing the model. Flat passed twice
in that process. Warm solve wall / CPU / summed wait took
68.24 / 55.65 / 113.46 s, with 113 Krylov iterations. These
contention-affected diagnostics do not measure physical GPU speed.

At 43,500 s the continuous upstream Orton storm had 162.500 m³ stored.
Converted CPU loaded that checkpoint and restarted again at 43,800 s.
At 44,100 s all five arrays matched exactly, including both face
volumes. Both hosts accepted 1,171 steps and rejected 947 CFL trials.
Storage reached 633.966 m³ with residual 4.24e-11 m³ and zero outlet
flow. Wall / CPU / runnable wait were 73.729 / 70.578 / 3.151 s for
Warp CPU and 176.524 / 149.275 / 27.244 s for converted CPU, excluding
prior advancement, restart and setup. This qualifies a wet interval only.

### Calibrated work lists on llvmpipe

Calibrate emitted and interpreted queues independently using the
existing profile identity, budget, bitwise CPU oracle and reverse-order
confirmation. The release profile chose 128×16 and 256×16 workers per
direction respectively at 100,003 records. Fresh processes loaded both
choices. Dispatches fell from 18,575 to 11 and 9,293 to 74 on these
isolated workloads. No physical performance inference is justified.

Full FP64 local Hancock pulse, 16 simulated seconds, synchronized
profiling after a separate warm-up. All schedules matched Warp within
3.13e-15 and agreed on steps and rejections. The automatic trace has
2,048 workers for advance and limit_donors, 4,096 for predict and 8,192
for the two face directions. No additional paths appeared after warm-up.

| Policy | Warm s | Solve wall / CPU / summed wait s | Dispatch / sync | H2D / D2H bytes |
|---|---:|---:|---:|---:|
| Original stride | 2.383 | 135.030 / 137.366 / 150.760 | 560,980 / 170,321 | 208 / 2,039,632 |
| Manual 256 compact | 2.874 | 20.980 / 44.086 / 4.483 | 44,669 / 4,799 | 4,336,504 / 25,964 |
| Automatic | 5.949 | 23.006 / 44.291 / 10.399 | 30,797 / 3,195 | 4,317,208 / 15,056 |

Automatic scheduling improved on the original, with fewer dispatches
but higher wall time than manual 256. Wait overlaps across threads.
Keep auto opt-in outside explicitly calibrated production validation.

The 1,024,000-cell structured Richards control also passed. Setup fell
from 145.94 s to 43.07 s, solve from 195.512 / 193.572 / 1.941 s to
174.080 / 171.127 / 2.953 s. All 8 Newton iterations, 122 Krylov
iterations, 164 matvecs, heads, water table and boundary fluxes matched.

### Reuse grouped queue storage

On the same calibrated 16 s FP64 local pulse, retaining up to 256
scratch entries instead of 128 reduced warmed allocations from 2,355
to 632 and uploads from 646 (4,317,208 bytes) to one (208 bytes).
The byte cap stays at 256 MiB. Wall / CPU / summed wait was
21.454 / 33.077 / 21.137 s. Each remaining pair of allocations was
tied to rebuilding the grouping index. Lease offsets and members from
the scratch pool too, clear inactive rows and retain old leases for
live readers. CPU and software Vulkan tests cover invalidation, empty
groups and allocation-free recycling after the last reader drops.

### Compile nested gathers on the device

The opt-in structured CubeCL path expands verified control flow and
dynamic vector reads. It retains ownership tags, checks indices, counts
completions and bounds dynamic work. If the trial exhausts its budget
or reports an invalid operation, abandon its private outputs before
retrying the original schedule on that device. Tests covered partial
groups, branches, nested loops, budget exhaustion and a late bad index.

On software Vulkan the packed 103,680-cell sloping solve ran all 114
interior Jacobian actions through compiled_device_structured. Their
synchronized time was 14.240 s vs 55.488 s interpreted on a previous
build. Solve wall / process CPU / summed runnable wait was
173.018 / 218.549 / 225.880 s vs 257.439 / 337.790 / 298.389 s. Builds
and concurrent load differed. Both matched Warp iterations, head and
water table within 1.78e-15 m and boundary flux within 7.12e-17. The
dominant interpreted launch is now evaluate_sides (49.532 s).

Recalibration with the grouped storage change selected widths 4,096
and 2,048 for compiled and grouped queues respectively. The FP64 pulse
used 40 allocations, one 208-byte upload and 30,797 dispatches. Maximum
field error was 3.13e-15. Wall / CPU / summed wait was 43.234 / 39.865 /
95.291 s under competing builds. This establishes an allocation saving
only. Different widths and contention preclude attributing elapsed
time to the storage change.

### Compile work-list selection and integer masks on CPU

An exclusive index reservation can use the structured Rust gather
compiler. Publish the private selection flags first, check compaction
capacity and the header, then commit the journaled auxiliary stores.
Give integer masks and counters the same direct loop lowering even
without a second ordinary output. The 63-kernel CPU and software
Vulkan test included overflow, short lists, bad indices, aliasing,
cross-worker conflicts and rollback. Both suites passed 12/12.

Million-cell 1250×800 channel, original FP64 Hancock, same three
seconds, five accepted steps and one rejected CFL trial. Single-core
wall / CPU / runnable wait in seconds. Each solver timed separately
from the restored synchronized kernel profile. All fields identical
to upstream. Prior extension also supported Vulkan. Both ran on CPU.

| Layout | Warp CPU | Prior Rust | Compiled work lists |
|---|---:|---:|---:|
| Dense | .269 / .269 / .000 | 2.135 / 2.131 / .004 | 2.058 / 2.053 / .005 |
| Sparse | .785 / .714 / .071 | 2.006 / 1.927 / .078 | 1.849 / 1.824 / .026 |
| Dynamic | .416 / .416 / .000 | 3.586 / 3.581 / .005 | 2.013 / 2.011 / .002 |
| Tiles | .125 / .125 / .000 | 1.925 / 1.923 / .002 | 1.404 / 1.386 / .018 |
| Hybrid | .123 / .123 / .000 | 1.377 / 1.376 / .001 | 1.164 / 1.142 / .022 |

In dynamic mode the 12 schedule_faces calls used 0.793 CPU s vs
2.090 s and stencil marking 0.013 vs 0.176 s. Warmed solve allocations
fell from 84 to 12, peak tracked storage from 808 to 676 MB. An
earlier contended run took 5.079 s with 2.781 s of measured wait.
A substantial gap to the upstream tile and hybrid schedules remains.

### Large CPU loop bodies and single-worker journals

Compile verified one-dimensional and multidimensional loops up to five
instruction quanta and 1,024 boundaries, still checking depth, watchdog,
indexing and output ownership. Packed 103,680-cell FP64 Richards controls
on one logical CPU, wall / CPU / scheduler wait in seconds.

| Case | Earlier blocks | Wider compiled rows |
|---|---:|---:|
| Sloping steady | 9.180 / 9.115 / .065 | 6.344 / 6.291 / .053 |
| Flat steady | 8.195 / 8.027 / .168 | 3.886 / 3.867 / .019 |

Separate synchronized slope profile, boundary_action 1.896 → .187 s,
boundary_from_selection .599 → .043 s. Both became compiled sparse rows.
Heads, water tables, fluxes and iteration counts matched Warp exactly.

Skip ownership tags only on non-reduction outputs of statically guarded
one-worker ranges. Preserve undo and reject any other owner. A dynamic
optional-tag branch regressed million-cell sparse Hancock CPU service from
1.824 to 2.348 s and was discarded. Static selection saved 60 MB of tracked
peak memory on tiles and hybrid. Hybrid allocations fell from 72 to 36 and
wall / CPU / wait to 1.083 / 1.074 / .009 s. All five schedules matched
the existing Warp controls exactly. Journal and 12 checked tests passed.

### SHANZ native exchange and checkpoint

Included Richards surface trajectory kernels in the shared coupled
registry. Ran upstream SHANZ native_fv1/exchange.json on Warp CPU and
the converted debug CPU extension. All 16 intervals, 64 native steps
(one BE and 63 BDF2), 208 surface steps, 1,616 Krylov iterations and
final fields and exchange volumes matched. Restart in a new process
after five intervals reproduced diagnostics and fields exactly.
Analytical max stage / pressure errors 2.779e-7 / 2.779e-6 m,
maximum independent water discrepancy 8.882e-16 m³ and cumulative
coupled defect −2.960e-16 m³. CPU-only upstream device selection,
six groundwater cells, no interval rejections. This is a workflow
correctness control. Its wall time includes setup, checks and file I/O.

### Measured nested gather selection

The release production runner now opts into compact gather profiles
with --calibrate. Ordinary execution still requires an explicit auto
or manual setting. Calibration runs a verified six-neighbor FP64
gather, checks every bit against Rust and rejects a direct trial if
it retried. Extended the compiler to checked shifts, atomic integer
updates and reservation counters. Traces record discarded trials.
Three software Vulkan tests covered nested gathers, tail lanes, masks,
bad shifts, out-of-range records, counter overflow and rollback.
16 non-device Vulkan library tests passed.

On llvmpipe the release CLI selected 256 lanes at 100,003 rows,
generic / selected synchronized wall .137 / .021 s, process CPU
.120 / .021, summed runnable wait .309 / .057. The release bridge
under different load selected 64 and reused the profile on a second
request. Zero numerical differences. No physical defaults inferred.

Same-build warmed packed Richards slope, 103,680 cells, compact
shader disabled / forced. Setup 115.08 / 114.82 s, warm-up
374.95 / 290.82. Measured profile wall 185.34 / 143.95, CPU
284.78 / 220.86, summed wait 184.62 / 137.91 s. Wait overlaps.
The 114 interior actions ran in 43.72 / 10.10 s. Both used 34,336
dispatches and 9,184 syncs. Allocations 615 / 555, H2D 304,704 /
142,464 bytes, D2H 2,513,764 bytes each. Same iteration histories,
maximum head error 1.78e-15 m, flux error 7.11e-17 and water defect
−1.77618e-9. Larger compiler budgets remain manual.

### Signed zero and production checks

Keep negative zero literals out of the signed integer register bank.
Later floating consumers can observe the sign. Added a dataflow test.
A separate experiment lowering signed loads, comparisons, shifts and
casts together regressed paired million-cell dynamic, sparse and hybrid
Hancock CPU service (1.796 → 1.902, 1.545 → 1.622 and .957 → 1.032 s).
Discarded that change.

The saved mixed-power pulse first diverged in the end_sources drag
update. All 28 differing cells and only those cells had glibc powf
one binary32 step away from the nearest result. Checked the actual
binary32 inputs at 70 decimal digits. Maximum errors .501456 ULP for
libm and .499994 ULP for the other rounding. Replaying drag and water
exchange with each result reproduced both momenta exactly in all 28.
The complete mixed comparison still fails. No tolerance change.

The remaining packed controls for 767b69d matched Warp fields and
iteration counts. Single-core solve seconds, wall / CPU / wait.

| Case | Warp CPU | Wider compiled rows |
|---|---:|---:|
| Seasonal | 17.000 / 16.967 / .033 | 16.710 / 16.618 / .092 |
| Pumping | 56.984 / 56.878 / .106 | 54.712 / 54.521 / .191 |
| 1,024,000 slope | 67.080 / 66.985 / .095 | 104.773 / 103.224 / 1.549 |

With explicit large shaders the warmed packed slope on llvmpipe
took 83.401 / 136.468 / 78.067 s, 33,400 dispatches and 8,734 syncs.
Setup 130.13 s and disposable warm-up 255.57 s. Compared with compact,
evaluate_sides 45.64 → 6.35 s and sample 16.47 → 2.29 s. Same fields,
fluxes and counts within the preceding limits. Contention differed.

### Contiguous CPU access for partial dot products

Recognize rank-two FP64 row dot products in the typed Rust syntax
tree. Check progress, signed increments and reachable addresses on
both backends. Interleave independent lanes on CPU when launch width
equals stride. Each sum visits the original columns in order and
uses the original multiplication and addition. Other legal strides
keep the scalar loop. Vulkan keeps the compiled shader. Test coverage
includes changed expressions, cancellation, odd tails, padded rows,
an incomplete lane group, invalid inputs and untouched spare storage.

Packed Richards CPU profile. 103,680-cell slope 180 partial dots in
.065 s vs .293. Million case 244 calls in 2.155 vs 10.394 s. Heads,
boundary fluxes, water table and iteration counts matched exactly.
Million wall / CPU / runnable wait 113.461 / 97.661 / 15.798 s vs
104.773 / 103.224 / 1.549 s. CPU service fell, elapsed time rose.
These production timings preceded the additional pre-launch guards.
CPU and llvmpipe passed the final imported partial-dot tests.

The saved medium gather profile requested 114 compiled interior actions
in the warmed software Vulkan slope, no ordered execution. Solve
165.51 s, 232.12 process CPU, 181.47 summed runnable wait across 11
threads, same numerical checks. Compare the committed route separately
from elapsed time under this load.

### Temporary NumPy mirrors

After importing edits, release a large private owning mirror on
GIL-enabled CPython only when no external reference remains. A live
slice or buffer keeps its owner. Never retire user-supplied copy=False
storage. No borrowed pointer crosses calls. CPU and software Vulkan
host suites exercised dropped temporaries, edits through descendants,
memoryview exports, copy=False aliasing and captured operations.

Paired million-cell V-FCG, three CPU workers and a 200² warm-up.
Retained / released wall 12.925 / 9.062 s, CPU 19.078 / 15.611,
summed runnable wait 3.712 / 1.955, VM steal sample 5.66% / 3.92%.
The 3,369 stencil calls took 6.136 / 4.147 s. Eight outer iterations,
112 cycles, identical final heads. Different load from the earlier
7.627 s run. Compare these paired observations within their context.

### Direct acyclic shaders and dynamic vector writes

Build structured shader plans lazily. Support checked lane writes
and include acyclic control flow in the explicit large budget. Four
software Vulkan tests passed, including an incomplete workgroup, bad
selectors at either end, ownership errors, discard and rollback.

Packed Richards slope, same 103,680 cells and 90 Krylov iterations.
Eight face_coefficients calls moved from interpretation (5.051 s)
to direct execution (.823 s). Dispatches 33,400 → 33,376, syncs
8,734 → 8,726. Whole warmed llvmpipe solve 83.401 → 84.349 wall,
136.468 → 128.288 CPU, 78.067 → 86.887 summed runnable wait.
Setup 119.56 s, disposable warm-up 304.71 s in the new run. Head
and table max 1.78e-15 m, boundary flux 7.11e-17. No overall elapsed
speedup established. seed_action and finish_sides still took 21.26
and 16.06 s. Expanding a 7,812-instruction program through the same
CubeCL path exceeded a 480 s debug trial. Keep the original ceilings.

### FP64 records in single-worker Rust ranges

Combine contiguous vector lanes only when a signed base is proven,
no block starts inside the sequence, bindings are disjoint and one
worker owns the full journal. Preserve address temporaries and save
both blocks before a straddling write. Two journal tests, two flow
tests and 13 importer checks passed, including a repeated record and
late failure in the 64-kernel CPU extension.

Million-cell FP64 Hancock, five accepted steps, all fields identical.
The original control predates mirror retirement and overstates the
vector gain. Against b5cd19b, paired hybrid process CPU .520 → .386
and .517 → .374 s. Second pair wall .622 → .407, runnable wait
.105 → .033. Dynamic CPU 2.041 → 1.884 then 1.315 → 1.414, sparse
1.176 → 1.258 then 1.310 → 1.335. No general speedup established.
Extending the grouping to tagged sparse outputs raised tile CPU from
.534 to .865 s and dynamic from 1.315 to 1.446. Discarded that variant.

Orton Bradley 43,500–44,100 s, including checkpoint reload at 43,800.
Warp CPU 73.729 / 70.578 / 3.151 s wall / CPU / runnable wait.
Converted before mirror retirement 176.524 / 149.275 / 27.244,
b5cd19b 105.909 / 100.730 / 5.179, grouped 103.870 / 98.884 /
4.986. Same 1,171 steps, all five field errors zero and maximum
absolute interval water residual 4.25e-11 m³ or less.

### Handoff after 255bc1d

Paused by request. Start was 74e849b2e14c390bb867aa56ebafdbaf4e7eb4b7.
Resume directly on main. The last verified implementation is
255bc1d721d869f729510beb3a10035f3f4437a7. Read the production qualification
section above before running more controls. Check upstream dev changes
against these inputs and keep the original translation corpus.

| Upstream | Tested revision |
|---|---|
| pdurney93/DarcyWarp, performance | 56359d689cfb3d30b9c66357e9f8bade69c1c899 |
| Lincoln-Environmental/DarcyWarp, translation | 10ce6aef75b41f269d7f4dff00efab61d30a47b2 |
| Lincoln-Environmental/RichardsWarp | c33641ce4f9fc1166476f0b906fe3c7b56762791 |
| Lincoln-Environmental/floodwarp | 702f1b1e577822534adecbacc3862561b2f753ef |
| Lincoln-Environmental/SHANZ | 45a41d0f4faad6367f81224555ad6398aaac9c81 |

Latest converted Richards CPU controls used the Vulkan-enabled release
bridge on CPU, single worker, synchronized profiling. Slope 103,680
cells 6.541 wall / 6.540 CPU / .001 wait s. Slope 1,024,000 cells
84.398 / 84.204 / .194 s. All head, table and flux errors zero, same
iterations as Warp CPU. The 164 interior gathers alone took 21.739 s.
Packed relax took 9.82 s, evaluate_sides 8.52 s and select_boundary
3.22 s. The latter used checked Rust blocks.

#### Next session

The separate Production-results archive holds timings, raw JSON and
three unmerged experiments under experiments/. Use git apply --check
on one patch at a time. The following commands assume the paths and
two Python interpreters documented in native/docs/benchmark.md.

1. Start with integer-lanes.patch. Keep the selector in integer registers
   only when proven. Preserve the floating path for mixed vectors. Four
   unit checks passed. On the actual fifth sloping tangent, 114 isolated
   row calls fell from .751 to .331 s with bitwise matching fluxes.
   The full extension check and solver comparison were interrupted.
   Run the checked importer suite, then compare complete packed solves
   with the same build features, initial states, algorithm and affinity.
2. Separately test nested-queues.patch. It scales the per-pass watchdog
   by program length and targets long storage-bounded loops. The code
   generation test passed. Verify select_boundary actually commits the
   sparse route and exercises rollback. Keep only a measured improvement.
3. wide-vulkan.patch is experimental. The first discarded design crashed
   Mesa during dispatch. Its replacement uses sticky errors and checked
   indexing. Six shader tests passed on llvmpipe. The full production
   build was interrupted. Test in isolation, then compare wide against
   large on the same warmed slope. Inspect seed_action and finish_sides,
   retries, extra fences, compilation time and all physical diagnostics.
   Keep this off by default. The shipped controls remain 0, 1, large, auto.
4. The Orton Bradley Warp run stopped after 82,800 simulated seconds.
   Only 43,500 s has a saved restart. Reuse that checkpoint and verify
   the saved 44,100 s fields before advancing to 87,300–87,900 s.
   The peak and full storm remain unverified. Keep the mixed-power
   Hancock failure separate from the passing FP64 cases.

```sh
DW_TEST_DEVICE=cpu cargo test --locked -p warp-import --test checked -- --include-ignored
WARP_PROFILE=1 native/tests/richards-packed.sh cpu slope million flat seasonal pumping
DW_TEST_DEVICE=vulkan-software cargo test --locked -p gpu-execution --features vulkan --lib shader::structured -- --include-ignored
GPU_EXECUTION_STRUCTURED_SHADER=large WARP_RICHARDS_WARMUP=1 WARP_PROFILE=1 native/tests/richards-packed.sh vulkan-software slope
```

On physical hardware run native/tests/accept-vulkan.sh vulkan:0
--calibrate --production --large with the verified adapter index.
There were no physical GPUs here. No physical vendor or CUDA/ROCm
performance claim. Solver times exclude setup. Runnable delays
overlap across threads and machine-wide steal is diagnostic.
