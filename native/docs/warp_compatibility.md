# Running Warp source with Rust

The compiler reads Python source as data. It generates a Rust kernel and
typed buffer layout for both the serial CPU launcher and CubeCL's Vulkan
backend. The Python bridge handles construction and launch. Numerical
kernels, reductions, memory operations and replay are Rust code.
The [development log](history/DEVELOPMENT.md) gives reference revisions,
measured errors, unsupported cases and the baseline.

## Choose an execution path

Run commands from the repository root. Use a recent stable Rust toolchain,
Cargo and a system linker. Paths below assume Cargo's default target
directory. Set `WARP_FLOAT` only when the application uses the project-wide
`WP_FLOAT` alias. Its value must match the application's precision.

```sh
export WARP_FLOAT=f64
cargo build --locked --release -p warp-import
target/release/warp-import audit /path/to/package
target/release/warp-import inventory /path/to/package counts.json --build cpu
```

**Rust only.** The following example includes Warp source in a Rust macro
and checks its numerical output. No Python interpreter is needed.

```sh
cargo run --locked -p gpu-execution --features warp --example imported -- cpu
cargo run --locked -p gpu-execution --features warp,vulkan --example imported -- vulkan:0
target/release/warp-import convert /path/to/package outputs/kernels
cargo build --release --manifest-path outputs/kernels/Cargo.toml --features vulkan
```

`convert` produces a library. Look up each function's module and name in
`conversion.tsv`. Call it with a device, dimensions and typed arguments
from Rust, as in [imported.rs](../rust/gpu-execution/examples/imported.rs).
The crate references this checkout by absolute path. Keep the generated
code under the original source's access and licence terms. Regenerate
after moving the checkout. Conversion leaves host orchestration to the
caller. Use `--strict` with audit or convert to fail on translation gaps.

**Python host.** Use CPython 3.10+ with NumPy and the application's
ordinary dependencies. Build in a separate directory. Supply all files
containing kernels you plan to launch. Additional static helper imports
are resolved within the package. To authorize another package, set
`WARP_IMPORT_ROOTS` to its absolute package directory containing
`__init__.py`. Separate directories with the platform path separator.

```sh
target/release/warp-import build /path/to/kernels.py outputs/compat vulkan \
    --release --also /path/to/more_kernels.py
export PYTHONPATH="$PWD/outputs/compat:/path/to/project"
export GPU_EXECUTION_DEVICE=vulkan:0
python -c 'import warp as wp; print(wp.__file__, wp.list_vulkan())'
python /path/to/project/run.py
```

For CPU-only builds, replace `vulkan` with `cpu` and set
`GPU_EXECUTION_DEVICE=cpu`. The explicit device passed by an application
takes precedence. Select `vulkan-software` to test on a software driver.
An application hard-coded to CUDA may need a device configuration change.
Check that the printed module path points to the newly built extension.
Use a fresh process after a rebuild.

For CPU comparisons sensitive to summation order, add
`--cpu-reference-sums` to `warp-import build PATH NEW_DIR cpu`.
Use a dedicated output directory. The resulting module reports
`wp.cpu_reference_sums` and marks each launch trace. Accelerator builds
reject this option. See [the reference control](benchmark.md#isolate-floating-point-summation-order)
for its scope and memory cost.

Use new report paths and a new directory for each converted crate. The
extension installer requires an empty directory for the first build.
It atomically replaces its own library on rebuild. Keep the output and
its parents under your control. Build commands run Cargo from the engine
checkout. Concurrent `warp-import build` commands sharing a Cargo target
serialize compilation and publication. Keep that target under your
control and avoid independent Cargo builds of `warp-compat` there while
publishing. Generated crates start with a copy of the engine lockfile.
Cargo updates the local package entries on their first build. Set
`CARGO_NET_OFFLINE=true` once the dependencies are cached.

Cargo tracks the source paths, dependencies, import roots, precision and
build features. The extension parses original source at decoration time
and compares the complete translation against its registry. This includes
the generated implementation, original flattened argument paths, layouts,
mutability, aliases, launch constraints and alternate specialization.
Registry lookup requires exact equality. The inventory and trace use a
short checksum of that same translation for reporting. Rebuild older
extensions and regenerate their inventories before comparing IDs.

To exercise both registration orders and a changed field in a fresh process,
run the [identity check](audits/2026-12-22/checks/bridge/stale.py) from
the full checkout with the bridge interpreter and NumPy.

```sh
python native/docs/audits/2026-12-22/checks/bridge/stale.py target/debug/warp-import cpu
python native/docs/audits/2026-12-22/checks/bridge/stale.py target/debug/warp-import vulkan-software
```

A changed helper, missing specialization or unsupported kernel fails at
launch. There is no fallback
to NVIDIA Warp. Python imports still execute the application's host code.
Use trusted projects for differential tests.

## Supported subset and limits

* Forward kernels, typed helpers, statically resolved imports and constants,
  fixed-size vectors, selected generic array overloads, accessible struct
  fields, branches, loops and tuple results are supported. A custom wrapper
  can register a kernel and return a named typed array overload. Other
  overloads, dynamic Python decorators and reverse-mode differentiation
  can require additional support.
* Untyped float array parameters are specialized for both FP64 and FP32
  when supported. If only one dtype compiles safely, the generated ABI
  fixes that dtype and rejects a different buffer at launch.
* A top-level vector argument is passed by value. The Python binding
  accepts a vector or a flat scalar sequence of the declared width.
  Command edits validate each component. Capture freezes all components.
  The standalone Rust entry point receives the components in lane order.
* An empty one-dimensional input is valid for a direct scalar or vector
  read if every access is guarded by a test that proves a nonzero length.
  A nonempty buffer must still cover the launch. An unguarded access in
  a helper or on a different branch restores the usual requirements.
  A two-dimensional table can be absent if every use is guarded by a
  nonnegative test on its own immutable row selector, and the selectors
  are all negative. Launch and command editing check the selected rows
  and column count before any worker runs. A read-only vector table
  indexed by row × immutable stride + column can be missing under a
  proven inactive scalar guard. Active launches check the final record,
  including padding, and signed index capacity.
* Postponed struct annotations can name numeric types, vectors or nested
  records in the module namespace or use a Warp alias such as `wp.float64`.
  The bridge never evaluates annotation strings. Missing checked record
  arrays have zero extent. Any actual access aborts before output commit.
* With checked translation, a one-dimensional `wp.array(dtype=Record)`
  can contain up to 32 explicit FP32, FP64 or supported integer fields
  through 32 bits. The host copies the supplied record sequence into
  private typed columns. Indexing loads a read-only row. The generated
  Rust API takes equal-length input columns in declaration order. Writes,
  nested fields, aliased host storage and record views are rejected.
  Scalar records expose `numpy_value()` in declaration order.
  FP64 `wp.acos` uses half-angle reduction on accelerators.
* Native snippets are never compiled. The intrinsic recognizer accepts a
  typed scalar identity, a no-argument integer or boolean literal and
  matching host branches of restricted CUDA preprocessor guards.
  When a range helper provably partitions CPU batches and assigns one
  item per accelerator worker, checked execution follows the target's
  scheduling choice. This does not execute native snippets.
  See [intrinsics.rs](../rust/warp-import/src/intrinsics.rs). Add a
  signature check, a portable lowering and a differential test for any
  new pattern. A barrier or a CUDA reservation needs its own semantics.
* Arrays may have independent dimensions. Contiguous reshape and flatten
  share storage. Equal-size dtype views reuse one device allocation,
  including FP64 and two-component int32 views. A CPU change of storage
  type repacks bytes for alignment. Strided NumPy inputs are packed by
  default. On CPU, `copy=False` preserves aliasing of compatible writable
  C-contiguous input via a synchronized mirror. A dtype conversion can
  allocate separate storage. Use one shared array for overlapping writes.
  General strided device slicing remains unsupported. An escaped writable CPU NumPy view requires
  reconciliation at operation boundaries. On GIL-enabled CPython, the
  bridge can release a large privately allocated CPU mirror after
  importing the final edits, once no exported NumPy view or buffer owns
  it. User-supplied storage stays attached. Device `.numpy()` calls return
  independent host copies.
* On Vulkan a [calibrated profile](tuning.md) can pair repeated reads
  of a one-element int32 array followed by a one-element float32 or
  float64 array. Each pair reads fresh values. Any mutable storage
  access, including a fill, alias write or replay, discards a pending
  value. A changed control path can cost one unused 4 or 8 byte
  transfer. Windows are excluded. Without a measured win, reads stay
  separate. Set `GPU_EXECUTION_PAIRED_READS=off` or `on` before starting
  the process to disable or explicitly test pairing independently of
  scheduling. Rust callers can use `Buffer::read_scalar_pair` directly.
* Direct writes, checked injective scatters, selected segmented layouts
  and reductions have separate validation. Empty optional maps can mean
  dense order. Ordinary scatter assignments require unique destinations. Adjacency
  lists, stencil shapes and dynamic neighbour indices must be valid for
  every reachable read. The compiler cannot prove bounds for arbitrary
  Python expressions.
* A worker may own an entire vertical column of a 3D grid. Forward
  and reverse sweeps check the immutable layer and horizontal extents.
  Neighbour reads need a recognised boundary test. A horizontal neighbour
  must belong to an immutable input. For contiguous partial reductions
  into `tid // span`, a worker owns one output row, including a short
  final row. Positive spans, input lengths, reduced output capacity
  and any reconstructed 3D dimensions are checked before launch.
* A deterministic 32-way reduction tree handles supported scalar slots
  and bounded histograms without floating-point atomics. This changes
  addition order. Selected tile reductions use a logical tile loop.
  Arbitrary tile programs remain unsupported. Memory and timing details
  are in the [benchmark guide](benchmark.md).
* `wp.utils.array_inner` and `wp.utils.array_sum` support FP32 and FP64
  scalars and vectors. Use a nonnegative axis to keep that dimension
  at size one, or omit it to reduce all records. A prefix count is in
  records. The inner product also sums the components. A full sum
  retains the vector width. The first pass accumulates up to 32 terms
  per output lane. Later passes reduce the partials on the same device.
  Supplying a separate `out` buffer avoids a host scalar read and allows
  graph capture. The output type, shape and device must match the result.
  Overlapping inputs and outputs are rejected.
* A single fixed INT32 unit reservation followed immediately by a
  record store can use parallel stable compaction. It supports scalar
  and vector lists and an inline count header. A nonzero starting count
  preserves the prefix. Counts and capacity are checked before commit.
  Checked parallel kernels can also append an unmodified 1D worker
  index to an INT32 list with an inline counter. The pair must occur
  outside loops. The list, its shape and the ticket must have no other
  uses. Aliases are rejected. Selection flags feed a stable scan and
  other writes stay private until capacity and ownership checks pass.
  Separately, the Rust `reserve_add` API implements native integer
  fetch-add for variable-sized disjoint intervals in device scheduling
  order. Both paths avoid locks between workgroups.
* Dynamic atomic scatter through a direct immutable row map or an
  immutable map and selector can use a cached reverse index. Each output
  row processes its own members in original invocation order. This
  supports floating-point accumulation, previous values, bounded table
  columns and checked unit increments. Large single-bin collisions can
  still serialize that row. Grouping costs additional scratch space and
  initial scalar checks. Writes to either input invalidate reuse.
* Set `WARP_ORDERED=1` at inventory, conversion and extension build
  time to admit an additional deterministic implementation when ordinary
  parallel lowering fails. Supported 1D kernels with atomic operations
  can read the old value, accumulate at runtime indices and reserve
  bounded list slots. Inspect `execution_mode` in the inventory, kernel
  object or trace. An ordered Vulkan launch uses one invocation looping
  over logical items in ascending order. This is for correctness checks
  on small inputs. A large ordered launch can exceed driver watchdog
  limits. The order is one possible serialization and can differ from
  a CUDA or parallel reduction order. Dynamic atomic index and append
  checks read one error flag back. Discard partial outputs on failure.
  Ordinary conflicting scatter writes remain unsupported.
* Set `WARP_CHECKED=1` for an additional opt-in `checked_parallel`
  implementation after the other enabled modes fail translation. Use
  `WARP_ORDERED=0` to exclude serial references. This path compiles
  1D, 2D and 3D launch bodies and helper calls to verified instructions.
  Generic scalar array parameters specialize to FP32 or FP64. Every
  dispatch uses the current trailing extents to derive coordinates from
  a global row-major worker number.
  A Vulkan worker interprets one invocation, with explicit branches,
  private registers, 1D–3D array addressing and local value records.
  Fixed vectors and matrices can have up to 255 scalar components.
  Packed uint32 masks support bitwise operations, shifts and atomic OR.
  Explicit FP32 round trips retain the intermediate rounding. Integer atomic add, max and OR
  and FP64 add, min and max support discarded return values. FP64
  updates use bounded packets and a segmented reduction. The order
  of floating sums can differ from sequential execution.

  The same input and output handle can refer to one staged array.
  Reads through either name see the worker's own writes. Different
  overlapping windows, multiple output handles, cross-worker conflicts,
  out-of-bounds indices and invalid integer arithmetic fail before
  publishing staged changes. Unset array fields in checked records bind as zero-length buffers. Any read
  or write through one of these missing fields triggers the same failure
  as an invalid index.

  Checked execution needs FP64 and uses eight register bytes per
  worker per allocated slot. Immutable inputs and staged writes
  occupy disjoint regions. If a packed input would exceed a device
  binding limit, a whole input array can occupy the read-only tail
  of the staging buffer. Outputs and aliases retain their offsets and
  ownership checks. If neither bank has room, dispatch fails before
  committing any changes. The register allocator
  reuses slots after the last possible read across branches and loops.
  Dynamic vector component addressing keeps contiguous slots.
  Each generated kernel retains an immutable Rust `checked::Program`.
  It verifies all instructions on first use. Replays check argument
  layouts and validate actual accesses with the current device, values,
  arrays and aliases. Each staged scalar uses one 32-bit atomic tag.
  The first reader can upgrade to a writer. Multiple readers prevent
  ordinary writes. A packet reduction reserves the slot for one
  operator. Ownership is checked at each access across all windows,
  without a separate validation dispatch. Mutable bindings are packed
  directly into staged storage. Only a successful launch publishes it.

  The CPU borrows immutable FP64 buffers for the duration of a checked
  launch. Other input types use a staged snapshot. A reader
  aliased to an output always sees the staged owner. Per-worker storage
  is reused serially on CPU. For 64 to 4,096
  instructions and at most 256 private slots, the importer emits Rust
  blocks that share the interpreter's memory checks and can resume at
  branches. Generic instructions remain available for every program.
  Device code can simplify a proven one-item span while retaining CPU
  batching. GPU register banks target 32 MiB including program counters
  and pending packet reductions, with room for at least one worker.
  Forward-only programs of at most 4,096 instructions can reserve fewer
  reduction slots using the longest path through the program. The worker
  grouping and reduction order stay fixed. Full windows with at most 128
  rows clear their own registers in the first dispatch. Partial windows
  and wider banks use a separate fill. Ownership checks cover the full
  launch across windows.
  Checked int64 and uint64 scalars and arrays use the full 64 bits of each slot.
  The register bank preserves integer bits across loads, copies and stores.
  Explicit numerical conversions to FP64 can round. Equal-width
  `wp.cast` between FP64 and these integer types reinterprets the bits.
  Checked 64-bit arithmetic requires Vulkan `shaderInt64` on accelerators.
  Integer sums and signed maxima with unused return values use the packet
  path, including for counters whose lengths change between launches.
  Each quantum runs up to 4,096 instructions or eight packet updates.
  Faults persist across dispatches. Status probes follow batches of
  1, 1, 2, 4, 8 and then 16 quanta. The status takes eight bytes or
  twelve for programs with packet reductions. The first nonempty packet
  pauses later quanta in the batch until the host drains it. This
  preserves packet order and avoids polling after each empty quantum.
  Device packets through 256 slots elect a single writer for each key.
  Through 32 slots this uses a left fold. Larger packets preserve the
  stable 32-way tree and above 256 use separate grouping storage.
  At most 1,024 quanta
  are allowed. Prefer directly lowered kernels for large
  launches. Checked dispatches have their own inventory and trace
  counts and are excluded from standard parallel performance results.
* Command edits validate the selected specialization, target, rank and
  tile dimensions. Failed edits preserve the previous arguments. A
  mutable command reads the structure's fields at launch. Capture keeps
  the field values and array bindings at that point. Later writes to
  the same storage are visible on replay.
* Graph capture records launches, fills, copies and array reductions. Replaying a graph
  retains its arrays and avoids rerunning Python capture callbacks.
  In a captured Vulkan plan, eligible direct 1D kernels can use
  device-written indirect workgroup counts. A conditional snapshots
  its choice for the entire body. One predicate dispatch refreshes
  packed counts for all retained body sizes on each iteration. Set
  `GPU_EXECUTION_INDIRECT=off` for host decisions. A loop submits groups
  of eight bodies by default and checks termination once per group.
  A [calibrated profile](tuning.md) may choose one to 32 bodies. The predicate can
  disable any of those iterations. A short loop can cost extra submissions.
  `predicate_dispatches` counts grid preparation. `indirect_submissions`
  includes zero-workgroup submissions. `launch_count` excludes indirect
  work whose actual execution is unknown to the host.
* Tracing needs exact evidence and uses host decisions. Windows, copies,
  fills, overlapping arguments, nested conditions and complex validation
  also keep the ordinary Rust plan. Outside capture, Python callbacks
  can have arbitrary effects and run only after a host predicate read.
  The native `indirect` integration test separately exercises CubeCL
  graph retention on Vulkan. That API re-encodes dispatches with cached
  bindings. The Python compatibility path retains Rust operations.
* Hardware support depends on the Vulkan driver, binding limits and
  capabilities of each compiled kernel. Use `wp.get_device("vulkan:0")`,
  `wp.list_vulkan()`, `wp.device_stats(device)` and
  `wp.synchronize_device(device)` for inspection. Driver memory budgets
  can be unavailable. Tracked allocations exclude driver-private memory.

## Reproduce the checks

For a CPU regression run or a Vulkan-capable Linux host, respectively,
use these commands. An explicit Vulkan target needs a Vulkan loader
and a compatible driver.

```sh
cargo test --locked --workspace --features warp,python
cargo test --locked --workspace --features vulkan,warp,python
DW_TEST_DEVICE=vulkan-software cargo test --locked --workspace \
    --features vulkan,warp,python --test native --test compute --test dispatch \
    --test import --test memory --test math --test rounding -- --ignored --test-threads=1
```

The optional application checks load local source trees. Use the revisions
from [DEVELOPMENT.md](history/DEVELOPMENT.md). Do not copy private sources
or generated crates into this repository. Provide absolute paths to two
interpreters. The reference interpreter needs NVIDIA Warp and the model's
dependencies. The test interpreter needs NumPy and the model's dependencies.
Keep NVIDIA Warp out of the latter environment.

```sh
export WARP_REFERENCE_PYTHON=/path/to/reference/bin/python
export WARP_TEST_PYTHON=/path/to/test/bin/python
export DARCYWARP_ROOT=/path/to/DarcyWarp
export RICHARDSWARP_ROOT=/path/to/RichardsWarp
export FLOODWARP_ROOT=/path/to/floodwarp
export SHANZ_ROOT=/path/to/SHANZ
export WARP_FLOAT=f64
export WARP_IMPORT_ROOTS="$RICHARDSWARP_ROOT/richardswarp:$FLOODWARP_ROOT/src/floodwarp"
export DW_TEST_DEVICE=vulkan-software
export WARP_RESULTS="$(mktemp -d)"
cargo test --locked -p warp-import --test host -- --ignored --nocapture
cargo test --locked -p warp-import --test production --test flood --test transport --test projects \
    -- --ignored --nocapture --test-threads=1
```

For timing, add `--release` to `cargo test`. Use a fresh results directory
for each target. The production test runs three DarcyWarp cases.
The flood test runs seven FloodWarp FV1 cases, one restricted to CPU graph
replay. It also checks adaptive FV2 restart, Hancock structures and
the original reservoir channel (see [benchmark details](benchmark.md#hancock-channel)).
The transport test runs five steady-flow and three transient
solute scenarios on 340 cells, with FP64 and mixed storage. A solver's
own acceptance criteria run before output comparison. The projects test runs synthetic inputs through original source
modules from all four applications. It includes individual kernels and
short sequences. It does not certify all combinations of their parameters.

### Transient groundwater and stream routing

The history check uses DarcyWarp's own solver, test setup and assertions.
It also requires pytest in both interpreters. Give each invocation a fresh
output directory. The harness sets FP64, enables checked parallel support
for stream work and disables ordered execution.

```sh
WARP_RESULTS="$(mktemp -d)" cargo test --locked -p warp-import --test history \
    -- --ignored --nocapture
```

For stream routing it checks four uneven periods, a split run and a
checkpoint resume against Warp CPU. The 35 additional cases use original
test assertions. For groundwater it compares nine outputs, including
dense and packed histories and two directional responses. This case must
complete entirely in standard mode. The CPU default uses PCG in the
symmetric packed phase. Vulkan defaults to FGMRES. The harness selects
`npf_krylov_method="fgmres"` in a second CPU run to match the GPU method,
and checks the actual method at every observed solve and period.

Reports named `npf-history-fgmres-vs-pcg-*.json` are separate controls.
They compare two different solver choices with the same tight thresholds.
Two fields exceed those thresholds even between the two Warp CPU runs.
The reports preserve those failures. Use the method-matched comparisons
to assess translation accuracy.

### Translation and execution evidence

The inventory counts definitions in the supplied tree, including detected
custom and nested registrations. Static analysis cannot enumerate
arbitrary runtime registration. A successful aggregate build establishes
compilation for included definitions. Shader creation happens on dispatch.
Audit, conversion, inventory and extension builds use the same kernel
discovery. Add `--strict` to audit, convert or build to fail on any
unsupported definition. Run the following from a clean, committed
engine checkout with a clean source tree. Keep generated files outside
the source package. Match the build's `WARP_FLOAT`, import roots and
`WARP_ORDERED` and `WARP_CHECKED` settings when collecting evidence.

```sh
target/release/warp-import inventory "$DARCYWARP_ROOT/DARCY_WARP_PACKAGE" \
    "$WARP_RESULTS/dw.json" --build both
target/release/warp-import evidence "$WARP_RESULTS/dw.json" \
    "$WARP_RESULTS/dw-measured.json" "$WARP_RESULTS/"*-converted.json
```

Schema 3 uses `cpu_compiled` for a successful aggregate CPU build and
`vulkan_type_checked` for a successful Vulkan check. `shader_created`
requires a completed Vulkan dispatch. `wp.stop_kernel_trace()` synchronizes
the traced device. Keep this final check outside timed regions. The trace
identifies the selected specialization, binding precision, device,
adapter, driver and execution mode. The engine and source commits,
module, kernel, translation and variant must match the inventory.
Unversioned or stale traces cannot certify a run.

For a grouped launch with all rows masked, the runtime records a separate
row with `outcome="skipped"`, `skip_reason="all_rows_masked"`,
`completed=false`, zero `launches` and a positive `skipped_launches`.
Building the initial row map may dispatch auxiliary work. A cached empty
map needs no dispatch. The skip decision comes directly from the grouped
executor, so auxiliary submissions cannot certify user shader execution.
The evidence join ignores skips in mixed traces and rejects a report
containing only skips.

The comparison harness supplies `device`, `scenario`, `scope`, `level`,
`validated` and the recorded `trace`. Use `kernel` only for an isolated
comparison with a single kernel. Use `sequence` for multiple operators
and `model` for a complete simulation. Each result is retained, including
failed comparisons and null outcomes. Null means unmeasured. The
`validated` count requires a passing isolated result and no failed runs.
`model_validated` and `sequence_validated` count participating kernels at
those respective scopes. A failure takes precedence over passes at the
same scope, regardless of the order of the input files. Inspect
`results_by_target` and each definition's `status.runs` for the individual
outcomes.

### Runtime identification and row views

The extension targets the Warp 1.17.0 API. Check `wp.__implementation__`
and `wp.__engine_version__` to identify the Rust implementation separately
from the API version in `wp.__version__`. Importing `warp.optim.linear`
is supported. Private GMRES routines, the optimizer class constructor and
BiCGStab raise on use. A solver defined by the input project can still
use the ordinary array, launch and conditional capture APIs.

`a[i]` on a multidimensional array and `a[start:stop]` create contiguous
leading-axis views. They own temporary device storage for the interval
and synchronize it with the parent on use. Construct them before capture.
Commands writing overlapping intervals fail. CPU NumPy mirrors alias,
GPU NumPy reads return snapshots. Non-unit slice steps are unsupported.

If a read-only parameter and a writer share a buffer, a snapshot can
preserve a read made before a write. It would hide a write made earlier
by the same worker. The importer tracks access order across helpers and
loop iterations. For eligible one-dimensional scalar kernels it compiles
an extra version with both names bound to the writer. The usual write
ownership and map validation rules apply to that version. Direct calls,
command edits and replay reject hazardous overlaps for which no such
version is available, including partial overlaps. Multiple simultaneous
read-after-write aliases require separate support. Checked programs have
their own shared storage and conflict checks.


### Two-dimensional water receipts

With the original DarcyWarp tests and both interpreters configured, run
`cargo test --locked -p warp-import --test production -- --ignored groundwater_receipts`.
The report distinguishes solver launches, host-only storage controls and
host solves using only device fills or copies. It preserves the upstream
assertions and compares per-step heads, package rates, face transfers,
storage, geometry, time intervals and cell residuals with Warp CPU.
The FAS scenario exercises an experimental upstream solver.

## Nested field regression

The checked binding test in `audits/2026-12-22/checks/bridge/stale.py`
now exercises each build order and a fresh-process edit. On Linux with
CPython 3.12 the two kernels returned the original Warp 1.17 CPU results
`[21, 10]` and `[203, 101]` in both orders. The CPU trace reported
`checked_cpu_interpreter` and Mesa llvmpipe (LLVM 19.1.7) reported
`checked_device_interpreter`. Each trace matched the corresponding inventory
ID. Both backends rejected the single-module edit before dispatch.
