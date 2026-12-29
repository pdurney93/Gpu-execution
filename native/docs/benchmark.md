# Benchmarking resident kernels

> Historical qualification at or before 5b04ed0. The application crates
> and their commands were retired in ffb541d. Use the
> [DarcyWarp CLI and direct worker](../../README.md) for current runs.

For end-to-end hydrology runs, see the [GTX 1050 solver comparison](vulkan-solver-performance.md).

Use a recent stable Rust toolchain and a working Vulkan driver. Run from
the repository root. Cargo can build all three precision modes together.
Check the driver on the machine that will run the model.

```sh
cargo build --locked --release -p dw-cli --features vulkan
target/release/dw --list-vulkan
cargo build --locked --release -p gpu-execution --features vulkan --example benchmark
target/release/examples/benchmark cpu f64
target/release/examples/benchmark vulkan:0 f32
target/release/examples/benchmark vulkan:0 mixed
target/release/examples/benchmark vulkan:0 f64
```

Use the hardware index printed by the listing, including for Intel Arc.
FP32 uses FP32 data and accumulation. Mixed uses FP32 fields and update,
then converts the result to FP64 before squaring and summation. Mixed and
FP64 require driver support for 64-bit floating point. An unsupported
request fails. Use `vulkan-software` explicitly to run on Mesa lavapipe.
Save the list of Vulkan adapters alongside the JSON records and report
the driver, build revision, problem size and precision with each result.

Each invocation takes a target, precision, and optional element count
and repeat count (defaults 1,048,583 and 20). For example, try a larger
case after checking storage binding, allocation and memory limits.

```sh
target/release/examples/benchmark vulkan:0 f64 10000001 10 > resident.json
```

## What is measured

One iteration copies a resident vector, gathers two fields in reverse
order, evaluates an affine expression, scatters it to unique rows, masks
every seventh contribution, clears a one-element accumulator and reduces
the squared values. Inputs are binary fractions. Each output element must
match an independent host calculation exactly. The total must agree within
a positive-sum rounding bound for the 32-way tree.

* `construction_s` includes the independent reference calculation.
* `allocation_and_upload_s` ends with a device fence.
* `first_batch_s` includes pipeline preparation, first validation of the
  row map and scratch preparation. On Vulkan this can include a readback.
* `steady_iteration_s` divides the time for a batch, including its final
  fence, by the repeat count. The run fails on additional explicit fences,
  host array transfers or fresh buffer allocations during this batch.
* `readback_s` includes both the scalar and the full output array.
  `end_to_end_s` includes setup and validation. It excludes the Cargo build.

Counters measure explicit runtime operations. The backend can also manage
command buffers, caches, scalar parameters and driver memory internally.
Peak bytes are a high-water mark of tracked application buffer storage,
including live scratch. Report process RSS and hardware memory separately
when available. Neither this bandwidth-oriented case nor software Vulkan
timings predict a complete model's hardware runtime.

A 10,000,001-element FP64 field needs about 76.3 MiB in one binding.
Allow room for five such fields, a row map, reduction scratch, host arrays,
validation and the backend. The importer uses signed 32-bit indices.
Models exceeding a single binding or index space require decomposition.
The engine does not automatically tile these allocations.

## Example measurement on a software driver

These are single release runs at `d1584a2` on a shared Linux host with Mesa
llvmpipe (LLVM 19.1.7, 256 bits) and three Mesa threads. All reported times
are milliseconds per steady iteration. There was no physical GPU available.
These runs measure correctness and resource use. Contention can change
timings substantially.

| Rows | Repeats | Precision | Rust CPU | Mesa Vulkan | Sum absolute error on both |
|---:|---:|---|---:|---:|---:|
| 1,048,583 | 20 | FP32 | 6.38 | 23.84 | 0.03125 |
| 1,048,583 | 20 | mixed | 7.12 | 48.09 | 0 |
| 1,048,583 | 20 | FP64 | 31.89 | 26.62 | 0 |
| 10,000,001 | 3 | FP32 | 92.22 | 374.75 | 0.5625 |
| 10,000,001 | 3 | mixed | 84.79 | 243.87 | 0 |
| 10,000,001 | 3 | FP64 | 96.96 | 239.33 | 0 |

At ten million rows the first iteration read back 40,000,004 bytes of
row indices on Mesa. All measured batches used one final synchronization,
zero new runtime buffer allocations and zero host array transfers.
Peak tracked storage was 241,290,360 bytes for FP32, 282,580,700 bytes
for mixed and 442,580,716 bytes for FP64. All affine outputs were exact.

## Checked program register lifetimes

At `e511a34`, a detached release build took 474.74 s with cached dependencies
on the shared host. Run `cargo run --release --locked -p gpu-execution
--features vulkan,warp --example registers -- vulkan-software compact` in a
fresh process for each combination of `cpu` or `vulkan-software` and
`original` or `compact`. The example builds bytecode directly. It adds 0.125
256 times per element and checks all 50,003 FP64 outputs exactly. Preparation
includes validation and, when selected, register allocation (259 to 4).
This measurement precedes splitting the register bank into smaller windows.

| Backend and allocator | Prepare ms | Construct ms | Upload ms | First ms | Next three total ms | Download ms | Peak tracked bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rust CPU original | 0.019 | 0.267 | 2.051 | 462.768 | 971.062 | 0.024 | 106,606,412 |
| Rust CPU compact | 0.087 | 2.206 | 3.314 | 196.963 | 503.267 | 0.024 | 4,600,292 |
| Mesa Vulkan original | 0.030 | 294.871 | 114.870 | 1766.381 | 1136.599 | 1.287 | 106,610,652 |
| Mesa Vulkan compact | 0.809 | 334.098 | 45.478 | 361.482 | 625.741 | 1.713 | 4,604,532 |

Both three-call CPU batches took 3 dispatches, 1 synchronization, 3 new
allocations and 12 scratch hits with no device transfers. Each Mesa batch
took 30 dispatches, 7 synchronizations, 9 new allocations and 15 hits.
Transfers were 12,744 bytes to the device, 1,200,096 between buffers and
48 to the host. Timings include contention. The shader cache can also
affect first-call times. These measurements apply to software Vulkan.

## Captured launch and alias probe

Build the Python bridge from the fixture in an empty directory. Run with
the isolated test interpreter from the compatibility guide. The probe
checks all outputs after timing. The CPU-only launch loop isolates host
overhead. The scatter case measures exact aliases on either device.

```sh
ext="$(mktemp -d)"
WARP_CHECKED=1 WARP_ORDERED=0 cargo run --locked -p warp-import -- build native/tests/fixtures/replay.py "$ext" vulkan
for target in cpu vulkan-software
do
  GPU_EXECUTION_DEVICE="$target" PYTHONPATH="$ext" "$WARP_TEST_PYTHON" -B native/tests/fixtures/replay.py "$target"
done
```

## Hardware acceptance

Run from a trusted Linux checkout with Bash, jq, git, Rust and the vendor
driver. Set `WARP_RESULTS` to the parent of a new private results directory.
Each invocation records the selection, adapter limits, toolchain, revision,
per-phase measurements and the native test log.

```sh
WARP_RESULTS="$HOME/gpu-results" bash native/tests/accept-vulkan.sh vulkan:0
# Optional, after configuring the interpreters and checkouts in warp_compatibility.md
bash native/tests/accept-vulkan.sh vulkan:0 --calibrate --models
```

The optional [calibration](tuning.md) runs before the native and model
checks. Set `GPU_EXECUTION_TUNE_SECONDS` to budget the initial search.
The model suite checks that converted solves load the same compatible
profile. `solve-times.json` includes raw elapsed, aggregate process CPU,
runnable delay, estimated loss and adjusted time in seconds. A workflow
interval includes original test setup. Solve intervals cover individual
synchronized calls. Dense and sparse Hancock runs have distinct entries.

Choose the selector shown by `dw --list-vulkan` for each NVIDIA, AMD or
Intel adapter. Physical selection rejects CPU, virtual and unknown devices.
Use `vulkan-software` for software-only correctness tests. FP32 runs first.
Full acceptance requires both advertised FP64 and an arithmetic readback.
The resident cases use 100,003 and 1,000,003 elements in FP32, mixed and
FP64. `--large` adds 20 million where one storage binding fits. Allow
sufficient host and device memory for all arrays and driver overhead.
Binding limits alone do not ensure the allocations fit. `--debug` is for
diagnosis. Use the release default for performance.

`--calibrate` includes a `kernel-times.tsv` table from the CLI benchmark.
Each row measures one synchronized batch, with the repeat count listed.
Transfer and allocation counts are differences within that batch. The
peak values are high-water marks. Throughput uses observed wall time.
Setup and uploads, first dispatch, final readback and validation are
timed separately. The CPU rows here are the portable Rust reference.

`--models` executes trusted original model and test code. Set absolute paths
for `DARCYWARP_ROOT`, `RICHARDSWARP_ROOT`, `FLOODWARP_ROOT`, `SHANZ_ROOT`,
`WARP_REFERENCE_PYTHON` and `WARP_TEST_PYTHON`. This adds original application
comparisons, including RichardsWarp direct steady, backward Euler and
BDF2 columns, root-zone withdrawals and a 400 × 250 DarcyWarp confined
solve (1,000 × 1,000 with `--large` in addition).
The latter uses the original MF6 truth geometry, 100 m cells, T = 50 m²/d,
recharge 0.00025 m/d, zero initial heads and a device diagonal preconditioner.
The head limit for these scale cases is a maximum absolute 1e-7 m.
Results retain the stricter allclose diagnostic. Residual histories still
require rtol 1e-12 and atol 1e-10, with exact iteration counts. Timings
include a synchronized solve separately from construction and assembly.
Initial pipeline preparation can still fall inside the first solver call.
Linux process peak RSS is in KiB. Engine peak bytes exclude driver overhead.
With `--models`, add `--canterbury` to run the original sea-precedence
stage-two inputs, or `--large` for million-cell PCG. These strict controls
can return nonzero even when heads agree. The former has two outstanding
near-cancelling water-budget differences. The latter exceeds the
residual-history limit. Both preserve JSON evidence for failed comparisons.
The SHANZ suite also runs the published `examples/native_fv1/exchange.json`
through the original `native_run.run` entry point. Its device validator
only accepts CPU and CUDA, so the native exchange workflow compares
Warp CPU and converted CPU. It verifies the packed solver, the two-storage
analytical solution, interval and step histories, independent water balance
and exact checkpoint continuation after five intervals in a fresh process.
The four reports in `native-exchange/` include setup, audits and file I/O.
Use `SHANZ_EXCHANGE_CONFIG` for a separate copy of the original JSON when
testing a sparse checkout. Other coupled controls exercise Vulkan.
Cold SHANZ pipelines may consume the original time budget. The suite uses
a separate warm-up model and records any deadline failure there.

`matched-methods.csv` shows Warp CPU, Rust CPU and the selected Vulkan
adapter side by side. It separates cases by interval, layout, layers,
run, subcase and reported settings. Each method has its own validation
flag, iteration count, elapsed time, contention estimate, CPU service
and estimated loss. Missing values stay blank. Conflicting scopes and
duplicate observations for a method stop the report. To regenerate
the table from one acceptance run, use
`jq -r -f native/tests/matched-methods.jq "$run/solve-times.json"`.

`solve-times.tsv` and `solve-times.json` list each measured interval.
An interval marked workflow includes the surrounding test work and can
include model construction, readbacks and checks. An interval marked
solve covers the numerical call through synchronization. First use may
include compilation. The 35 additional routing controls have separate
rows. The deliberate FGMRES versus PCG comparison reuses measurements
and is excluded from this table.

The TSV includes optional setup, compilation, capture, end-to-end and
memory columns. Layout setup appears only on the first timed call for
each layout. Model-reported compilation and graph capture may overlap
the solver call. Avoid summing the columns. A blank means unavailable.
Columns prefixed with `reported_` preserve each test's counter scope.
The groundwater scale controls, steady columns and adaptive restarts
take differences around individual solves. Other tests can include
model construction or earlier work in the session. A peak is an absolute
high-water mark. The exporter leaves it blank for a difference of peaks.
To inspect a fresh table from retained model JSON, run

```sh
"$WARP_TEST_PYTHON" -B native/tests/host_timing.py "$run/models" |
    jq -r -f native/tests/solve-times.jq
```

### Isolate floating-point summation order

For the groundwater scale cases, reuse the unmodified Warp CPU arrays
from a trusted `--models` run, including optional `--large` and
`--canterbury` inputs where present.

```sh
bash native/tests/cpu-reference-sums.sh "$run/models"
```

The script checks the DarcyWarp revision and builds a separate CPU
module. It writes a new result directory next to `models`. Each worker
materializes its contribution to a mapped FP32 or FP64 sum. The CPU
adds those contributions in increasing logical index order, starting
with the existing accumulator. This avoids the fused first pass and
the 32-way tree, at the cost of full-size temporary arrays. It cannot
reconstruct multiple additions already combined within one worker.
Grouped writes, tile reductions and checked operations retain their
own semantics. This is a numerical control. Its traces are rejected
by the production evidence command.

### Matching dispatch evidence to inventory

After `--models`, pass the reported run's `models` directory to the
following command. Keep the same checkouts, compiler and clean engine
revision. The optional second argument can point to a directory of
prebuilt, fresh schema 3 inventories named for each package.

```sh
bash native/tests/model-evidence.sh "$run/models"
```

The script builds CPU and type-checks Vulkan by default. Each result
directory contains per-definition JSON with target and specialization,
a list of included and excluded reports and a TSV summary. The shader
column counts definitions with a completed Vulkan dispatch. Multiple
checked programs can use one interpreter shader. Dispatched includes
CPU-only results. Isolated counts individually verified definitions.
Sequence and model count participating definitions at those scopes.
These counts overlap. Failed comparisons remain in the totals and
preclude success at the same scope. Deliberate cross-solver controls,
host-only runs and generated fixtures are listed separately.

`devices.tsv` splits the same evidence by adapter with exact engine
and package revisions. The last two counts refer to distinct scenarios
at model scope. `devices.jsonl` lists those scenarios. A successful
scenario can cover only part of an application. Definitions shared by
several models or devices must be counted once when reporting a union.

### CPU availability during a timed interval

Linux scale comparisons and Vulkan-enabled Rust benchmarks (including
their CPU reference) record process service with a process clock. This
includes worker CPU time even if a thread exits before synchronization.
The resident example emits `first_timing` and `steady_timing` for its two
batches. Reports preserve elapsed time,
per-thread CPU service and runnable delay from `/proc`, the VM-wide steal
fraction, and cgroup throttling when available. Process CPU seconds can
exceed elapsed seconds on a multi-threaded host. For CPU and software
Vulkan the estimate weights overlapping delays by the fraction of runnable
time spent waiting. On that same exposure it applies the observed guest
availability, floored at mean CPU service per observed thread. Aggregate
quota throttling can overlap these delays and is reported separately.
This is an estimate because worker activity can overlap and guest-wide
steal cannot be assigned to individual threads. Short windows with no
tick sample keep the raw timing. Physical GPU time stays unadjusted.

### Hancock channel

The ignored FloodWarp `adaptive_restart` test also runs the upstream
`validation.hancock_channel.channel` reservoir and dry floodplain on
Warp CPU and the converted devices. The default is a 128 by 80 dense
grid with 10 m cells, FP64 Manning power and three simulated seconds.
Set `WARP_HANCOCK_GRID=400x250` for 100,000 cells or `1250x800` for
one million. Use a fresh results
directory per run. Model construction, warm-up and in-place restoration
are outside the synchronized solve clock. The original launch schedule
and adaptive rejections, final fields and water budget are checked.

The channel uses dense scheduling by default. `WARP_HANCOCK_LAYOUT`
also accepts `sparse`, `dynamic`, `tiles` and `hybrid`. Each has a distinct
Warp CPU reference. The report includes the scheduler's actual work list
and any dense fallback after each interval. Dynamic acceptance requires a
face scheduling launch. Tile and hybrid schedules need additional typed
kernel overloads on the converted backend. An unsupported launch fails.
No local time stepping or graph capture is enabled here.

Set `WARP_HANCOCK_STORMS=1` for the upstream seven reporting intervals
covering 480 simulated seconds. First run the dense reference in the
same results directory. The other original schedules must reproduce
its state fingerprints at every interval. The harness checks integrated
rainfall and the upstream volume and boundary gates. For example, with
the checkout and its `src` on `PYTHONPATH`, from a fresh output directory

```sh
export WARP_HANCOCK_GRID=400x250 WARP_HANCOCK_STORMS=1
for mode in dense tiles hybrid; do
    WARP_HANCOCK_LAYOUT=$mode "$WARP_REFERENCE_PYTHON" -B \
        "$ENGINE/native/tests/hancock_channel.py" cpu reference
done
```

Set `WARP_HANCOCK_PROFILE=1` for a separate diagnostic replay after
validation. The `synchronized_launches` section groups call counts, wall
and process CPU nanoseconds, and available device counters by kernel.
Its extra waits affect scheduling. Sum `runs[].solve_timing.wall_s` for
whole-solver comparisons. `WARP_HANCOCK_MANNING=fp32_power` exercises
the upstream mixed mode with the same strict field comparisons.

The channel appears in `matched-methods.csv` with the grid and precision.
`solve-times.json` includes rejected CFL trials alongside accepted steps.
The TSV separates construction and upload, warm-up and state restoration,
and synchronized solution time. Warm-up compilation is already included in
the warm-up interval. End-to-end time runs from channel construction through
the measured solve and excludes output comparison and diagnostic replay.

### Per-kernel execution costs

Use `wp.start_kernel_trace(device, timing=True)` on the compatibility
bridge for a separate diagnostic replay after restoring the initial
state. Call `wp.stop_kernel_trace()` in a finally block. Each row reports
the number of launches, launches with one logical worker, and the sum
of synchronized execution times in `synchronized_wall_s`. Timing begins
after host argument validation. Waiting after each call changes submission
overlap. Use an independent solve with a final fence for comparisons.
The ordinary trace leaves timing disabled.

`execution_path` distinguishes `compiled_cpu` and `compiled_device`
from specialized paths such as `compiled_cpu_sparse` and
`compiled_device_queue`. The `checked_cpu_blocks` path may invoke the
evaluator for individual instructions or resume. Interpreter paths
include `checked_cpu_interpreter`, `checked_device_interpreter` and
`checked_device_queue_interpreter`. Check `ordered` separately from
the count of launches with a single logical worker. Device results require the adapter and
software flags alongside these timings.

### Full packed RichardsWarp controls

From the engine checkout, set `RICHARDSWARP_ROOT` to a trusted dev checkout,
`WARP_REFERENCE_PYTHON` to its Warp CPU interpreter and `WARP_TEST_PYTHON`
to a separate Python with the model's host dependencies. Use absolute paths.
The runner uses Cargo, Bash and jq. It imports the model in both processes.
Set `WARP_RESULTS` to a results parent directory. Each run creates a new
private directory.

```sh
native/tests/richards-packed.sh cpu flat slope seasonal pumping million
WARP_PROFILE=1 native/tests/richards-packed.sh cpu slope
native/tests/richards-packed.sh vulkan:0 flat
```

Omitting case names runs all four 103,680-cell cases. The million case
uses 1,024,000 cells. The reference is upstream's default packed study
with its original physical criteria. Compare source contents and revision,
the selected coarse operator, hierarchy, smoother, endpoint mobility,
accepted and rejected steps, BDF2 use, storage, exterior volume, heads,
water table and boundary flux. Inspect `matched_iterations` before using
a time as a matched comparison. A nonzero exit or failed result is not
qualification. All five cases have run on CPU. The flat and sloping
103,680-cell steady cases have also passed on software Vulkan.
Physical Vulkan is still a validation target.

The build log separates source translation from the release build.
Each case records construction, synchronised solve intervals, per-step
work and transfer counters, peak numerical bytes and host contention.
Host runs are pinned to one available logical CPU. Warp compiler events
are recorded by the upstream runner. The optional profiling mode waits
after every converted kernel and changes overlap. Keep it separate from
throughput runs. The first device run may include pipeline preparation.
Set `WARP_RICHARDS_WARMUP=1` to validate a disposable complete solve,
release its model, then reconstruct from the original state on the same
device. The hardware production runner requests this by default. The
`warmup` record carries cold construction and solve timings, including
first pipeline use. The main intervals cover the newly constructed solve.
`full_run_s` includes both runs and validation. Use the counter snapshots
around each phase to separate device costs. Peak memory is cumulative.

### Production Hancock controls

Use separate Warp and converted hosts, an unmodified FloodWarp checkout
and a private results directory. The regime runner includes the upstream
dense and tile schedules plus public default, global and local gravity
controls. It requests FP64 and checks the resolved state, Manning power,
predictor and face precisions at runtime. To exercise the original factory
default separately set `WARP_HANCOCK_MANNING=upstream`. The recorded
revision selects `fp32_power` there. Each precision has distinct files.

```sh
native/tests/hancock-regimes.sh cpu localized channel rain floodplain pulse
WARP_HANCOCK_MANNING=upstream native/tests/hancock-regimes.sh cpu pulse
native/tests/hancock-leaf.sh cpu base/explicit crest/packed crest/diagonal switch/auto
native/tests/hancock-leaf.sh cpu minor/subcycled
```

Both scripts read `FLOODWARP_ROOT`, `WARP_REFERENCE_PYTHON`,
`WARP_TEST_PYTHON` and optionally `WARP_RESULTS`. Use `vulkan:N` or
`vulkan-software` in place of `cpu` for converted device validation.
Set `WARP_HANCOCK_PROFILE=1` for synchronized kernel timings. The
quadtree driver needs the upstream benchmarks and six-week flood files,
including grid.npz. If the checkout is sparse, set
`FLOODWARP_BENCHMARK_ROOT` to a matching complete source tree.
A new directory holds spin-up, checkpoints, compilation and period
timings. The 900 s crest starts from one shared Warp snapshot. The
3,600 s switching control verifies the cumulative hydrograph and
rainfall at all eight endpoints. Checkpoints and pressure work are
always compared against Warp running the same method. Failed controls
retain diagnostics and exit nonzero. Physical GPU validation is pending.

### Device work queues

`GPU_EXECUTION_QUEUE_WIDTH=256` opts into queue expansion. Omit the
variable or use 1 for the original launch. Valid numeric widths are
1–4096. Use `auto` to request both width and workgroup size from a
[validated capacity profile](tuning.md).
It applies to a verified final unit-stride loop with one worker or a
small set of directions. The compiler rejects loop-carried register
dependencies, order-sensitive sums, early exits and observable uses of
the original stride or worker ID. Runtime ownership and bounds checks
still apply. Conflicting workers discard their staged output and retry
the original schedule on the same device. The trace reports
`queue_workers` only after a successful expanded launch. Look for
`checked_device_queue_interpreter` or `compiled_device_queue`.
Both are awaiting physical adapter validation.

### Personal DarcyWarp V-FCG

Use the **pdurney93/DarcyWarp dev** checkout for the performance control.
Leave DARCYWARP_ROOT pointed at Lincoln-Environmental for import tests.
Set WARP_REFERENCE_PYTHON and WARP_TEST_PYTHON to absolute Python 3.11+
paths with the upstream benchmark dependencies. Only the reference
environment needs Warp. DW_BENCHMARK_PYTHONPATH can supply additional
directories for those dependencies.

```sh
export DARCYWARP_PERSONAL_ROOT=/path/to/personal/DarcyWarp
GPU_EXECUTION_CPU_THREADS=3 native/tests/personal-vfcg.sh vulkan:0
```

The default side is 1000 (WARP_VFCG_SIZE). Both native CLIs use four
workers (WARP_VFCG_THREADS). The original Warp CPU and converted CPU
drivers use the same seed-42 case, upstream stopping options and a
separate 200² warm-up. WARP_PROFILE=1 adds synchronized converted
kernel timings. The optional accelerator run uses the workspace native
solver with device systems and CPU orchestration. Use cpu to omit it.

Compare stats.solve_s, independent budget checks, iterations and final
heads. Whole-process native CPU and sampled thread wait include setup
and I/O. API solve_timing covers the solve call. Concurrent thread waits
overlap and cannot be subtracted from solver wall time. A new results
directory records both revisions, the input digest and build logs.

Set `GPU_EXECUTION_QUEUE_SHADER=1` with an expanded width to request
direct CubeCL compilation of small single-loop queues. Rust callers can
use `Program::with_queue(width, true)` to override the environment for
one program. The trace distinguishes a committed `compiled_device_queue`
from the interpreted expanded path. Only verified ungrouped programs
with up to 48 registers, 640 operations and 32 block boundaries are
eligible. `GPU_EXECUTION_QUEUE_SHADER=large` or
`Program::with_queue_shader(width, QueueShader::Large)` includes up to
4,096 operations and 768 boundaries. A large shader can cost more to
compile than a short run. Measure warm-up separately.

The direct path checks bounds, integer conversions, ownership and
completion. FP64 minima and maxima can use 32 keys in one binding.
Each worker stores only its own extrema and validity mask. A final
dispatch folds the live keys into the staged result. A zero or
nonfinite contribution, larger key, progress limit or conflicting
owner discards the trial and runs the original schedule before
publication. Summation retains the original packet order. Software Vulkan testing does not
establish the best settings for a physical device.

Set `GPU_EXECUTION_STRUCTURED_SHADER=1` to compile small, nested
non-queue gather loops directly on the accelerator. A Rust
`Program::with_structured_shader(true)` or `false` overrides this
setting. Borrowed programs default to the checked schedule. The
compact budget accepts verified loops of up to 320 instructions
with up to 48 registers, four natural loops and 40 block boundaries.
Aliases, packet reductions and grid-stride loops
keep their existing routes. A successful trial records
`compiled_device_structured`. If a worker exceeds its instruction
budget, or a check fails, the engine discards staged
changes and retries the checked schedule on the same device.
Traces retain `retry_from` and `retry_reason` for discarded attempts.
Device errors propagate. Compare complete warmed solves with the
option off and on before choosing a setting for physical hardware.

With the variable unset, portable owned programs automatically consider
short kernels at 256 workers, chunked loops at any launch size and
eligible loop-free grid kernels at 65,536 workers. Chunked loops have
an eight-quantum budget. For eligible sums over unit-stride ranges of
up to 256 cells, a workgroup computes independent terms in parallel
and adds them in the original order. This schedule applies to 32
through 65,535 chunks. Simple read-only loops with one block of up
to eight instructions switch back to one thread per chunk at 1,024
chunks. Set `GPU_EXECUTION_STRUCTURED_SHADER=0` for
the interpreter baseline. Compare cold and warm timings separately.

With `GPU_EXECUTION_STRUCTURED_SHADER=auto`, only a winning compact
`structured_gather` profile can request this route. Explicit `large`
or `Program::with_structured_shader_budget(ShaderBudget::Large)` also
allows programs up to 2,560 instructions, 96 registers, eight loops
and 320 boundaries, including acyclic programs. Dynamic vector
loads and replacements check each selector before indexing. Acyclic
shaders and those above the compact limits use an eight-quantum
execution budget. Compile time can dominate short runs.
Integer masks, shifts and reservation counters use the same checked
arithmetic and staged storage as the compact path.

### Production hardware qualification

From the engine checkout, set the absolute paths described above for
the two interpreters, DARCYWARP_PERSONAL_ROOT, RICHARDSWARP_ROOT and
FLOODWARP_ROOT. Use a complete FloodWarp benchmark tree. Then run

```sh
native/tests/accept-vulkan.sh vulkan:0 --calibrate --production
```

This first verifies the adapter and native tests. Combining release
calibration with production requests automatic work-list widths and
compact gather selection unless overridden. Check `profile.json` for
the queue and structured gather families. Missing entries
preserve the original schedule. The suite then runs the
personal V-FCG control, four packed RichardsWarp controls, FP64
Hancock regimes and all five channel schedules on 400×250 and
1250×800 grids, followed by quadtree base, minor flood, crest with
both preconditioners and automatic switching. Production drivers use
release builds. Add `--large` for the million-cell RichardsWarp
slope and the additional native memory tests. `--models` retains
the separate Lincoln-Environmental conversion corpus.

For channels alone run `native/tests/hancock-regimes.sh cpu channels`.
The default channel interval is the three-second upstream release.
Set WARP_HANCOCK_STORMS=1 for the 480-second sequence. For raster and
connected regimes, production runs first warm a disposable model for
one simulated second (WARP_HANCOCK_WARMUP). Standalone runs default
to zero. Measured runs always rebuild from upstream inputs and use the
full original duration. Inspect new_routes_after_warmup for additional
cold paths and warmup for separate measurements. Kernel routes do not
uniquely identify every driver compilation. Compare like-for-like
profiles and retain failed controls when interpreting these results.

### Public Orton Bradley storm

Use an extracted [v0.1.0 release](https://github.com/Lincoln-Environmental/floodwarp/releases/tag/v0.1.0)
verified against its published SHA256SUMS. Retain the accompanying
data licence and notices. The reference interpreter needs FloodWarp's
raster extra. Both interpreters use the upstream validation and examples
packages from the dev checkout. No model data are distributed here.

```sh
export WARP_ORTON_DIRECTORY=/path/to/orton_bradley_v0.1.0
native/tests/hancock-regimes.sh cpu orton
```

This also joins --production when WARP_ORTON_DIRECTORY is set. The
public release loader checks the forcing and rebuilds the dry 5 m
state. The original geometry and forcing checks prepare the 10 m
qualification domain. The upstream Hancock method uses FP64 fields,
faces and predictor with FP32 Manning depth power. WARP_ORTON_LAYOUT
defaults to dense. Separate runs may select sparse or tiles.

The default measures **the opening 600 seconds only**. The 48-hour
storm is followed by recession through 72 hours. Set WARP_ORTON_SECONDS
to 259200 for that complete run. Set WARP_ORTON_START to measure a
later window, for example 87300 with a 600-second duration. Both
parameters must be multiples of 300 seconds. Warp CPU advances from
the original start to create the common input checkpoint. Only the
converted host reloads it. For windows of at least two intervals the
converted host also saves and reloads its own state after the first
300 seconds. Compare the uninterrupted original against the resumed
trajectory. Timings separate preparation, warm-up, setup, prior
advancement, checkpoint loading, restart and each solve interval.

Reproduce the first wet restart control on the original 10 m domain with

```sh
WARP_ORTON_START=43500 WARP_ORTON_SECONDS=600 native/tests/hancock-regimes.sh cpu orton
```

The original host must advance through 43,500 s before this window.
It includes wetting and rejected CFL trials. Boundary outflow is still
zero at its end. Use a later window to test the outlet response.

### CPU partial dot products

`compiled_cpu_striped_dots` identifies a compiled FP64 projection
with contiguous reads. Each output accumulates its original strided
sequence. The compiler checks the exact loop, index expressions, types
and store. The original loop handles legal unequal launch widths and
strides. Both backends validate the last live input, output padding and
signed cursor increment before dispatch. Rust callers can also use
`gpu_execution::reduction::try_striped_dots` on host slices. A false
return leaves the destination untouched.
