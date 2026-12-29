# Checked Vulkan graph execution

See the [per-kernel expansion measurements](vulkan-execution-expansion.md)
for later compiler and checked execution results.

## Same-card protocol

All hardware results here use one GeForce GTX 1050 (4 GiB, PCI
0000:01:00.0) on the i7-8750H host, driver 580.196.07. Native Warp
1.17.0 uses its CUDA backend with backward generation disabled. Vulkan
runs the standalone portable wheel in GPU-only mode with CUDA hidden.
The comparison process requires a matching host fingerprint and PCI
address. No clock lock or driver change was used.

DarcyWarp revision `10ce6aef` was also the head of `dev` when checked.
The production-depth comparison therefore uses the same source revision.
All cases use the same masked, three-layer FP64 system, seed 561, packed
FGMRES, restart 24, final relative tolerance 1e-11 and independent
acceptance. The requested K-cycle controls produce the saturated Galerkin
V-cycle with red/black smoothing on this problem. The native layouts
differ. CUDA selects direction-major storage and Vulkan selects cell-major
storage. A level cap is passed explicitly whether graphs are on or off.

| Cells | Cap | Actual free rows by level | Iterations | Reports on / off |
|---:|---:|---|---:|---:|
| 459 | 5 | 402, 80 | 31 | 6 / 43 |
| 6,435 | 5 | 6,234, 1,088, 144, 40 | 42 | 6 / 54 |
| 99,459 | 5 | 98,682, 16,640, 2,112, 544, 144 | 83 | 7 / 97 |
| 99,459 | 9 | 98,682, 16,640, 2,112, 544, 144, 40 | 64 | 7 / 78 |

`benchmark_darcy.py` alternates isolated workers. Each round checks the
true residual against its target for every linear solve, the model's
independent verdict, the complete iteration/restart path, hierarchy,
graph activity and every active head against the saved native CPU
solution (absolute tolerance 1e-8). CPU data are an accuracy oracle only.
Round zero is kept in the raw data and excluded from the warm medians.
Fresh samples rebuild the model and capture anew. Persistent samples
restore the original head in place and require workspace reuse. Graph
activity counts come from observing capture and launch calls separately
from the solver reports. Bridge predicate reads are additional transfers.

### Initial graph implementation

These are synchronized model.solve medians in milliseconds for the
first working graph bridge (`bbd20d2`). They include solver setup and
independent acceptance. Construction, teardown and the external head
comparison are outside the timer. Two reversed warm rounds per case give
screening estimates. The earlier [direct replay benchmark](vulkan-solver-performance.md)
used fresh models and disabled graphs.

| Cells | Cap | Model | CUDA off | CUDA on | Vulkan off | Vulkan on |
|---:|---:|---|---:|---:|---:|---:|
| 459 | 5 | Fresh | 87.07 | 141.11 | 83.41 | 119.55 |
| 6,435 | 5 | Fresh | 204.21 | 151.45 | 158.25 | 196.26 |
| 99,459 | 5 | Fresh | 748.13 | 555.56 | 946.18 | 1027.26 |
| 99,459 | 9 | Fresh | 505.61 | 531.64 | 876.05 | 925.16 |
| 459 | 5 | Persistent | 72.54 | 28.20 | 84.10 | 102.26 |
| 6,435 | 5 | Persistent | 175.78 | 37.84 | 117.98 | 160.33 |
| 99,459 | 5 | Persistent | 665.83 | 419.62 | 828.18 | 928.24 |
| 99,459 | 9 | Persistent | 422.54 | 381.58 | 736.40 | 759.77 |

The initial Vulkan implementation read 156, 156 and 182 predicates on
the three grids. Each warm graph solve reused its capture. The maximum
active-head error was 1.78e-15 at cap five and 4.80e-13 at cap nine
against the same cap-five oracle. A separate restart-three test on 459
cells exercised a second block in every one of six linear solves.

An Nsight Systems trace of a persistent five-level large solve measured
859.12 ms wall time, 536.03 ms GPU workload union, 300.92 ms of gaps
before subsequent submissions, 1,333 queue submissions and 3,587 command
buffers begun. Four gaps over 1 ms accounted for 140.91 ms. Of 491.67 ms
in semaphore waits, 456.13 ms overlapped GPU work. The remaining gaps
include model execution and independent verification. These are
diagnostic timings and overlap the phase measurements.

[Initial sample data](../../platform/results/graph-gtx1050/initial.csv)
includes every linear residual and target in order, with space-separated
vectors for iterations, restart counts and unknowns. `solve_s` is
synchronized model.solve time. The `numerical_solution_seconds` column
comes from DarcyWarp. Phase measurements can overlap. The model
constructor or reset is `setup_s`. `wall_s` spans setup through solve and
fresh-model context exit. Peak memory is a process high-water mark, using
CUDA pool usage or Vulkan logical buffer bytes, excluding driver memory.
These different accounting methods do not support a VRAM savings claim.

To reproduce from the repository root, set `dw` to the read-only checkout,
`ref` to native Warp's Python and `py` to the standalone wheel's Python.
Use a new output directory per grid. The example uses five levels.
Pass `--levels 9` to the comparison to test the production cap separately.

```sh
work=$(mktemp -d)
"$ref" -B platform/model_workflows.py dw "$dw" "$work/cpu" \
  --reference --device cpu --grid 129 257 --levels 5 --no-cuda-graph
"$py" -B platform/benchmark_darcy.py "$dw" --reference-python "$ref" \
  --grid 129 257 --levels 5 --heads "$work/cpu/dw/heads.npy" \
  --repeat 2 --output "$work/comparison.json"
```

## Reusable dispatch sequences

The current default (`GPU_EXECUTION_SEQUENCES=auto`) records runs of at least
six compatible generated kernels. On the first actual execution, a run
collects only direct dispatches certified by the checked access proof.
It re-encodes their descriptors into a CubeCL wgpu graph without applying
the operations twice. The graph retains the exact device handles,
including immutable parameter images. Replays check session, allocation
identity and index versions. A failed guard returns to checked execution.
A failed backend submission propagates its error. No user code is invoked
inside CubeCL capture. The Rust plan still visits non-recordable operations
and control flow. wgpu reuses resolved bindings and pipelines but records
commands on each submission.

The [sequence screen](../../platform/results/graph-gtx1050/sequences.csv)
used the first working wheel as `--vulkan-baseline` and selected
`--modes cuda-on vulkan-base-on vulkan-seq-on vulkan-plain-on`. Base is
the initial graph bridge. Plain includes the new bounded conditional
proof, scalar shader selection and skipping identical inactive predicates.
Seq enables wgpu recording on top of plain.

| Persistent, ms | CUDA | Base | Plain | Seq | Seq dispatches reused | Base → Seq host copies |
|---|---:|---:|---:|---:|---:|---:|
| 459 cells | 26.53 | 125.29 | 88.24 | 79.67 | 1,035 | 368 → 230 |
| 99,459 cells | 519.25 | 1232.51 | 956.25 | 1072.57 | 4,774 | 554 → 393 |

There were no warm invalidations or recaptures. The large case's
independent acceptance took 169 and 514 ms with sequences. The numerical
solution phase took 707 and 709 ms, versus 624 and 878 ms with plain
replay. This early version kept recordings opt-in. Later revisions below
reduce recaptures and distinguish single branches from iterative loops.
Use `--profile` to measure individual portable host launches separately.
The profiler leaves fusion and indirect paths enabled. A kernel's host
time can include a wait for earlier dispatches. Recorded sequences count
as a group in the graph counters, outside individual launch timings.

## FloodWarp and RichardsWarp

FloodWarp revision `702f1b1e` uses 32 logical lanes for CUDA partials
and a single logical worker per chunk on Vulkan. The Vulkan path below
uses the original arithmetic order. A 128-thread workgroup can evaluate
two rounds of independent terms and fold them in order on one lane.
The direct path requires verified bounds, per-term independence, stable
branch decisions and a successful checked dispatch. A 257-term chunk
takes the existing checked retry. A separate proof recognizes the lane
guard in a contiguous final sum after the compiler folds integer constants.

These synchronized pressure solve medians use one warm-up and two timed
samples per backend, CUDA followed by Vulkan, standing wave, one step,
diagonal preconditioning. The [new baseline](../../platform/results/graph-gtx1050/flood-initial.json)
includes direct replay from `15ee4e4` plus the initial staging changes.
[Ordered replay](../../platform/results/graph-gtx1050/flood-ordered.json)
also includes the conditional proof and final-sum fix. The comparison
spans separate screens. Treat the magnitude as preliminary.

| Cells | Iterations | Initial CUDA ms | Initial Vulkan ms | Later CUDA ms | Ordered Vulkan ms |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 16 | 5.13 | 74.96 | 5.78 | 33.33 |
| 1,000,000 | 9 | 30.43 | 245.74 | 33.20 | 138.14 |
| 5,000,000 | 5 | 110.97 | 768.29 | 105.12 | 511.89 |

Every depth field matched CUDA exactly. The true residual ratios differ
slightly in their low digits, with the largest ratio below 0.91. The
analytical and mass error limits remain 3e-10 and 2e-14. On the earlier
`0023b9c` build, `--steps 2 --roughness 0.035` took 34 iterations on
100,000 cells and passed the same checks. The first step starts from
rest. The second exercises friction with nonzero flow.

The implicit fixture requires fully wet cells. The separate explicit
Hancock test uses the repository's perennial channel with dry banks,
boundary stage, infiltration, initial momentum and Manning coefficients
0.035 and 0.06. Over two seconds the 128 × 256 dense solver accepted
three steps and rejected one CFL trial. At `0023b9c` the warm native
CUDA graph took 1.93 ms and the Vulkan model loop took 111.63 ms.
FloodWarp selects the graph loop only on devices reporting CUDA.
Identical restarts reproduced the depth and both momentum arrays within
each runtime. Maximum cross-backend error was 9.66e-11. Both passed the
model's mass budget. The snapshots use a new output path per backend.

```sh
"$ref" -B platform/benchmark_hancock.py "$fw" --reference --duration 2 \
  --output "$work/hancock-cuda.json"
"$py" -B platform/benchmark_hancock.py "$fw" --duration 2 \
  --cuda-target "$work/hancock-cuda.json" --output "$work/hancock-vulkan.json"
```

RichardsWarp `c33641ce` passed the BDF2 transient fixture on physical
Vulkan after a forced failure following an internal acceptance.
The [workflow](../../platform/results/graph-gtx1050/richards.json)
checks temporal rollback and exact replay. It recorded 561 launches
in the separate diagnostic pass. Reproduce with
`platform/model_workflows.py rw "$rw" "$work" --device vulkan:0 --repeat 1`.

### Device-controlled pressure iteration

With `GPU_EXECUTION_SEQUENCES=on` the bridge can record a complete
verified body with scalar i32 writes, ordered reductions and dense FP64
prefixes. The latter bind the exact length at the allocation start. A
different view of the same root in the recording, a changed index proof,
an escaped host mirror or an unsupported operation disqualifies this path.
The first ordinary execution validates commands. A device shader snapshots
the predicate before each iteration and computes zero-sized grids when
inactive. One scalar read checks completion per bounded batch. The graph
can submit inactive grids, so indirect submissions are counted separately
from confirmed launches. Cancellation is checked at the batch boundary.
`GPU_EXECUTION_INDIRECT=off` retains static replay and host decisions.

Run the comparison with the portable Python, adding `--roughness 0.035
--steps 2` for the drag case. No changes to the model are needed.

```sh
GPU_EXECUTION_SEQUENCES=on python -B platform/benchmark_basin.py /path/to/FloodWarp \
    --device vulkan:0 --reference-python /path/to/native-warp/bin/python \
    --shape 250 400 --repeat 4 --output paired.json
```

[Paired raw data](../../platform/results/graph-gtx1050/pressure-batches.json)
include the first solve, alternating warm order and measured counter deltas.
The solver timer includes the synchronized pressure graph, excluding the
restart, readback and external acceptance. All depth differences from the
same-card CUDA field were zero. Values in ms are medians. CUDA is from
the indirect comparison. Static and plain Vulkan have their own matched
controls in the raw data. The first two indirect runs have four warm
samples each. Other comparisons have two. These are short screens.

| Grid | Iterations | CUDA | Plain VK | Static VK | Indirect VK | Host predicate reads, static / indirect |
|---|---:|---:|---:|---:|---:|---:|
| 250 × 400 | 16 | 5.80 | 26.36 | 23.57 | 24.53 | 17 / 2 |
| 1000 × 1000 | 9 | 28.75 | 141.17 | 126.29 | 120.20 | 10 / 2 |
| 2000 × 2500 | 5 | 115.74 | — | — | 497.49 | — / 1 |
| 250 × 400, rough, two steps | 34 | 11.41 | — | — | 56.53 | — / 5 |

On 1M cells, prefix binding reduced warm device copies from 256 MB
to 48 MB. On 100k cells the static and indirect results give no reliable
evidence for preferring indirect. At 5M cells the warm workflow still
performed 47 downloads including one host predicate check. Large checked
kernels can require many independently validated windows.

### Scalar and vector direct replay

The compiler folds known vector components inside a basic block. Replay
can bind FP64 records directly after checking the scalar extent and the
logical dimensions. For a single worker, bounded interpretation of exact
integer induction variables checks every iteration and every feasible
payload branch. The proof rejects overflow, unknown writes to i32 flags
and loops exceeding its fixed budget. A conditional floating expression
can repeat a read already proved in the dominating block only with the
same unmodified address. All results of the optional path are treated
as dynamic. The ordinary staged path remains available.

During a 24-column diagnostic on the original solver the warm rotation
count fell from 360 dispatches and 24 downloads to 24 dispatches and
zero downloads. The full small model recorded 31 rotations with zero
downloads in the ungrouped command profile. In the large case on
the release wheel, 4,857 dispatches ran through the sequence cache,
with 104 predicate reads and 296 total downloads per warm solve.
The `physical_rows` phase still took 106.69 ms on the calling thread
including waits and used 688 dispatches and 32 downloads in that profile.

[Darcy raw rows](../../platform/results/graph-gtx1050/scalar-vector.csv)
cover five levels, independent acceptance and two alternating warm rounds.
The restart-3 test is a separate single-round correctness screen. Times
are milliseconds for persistent models with graphs enabled.

| Cells | CUDA | Vulkan direct | Vulkan sequences | Numerical phase CUDA / sequences |
|---:|---:|---:|---:|---:|
| 459 | 21.10 | 62.54 | 58.31 | — |
| 99,459 | 473.42 | 732.67 | 734.97 | 259.2 / 577.8 |

The large case is inconclusive for static recordings. Independent
acceptance alone took about 207 ms on CUDA and 142 ms on Vulkan.
An earlier Nsight trace of the pressure-batch revision with sequences
enabled recorded 874.02 ms elapsed, 444.47 ms of GPU coverage and
394.51 ms before submissions. Of 404.03 ms in semaphore waits, 370.65
ms overlapped GPU execution. Fourteen gaps over 1 ms contained 268.12
ms before host submission. This timing includes model-level host work.

[Pressure raw data](../../platform/results/graph-gtx1050/pressure-vectors.json)
use the same pressure graph and the same ordered fold. All depth
differences were zero. The previous column is the indirect result from
the preceding screen. Runs across versions were separate.

| Grid | Previous VK | Vector VK | CUDA | Paired throughput |
|---|---:|---:|---:|---:|
| 250 × 400 | 24.53 | 20.23 | 5.79 | 28.6% |
| 1000 × 1000 | 120.20 | 111.09 | 30.22 | 27.2% |
| 2000 × 2500 | 497.49 | 355.53 | 114.27 | 32.2% |
| 250 × 400 rough, two steps | 56.53 | 36.88 | 12.53 | 34.1% |

### Complete conditional columns

Mixed sequences can now retain same-session FP64 fills and copies, an
isolated lane-zero 64-bit counter and the ordered scatter pair. Each
scatter owns its temporary lease and reuses the verified inverse map.
The same predicate gates the map, the fold, and all other commands.
An unaligned dense window uses a guarded transfer at each necessary
boundary, skipping the import on a proven full overwrite. Prefixes
continue to bind directly. Aliased roots disqualify the recording.
An explicit one-element i32 fill carries an exact value proof until
the next write. All other index contents use the existing version tokens.

[Alternating raw samples](../../platform/results/graph-gtx1050/mixed-commands.csv)
include a separate diagnostic run named prof7. The table uses the two
untraced warm rounds only. Both graphs and the workspace persist.
Static denotes `--modes vulkan-static-on`, which records sequences but
keeps host control. Indirect uses `vulkan-seq-on`. Plain Vulkan uses
`vulkan-plain-on` with the solver graph still enabled.

| Cells | CUDA ms | Plain ms | Static ms | Indirect ms | Predicate reads static / indirect |
|---|---:|---:|---:|---:|---:|
| 459 | 21.49 | 64.22 | 67.89 | 68.65 | 49 / 33 |
| 99,459 | 444.50 | 755.79 | 722.38 | 813.54 | 104 / 54 |

Reject enabling this indirect strategy globally. The large case still
invalidated 18 recordings per solve. The full graph uses checked host
decisions for restart and for any column without a current certificate.
The matched restart-3 control also passed. A separate
[pressure screen](../../platform/results/graph-gtx1050/pressure-mixed.json)
confirmed identical depth and a 16.94 ms warm median on 250 × 400.

In the instrumented large solve, sequence recording took 30.24 ms,
binding checks 1.76 ms and replay submission 56.26 ms. Parameter lookup
and uploads took 1.62 and 0.89 ms. Proof lookup took 2.37 ms. Checked
structured shader calls included 217.32 ms of host time including waits.
These are nested host intervals. In particular, the checked shader time
includes waiting on earlier GPU work. `--profile` enables these timers.

### Repeated inputs and isolated status flags

[Release samples](../../platform/results/graph-gtx1050/status-and-layout.csv)
cover two alternating warm rounds per case. The bridge keeps an exact
host snapshot for explicitly assigned Vulkan i32 tables up to 1 MiB.
A repeated identical assignment preserves the allocation proof. Every
other write invalidates it. On 99,459 cells this reduced invalidations
from 18 to 4 per solve. Both transposed and contiguous windows now
check root and scratch revisions before a transfer. This also preserves
immutable transposed index tables across launches.

| Cells | CUDA ms | Plain ms | Static ms | Indirect ms | Predicate reads static / indirect |
|---|---:|---:|---:|---:|---:|
| 459 | 20.46 | 67.50 | 52.98 | 53.01 | 49 / 24 |
| 99,459 | 430.26 | 755.43 | 724.21 | 737.50 | 104 / 28 |

A separate run of the same harness with
`--modes vulkan-plain-on vulkan-physical-on vulkan-transpose-on`
uses disposable, source-digest-guarded copies of the packed solver. It
tests default cell-major, contiguous [direction, cell] indexing and
[cell, direction] with a transposed backing array. The last variant
still packs changed views. The large medians were 709.80, 747.78 and
778.09 ms. Keep cell-major. Small medians were 86.17, 71.84 and
68.42 ms, with a 28 ms spread between the two baseline samples.

An isolated FP64 atomic maximum of a fixed positive integer can reduce
to an atomic marker and one conditional publication. The proof checks
the exact target, rejects aliases and other reads or writes of the
target, and checks both successors of changing conditions. This cut
the pressure commit from 18 dispatches and one download to three
dispatches and no download. The ordered dot product remains unchanged.

[Pressure samples](../../platform/results/graph-gtx1050/pressure-status.json)
had zero maximum depth difference from CUDA. The rough case slowed in
this screen. With just two warm rounds and substantial CUDA variation,
a matched within-Vulkan control is needed to attribute the difference.

| Grid | CUDA ms | Vulkan ms | Paired throughput |
|---|---:|---:|---:|
| 250 × 400 | 5.12 | 16.08 | 31.8% |
| 1000 × 1000 | 27.94 | 88.07 | 31.7% |
| 2000 × 2500 | 115.97 | 307.11 | 37.7% |
| 250 × 400 rough, two steps | 12.73 | 41.93 | 30.2% |

For diagnosis, add `--nvtx` on Linux with NVTX installed, profile
with `nsys profile --sample=none --cpuctxsw=none --trace=vulkan,nvtx
--vulkan-gpu-workload=individual --export=sqlite`, then run
`python platform/profile_vulkan.py trace.sqlite`. Use one Vulkan
worker per trace and set `NSYS_NVTX_PROFILER_REGISTER_ONLY=0`.
The report separates API intervals, GPU union, wait overlap and the
part of each idle interval before the next submission. Incomplete
queue correlations produce a diagnostic instead of a timing estimate.

### Repeated workgroups and CUDA metric controls

`GPU_EXECUTION_SEQUENCES=on GPU_EXECUTION_SWEEPS=on` allows one workgroup
to execute up to eight repeated pairs of certified map operations. The
program, parameters, sizes, inputs and destinations must match. Only
the two sets of read-only index tables may alternate. Every original
allocation and version guard still runs. A uniform storage barrier
separates every colour, including inactive lanes. The hardware regression
changes the input twice and then injects an invalid index.

[Alternating sweep trials](../../platform/results/graph-gtx1050/sweeps.csv)
reduced 9,160 dispatches to 8,081 on the large static recording. The
initial 734.43 to 681.62 ms screen did not hold up at that magnitude.
In four more balanced rounds the medians were 730.68 and 723.01 ms,
with two wins each. Keep this option experimental. Use
`--modes vulkan-static-on vulkan-sweeps-on` for the within-Vulkan
comparison. The small two-round screen went from 83.09 to 76.32 ms.

The same CSV includes a separate screen of graph-enabled CUDA with
and without the model's optional tiled metrics. Every worker verifies
the model's reported selection. The default remained the faster
median for these cases and keeps the original physical-metric path.

| Cells | Default CUDA ms | Tiled CUDA ms | Static VK with sweeps ms |
|---|---:|---:|---:|
| 459 | 23.51 | 23.54 | 50.83 |
| 6,435 | 39.04 | 40.67 | 86.09 |
| 99,459 | 444.34 | 463.47 | 722.03 |

[Startup and Nsight records](../../platform/results/graph-gtx1050/startup-and-gaps.json)
include module translation counters, separate from model import time
which includes them. The first complete warm large Darcy trace took
750.61 ms with 429.70 ms GPU coverage and 295.25 ms before submissions.
Sixteen gaps above 1 ms included 166.37 ms before submissions. Of
388.24 ms in semaphore waits, 361.49 ms overlapped GPU work. The trace
recorded 734 submissions and 1,955 command buffers. The other warm
interval lacked complete correlations. The 5M basin trace contained
host APIs only. No GPU times have been inferred for those intervals.

## Optional persistent SPIR-V

Build the portable native wheel with
`GPU_EXECUTION_NATIVE_WHEEL=release GPU_EXECUTION_BUILD_SPIRV_CACHE=1`
or use the Rust feature `warp-compat/vulkan-cache`. Before opening the
first device, set `GPU_EXECUTION_SPIRV_CACHE` to a private, trusted
absolute directory. Leave it unset to skip this integration. Stop all
workers and use an empty directory to measure a cold cache. The default
wheel omits the persistence dependency and its build cost.

CubeCL stores compiled shader artifacts, keyed by specialized code,
layout and launch settings. The platform scopes the store by adapter
inventory, driver and limits, compiler, build and source fingerprint,
precision and execution settings. Ambiguous device identities with
different capabilities or drivers are refused. These are compiled
artifacts and should never be shared with untrusted writers. The
application still creates pipelines, prepares graphs and validates
new bindings in each process.

The [fresh-process measurements](../../platform/results/graph-gtx1050/spirv-startup.json)
use a cache-enabled release build of the sweep milestone. Each cell is
the first solve in a new worker with the same translated model. These
are single screens, including graph preparation. The first series had
variable build load. Prefer the isolated second series shown here.

| Workload | Cache off ms | Populate ms | Reopen ms | Next warm solve ms after reopen |
|---|---:|---:|---:|---:|
| Darcy 99,459, cap 5, static sequences | 5096.28 | 6313.77 | 1278.78 | 691.28 |
| Basin 250 × 400, indirect loop | 1661.73 | 1608.91 | 67.01 | 17.19 |

The extra Rust release build with persistence took 12 min 20 s on this
host with previously built dependencies available. Populating the
store can also slow a one-shot run. Reopening saved 75% and 96% of
first-solve time respectively in this screen. No warm throughput
improvement is inferred from these startup measurements.

## Automatic recordings and checked shader screens

The default records eligible runs and uses indirect dispatch for
complete, proven loops. Individual generated branches use cached
sequences with host selection. Set `GPU_EXECUTION_SEQUENCES=on` to
also try indirect grids for those branches, `off` to run individual
commands, or `GPU_EXECUTION_INDIRECT=off` to disable indirect execution.
Predicate refresh, signal checks and certification still apply. No
inactive branch may publish a result or validation failure.

In the [250 × 400 pressure screen](../../platform/results/graph-gtx1050/polling-and-roughness.json),
16 iterations with polling intervals 1, 4, 8 and 16 took 23.69, 20.98,
19.07 and 19.76 ms respectively. The loop needed 16, 4, 2 and 1 host
checks. CUDA took 5.35 ms. Use `--batches 1 4 16` with the paired basin
harness to compare alternatives with the calibrated or default interval.
The file also includes a separate two-step, roughness 0.035 comparison.
The earlier mixed-sequence build took 41.60 ms, the newer build took
36.83 ms and CUDA took 10.72 ms. All performed 34 iterations.

[Darcy screens](../../platform/results/graph-gtx1050/binding-screens.csv)
compare additional direct FP64 and signed int32 inputs with the previous
four FP64 slots. Staged writes still use the original checked journal.
On the large grid the two-round median fell from 733.16 to 679.48 ms.
A second four-round comparison gave 761.63 and 694.58 ms, with variable
host load and an outlier over 1.2 seconds. On 459 cells the extra slots
cost 55.89 versus 48.74 ms. Vulkan therefore tries the extra inputs for
medium and larger dispatches on devices with sufficient binding slots.
Use `GPU_EXECUTION_TYPED_READS=off` or `on` for a controlled comparison.
A subgroup ballot experiment regressed both sizes and was removed.
Grouping completion reports for at most eight full packet windows cut
16 downloads per large Darcy solve without changing the 32-way fold.

The [Hancock channel screen](../../platform/results/graph-gtx1050/hancock-compilation.json)
uses alternating CUDA and Vulkan workers. Vulkan normally runs a host
loop. With `--vulkan-graph` a disposable copy of the pinned source also
permits Vulkan in the graph capability check. The captured trial reused
the graph and took 108.37 ms against 1.93 ms on CUDA. It still made 82
downloads. Setting `GPU_EXECUTION_STRUCTURED_SHADER=large` and
`GPU_EXECUTION_EXTENDED_SHADER=on` experimentally raised the expansion
budget to 4,096 instructions and 256 registers. Nine of fourteen kernel
and grid combinations then used checked shaders, including both major
stencils. Profiled warm time was about 92 ms, with 33.8 s on first use.
This is diagnostic evidence only. The extra budget remains opt-in.
An inlined FP64 exponential changed exp(1) by one ULP on this driver
and was removed. The direct minimum and maximum path uses the original
ordered packet fold, and retries the checked evaluator for spills.

Use `--profile` to separate per-kernel compiled paths, discarded
schedules and transfers without adding per-kernel synchronization.
The profiler reports maximum IR instruction, register and retained
window sizes for each kernel and extent. Cached dispatches are counted
at the graph level. An exact kernel trace can expand the graph and is
unsuitable for accepting speedups.

The [ordered-fold calibration](../../platform/results/graph-gtx1050/ordered-calibration.json)
selected 32 lanes for 100,003 and 10,000,003 terms and retained 128 for
10,003 and 1,000,003. In the [solver check](../../platform/results/graph-gtx1050/ordered-qualification.json)
the saved profile adjusted 17 launches at 250 × 400, with medians of
17.96 ms versus 18.35 ms untuned. No launches were adjusted at 1000 ×
1000, where even the two equivalent workers differed by 6 ms. The small
timing change does not establish a reliable solver speedup. Retain the
deterministic default unless a compatible profile is loaded.

### Repeated minima and maxima

The checked shader now groups mixed FP64 extrema on the device for
windows above 256 workers and at most 32 destinations. Each run counts
occupied slots, scans the counts and writes the original lane and slot
order. The existing 32-way reduction reads the destination's operation
from the ownership tag. Conflicts, spills and invalid destinations
remain transactional. A short tail still uses the evaluator's packet
rules. Tests cover two report batches, repeated destinations, short
tails and failure rollback.

In the [paired Hancock runs](../../platform/results/graph-gtx1050/extrema.json)
both versions used the extended shader budget and the disposable
graph fixture. The median of three warm Vulkan solves fell from 77.41
to 68.32 ms with 82 to 58 downloads. Each build alternated with CUDA
separately. The new build's CUDA control was 1.94 ms. Maximum field
error stayed at 9.66e-11. First execution took 17.25 seconds on Vulkan.
The diagnostic run counted one download per trial for each of
`adaptive_predict` and `contact_faces`, down from four apiece.

An [alternating Darcy control](../../platform/results/graph-gtx1050/extrema-control.csv)
gave 717.33 versus 669.01 ms on the large persistent problem. That
workload primarily uses the original sum schedule. Two rounds show
no evident regression and cannot attribute a Darcy speedup to extrema.

## Predicate recording and matched application controls

The checked loop can now record its predicate refresh with the body.
This preserves device decisions inside a batch and the original host
termination checks between batches. The stability regression exercises
64 changed inputs without retained growth or another recording.

[Darcy raw trials](../../platform/results/graph-gtx1050/final-darcy.csv)
give these median solve times in ms over the two warm rounds,
excluding round zero. These use `solve_s`, which includes independent
acceptance. The CSV separates numerical solution, verification,
construction and workflow time. Small fresh CUDA graphs have large
capture costs and individual trials have substantial noise.

| Cells | Levels | Model | CUDA off | CUDA on | Vulkan off | Vulkan on |
|---:|---:|---|---:|---:|---:|---:|
|459|2|fresh|89.37|143.15|99.63|101.77|
|459|2|persistent|177.38|49.13|215.70|118.73|
|6,435|4|fresh|160.74|224.09|152.39|136.92|
|6,435|4|persistent|184.07|39.14|130.59|90.46|
|99,459|5|fresh|645.98|615.05|896.71|853.01|
|99,459|5|persistent|755.66|606.95|810.92|825.57|
|99,459|6|fresh|661.63|731.00|883.24|975.14|
|99,459|6|persistent|614.67|463.39|741.70|716.15|

The six-level runs use the normal cap of nine. The short restart
fixture is separate. At five levels Vulkan graph replay did little
for the large persistent solve. Host reporting and checked work remain.

[Pressure raw trials](../../platform/results/graph-gtx1050/final-pressure.json)
include the rejected eight-way ordered fold expansion. One million
cells improved in only one of four pairs. We removed that variant.
Recording the predicate delivered no clear whole-solver improvement.
The final pressure screens gave CUDA/Vulkan times of 5.41/19.60,
28.97/85.27 and 107.96/325.50 ms at 100k, 1M and 5M cells respectively.

See the [direct Vulkan experiments](direct-vulkan.md) for equivalent
shader dispatch, independent shaders and limitations on extrapolation
from these probes to complete solvers.
