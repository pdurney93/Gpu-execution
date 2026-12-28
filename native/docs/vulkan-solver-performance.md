# Vulkan solver performance on the GTX 1050

See [graph-enabled performance](vulkan-graph-execution.md) for the matched
CUDA and Vulkan graph comparison, including persistent models.

The target for each grid is a warm Vulkan solve time at or below native
CUDA on the same GPU, with the same solver settings and numerical checks.
The latest [DarcyWarp measurements](#darcywarp-direct-replay) compare
three builds in alternating order. The [previous pass](#follow-up-on-the-same-card)
contains the latest FloodWarp measurements. Earlier tables describe
intermediate builds and their own baselines.

## Test setup

Measurements on 29 December 2026 used one GeForce GTX 1050 with 4 GiB,
driver 580.196.07 and an i7-8750H host. The baseline is the release built
from the changes published in `297e17a`. The candidate adds the optimizations
described below. Both ran GPU-only portable FP64 on physical Vulkan. Native
CUDA used NVIDIA Warp 1.17.0 in a separate environment with backward
generation disabled for the forward solves. No clocks were locked.
Each process discarded its first sample. Tracing ran separately.

## Synchronized solve

| Case | CUDA (ms) | Vulkan before (ms) | Vulkan after (ms) | Time saved | After / CUDA |
|---|---:|---:|---:|---:|---:|
| FloodWarp 250 × 400 | 6.04 | 111.12 | 110.29 | 0.7% | 18.25× |
| FloodWarp 1000 × 1000 | 29.35 | 361.37 | 292.06 | 19.2% | 9.95× |
| FloodWarp 2000 × 2500 | 109.69 | 1,131.96 | 896.79 | 20.8% | 8.18× |
| DarcyWarp 3 × 9 × 17 | 63.68 | 467.49 | 340.18 | 27.2% | 5.34× |
| DarcyWarp 3 × 33 × 65 | 97.82 | 883.27 | 642.28 | 27.3% | 6.57× |
| DarcyWarp 3 × 129 × 257 | 474.72 | 7,720.42 | 4,168.15 | 46.0% | 8.78× |

## Full workflow

| Case | CUDA (ms) | Vulkan before (ms) | Vulkan after (ms) | Time saved | After / CUDA |
|---|---:|---:|---:|---:|---:|
| FloodWarp 250 × 400 | 6.99 | 112.78 | 112.10 | 0.6% | 16.03× |
| FloodWarp 1000 × 1000 | 35.53 | 384.61 | 323.98 | 15.8% | 9.12× |
| FloodWarp 2000 × 2500 | 190.13 | 1,437.08 | 1,164.76 | 18.9% | 6.13× |
| DarcyWarp 3 × 9 × 17 | 65.67 | 468.94 | 342.02 | 27.1% | 5.21× |
| DarcyWarp 3 × 33 × 65 | 100.51 | 885.72 | 645.10 | 27.2% | 6.42× |
| DarcyWarp 3 × 129 × 257 | 494.75 | 7,739.76 | 4,190.34 | 45.9% | 8.47× |
| FloodWarp gravity | 20.36 | 1,309.01 | 1,138.63 | 13.0% | 55.94× |
| FloodWarp shoreline | 12.72 | 98.88 | 97.84 | 1.1% | 7.69× |

The FloodWarp basin cases used revision `702f1b1e` and eleven timed runs
per grid and build. The solver timer covers synchronized graph replay of
one implicit midpoint pressure step with diagonal preconditioning. The
full timer includes resetting the wave and reading results. Each grid
ran CUDA, candidate and baseline in that order. An initial three-sample
pass in the opposite Vulkan order showed a 4% slowdown at 100,000 cells.
The longer run had overlapping ranges of 101–115 ms before and 102–139 ms
after. Treat this grid as unchanged. At 1M and 5M cells the first pass
also showed an improvement, about 14% and 15% respectively.

Every Vulkan depth field matched the saved CUDA values exactly. The
iteration counts were 16, 9 and 5 respectively. True residual, mass and
analytical wave checks passed. See [the basin commands](../../docs/performance.rst)
and set `--repeat 11` on each run. The optional `--cuda-target` check
was also exercised in a separate three-sample run at 100,000 cells.

The two additional FloodWarp workflows measure setup, execution and
validation together. Run `platform/model_workflows.py` for `gravity`
(still lake, dry guard and standing wave) and `fw` (masked shoreline and
disconnected pools). Use separate output directories and environments
with `--reference --device cuda:0 --repeat 11` and `--device vulkan:0 --repeat 11`.
The shoreline result is inconclusive. A shorter three-sample run
measured 127 ms before and 193 ms after, while both eleven-sample
medians were about 98 ms. Both builds used the same execution paths
for all 159 launches.

DarcyWarp revision `10ce6aef` used the masked confined case in
`platform/model_workflows.py` with three layers, seed 561, packed FGMRES,
K-cycle preconditioning, graph capture disabled and final relative
tolerance 1e-11. Timings used 9, 5 and 3 fresh models respectively.
The solve timer excludes construction and teardown. The full timer
includes both. All cases passed independent acceptance and every true
residual check. Total iterations were 31, 42 and 83. The maximum active
head difference relative to the native CPU solution was 1.78e-15.

## Changes and remaining work

1. **Implemented ordered reductions and short indirect gathers.** On the
   largest DarcyWarp case all 1,142 `project_and_dot` and 2,158 `_relax`
   launches used structured shaders. Interpreted launches fell from
   5,317 to 695. Per-workflow dispatches fell from 96,999 to 49,636 and
   synchronizations from 9,887 to 7,603. The 256-lane reduction preserves
   the original eight ordered sums of 32 terms and the final ordered sum.
2. **Implemented direct immutable inputs and guarded exits.** Up to four
   FP64 inputs bind directly. Writes remain staged. An exceptional atomic
   maximum path discards speculative writes before retrying. For the 5M
   basin case, dispatches across all twelve samples fell from 8,482 to
   5,242 and synchronizations from 1,536 to 1,056. Reported device copy
   volume remained about 42.24 GB for both builds.
   In separate traces `_commit` switched from interpreted to compiled
   and took 33 ms, down from 95 ms.

## Follow-up on the same card

The next pass kept the driver, model code, tolerances and precision fixed.
The local model snapshots did not contain complete commit histories.
Upstream [DarcyWarp cd32e71](https://github.com/Lincoln-Environmental/DarcyWarp/commit/cd32e71e29af069f6e81afdef88fac9e92337d45)
kept Arnoldi coefficients on the device and read a column back together.
[FloodWarp 39a9a2b](https://github.com/Lincoln-Environmental/floodwarp/commit/39a9a2bbe1eb95d78305216003ddc0cb763b296d)
reduced unnecessary scratch work for the sparse FV1 solver. The basin
benchmark uses the pressure solver. Its own traces determined which
transfers could be eliminated.

### What changed

* A verified sum of contiguous FP64 chunks can dispatch without a
  host completion readback. The final addition order is unchanged.
  Partially filled tile groups handle only their active lanes.
* The runtime tracks writes to an allocation and its packed Vulkan
  window. A contiguous window can reuse its device copy until either
  version changes. Each store still updates the root. The tests replay
  captured commands after writes through sibling views and reshapes.
* Full overwrites skip the initial snapshot when the engine can prove a
  store is unavoidable and verify each lane's destination at runtime.
* The compact DarcyWarp matrix action passes the same buffer for the
  previous and new output. An exact read alias can now share ownership
  tags with the staged writer. The shader handles the isolated 64-bit
  counter and retries if another lane tries to update it. A final FP64
  scatter can use the existing ordered reduction directly.

### Untraced warm solve times

The baseline here is the optimized Vulkan build in the first table.
CUDA and baseline measurements were repeated for this comparison.
Each FloodWarp entry uses seven timed samples, each DarcyWarp entry
uses 9, 5 or 3 as above. Synchronizations are per step for FloodWarp
and per full workflow for DarcyWarp. Timings vary between runs on
this display GPU. Compare within a row.

| Case | CUDA (ms) | Previous Vulkan (ms) | Updated Vulkan (ms) | Time saved | Updated / CUDA | Synchronizations |
|---|---:|---:|---:|---:|---:|---:|
| FloodWarp 250 × 400 | 5.55 | 93.84 | 72.08 | 23.2% | 12.98× | 231 → 129 |
| FloodWarp 1000 × 1000 | 28.14 | 312.03 | 279.94 | 10.3% | 9.95× | 140 → 80 |
| FloodWarp 2000 × 2500 | 112.22 | 918.20 | 888.16 | 3.3% | 7.91× | 88 → 52 |
| DarcyWarp 3 × 9 × 17 | 78.86 | 418.92 | 464.51 | -10.9% | 5.89× | 1,698 → 1,538 |
| DarcyWarp 3 × 33 × 65 | 193.93 | 780.35 | 847.96 | -8.7% | 4.37× | 3,053 → 2,849 |
| DarcyWarp 3 × 129 × 257 | 651.65 | 4,674.63 | 4,302.47 | 8.0% | 6.60× | 7,603 → 7,229 |

### Alternating DarcyWarp runs

Two warmed processes took turns using the GPU. Each pair reversed
which build went first. The columns show median solve times and the
median percentage saving calculated within each pair. Both processes
used a fresh model and the same independent CPU solution for every solve.

| Grid | Previous (ms) | Updated (ms) | Median saving per pair | Faster pairs |
|---|---:|---:|---:|---:|
| 3 × 9 × 17 | 635.25 | 562.81 | 14.4% | 7/10 |
| 3 × 33 × 65 | 1,120.09 | 962.65 | 12.1% | 5/8 |
| 3 × 129 × 257 | 5,766.40 | 4,752.53 | 17.6% | 4/4 |

The two smaller grids were 10.9% and 8.7% slower in separate runs.
The alternating tests reversed that result. These grids are sensitive
to run conditions and showed slow outliers in both builds. The largest
grid improved in both experiments. GPU temperatures before each pair
were 86–87°C. The laptop paused between pairs for cooling as needed.

All six grids retained the same iteration histories across builds.
FloodWarp depths were identical to CUDA. DarcyWarp met independent
acceptance and true residual targets with a maximum active head
difference of 1.78e-15 against the CPU reference.
The updated build also passed the gravity and masked shoreline workflows
and ten explicit GTX 1050 shader tests, including rollback and invalid
inputs. The large basin kernel trace briefly reached 91°C. No clocks,
display settings or drivers were changed.

### Where the time goes

Nsight Systems profiled the second solve in each process, bounded by
an NVTX range around graph replay and synchronization for FloodWarp,
or around `model.solve` and synchronization for DarcyWarp. Host API
counts come from calls within this range. Profiles include tracing
overhead. All timing comparisons in the tables used separate runs.

* **FloodWarp at 100,000 cells.** Vulkan made 451 `vkQueueSubmit` calls
  before this pass and 247 after it. The CUDA trace shows one
  `cudaGraphLaunch` and a separate graph node trace shows 225 kernels.
  A queue submission may include multiple dispatches. Both solvers
  replay a graph at the Python level, but the Vulkan runtime still
  returns to the host for completion checks. Removing 102 readbacks
  per step reduced the number of submissions by 204.
  In an extended capture, all 618 command buffer IDs from the 247
  submissions matched GPU events. The union of the 1,427 GPU workload
  intervals covered 45.54 ms of the 98.16 ms profiled step. Of the
  remaining 52.62 ms, 50.87 ms fell in 125 gaps longer than 100 µs.
  The runtime reported 125 host readbacks per full step, including
  reset and output. A one-to-one mapping between readbacks and gaps
  has yet to be verified. In the CUDA node trace the kernel intervals
  covered 5.68 ms of 6.86 ms. Both the gaps and the time spent on
  device work warrant investigation.
* **FloodWarp at 5 million cells.** The runtime's explicit device copy
  volume averaged 3.52 GB per step before and 0.83 GB after, including
  warm-up. This counter excludes loads and stores within shaders.
  The untraced ranges overlap (874–973 ms and 883–901 ms). A separate
  Python profile measured 10.5 ms of main-thread CPU time over 776.5 ms
  elapsed. Nsight counted 93 submissions and 854 ms in
  `vkWaitSemaphores` in an 894 ms trace. This includes time spent waiting
  for useful GPU work. It cannot be counted as removable overhead.
* **DarcyWarp at 6,435 cells.** Nsight counted 5,785 submissions and
  14,725 calls to `vkBeginCommandBuffer`. In a separate Python profile
  the 2,518 `warp.launch` calls took 538 ms of 594 ms elapsed, including
  GPU waits. Main-thread CPU time was 178 ms. Python solver arithmetic
  accounts for little of this wall time.
* **DarcyWarp at 99,459 cells.** Of 6,271 traced launches, 171 still
  ran through the interpreter, down from 695. All 90 `jacobian_action`
  launches now use a compiled shader. The runtime's synchronized
  kernel trace attributed 1.12 s to 1,142 `project_and_dot` calls,
  0.89 s to 2,158 `_relax` calls and 0.58 s to just 16 interpreted
  `physical_rows` calls. This trace forces completion at each kernel.
  Use it to prioritize work and use untraced solves for speedups.
* **Large basin kernels.** The 5M-cell synchronized trace attributed
  228 ms to one `_assemble`, 196 ms to five `_product` calls and
  131 ms to five `_correct` calls. All three used compiled shaders.
  Together these took 554 ms, close to the first pass's 540 ms despite
  the reduction in explicit copies.

For the small basin, capture `vulkan,nvtx` with individual Vulkan
workloads, mark the second synchronized graph replay, and keep running
for five additional steps to flush delayed events. Match every
`vkQueueSubmit` correlation ID range to `VULKAN_WORKLOAD` before merging
overlapping intervals. Short captures omitted trailing GPU events.
GPU coverage above applies only to the small basin. Gaps measure time
outside the application's recorded workloads. Other GPU clients and
profiler overhead can also contribute.

### Priorities after the FloodWarp and DarcyWarp pass

1. Batch compatible dependent dispatches in the Vulkan graph runtime.
   Keep validation flags on the device until a host decision, observable
   copy or error boundary. Start with repeated reductions and smoother
   sweeps. Retain staged writes and test rollback on failure. Count
   submissions, readbacks and untraced time together.
2. Inspect generated code for the large basin's three leading kernels.
   Compare memory traffic and checked indexing against a specialized
   stencil at the same precision. Preserve the dry-cell and residual
   checks and rerun the depth comparisons.
3. Compile the remaining `physical_rows` operations and validate masked
   cells before investigating less expensive DarcyWarp kernels.

The measured changes establish that implementation choices affect the
gap on this card. These runs do not isolate the driver contribution or
establish a lower bound on Vulkan solve time.

## DarcyWarp direct replay

The latest pass used the same masked confined problem, solver controls
and GPU as above. The model source stayed unchanged. Both backends ran
the fused projection and dot product followed by a device reduction.
Graph capture was disabled on both sides. The model selects direction-major
neighbour tables on CUDA and cell-major tables on Vulkan. That difference
is part of the measured solver paths.

### Implementation

* After a successful checked dispatch the runtime can launch the same
  access pattern directly against current buffers. This removes the
  staging copies, ownership checks and host completion readback from
  repeated smoother sweeps and projections. A bounded cache tracks
  shapes, bindings, scalar inputs and the versions of index buffers.
  It retains no model arrays. A miss runs the checked schedule.
* The compiler follows dependencies through branches and loops. A
  changing FP64 value cannot control a memory address or a fallible
  integer operation. For a single worker the compiler can also prove
  both sides of a branch safe before permitting data-dependent control
  flow. An unproven program keeps the checked path.
* A scatter through a fixed pair of index tables reuses their stable
  grouping. Short vectors of sums or maxima use occupancy masks and a prefix scan
  to compact the contributions in lane order. Each worker uses the count
  of preceding set bits to locate its element. A known capacity allows
  the prefix scan to stay on the device. Only the final writer checks
  ownership of the destination. The FP64 fold keeps the
  original packet windows and 32-term groups. Repeated keys within a
  lane, out-of-range bins and packet spills discard the staged result
  and retry through the interpreter.
* The 256-thread tile reduction uses eight padded rows of shared memory.
  Each row stores its own partial sum in the extra cell. Full tiles can
  omit per-term bounds checks. The compiler also specializes the tile
  width and small integer constants so the shader can simplify index
  arithmetic. The original checks still run before replay.
* CubeCL looks up the kernel for every launch. The runtime shares the
  immutable instruction tree and computes its hash once. A matching
  hash still requires equality of the underlying instructions.

The first implementation used a checked shader's result on a cache
miss and a direct shader's result on a hit. The FP64 qualification
test found a difference of 2.22e-16 between runs. The runtime now
validates into scratch memory on a miss and uses the direct shader
for the published result on both paths. An in-place regression test
checks that the first call updates its input exactly once.

### Matched warm solves

Three warmed processes took turns on the same card. Each round rotated
or reversed their order and each solve used a fresh model. The previous
Vulkan build is the updated build in the preceding pass. Times in ms
are medians of untraced, synchronized solves. Savings and ratios are
medians of within-round comparisons. They can differ from ratios of
the displayed medians. The last column counts rounds where the new
Vulkan build met or beat CUDA.

The [individual solves](../../platform/results/darcy-gtx1050-2026-12-29.csv)
include the run order, timings, iteration histories, residual checks,
head errors and Vulkan counters. Exclude round zero to reproduce the
warm medians. The temperature was sampled before each warm round
and before each process started for round zero.

| Grid | Rounds | CUDA | Previous Vulkan | Current Vulkan | Paired saving | Vulkan / CUDA | Wins vs CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 × 9 × 17 | 12 | 75.37 | 288.68 | 84.41 | 73.0% | 1.091× | 1/12 |
| 3 × 33 × 65 | 12 | 124.34 | 616.27 | 150.58 | 75.5% | 1.207× | 1/12 |
| 3 × 129 × 257 | 6 | 655.29 | 3,528.36 | 960.01 | 74.0% | 1.463× | 0/6 |

The current build beat the previous Vulkan build in all 30 rounds.
CUDA still led on all three grids. The median paired gap grew from
9% on the smallest grid to 46% on the largest. The ranges for the
largest grid did not overlap.
All six execution orders ran equally often at each size. Starting
temperatures were 80–85°C with pauses between rounds for cooling.
Driver, power, clock and display settings were unchanged.

The ranges below cover all timed solves. Dispatch and synchronization
counts are medians for the full Vulkan workflow, including setup and
teardown, shown from the previous build to the current build.

| Cells | CUDA range (ms) | Current Vulkan range (ms) | Dispatches | Synchronizations |
|---:|---:|---:|---:|---:|
| 459 | 66.4–102.7 | 71.1–135.2 | 9,002 → 2,808 | 1,538 → 191 |
| 6,435 | 115.1–198.6 | 140.3–183.3 | 17,140 → 4,516 | 2,849 → 234 |
| 99,459 | 547.6–808.0 | 882.6–1,072.3 | 43,373 → 9,603 | 7,229 → 343 |

**Startup matters.** For increasing grid sizes the first solve in
each new process took 4.69, 3.81, 4.20 s on current Vulkan,
1.53, 1.92, 4.68 s on previous Vulkan, and 0.40, 0.50, 1.00 s on CUDA.
These are individual observations that include shader preparation. For
a one-off small solve the startup cost outweighs the warm speedup.

All runs, including first solves, passed independent acceptance, met
every true-residual target and kept the same iteration histories
(31, 42 and 83 total iterations). The maximum absolute active-head
difference against the native CPU reference was 1.78e-15. The
project's five-run qualification also passed exact repeatability
and the zero-growth memory check. The portable graph tests passed
both with default shaders and with the interpreter forced.

### Profiles and remaining cost

Nsight Systems captured a warm synchronized solve separately from
the timing runs. Each submission's command buffer IDs matched recorded
Vulkan workloads, with no missing or extra IDs.

| Grid | Vulkan build | Queue submissions | Command buffers begun | Semaphore waits |
|---|---|---:|---:|---:|
| 3 × 33 × 65 | Previous | 5,785 | 14,725 | 11,251 |
| 3 × 33 × 65 | Current | 635 | 1,868 | 2,393 |
| 3 × 129 × 257 | Current | 1,052 | 3,229 | 3,142 |

The medium solve used 89% fewer queue submissions. The CUDA traces
showed 2,518 and 6,271 kernel launches on the medium and large grids.
These counts agree with the model launch counts. One Vulkan submission
can contain multiple dispatches and copies. The final captures ran
after compilation finished. Both repeated the submission and command
buffer counts of an earlier capture. Semaphore wait counts varied.

In the 862 ms large-grid capture, Vulkan workloads covered 430 ms.
Of the 382 ms spent in semaphore waits, 358 ms overlapped GPU work.
Matching each workload to its submission showed 414 ms of gaps before
the host began submitting the next recorded work, including the initial
gap. The 33 gaps longer than 1 ms accounted for 280 ms. These intervals
can include necessary solver work, other GPU clients and profiler
overhead. They are an upper bound on the time available to save there.

* The large grid ran 6,256 of 6,271 launches in compiled shaders.
  Interpreter launches fell from 171 to 15. In a separate trace that
  synchronized after every kernel, 1,142 `project_and_dot` calls took
  210 ms, 2,158 `_relax` calls took 202 ms and 16 `physical_rows` calls
  took 99 ms. All three used compiled shaders. These numbers help
  identify expensive kernels. The extra waits preclude adding them
  together to estimate an untraced solve.
* The maximum and sum instructions now use the same reduction code.
  On the large grid, two of five local balance checks used to retry
  through the interpreter. All five checks and all seven correction
  maxima now run as compiled shaders. Across these twelve calls
  dispatches fell from 364 to 225 and device-to-host reads from 32 to 12.
  The separate synchronized trace measured 36.3 → 14.3 ms for the
  balance checks and 14.3 → 2.9 ms for the correction maxima.
* In a separate queue-size experiment before the maximum change, the
  default 32 tasks per submission gave a median of 1,016 ms on the
  large grid. A limit of 8 gave 978 ms and won five of six rounds.
  A limit of 128 took 1,155 ms and lost all six. For the medium grid,
  8 won seven of twelve paired rounds but had a higher median time
  (227 vs 219 ms). This was a process-local CubeCL setting. The
  runtime default stayed at 32.
* A separate experiment compiled narrow matrix strides into the shader
  and used integer address arithmetic for two-dimensional reads. In 20
  alternating rounds on scratch outputs, the largest smoother launch
  improved from 185.5 to 134.3 µs and won every round. Complete solves
  on the large grid went from 930 to 1,015 ms, with a 4.6% median paired
  slowdown and only three wins in twelve rounds. One sample took 2.15 s.
  The runtime keeps the simpler indexing implementation.

### Recommended next steps

1. Add host timing ranges around solver phases, readbacks and command
   recording in the benchmark harness. Match the 33 longest gaps to
   those ranges. Separate time needed for CPU decisions from delays
   that can be reduced by queuing independent work earlier.
2. Measure `project_and_dot` and `combine_scalar_tiled` together. They
   run back to back for each Gram-Schmidt projection. Test recording
   the pair once and rebinding its inputs, preserving the ordered FP64
   fold and avoiding a host wait between launches.
3. Measure first-use shader preparation separately. Investigate reusing
   compiled pipelines across processes with a device, driver and shader
   identity check. Retain the access checks for each new set of inputs.

Accept changes using alternating full solves on the same card. Keep
the iteration histories, independent residual and active-head checks,
and report first-use costs alongside warm medians.

Run the [DarcyWarp comparison](../../docs/performance.rst#darcywarp-solver-comparison)
with `--cuda-target` to compare two independent medians. The benchmark
checks the host, PCI address, grid, graph setting, active-head file and
iteration histories. The table above uses alternating runs to limit
the effect of drift on this machine.
