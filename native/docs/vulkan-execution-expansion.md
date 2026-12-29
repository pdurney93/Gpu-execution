# Where the Vulkan solver time goes

The [raw comparisons](../../platform/results/expansion-gtx1050/) were made on
the same GeForce GTX 1050 as the [graph experiments](vulkan-graph-execution.md).
Warp 1.17.0 used CUDA graphs. Vulkan used the standalone GPU-only backend.
Each row represents one configuration. Compare matching workers in one file
to control for changes in temperature, boost clocks and operating conditions.
Software Vulkan results are correctness checks only.

## How much work each launch creates

Add `--profile` to the Darcy, basin or Hancock comparison, then run
`python platform/execution_expansion.py REPORT --out detail.json`.
The report separates the warm numerical workflow from independent checks.
Aggregate counts include commands outside generated kernels, such as graph
predicates, convergence reads and fills. A predicated slot is a recorded
launch opportunity. The hardware may execute zero workgroups for it.
Host intervals include queued GPU work and waits. Kernel timing would require
GPU timestamps. Cached sequences contribute counters for their members
without allocating an arbitrary share of the batch time to each kernel.

| Profile | Compiled kernel/grid pairs | Interpreted launches | Direct slots / launches | Physical dispatches | Dispatches / launch | D2H | D2H / iteration |
|---|---:|---:|---:|---:|---:|---:|---:|
| baselined, 99,459 Darcy | 51/59 | 14 | 6,208/6,299 | 8,851 | 1.405 | 273 | 3.29 |
| profile27d, same | 53/59 | 12 | 6,208/6,299 | 8,702 | 1.381 | 269 | 3.24 |
| baselineb, 100,000 pressure | 12/12 | 0 | 208/208 | 234 | 1.125 | 4 | 0.25 |
| baselineh, 32,768 Hancock | 9/14 | 20 | 4/56 | 1,001 | 17.88 | 58 | 19.33 |
| profile23h, same | 14/14 | 0 | 4/56 | 621 | 11.09 | 58 | 19.33 |

Darcy counts use 83 Krylov iterations, pressure 16 iterations and Hancock
three accepted steps plus one rejected attempt in the measured workflow.
No identical-operation pointwise replay savings were recorded in the ten
previous pointwise comparisons. These profiles give no basis for attributing
whole-application timing changes to that optimisation.

* Pressure already replays 202 slots in cached sequences, including 192
  predicated slots. All four readbacks occur outside those kernels. The
  solver gap persists even with little dispatch expansion. Profile the
  stencil, reduction tree and inactive slots before changing submission size.
* Darcy replays 6,137 slots in sequences. In profile27d, 151 of 269 reads
  occur outside generated commands. Sixteen compiled `physical_rows` calls
  expand to 464 dispatches. Four interpreted `_aggregate` launches reject
  multiple reduction destinations. Seven `candidate_head` and one `_fine`
  launch report a disabled compiler policy. These six grid combinations
  represent only 12 of the 6,299 calls.
* In Hancock, `adaptive_predict` and `contact_faces` account for 240
  dispatches after grouping transfers, including 192 in reductions.
  Reductions across all kernels take 276 dispatches. Snapshots and
  publication take 228, validation initialisation takes 52 and arithmetic
  takes 60 checked plus four direct dispatches. There is one other dispatch.
  Each of 52 checked launches still waits for completion. The remaining
  six reads include five predicate reads. Compiling the last five kernel
  combinations leaves these costs in place.

## Deferred completion on private graph storage

`GPU_EXECUTION_TRANSACTIONS=on` enables an experimental bounded transaction
for consecutive generated graph commands. It is off by default. It preserves
checked reads, writes, ownership, rollback, reduction order and completion
counts. It creates no proof for subsequent direct execution. A successful
trial publishes to the original allocations. On a guard failure, replay
starts at the first operation in the private segment, so earlier valid
launches take effect exactly once. Tests cover a failing last worker,
changed inputs, retry and reinterpreting one allocation as FP64 and integer
pairs. Device errors still propagate. Slices, exposed host storage,
unsupported schedules, control-flow boundaries and incompatible views
constrain grouping. Existing certified sequences run separately.

This is Rust graph replay with GPU kernels and combined host validation.
It still reads graph predicates. It does not record a Vulkan command buffer
for the entire solve. The profiler labels a failed attempt `@discarded`
and a layout split `@boundary`. Extra snapshot, completion and publication
work is in the workflow totals, outside individual kernel rows.

| Hancock experiment | Dispatches | D2H | Synchronisations | Result |
|---|---:|---:|---:|---|
| Grouped transfers and flow | 621 | 58 | 59 | Reference for both comparisons |
| First trial, profile28h | 749 | 58 | 59 | All four batches declined after allocating copies |
| Split layouts, profile29h | 1,021 | 26 | 27 | 12 batches, 56 launches, zero retries |

The first trial rejected an allocation used with different types in the same
batch. Median time was 54.64 vs 54.39 ms in idle28. Splitting at the layout
change allows the full graph to run. In profile29h, 48 validation reports
were deferred. Eight still required individual completion reads. Private
storage and reports raise device copies to 440 (127,448,704 bytes).
The first screen (idle29) favoured batching four times, 64.71 vs 72.06 ms
median. One control took 128.49 ms, so this screen alone is inconclusive.

Nsight Systems, isolated worker, first complete warm intervals only

| Trace | Elapsed ms | GPU coverage ms | Gaps before submission ms | Submits | Command buffers begun |
|---|---|---|---|---:|---:|
| h27trace, paired folds | 65.18–74.48 | 33.97–36.65 | 24.09–34.05 | 115 | 288 |
| h29trace, deferred reports and reference folds | 45.87–47.68 | 32.29–33.70 | 12.61–12.99 | 67 | 176 |

These diagnostic configurations differ in reduction settings too. GPU
coverage is the union of recorded Vulkan workloads. About 26–27 ms of the
second trace overlaps semaphore waits. Subtracting that wait from elapsed
time would double count useful work. Incomplete correlations, including
later ranges and the h25 and h26 attempts, cannot establish GPU time.

The six alternating rounds in balanced29 then measured 54.21 ms with
private storage vs 57.98 ms without it. Batching won six of six, reducing
median elapsed time by 6.5%. CUDA measured 2.07 ms. All Vulkan results
retained the same field digest and maximum absolute discrepancy
9.658e-11 against the independent CUDA fields (limit 1e-10). The extra
copies make this an opt-in experiment pending larger cases.

## Experimental reduction offsets

`GPU_EXECUTION_SCAN=blocked` selects an integer prefix scan for bounded
packet counts on physical Vulkan. Each workgroup scans 512 entries before
recursing over tile totals. It preserves the assignment of terms to slots
and the original FP64 addition order. The GTX 1050 passed the separate
prefix test through 262,145 counts and the 27 shader regressions. Directly
invoking the experimental workgroup test on the local software driver
crashed it. Software targets retain the original path. Application timing
for this option remains unmeasured.
