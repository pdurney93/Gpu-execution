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
