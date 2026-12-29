# DarcyWarp on one 4 GiB GeForce GTX 1050

## Numerical solve only

Personal fork [pdurney93/DarcyWarp dev at b4f4db03](https://github.com/pdurney93/DarcyWarp/commit/b4f4db0393fc4b847b04e5c81717aed11db744b0).
GPU Execution [44c0c29](https://github.com/pdurney93/Gpu-execution/commit/44c0c29ad12f7fcf5fb7eca8bcb4accd33ca588f).
Native Warp 1.17.0 and GPU-only Vulkan used the same physical GPU at
0000:01:00.0 with driver 580.196.07. The graph-enabled, masked, confined
three-layer case used seed 561, FP64, packed FGMRES, restart 24, final
relative tolerance 1e-11 and a red/black Galerkin V-cycle. The production
cap of nine produced seven levels on the 385 by 513 grid, with 590202,
98816, 12416, 3136, 800, 208 and 56 free rows.

The comparison uses warm `numerical_solution_seconds` on persistent models.
Initial heads were restored for each solve. Construction, shader preparation
on first use, independent acceptance and the separate active-head comparison
are excluded. The worker used device acceptance with no independent audit
inside any timed solve. A separate reference produced the comparison heads.
All seven true residual tests passed. Each run took 4, 11, 11, 12, 11, 12
and 10 Krylov iterations with zero restarts. Maximum error against saved
active heads was 1.78e-15, below the unchanged 1e-8 limit. CUDA differed in
low bits across runs. No bitwise cross-backend agreement is claimed.

| 592,515 cells | Warm seconds, tracing off | Evidence |
|---|---:|---|
| Native CUDA, original dev | 1.0762, 1.0742 | cuda592dev |
| Native CUDA, compatibility fixture | 1.1141, 1.1111 | cuda592compat |
| Vulkan, compatibility fixture | 18.7247 | vk592plain |

The matched fixture throughput ratio is 5.94%. Relative to original dev
CUDA it is 5.74%. These are diagnostic screens, with one untraced Vulkan
sample and separate workers to fit VRAM. Thermal and clock variation
preclude interpreting small differences. There were seven successful
FGMRES graph executions per solve. The first warm solve also captured one
additional graph and replayed eight graphs in total. The next native warm
solve captured none. The Vulkan measurements use Rust graph execution
with some certified backend sequences. They still require many submissions.
The production layouts are direction-major on CUDA and cell-major on Vulkan.

Unmodified dev could not run on this Vulkan bridge. The profiling worker
supplied an empty CPU compiler preference to satisfy a module import.
In a temporary copy, the independent lane-zero update precedes the
256-lane tile store in `_project_tiles` and `_packed_product`. The quotient
is bound to a local variable using the same block size, so the existing
checked importer recognizes the terminal store. No solver equation, tree,
threshold or external checkout was changed. The CUDA fixture control
checks the effect of using this spelling. Vulkan used the flow compiler
and grouped transfers with other experimental options left at defaults.

## Vulkan spends most of its time expanding checked reductions

The warm expansion profile (vk592compat) used 18.454 seconds, 5,830
logical slots, 118,369 dispatches, 11,975 downloads and 11,983
synchronisations. The uninstrumented run had the same dispatch and
download counts. There were 1,019 interpreted launches, and 47 of 66
kernel/grid combinations were fully compiled. Of all dispatches, 92,837
were reduction work. The profile labels interpreter work by host intervals
which include waits for earlier submitted GPU work.

| Kernel | Calls | Dispatches | Downloads | Host interval seconds |
|---|---:|---:|---:|---:|
| _project_tiles | 838 | 93,856 | 10,056 | 14.335 |
| masked_dot_tiles | 71 | 7,029 | 852 | 1.123 |
| _restrict, fine colour | 71 | 3,834 | 426 | 1.025 |
| physical_rows | 16 | 2,544 | 32 | 0.454 |

The first three report `compiler_packet_window`.
[Structured::supports](https://github.com/pdurney93/Gpu-execution/blob/44c0c29/native/rust/gpu-execution/src/checked/shader/structured.rs#L482-L520)
requires the entire tiled reduction to fit the checked storage window.
For projection this is 4,194,304 FP64 slots divided by 27 slots per worker
(9 register-window slots, 2 control and 16 packet slots). That gives
155,344 workers before rounding to complete blocks. The actual grid
uses 590,336. The interpreter therefore issues 112 dispatches and 12
downloads per projection, with only 67,040 bytes across those 10,056
downloads. The control cost is overwhelmingly in the number of operations
and their dependencies.

Nsight recorded 24,454 submissions in the warm solve. Only six of seven
FGMRES ranges have complete workload correlations. Their combined
15.545 seconds contain 11.563 seconds of GPU workload coverage and
3.383 seconds of gaps before submission. 10.476 seconds of semaphore waits
overlap GPU work. The seventh range is excluded from this attribution.
Moving the entire batch to native submission alone would leave much of
the expansion cost on the GPU. The first place to investigate is a
checked schedule that partitions independent complete tiles while
preserving the FP64 fold within each tile, the leader update and rollback.

## CUDA has different limits in different kernels

The warm CUDA graph-node trace covers 6,452 kernels with 1,037.43 ms
of kernel work. In the seven FGMRES intervals, 904.81 of 927.82 ms
contain GPU work. There is little room to recover idle time inside the
native graphs. Driver queries on loaded 256-thread kernels give maximum
residency. These limits do not measure achieved occupancy.

| CUDA kernel or grid | GPU ms | Kernel share | Registers/thread | Max active blocks/SM | Occupancy ceiling |
|---|---:|---:|---:|---:|---:|
| jacobian_action | 299.02 | 28.8% | 154 | 1 | 12.5% |
| _project_tiles | 251.64 | 24.3% | 40 | 6 | 75% |
| _relax, fine colour | 169.05 | 16.3% | 32 | 8 | 100% |
| physical_rows | 84.87 | 8.2% | 203 | 1 | 12.5% |
| _restrict, fine colour | 55.73 | 5.4% | 32 | 8 | 100% |

The two register-heavy kernels account for 37.0% of kernel time.
With 65,536 registers and 2,048 resident threads per SM, even two blocks
would exceed the register budget. This limits how well the GPU can hide
load latency. It does not establish the speedup from lowering register use.

Projection streams three FP64 words on a norm pass, four on the other
passes and writes one partial per block. With 71 norm passes out of 838,
that is about 15.51 GB of useful data in 251.64 ms, or **61.6 GB/s**.
About four arithmetic operations per row give **7.9 useful GFLOP/s**.
Fine colour relaxation reads six weights, six indices, six neighbours,
a row ID, RHS and inverse diagonal, and stores the updated value. This
gives roughly 148 bytes and 13 arithmetic operations per row, about
**55.0 GB/s** and **4.8 useful GFLOP/s**. These source-level estimates
exclude implementation overhead, cache effects and speculative loads.
They indicate low arithmetic intensity. They cannot establish saturation
of DRAM or a precise fraction of time stalled on memory.

The measured device has a 128-bit bus and a 3,504 MHz memory clock
(112.1 GB/s nominal). The previous same-card [5,000,003-element triad](../direct-gtx1050/latest-5000003.json)
measured about 95.8 GB/s on CUDA using the last two GPU times. Five SMs at 1,657 to 1,670 MHz with
four FP64 FMA results per SM per clock give an ideal 66.3 to 66.8 GFLOP/s.
The driver reports a 32:1 FP32 to FP64 arithmetic throughput ratio. The
selected packed path uses FP64 throughout. No mixed-precision trial was
performed. [NVIDIA arithmetic throughput](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#arithmetic-instructions)
and [NVIDIA sampling definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
explain the distinction between peak throughput and sampled activity.
Nsight Systems reported unsupported GPU metrics on this architecture,
and Nsight Compute could not query counters. The driver restricts
performance counters to administrators. No driver setting was changed.

## Larger native CUDA trace and memory capacity

A second graph-node trace uses unmodified dev on a 3 by 961 by 1025
grid (2,955,075 cells). This is a CUDA-only diagnostic and does not enter
the paired ratios. Seven FGMRES graph solves totalled 79 iterations.
The warm numerical phase took 6.256 seconds with tracing active. The
final true residual was 5.6721e-14 against 6.5771e-14. The active heads
matched the separately generated reference within 1.78e-15. The GPU
covered 5.290 of 5.323 seconds inside the seven FGMRES intervals.

| CUDA hotspot | Calls | GPU seconds | Share of 5.996 s kernel time |
|---|---:|---:|---:|
| jacobian_action | 86 | 1.716 | 28.6% |
| _project_tiles | 1,018 | 1.573 | 26.2% |
| _relax, fine colour | 237 | 0.990 | 16.5% |
| physical_rows | 16 | 0.460 | 7.7% |
| _restrict, fine colour | 79 | 0.337 | 5.6% |

At this size the corresponding useful traffic estimates were 59.9 GB/s
for projection and 52.2 GB/s for fine relaxation. These measurements
support prioritising Jacobian register pressure and memory access plus
the projection and smoothing data paths. They leave actual DRAM saturation,
instruction issue efficiency and achieved occupancy unresolved.

The card has 4,096 MiB. On the personal fork CUDA reported a 562,281,016
byte pool high-water mark at 592,515 cells and 2,807,217,440 bytes at
2,955,075 cells. Both give about 950 bytes per cell. Five million cells
would require approximately 4.75 GB (4.42 GiB) for those allocations alone,
assuming the same restart length and layout. That estimate excludes the
display and CUDA context. An in-solve reading at the larger size showed
3,251 MiB used on the whole card. Vulkan reached 3,291 MiB of whole-card
use at just 592,515 cells. At 986,499 cells an earlier upstream fixture
(10ce6aef) failed during Vulkan replay trying to allocate another
190,840,832 bytes. That failure informed sizing only. There is no
five-million-cell timing or measured capacity limit for the personal fork.

## Bandwidth versus FP64 arithmetic

**The strongest evidence on CUDA favours memory access and latency over
peak FP64 throughput.** The measurements also rule out explaining the
entire projection time with a simple constant-bandwidth model for its
useful vector traffic. Vulkan pays for a different schedule. The many
intermediate operations and waits dominate its projection path, so the
source arithmetic alone cannot explain its timing.

A natural experiment within the native CUDA graphs compares consecutive
calls of the same projection kernel. The last projection of each Arnoldi
column multiplies the updated value by itself. Its predecessor multiplies
by another FP64 vector. Both perform one update, one product and the same
tile sum. The norm pass drops one 8-byte vector load per row, reducing
the main vector payload from 32 to 24 bytes. The coefficient, partial
and column bookkeeping remain. The data come from the two warm Nsight
traces. Each column with zero-based index j contained exactly 2(j+1)
projections followed by the column rotation. Exclude column zero where
the first pass reuses its own basis vector and the scalar update differs.

| Cells | Pairs | Preceding projection median | Norm median | Median paired time reduction |
|---|---:|---:|---:|---:|
| 592,515 | 64 | 294.09 µs | 270.96 µs | 7.89% |
| 2,955,075 | 72 | 1,455.50 µs | 1,354.67 µs | 6.92% |

[Paired GPU durations](projection-pairs.csv) include column zero for audit.
The norm took less time in 64/64 and 63/72 pairs respectively. Pairing
with the same row of the first sweep instead gives 8.06% and 6.97%.
A 25% reduction in payload gave a much smaller time saving. These
naturally occurring branches also differ in addressing, ordering and
cache state. The savings establish sensitivity to this change without
isolating DRAM time or proving that clock changes would scale linearly.

At the larger size, the useful work estimates are as follows.

| Kernel | Share of kernel time | Useful FLOP/byte | Useful GB/s | Useful GFLOP/s |
|---|---:|---:|---:|---:|
| Projection including norm passes | 26.2% | 0.127 | 59.9 | 7.63 |
| Fine-grid relaxation | 16.5% | 0.088 | 52.2 | 4.59 |
| Jacobian action | 28.6% | — | — | ≤4.44 |

The Jacobian estimate allows six neighbours with two multiply-adds each,
a storage multiply-add, a division counted as one mathematical operation
and up to three final operations per free row. This is at most 30 useful
FLOPs per row for 2,949,306 rows and 86 calls. The boundary mask, selected
coefficient arrays and reuse make the DRAM byte count uncertain. Its low
residency and dependent neighbour loads suggest a latency problem even
if the memory bus is below peak. Division latency can also matter.

For comparison the theoretical FP64 FMA peak divided by nominal DRAM
bandwidth gives about **0.59 FLOP/byte**. Both streaming kernels fall
below that crossover on useful work. Their payload rates are about 63%
and 55% of the same-card warm triad rate. Hardware instruction demand
can exceed useful FLOPs. In the cached Warp PTX, projection includes five
shuffle/add steps per full warp plus a block finish. Both arithmetic
dependencies and synchronisation can therefore matter. Useful GFLOP/s
as a fraction of ideal FMA throughput is not a hardware utilisation counter.

For Vulkan, the same 592,515-cell projection payload divided by the
14.335 s host intervals gives only 1.08 GB/s and 0.14 useful GFLOP/s.
Those are end-to-end rates. The interpreter writes packets, builds
destination groups and folds them in several passes. They generate extra
GPU traffic absent from the source-level calculation. Neither DRAM nor
FP64 saturation of those individual dispatches can be inferred from the
host intervals. The exact split requires per-kernel DRAM transaction,
FP64 instruction and stall counters on a supported profiling setup.

## Reading the data

* cuda592dev and cuda592compat contain the original and adapted native
  runs. cudaResources contains the separate CUDA driver queries.
* vk592plain is the untraced timed run. vk592compat is the expansion
  diagnostic. Run `python platform/execution_expansion.py` followed by
  that JSON path at the GPU Execution repository root for kernel counts.
* The three trace summaries contain the warm worker and GPU data.
  Only correlated intervals in vk592trace-summary support a full
  time breakdown. The raw span unions outside these intervals may be
  incomplete. Binary Nsight reports remain local.
* The five device sampling CSVs give whole-card operating conditions sampled at 250 ms intervals.
  They include setup and waits. Memory utilisation is the fraction of
  sampling time with memory activity. It cannot directly measure GB/s.
  The GPU reached 93 °C during the matched Vulkan runs. Clocks varied
  between operating states. No clock, power or driver changes were made.
