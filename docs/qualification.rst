Compatibility and qualification
===============================

Rust execution paths
--------------------

The native wheels bundle the Rust compiler, device tools and CPython
extension. The portable path lowers typed functions to checked instructions
in memory. It caches the last module and verifies its source, helper
dependencies and package resolution before reuse. Short eligible programs
can lower directly to structured Vulkan shaders at 256 workers or more.
Portable programs with a single loop that reads a chunk bounded by an
array length or a scalar count can also qualify at smaller launch sizes.
The scheduler looks for a minimum immediately after an array size or
integer addition. It allows up to 32,768 instructions per worker on this
path. If the trial runs over budget, the engine discards the staged
results and retries in the interpreter.

For 32 to 65,535 chunks, the scheduler can assign a workgroup to each
chunk of up to 256 elements. It checks that no iteration needs a value
written by another iteration, apart from the running sum. Each lane
computes up to two terms and stores them in shared memory. One lane
adds the terms in the original FP64 order. For 1,024 chunks or more,
simple read-only loops with a single block of up to eight instructions
keep the per-worker schedule to avoid the workgroup barrier.
Unsupported loop shapes also keep the per-worker schedule.
A failed runtime check discards the
staged updates and retries the checked schedule.

At 65,536 workers or more the scheduler also considers loop-free grid
kernels with 32 to 320 instructions and up to 32 registers. It looks for
integer remainder, array reads and array writes. Structured shaders
support up to two FP64 power operations using the same implementation as
the device interpreter. All candidates still undergo instruction and
binding checks. The engine checks completion and ownership before
publishing the results.

Short indirect gathers and tile sums with up to 160 instructions and
24 registers can also use the larger shader budget. The scheduler
considers up to 256 instructions for floating-point atomic sums,
atomic maxima and isolated 64-bit counters. For short vector lookups
with floating-point sums the limits are 768 instructions and 64
registers. The compiler still checks the actual control flow and
bindings before using these paths.

For one isolated FP64
tile sum the scheduler can fuse production and reduction when a single
packet window covers all workers. Each group of 256 must contribute to
its own output. Eight lanes each sum 32 consecutive terms in order, then
one lane adds the eight partials in order. A partial final group folds
only its active lanes. A missing contribution or
unexpected destination triggers a checked retry.

On devices with at least 11 storage bindings, structured shaders can
read up to four nonempty immutable FP64 arrays directly. Extra inputs
use the existing packing logic. Writes remain staged. Devices with fewer
bindings use the checked fallback. If the program always stores to a
write-only FP64 output with one element per worker, the runtime can
skip the initial copy. Every store must then target its own worker's
index. A permutation retries with the original snapshot and checks.

An exact read alias of a staged writer can share the writer's ownership
checks. A conflicting access still triggers a checked retry. A contiguous
Vulkan slice can reuse its packed copy while both the parent and slice
versions match. Mutating the parent through another view invalidates
the cached copy, including during graph replay. CPU and strided slices
continue to refresh on each import.

A verified sum of consecutive 256-element FP64 chunks can bypass the
completion readback. The verifier checks the induction variable, source
access, addition order and output mapping. The runtime checks array
dimensions, scalar count, device and launch size on each invocation.
A short final chunk leaves the unused output tail unchanged.

An isolated 64-bit counter update is handled in the shader when only
worker zero contributes. Any other contributor causes a checked retry.
For an unconditional final FP64 atomic addition, an eligible shader can
emit one contribution per worker into the original ordered reduction.
For one FP64 sum or maximum instruction, a worker may contribute to
up to eight distinct destinations among the first 16 cells. This
includes conditional maxima followed by an early exit. A bit mask
records occupied cells. The shader compacts values in worker order before the
32-way FP64 fold. A fixed bound on the number of contributions lets
the prefix scan run entirely on the device. Only the final writer
claims each destination. A repeated cell in one worker, a packet spill,
a larger index or a conflicting access discards the trial and retries
the original program.
Set ``GPU_EXECUTION_STRUCTURED_SHADER=0`` to compare the interpreter.

**Reusing a checked access pattern**

The first successful structured launch can certify later launches of
the same program. The compiler follows register dependencies through
branches and loops. It requires addresses, branches, tile destinations
and checked integer arithmetic to depend only on the launch size,
shapes, exact integer parameters and unchanged integer index buffers.
A floating-point value that controls any of these decisions prevents
multi-worker replay. This includes a value carried around a loop.
For a single worker, a forward branch may also depend on a floating-point
value if every possible path has proven bounds and only infallible
arithmetic. The verifier checks both paths even when only one ran.

The runtime checks the device, shapes, aliases and index versions on
each call. The program keeps at most 64 access patterns. The cache
contains no user buffers. On the first successful check the runtime
discards the staged result and computes the published result with the
same shader that will handle subsequent launches. This keeps FP64
rounding consistent between the first run and later runs. A cache hit
binds the current values directly and skips the staging copy and
completion readback. The output
remains ordered with subsequent device work. A failed launch or a
discarded optimization never certifies an access pattern.

For an indexed scatter, a stable inverse map groups contributors by
destination. Both the row selector and the destination map must still
match. The direct reduction handles groups of up to 32 terms and keeps
the prior destination value in its original position in the sum.
Larger groups use the ordinary checked reduction.

The ahead-of-time path (AOT) generates Rust for the selected project and
builds a cached extension. Use it for supported explicit adjoints. Both
paths handle typed record overloads and statically bounded kernel factories.
Array storage, validation, scheduling and execution stay in Rust.

.. list-table:: Static translation of the validation snapshots
   :header-rows: 1

   * - Source
     - Definitions
     - Rust AOT
     - Portable
   * - DarcyWarp
     - 463
     - 463
     - 463
   * - FloodWarp
     - 529
     - 529
     - 529
   * - RichardsWarp
     - 365
     - 365
     - 365

These are package-level definitions, including shared transport code in
each repository. Counts exclude upstream tests. The FloodWarp plan also
checks 19 record overloads. Translation does not verify
runtime parameters or physical GPU execution. The table uses checked mode,
FP64 and no ordered translation. Recompute coverage after a model update.

.. code-block:: sh

   export WARP_CHECKED=1 WARP_FLOAT=f64 WARP_ORDERED=0
   export WARP_IMPORT_ROOTS=/absolute/path/to/package
   warp-import inventory "$WARP_IMPORT_ROOTS" model.json
   warp-import plan --portable "$WARP_IMPORT_ROOTS" > portable.json
   python platform/api_coverage.py --reference-python /path/to/reference/python \
       --output host-api.json model.json

The reference interpreter needs warp-lang 1.17.0. The host comparison
looks up callables recorded by the Rust inventory. It cannot prove argument
compatibility, account for dynamic imports or verify an entire model.
Use an isolated environment for each implementation.

Numerical checks
----------------

Run the following commands in the installed bridge environment. Use a new
output path for each run. No physical adapter is required for the first two.

.. code-block:: sh

   gpu-execution qualify --device cpu --steps 1024 --max-growth-mib 0 --output cpu.json
   gpu-execution qualify --device vulkan-software --reference-python /path/to/reference/python \
       --repeat 5 --steps 256 --max-growth-mib 0 --output mesa.json
   gpu-execution devices
   gpu-execution qualify --device vulkan:0 --steps 256 --output hardware.json
   gpu-execution qualify --device vulkan:0 --steps 256 --baseline hardware.json \
       --max-slowdown 0.20 --max-growth-mib 0 --output repeat.json

The default reference is the Rust CPU backend. Use ``--reference-python``
for independent numerical comparisons. The command checks seeded FP32
and FP64 routing, wetting and drying, mass conservation, checkpoint restore,
a periodic Jacobi solve and its residual history. NumPy checks the equations
inside each subprocess. Repeats must agree exactly on the same device.
The report records the adapter, driver, launch counts, paths, allocation
counters, timings and maximum absolute differences. Physical mode rejects
CPU or software Vulkan execution. The CPU reference runs separately.

Use ``--seed`` and ``--size`` to change the problem. The warm median excludes
the first run and includes NumPy checks and readbacks. Compare the same
device, driver, size, seed and step count under similar load. The growth
budget measures logical device buffer bytes after warm-up. It excludes
driver memory, host objects and compiler allocations.

Graph replay and memory
-----------------------

The Rust graph optimizer pairs adjacent, one-dimensional FP64 pointwise
transforms with a shared intermediate. All three arrays must be disjoint
and cover the launch. The intermediate remains visible. Indirect indices,
branches, atomics, views and overlapping buffers prevent fusion. A trace
replays the original pair to preserve per-kernel evidence. Compare untraced
runs with the native wheel from the project root.

.. code-block:: sh

   GPU_EXECUTION_DEVICE=vulkan-software GPU_EXECUTION_FUSION=0 python platform/benchmark_graph.py
   GPU_EXECUTION_DEVICE=vulkan-software GPU_EXECUTION_FUSION=1 python platform/benchmark_graph.py

Stream handles on a device share its ordered queue. Recording an event
waits for completion. Event timings are synchronized wall-clock milliseconds.
There is no independent stream overlap or CUDA stream pointer. Memory pool
queries expose allocated bytes, high-water mark and scratch retention limit.
The CPU ordered mode described in :doc:`repositories` remains necessary
for launches with intentional dependencies between workers.
