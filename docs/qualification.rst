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
Set ``GPU_EXECUTION_STRUCTURED_SHADER=0`` to compare the interpreter.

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
