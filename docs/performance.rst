Performance and troubleshooting
===============================

Measure a workload
------------------

Use the same inputs, seed, precision, step count and output checks across
implementations. Record the driver and adapter from ``gpu-execution devices``.
Separate first compilation, first launch and steady-state execution.

#. Run a reference in its own environment and save output arrays.
#. Verify the candidate on CPU. Compare dimensions, integer results,
   floating-point tolerances and any model conservation checks.
#. Repeat on the target device with ``--gpu-only --stats run.json``.
   Record process time separately. Entry timing excludes the initial
   extension build.
#. Use ``--trace trace.json`` on a separate run to locate expensive kernels.
   Synchronizing each launch changes throughput. For microbenchmarks,
   warm up, synchronize after each timed sample and report a median.
#. Repeat after tuning. Accept a new profile only after checking numerical
   outputs and runtime on representative workloads.

For production measurements set ``GPU_EXECUTION_PROFILE=release`` before
starting the process. Keep arrays resident across launches and avoid
reading them back until the host needs the result.

Measure generated kernels
-------------------------

From a source checkout with the package installed, run the following
commands in separate processes. Each JSON report includes synchronized
samples in microseconds per launch. The script checks the FP64 forward
result, accumulated gradients and preservation of external seeds.

.. code-block:: console

   python platform/benchmark_compat.py --device cpu --ordered-sizes 4096 16384 32768
   GPU_EXECUTION_DEVICE=vulkan-software python platform/benchmark_compat.py --device vulkan-software

The ordered test uses a dependent chain of updates on CPU. Compare it
only with the same execution mode. A software Vulkan adapter is useful
for checking dispatch, numerical results and regressions on the same
host. Use the physical adapter for GPU throughput and memory measurements.

Measure a FloodWarp pressure solve
----------------------------------

Use the native release wheel and the FloodWarp checkout at revision
``702f1b1e`` with its numerical dependencies installed. Run each size and
device in a fresh process. Check available device memory before increasing
the grid. The example covers 100,000 cells. Use ``1000 1000`` and
``2000 2500`` for one and five million cells.

.. code-block:: console

   python platform/benchmark_basin.py ../floodwarp --device cpu --shape 250 400 --output cpu.json
   "$WARP_REFERENCE_PYTHON" platform/benchmark_basin.py ../floodwarp --reference --device cpu --shape 250 400 --output reference.json
   "$WARP_REFERENCE_PYTHON" platform/benchmark_basin.py ../floodwarp --reference --device cuda:0 --shape 250 400 --save-depth cuda.npy --output cuda.json
   python platform/benchmark_basin.py ../floodwarp --device vulkan:0 --shape 250 400 --compare-depth cuda.npy --cuda-target cuda.json --output gpu.json

Use a separate NVIDIA Warp 1.17.0 environment for both reference runs.
For a GPU comparison, check that CUDA and Vulkan select the same physical
card. The CUDA run disables backward generation for this forward solve.
The last command checks every depth field against the saved CUDA field
with absolute tolerance 3e-10 and reports the largest difference per run.
The optional ``--cuda-target`` checks the hostname hash, PCI address,
grid shape, saved depth checksum and iteration count. It records
``meets_cuda_target`` when the median Vulkan solve is at least as fast
as CUDA. A ratio above one in ``solve_time_over_cuda`` means the target
was missed. Use distinct output paths per shape. Each sample restarts
a fully wet standing wave,
advances one implicit midpoint step with diagonal preconditioning and
checks the true residual, mean water depth and analytical wave shape.
The warm median excludes the
first sample. Wall time includes resetting state and reading results.
The solver timer (``warm_solve_median_s``) covers synchronized graph replay.
Depth comparisons take place outside both timers. The grid spacing
is fixed, so the wavelength and iteration count can change with grid size.
Compare devices at the same shape. These timings cover the pressure
experiment alone.

DarcyWarp solver comparison
---------------------------

Use the same physical card for CUDA and Vulkan. These commands run the
three-layer masked case with packed FGMRES and K-cycle preconditioning.
They disable CUDA graph capture for the comparison. The reference run
writes active heads for the candidate to check. Use a fresh directory
for each grid and save the CUDA timing before the candidate run.

.. code-block:: console

   "$WARP_REFERENCE_PYTHON" platform/model_workflows.py dw ../DarcyWarp results/medium --reference --device cuda:0 --grid 33 65 --no-cuda-graph --repeat 5
   cp results/medium/dw/timing.json results/medium/dw/cuda.json
   python platform/model_workflows.py dw ../DarcyWarp results/medium --device vulkan:0 --grid 33 65 --no-cuda-graph --repeat 5 --cuda-target results/medium/dw/cuda.json

The optional ``--cuda-target`` compares the host, GPU PCI address, grid,
graph setting, saved heads checksum and iteration histories. It reports
``solve_time_over_cuda`` as the ratio of the two ``median_solve_s``
values and sets ``meets_cuda_target`` for ratios at or below one.
Each synchronized solve excludes model construction and
teardown. The Vulkan dispatch and synchronization counts cover the
whole workflow. A separate verification run collects the kernel trace.
The timed runs exclude that trace and one additional warm-up. Use
``--grid 9 17`` and ``--grid 129 257`` for the other two cases.

Where work is reused
--------------------

* The installed loader caches input discovery and repository preflight
  in its private cache. A repeated scan enumerates the source set, checks
  file contents and verifies import resolution, including previously
  absent candidates. A corrupt scan index is rebuilt. A corrupt native
  extension still fails its integrity check.
* An extension records the kernel bindings found during compilation.
  At import time it checks source and helper contents, precision and
  package paths. If they differ, the compiler translates the module again
  and requires an exact match with a compiled entry.
* A generated kernel reuses its verified program for a given argument
  count and set of active gradients. The cache holds up to 16 signatures
  per declaration. Each launch binds the current arrays and scalars.
* After a successful checked dispatch, eligible FP64 programs can reuse
  the validated access pattern. The cache matches array shapes, alias
  layout, launch size, integer parameters and index buffer versions.
  New FP64 data can use the same pattern when it cannot affect an
  address or a branch. A single worker may also branch on FP64 data
  if the compiler proves every possible access is in bounds.
  Replay binds the current buffers directly and skips the completion
  readback. A changed index buffer needs a fresh check.
* A checked FP64 kernel with one output occupying the whole staging
  buffer can publish the result by exchanging allocations after success.
  Multiple outputs and converted types retain the copy path.

Collective costs
----------------

If a block leader stores a mask that distributes over bitwise OR, each
lane can contribute independently. A zeroed temporary preserves overwrite
semantics. Results reach the destination after successful completion.
Expressions that need multiple rows simultaneously, such as row intersection,
retain ordered block evaluation.

For a uniform warp barrier, all work in one phase finishes before the next
phase starts. With contiguous offset ranges the compiler can skip the
inactive tail of a phase. A dense phase still visits every active lane.

Diagnose a failure
------------------

**A build fails on the first command**
   Verify Cargo, the C++17 compiler, development headers, registry access
   and free disk space. The wheel contains native source. The installed
   package directory can be read-only. The build cache must be writable.

**The wrong warp module loads**
   Inspect ``python -m pip show gpu-execution-warp warp-lang``. Start a
   clean environment if both packages are present. Remove conflicting
   paths from ``PYTHONPATH``.

**The cache is rejected**
   Use a user-owned directory with mode 0700. Avoid symlinks and shared
   writable locations. If an artifact fails its digest check, stop jobs
   using it and remove only the reported entry before rebuilding.

**Preflight succeeds but a launch fails**
   Check the runtime source selection, block size, bounds, array dtype and
   device features. Reduce to a single launch and compare with the reference.
   Software Vulkan can help diagnose shader issues without hardware.
   Its timing gives no physical GPU speed estimate.
