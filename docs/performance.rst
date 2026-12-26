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
