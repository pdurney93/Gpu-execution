Run a repository
================

Plan the kernel set
-------------------

Install your application's other dependencies in the environment containing
GPU Execution. If its dependency list includes ``warp-lang``, keep the
original environment for reference runs. Start with a script that exercises
a small, representative input.

.. code-block:: sh

   gpu-execution run ../model --entry examples/run.py --device cpu --preflight

The runner follows ordinary imports from the script directory, repository
root and ``src``. It reads Python syntax without importing the model during
preflight. It includes conditional imports, so a plan may contain unrelated
solvers. Review the selected count and any file, line and kernel errors.

Select dynamic imports
----------------------

If the script discovers kernels dynamically, provide their source files.
Each ``--source`` path is relative to the model root. This replaces automatic
discovery. Repeat ``--kernel`` to limit the selection. Use the full name
printed by the plan for a nested definition.

A JSON manifest makes a selection reusable. Save this example as
``affine.json`` in the project root.

.. code-block:: json

   {"sources": ["platform/affine.py"], "names": ["affine"]}

.. code-block:: sh

   gpu-execution run . --entry platform/affine.py --manifest affine.json --device cpu

Include every kernel needed by the chosen workload, including device-specific
branches. A launch of an excluded definition fails.

Execute and collect evidence
----------------------------

.. warning::

   Running a repository executes its Python code with your permissions.
   Use trusted repositories, dependencies and compiler tools.

.. code-block:: sh

   gpu-execution devices
   gpu-execution run ../model --entry examples/run.py --device vulkan:0 \
     --gpu-only --stats counters.json -- --steps 5

The runner changes directory to the model root. Arguments after ``--``
go to the script. The stats file is relative to the original directory.
Use a new path on each run. With ``--gpu-only``, the runner requires
physical device launches, checks completion and rejects skipped launches.
The Python host still runs on the CPU.

Inspect limitations
-------------------

* The runner enables checked translation and disables the ordered fallback.
  Unsupported constructs fail preflight. A plan does not validate Python
  host calls, driver features or input-dependent paths.
* Launch collectives with the required block size. Recognized ballots
  need complete blocks. Uniform barrier loops operate on one 32-lane warp.
  Arbitrary CUDA source in native helpers is unsupported.
* A literal ``WP_FLOAT = wp.float32`` selects single precision when
  unambiguous. Mixed or dynamic aliases default to double precision for
  planning. Use ``--precision`` to select explicitly. Check that the target
  adapter supports the required arithmetic.
* Parallel reduction order can affect floating-point rounding. Compare
  outputs with tolerances appropriate to the model and precision.
