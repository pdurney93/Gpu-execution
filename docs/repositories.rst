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

Run an existing Python script
-----------------------------

When you run a Python file directly, the installed bridge follows local
imports from that file. It looks for the nearest project containing
``pyproject.toml`` or Git metadata. Without a project marker, discovery
starts in the script directory. Configure Python's normal import path for
a source layout or install the model in the environment.

.. code-block:: sh

   cd ../model
   PYTHONPATH=src GPU_EXECUTION_DEVICE=cpu python examples/run.py

Discovery recognizes literal calls to ``importlib.import_module`` and
``__import__``, including aliases of the importlib function. It cannot infer
module names computed from input data. For a test runner you can supply
the package, tests and other kernel sources together. For example, on Linux
or macOS, from the model root, run

.. code-block:: sh

   GPU_EXECUTION_SOURCES=src/model:tests PYTHONPATH=src python -m pytest tests

This compiles the selected kernels once and reuses a cached extension.
A changed helper or compiler option invalidates the cache. A fresh process
is required after changing sources.

Select sources explicitly
-------------------------

Supply files or package directories for modules with computed names.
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

Solve a linear system
---------------------

The bridge supports ``warp.optim.linear.bicgstab`` for a single square
``LinearOperator`` with matching one-dimensional float32 or float64 vectors.
The initial guess ``x`` is updated in place. Check the returned residual
against the returned tolerance before accepting a solution.

.. code-block:: python

   from warp.optim.linear import bicgstab

   steps, residual, limit = bicgstab(A, b, x, M=inverse_diagonal, tol=1e-8,
                                     atol=1e-12, maxiter=200)
   if not residual <= limit:
       raise ArithmeticError(f"BiCGStab stopped at step {steps} with residual {residual}")

The solver accepts a diagonal vector or a second linear operator as a right
preconditioner. Its vector updates and reductions run on the selected
device. Scalar checks synchronize with the host. Iteration counts can differ
from NVIDIA Warp. Multiple batches, left preconditioning, deferred solvers
and graph capture of the solve are unsupported.

For restarted GMRES, instantiate a reusable solver. The public call returns
the iteration count, true residual norm and stopping threshold. A subsequent
call can supply another compatible right-hand side or solution vector.

.. code-block:: python

   from warp.optim.linear import GMRES

   solve = GMRES(A, b, x, M=preconditioner, restart=20, maxiter=200,
                 tol=1e-8, atol=1e-12)
   steps, residual, limit = solve()
   if not residual <= limit:
       raise ArithmeticError(f"GMRES residual {residual} exceeds {limit}")

GMRES accepts a single system and an optional left or right
``LinearOperator`` preconditioner. The basis stays on the selected device.
The host performs the small least-squares solve and checks the true residual
at restart boundaries. Private Warp helper kernels, subclass overrides of
``_run`` and CUDA graph optimizations are unavailable.

For particle source offsets, ``wp.utils.array_scan`` accepts separate
equal-length int32 vectors on one device. It checks for negative counts
and overflow before writing the output. Pass ``inclusive=False`` to exclude
the current count from each prefix. Call it outside graph capture.

When a generic kernel copies indexed array elements, the compiler tries
int32 and int64 specializations alongside the floating-point versions.
This keeps integer counts above ``2**53`` exact. Source and destination
arrays with the same generic type must agree on the dtype.

The bridge registers compiled modules ahead of time. ``kernel.module``
returns the module name. ``wp.load_module`` opens the requested devices
and accepts the preload hints ``recursive``, ``block_dim`` and
``max_workers``. A model that constructs a new kernel from source can
use ``wp.Kernel(function, key=name, module=module, source=source)``.
The runtime collects the referenced typed helpers, verifies the generated
program, then dispatches it through the checked engine. It does not call
the Python kernel body. This path requires fixed types. It supports
recorded commands and scalar updates by name.

A pointer obtained from ``array.ptr`` keeps the owning allocation alive.
The bridge accepts byte offsets and positive, non-overlapping byte
strides for matching array types. A numeric struct field can be selected
by its aligned offset and record stride. A raw integer address is invalid.

Launch an explicit adjoint
--------------------------

For a differentiable kernel with one read-only FP64 input and one output,
allocate matching gradient arrays and seed the output gradient. An adjoint
launch adds the vector-Jacobian product to the input gradient. Primal data
stays unchanged. An ordinary store clears the incoming gradient at the
written position. Seed it again when repeating a launch. Unwritten
positions keep their gradient.

.. code-block:: python

   x.requires_grad = True
   y.requires_grad = True
   x.grad.zero_()
   y.grad.assign(weights)
   wp.launch(kernel, dim=x.size, inputs=[x], outputs=[y], adjoint=True,
             adj_inputs=[x.grad], adj_outputs=[y.grad], device=x.device)

Pass ``None`` for each inactive argument. Use ``record_cmd=True`` to
retain the command for repeated calls. A regular assignment consumes the
seed at each written location when the seed is the array's own gradient.
Set ``y.retain_grad = True`` to keep it. Separate seed buffers passed by
the caller remain available for repeated transpose products.

The checked implementation
recomputes each worker's path once per active read and accumulates shared
gradients using reductions. This can be expensive for long loops. Supported
inputs include scalar and vector FP64 arrays. Automatic tape recording,
FP32 adjoints, cross-worker read/write dependencies and graph capture of
adjoints are unsupported. Unsupported operations raise at launch.

Run dependent CPU lanes
-----------------------

Some CPU models use launch order to route values from an upstream cell
to a downstream one. Set ``GPU_EXECUTION_CPU_ORDERED=1`` only for programs
that rely on these serial semantics. Checked CPU workers then see completed
writes from preceding workers and receive a larger instruction budget.
The default catches conflicting accesses across workers. Both modes keep
bounds checks and publish staged writes only after a successful launch.
This setting has no effect on Vulkan. On parallel devices use separate
launches for successive dependency levels.

Inspect limitations
-------------------

* The runner enables checked translation and disables the ordered fallback.
  Unsupported constructs fail preflight. A plan does not validate Python
  host calls, driver features or input-dependent paths.
* In checked mode, kernels defined directly inside a host function can
  use local module imports and statically linked device helpers. Arbitrary
  captured Python values are unsupported.
* Launch collectives with the required block size. Recognized ballots
  need complete blocks. Uniform barrier loops operate on one 32-lane warp.
  Arbitrary CUDA source in native helpers is unsupported.
* A literal ``WP_FLOAT = wp.float32`` selects single precision when
  unambiguous. Mixed or dynamic aliases default to double precision for
  planning. Use ``--precision`` to select explicitly. Check that the target
  adapter supports the required arithmetic.
* Parallel reduction order can affect floating-point rounding. Compare
  outputs with tolerances appropriate to the model and precision.
