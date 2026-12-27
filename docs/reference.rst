Command reference
=================

Repository runner
-----------------

.. program:: gpu-execution run

.. code-block:: text

   gpu-execution run REPO --entry SCRIPT [OPTIONS] [-- SCRIPT_ARGS...]

.. option:: --entry SCRIPT

   Python script under REPO. Absolute paths outside the repository are rejected.

.. option:: --device DEVICE

   Select ``cpu``, ``vulkan-software`` or a physical index such as ``vulkan:0``.
   The runner defaults to ``GPU_EXECUTION_DEVICE`` or ``vulkan:0``.

.. option:: --gpu-only

   Require evidence of completed physical GPU launches when running the script.

.. option:: --preflight

   Check selected definitions and exit before importing the application.

.. option:: --source PATH

   Replace discovery with files or directories relative to the model root.
   Repeat for each path.

.. option:: --kernel NAME

   Restrict translation to named definitions. Repeat to add names.

.. option:: --manifest FILE

   Read a JSON object with nonempty string lists ``sources`` and ``names``.
   Its entries add to the individual command line selections.

.. option:: --precision {f32,f64}

   Override precision inference for the plan.

.. option:: --stats FILE

   Write elapsed seconds, device selection, timing mode and device counters.

.. option:: --trace FILE

   Record synchronized kernel timings in JSON. Use a separate file from stats.
   Both paths must be new files in existing directories.

Device commands
---------------

.. code-block:: sh

   gpu-execution devices
   gpu-execution profile --device vulkan:0
   gpu-execution benchmark --device vulkan:0 --family stencil2d --precision f32 --size small
   gpu-execution tune --device vulkan:0
   gpu-execution tune --device vulkan:0 --reset

Benchmark measures candidates. Tune writes the selected device's profile.
Reset clears that profile. Test your workload before deploying a change.

Compiler
--------

.. code-block:: sh

   WARP_CHECKED=1 WARP_ORDERED=0 WARP_FLOAT=f64 warp-import plan platform/affine.py
   warp-import inputs platform/affine.py
   warp-import build platform/affine.py ./affine-extension cpu --strict

Plan reports translation decisions as JSON. Inputs lists compiler
dependencies. Build creates an extension in a new directory. Strict mode
rejects unsupported selected definitions. Use the repository runner for
automatic caching and source discovery.

Environment
-----------

.. envvar:: GPU_EXECUTION_RUNTIME

   Select ``auto``, ``aot`` or ``portable``. A source wheel uses AOT. A native
   wheel supports both paths. Direct Python imports choose the bundled path
   when available. Use ``aot`` explicitly before importing full models.

.. envvar:: GPU_EXECUTION_MEMORY_MIB

   Positive per-session budget for logical device buffers in MiB. Set before
   opening the device. The engine evicts idle scratch first and rejects
   requests over budget. The default has no additional allocation cap.

.. envvar:: GPU_EXECUTION_WINDOW_MIB

   Limit the checked register window for independent device workers. The
   default is 32 MiB. Reductions and queues retain their grouping.

.. envvar:: GPU_EXECUTION_FUSION

   Set to ``0`` before graph capture to keep adjacent transforms separate.

.. envvar:: GPU_EXECUTION_CACHE

   Private directory for native builds and extensions. Defaults to
   ``$XDG_CACHE_HOME/gpu-execution-warp`` or ``~/.cache/gpu-execution-warp``.

.. envvar:: GPU_EXECUTION_PROFILE

   Extension compilation profile, either ``debug`` (default) or ``release``.

.. envvar:: GPU_EXECUTION_IMPORTER

   Optional path to a compatible native warp-import executable. Leave unset
   to build from the installed sources.

.. envvar:: GPU_EXECUTION_DEVICE

   Backend selected before importing warp. Direct Python imports default
   to CPU. The runner sets this to the requested device.

.. envvar:: GPU_EXECUTION_SOURCES

   Files or directories separated by the OS path separator for a direct
   Python import. By default the loader follows local imports from the
   main Python script. For notebooks, test runners and computed module
   names, set this before importing Warp. The repository runner supplies
   its selected files.

.. envvar:: GPU_EXECUTION_GPU_ONLY

   Set to ``1`` to reject CPU and software selections. Use the runner to
   also check the launch evidence at exit.
