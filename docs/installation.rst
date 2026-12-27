Install and verify
==================

Prerequisites
-------------

For source builds, use CPython 3.10 or newer, Python development headers, a current stable
Rust toolchain with Cargo, a C++17 compiler and a system linker. On
Debian or Ubuntu the system packages include ``python3-venv``,
``python3-dev`` and ``build-essential``. Check that ``rustc --version``
and ``cargo --version`` work in the shell used to run Python.

For Vulkan install the loader and a driver for the selected adapter.
On Linux, Mesa's software driver is useful for testing without a GPU.
The CPU example needs no Vulkan driver, CUDA toolkit or NVIDIA Warp.

Install a native wheel
----------------------

Choose the Linux x86-64 or Windows x64 artifact from the standalone CI
run. Install its wheel in a fresh CPython 3.10+ environment. NumPy is the
Python runtime dependency. A compatible Vulkan loader and driver are needed
for Vulkan. CPU operation and the bundled compiler require no CUDA toolkit.

.. code-block:: sh

   python -m pip install /path/to/gpu_execution_warp-0.5.0-cp310-abi3-linux_x86_64.whl
   gpu-execution qualify --device cpu --output cpu.json

On Windows use the wheel ending in ``win_amd64.whl``. The Linux wheel
targets Ubuntu 24.04 x86-64 and glibc 2.39. CI checks the glibc symbol
versions of the Rust extension and both executables. This wheel carries
the Linux platform tag without a manylinux guarantee. Check your local
version with ``getconf GNU_LIBC_VERSION``. On older distributions, install
from source to link against your system libraries.

The default runner uses the portable Rust engine first. If a selected
definition requires AOT, the runner announces the change and uses Cargo
when available. Explicit portable mode rejects unsupported kernels.
For model repositories, see :doc:`qualification`.

Build a native wheel locally with ``GPU_EXECUTION_NATIVE_WHEEL=release python
-m build --wheel``. Omit that environment variable for the source wheel.

Install from source
-------------------

Start in the project root. Use a dedicated virtual environment because
both this distribution and NVIDIA's ``warp-lang`` install the name ``warp``.

.. code-block:: sh

   python3 -m venv .venv
   . .venv/bin/activate
   python -m pip install .
   gpu-execution run . --entry platform/affine.py --device cpu

From a wheel
------------

In a new environment, point pip at the downloaded wheel.

.. code-block:: sh

   python -m pip install ./gpu_execution_warp-*.whl

The wheel bundles source for all five engine crates. It works outside
the source tree. The first command builds the importer. The first run of
a new kernel set compiles a native extension. Allow network access to
the Cargo registry or provision its dependencies in advance. Keep the
toolchain installed for later builds.

Verify a launch
---------------

The example above should print the Rust implementation, CPU device and
four values equivalent to ``[1, 4, 7, 10]``. With a wheel alone, save this
example as ``affine.py`` and run
``gpu-execution run . --entry affine.py --device cpu``.

.. literalinclude:: ../platform/affine.py
   :language: python
   :start-at: import sys

List devices with ``gpu-execution devices``. Repeat with
``--device vulkan-software`` for a software Vulkan test, or with
``--device vulkan:0 --gpu-only`` for a physical adapter.
