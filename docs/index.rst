GPU Execution
=============

Translate supported Warp kernels from a Python project and run them on
CPU or Vulkan. The host program continues to run in Python. The importer
reads kernel definitions and their dependencies, generates Rust and
builds an extension for the selected backend. The extension handles
array storage, launch and synchronization.

.. toctree::
   :maxdepth: 2

   installation
   repositories
   reference
   performance
   qualification
   development

Start with :doc:`installation` to check one kernel on CPU. Follow
:doc:`repositories` to preflight a model and collect execution evidence.
The :doc:`reference` explains the command line and environment settings.

Compatibility boundary
----------------------

The bridge implements a subset of Warp. A successful plan establishes that
selected definitions translate. It cannot verify every launch shape, host
method, device capability or numerical result. Use :doc:`performance` to
design a comparison with the original application.
