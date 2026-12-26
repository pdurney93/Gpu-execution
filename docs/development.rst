Development and releases
========================

The default Cargo workspace selects five platform crates. The importer
translates Warp syntax, the compatibility crate exposes the Python bridge,
and the execution engine, macros and intermediate representation provide
the runtime. Model-specific solver crates stay outside the Python package.

Local checks
------------

.. code-block:: sh

   cargo test --locked --features warp,views
   cargo run --locked -p gpu-execution --example affine -- cpu
   bash platform/check-standalone.sh

The standalone script requires Bash, a Python environment with venv and pip,
and a Vulkan software driver. Use Python 3.12 for the pinned validation
dependencies. It exercises Rust, the installed Python module, CPU and
software Vulkan paths. From a Git checkout, ``bash platform/validate-export.sh``
repeats validation against an export of HEAD.

Build a distribution
--------------------

Use a clean tree and empty output directory. Build docs with Python 3.13+.

.. code-block:: sh

   python -m pip install build twine -r docs/requirements.txt
   python -m build
   python -m twine check --strict dist/*
   sphinx-build -W --keep-going -b html docs docs/_build/html

The build creates a source archive and a wheel built from that archive.
Install the wheel into a fresh environment and invoke the runner from
outside the checkout with the importer override unset. Check both the
first build and reuse of the cached extension.

Release criteria
----------------

Record the source revision, dependency lockfile, artifact digests and
validation results. Before claiming hardware support, run a representative
workload on each target adapter with GPU-only enforcement. Compare to a
reference implementation, record numerical tolerances and inspect launch
evidence. The software Vulkan suite alone cannot qualify a physical driver.
