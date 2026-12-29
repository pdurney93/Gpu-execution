# GPU Execution

Run supported NVIDIA Warp kernels from a Python repository on Vulkan or CPU.
The runner follows local imports, translates kernels to Rust and compiles
a Python extension. The Vulkan backend uses CubeCL and SPIR-V. Model code
keeps its existing `import warp as wp` calls.

## Install and verify

The Linux and Windows CI artifacts include native wheels with a compiled
Rust engine. The Linux x86-64 wheel targets Ubuntu 24.04 with glibc 2.39.
On older systems use the source build below. Install the wheel in a separate CPython 3.10+ environment
and run `gpu-execution qualify --device cpu --output cpu.json`.
For full model repositories use `GPU_EXECUTION_RUNTIME=aot` with the
Rust build tools below. Vulkan requires a loader and driver. CUDA is optional.

Use CPython 3.10+, current stable Rust with Cargo, a C++17 compiler and a
linker. Keep NVIDIA `warp-lang` in a separate environment. Both packages
provide `warp`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
gpu-execution run . --entry platform/affine.py --device cpu
```

The first run compiles the engine and checks the result `[1, 4, 7, 10]`.
The wheel includes the engine sources, so you can use it outside this
checkout. Cargo downloads dependencies during setup and the first build.
Keep the native toolchain available.

## Run your repository

Install the model's other dependencies in the bridge environment. For a
Python script, the first `import warp` follows local imports and builds the
discovered kernels. The script must be able to import the model as usual.

```sh
cd ../model
GPU_EXECUTION_DEVICE=cpu python examples/run.py
```

For a translation check or device evidence, use the runner from the original
directory. Vulkan uses the installed loader and driver. CPU and Vulkan
execution require no CUDA toolkit.

```sh
gpu-execution run ../model --entry examples/run.py --preflight
gpu-execution devices
gpu-execution run ../model --entry examples/run.py --device vulkan:0 --gpu-only --stats run.json
```

Run only trusted code. A successful preflight covers kernel translation.
Host API compatibility, numerical agreement and accelerator performance
require workload tests. Mesa `vulkan-software` runs on the CPU.

## Direct finite-volume plans

For Cartesian diffusion and repeated sensitivity solves, the
[standalone Rust and ash library](native/rust/vulkan-solver/README.md)
has its own Cargo workspace and a [persistent Python client](platform/finite_volume.py).
It supports scheduled boundaries and storage, optional nonlinear mobility,
directed drain planes, channel chains and shared-parameter gradients.
See the [GTX 1050 evidence and limitations](platform/results/finite-volume-gtx1050/README.md).
Select this route explicitly from the source checkout or standalone export.
The Warp importer and wheel retain their existing dependencies.

## Guides

- [Install, run and troubleshoot](docs/index.rst) · [Kernel support and limitations](platform/REPOSITORIES.md)
- [Rust examples and explicit extension builds](platform/README.md) · [Architecture](platform/architecture.md)
- [Acceptance tests](platform/ACCEPTANCE.md) · [Release checks](docs/development.rst)

Build the searchable manual with Python 3.13+.

```sh
python -m pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs docs/_build/html
```

The full Git checkout includes historical solver crates. From that checkout,
`bash platform/export.sh ../gpu-platform` extracts the committed standalone
sources and tests into a new directory. Python packages include only the
five engine crates.

[AGPL-3.0-only](native/LICENSE) · [Third-party notices](native/THIRD_PARTY_NOTICES.md)
