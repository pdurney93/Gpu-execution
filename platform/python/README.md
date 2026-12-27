# GPU Execution for Warp

Translate supported NVIDIA Warp kernels to Rust and run them on CPU or
Vulkan. The package provides the `warp` module, `gpu-execution` runner and
`warp-import` compiler command.

The Linux and Windows CI artifacts include native wheels with a compiled
Rust engine. The Linux x86-64 wheel targets Ubuntu 24.04 with glibc 2.39.
On older systems use the source build below. Install the wheel in a separate CPython 3.10+ environment
and run `gpu-execution qualify --device cpu --output cpu.json`.
For full model repositories use `GPU_EXECUTION_RUNTIME=aot` with the
Rust build tools below. Vulkan requires a loader and driver. CUDA is optional.

Use a separate virtual environment from `warp-lang`. Install current stable
Rust with Cargo, a C++17 compiler, a linker and CPython 3.10+ with development
headers. The wheel contains engine source. First use compiles native code
and downloads Cargo dependencies. Vulkan also needs a loader and a driver.

From the [project root](https://github.com/pdurney93/Gpu-execution/tree/standalone-gpu-platform)
run the following commands.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
gpu-execution run . --entry platform/affine.py --device cpu
```

For an installed wheel, supply a trusted model directory and its script.
Install the model's other dependencies separately.

```sh
gpu-execution run ../model --entry main.py --preflight
gpu-execution devices
gpu-execution run ../model --entry main.py --device vulkan:0 --gpu-only
```

You can also run a Python script directly. The bridge follows local imports
and recognizes literal module names in importlib calls. Use a package path
for computed names or a test runner. The following examples assume Linux or
macOS, a source layout and the model repository as the working directory.

```sh
PYTHONPATH=src GPU_EXECUTION_DEVICE=cpu python examples/run.py
PYTHONPATH=src GPU_EXECUTION_SOURCES=src/model:tests python -m pytest tests
```

CPU and Vulkan execution need no CUDA toolkit. Reverse-mode differentiation
and arbitrary Python closures are unsupported. Preflight checks static translation. Verify the model's host API usage and
results against a reference before deployment. Use `vulkan-software` for Mesa
CPU emulation. Set `GPU_EXECUTION_CACHE` to a private, writable directory
to relocate the build cache.

[Compatibility and usage](https://github.com/pdurney93/Gpu-execution/blob/standalone-gpu-platform/platform/REPOSITORIES.md)
