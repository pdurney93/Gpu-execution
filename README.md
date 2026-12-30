# GPU Execution

Use the [direct Rust Vulkan finite-volume solver](native/rust/vulkan-solver/README.md)
for production groundwater flow, resident histories and adjoints.
See [architecture and current limitations](ARCHITECTURE.md) and
[physical release measurements](platform/results/darcy-consolidation/README.md).

## Install the direct worker alongside DarcyWarp

Use current stable Rust, glslangValidator, spirv-val and a Vulkan 1.2
driver with shaderFloat64. Run from this checkout in the DarcyWarp dev
Python environment. The direct wheel leaves NVIDIA Warp installed.

```sh
GPU_EXECUTION_NATIVE_WHEEL=direct python -m pip install --no-cache-dir .
export DARCY_FLOAT=float64
python -c "from gpu_execution.finite_volume import executable; print(executable())"
```

```python
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

report = run_mf6_model("model.dw", "results", device="vulkan:0")
```

With DarcyWarp dev installed, use the same interface from the shell.

```sh
dw check --device vulkan
dw prepare path/to/mf6 model.dw
dw run model.dw results --device vulkan
```

The old GPU Execution dw-cli application was retired at ffb541d.
Its final source is available at [5b04ed0](https://github.com/pdurney93/Gpu-execution/tree/5b04ed0/native/rust/dw-cli).
The current model CLI belongs to DarcyWarp.

Use a raw MF6 directory in place of model.dw if desired. Select a physical
adapter with DW_VK_PCI. Normal NPF model construction, solve and
solve_transient_npf use the same direct client on Vulkan. Unsupported
equations raise an error. For native calibration pass
`npf_vulkan_calibration=True` and construct `NPFLinearization` after
acceptance. This also supports steady directed drain planes and their
compensated head checkpoints. See [the original qualification](platform/results/finite-volume-gtx1050/README.md)
for solver controls and cold versus warm definitions.

DarcyWarp TransportSolver and TransientTransportSolver select the
shared FP64 worker on vulkan:0 for SSPRK2 and implicit upwind solute transport, including wet/dry event steps.
HeatSolver and DarcyHeat use the same direct scalar solver for FP64
steady and transient heat with upwind, tvd and mf6_tvd reconstruction on orthogonal grids.
[Application timings and scope](platform/results/darcy-consolidation/README.md)
cover flow, adjoints, solute and heat on the GTX 1050.

## Optional Warp compiler

Run supported NVIDIA Warp kernels from a Python repository on Vulkan or CPU.
The runner follows local imports, translates kernels to Rust and compiles
a Python extension. The Vulkan backend uses CubeCL and SPIR-V. Model code
keeps its existing `import warp as wp` calls.

### Install the importer in a separate environment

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

### Run a Warp repository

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

## Guides

- [Install, run and troubleshoot](docs/index.rst) · [Kernel support and limitations](platform/REPOSITORIES.md)
- [Rust examples and explicit extension builds](platform/README.md) · [Architecture](platform/architecture.md)
- [Acceptance tests](platform/ACCEPTANCE.md) · [Release checks](docs/development.rst)

Build the searchable manual with Python 3.13+.

```sh
python -m pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs docs/_build/html
```

Run `bash platform/export.sh ../gpu-platform` to extract the committed
solver, compiler, guides and standalone checks into a new directory.

[AGPL-3.0-only](native/LICENSE) · [Third-party notices](native/THIRD_PARTY_NOTICES.md)

For native calibration use DarcyWarp solve or solve_transient_npf
with npf_vulkan_calibration=True, then NPFLinearization. Reuse jvp and
vjp on the accepted trajectory. Explicit checkpoint and restore also
support separate forward steps. See [the device checkpoint contract](native/rust/vulkan-solver/README.md#saved-native-trajectory-actions).

## Shallow water

### Resident Rust CPU

Install the [CPU worker](native/rust/surface-cpu/README.md) in a separate
environment with stable Rust and a system linker. The wheel needs no
Vulkan or CUDA installation. This example advances a dam break and
reads the accepted time and water balance.

```sh
GPU_EXECUTION_NATIVE_WHEEL=cpu python -m pip install .
```

```python
import numpy as np
from gpu_execution.surface_cpu import CpuSurface

bed = np.zeros((32, 160))
depth = np.zeros_like(bed)
depth[:, :40] = 0.5
with CpuSurface(bed_elevation=bed, depth=depth, dx=2, dy=2, manning_n=0.03,
                threads=4, execution_mode="auto") as model:
    result = model.run(10.0)
    print(result["time_s"], result["balance_error_m3"], model.metrics())
```

For prepared terrain or a refined mesh, select `device="rust:cpu"` in
[FloodWarp](https://github.com/Lincoln-Environmental/FloodWarp/blob/dev/docs/rust_cpu.md).
See [paired CPU measurements](platform/results/surface-cpu/README.md)
for sparse execution, pressure solves, full-grid timings and derivatives.

### Direct Vulkan

The direct wheel also provides an explicit, GPU-resident full shallow-water
solver using FloodWarp's adaptive MUSCL–Hancock scheme. For example, run a
dam break on a flat bed with reflecting sides.

```python
import numpy as np
from gpu_execution.surface import Surface

bed = np.zeros((32, 160))
depth = np.zeros_like(bed)
depth[:, :40] = 0.5
with Surface(bed_elevation=bed, depth=depth, dx=2, dy=2, manning_n=0.03) as model:
    report = model.run(10.0)
    h, hu, hv = model.get_conservative_state().transpose(2, 0, 1)
```

For graded rectangular cells supply one positive width per column in
`dx` and one per row in `dy`. Either axis may use a scalar. To resume
an accepted FloodWarp Hancock snapshot on either grid, pass
`solver.capture_state()` to `Surface.from_floodwarp`. The new plan resumes
at the saved simulation time. Each call reports both interval steps and
total_steps. Use device checkpoints for further restores in the same plan.

The factory defaults use adaptive slopes and the legacy CFL bound and
proposal. To match an explicit FloodWarp run, pass `limiter="mc"` or
`limiter="minmod"`, `cfl_policy="directional"` or
`timestep_predictor="geometric"` as needed. Snapshot imports apply these
choices automatically.

For steep wet fronts with frequent rejections, try
`timestep_predictor="damped"`. This proposes 0.90 times the geometric
mean of the last trial duration and its midpoint CFL bound. Every trial
still has to satisfy the original midpoint test. Compare hydrographs
and peak depths before switching an established model to a new clock.
A fixed replay that exceeds the bound raises
`gpu_execution.surface.ReplayCFLViolation`. Restore the initial checkpoint
before retrying with an adaptive clock. Keep derivatives on the original
accepted trajectory.

For diagnosis only, set both `DW_VK_PROFILE=1` and
`DW_VK_PROFILE_TRIALS=1`. This prints per-trial Vulkan timestamps in
nanoseconds and forces a fence after each trial. Unset both variables
before benchmarking normal execution.

See [shallow-water qualification](platform/results/surface-gtx1050/README.md)
for the supported inputs, limitations and physical CUDA comparison.
