# Warp 1.17.0 isolated validation

Engine `8310d9c227b5a792cf1ce57359d04ee57c8cc0be` on standalone-gpu-platform. Reference source `f4c57f26f1e3936a89afd283e39fcabf6d548dc7`. The pinned directory digest covers 21 files including two without kernels. The reference uses NVIDIA Warp 1.17.0 on CPU. [Rerun instructions](../../ACCEPTANCE.md).

## Baseline

The initial tip was 9793c3a. Committed scans at 2a48371 and d30ece2 translated 34 and 26 kernels. Rebuilding at the initial tip yielded 49 CPU builds and one unsupported definition, process_queue, due to integer printf. The Vulkan build stopped at a CubeCL integer type mismatch in neighbours. See the [baseline inventory](../core-1.17.0-9793c3a.json).

## Results

```
Original kernels discovered:       50/50
Successfully translated:           50/50
Rust CPU compiled:                 50/50
GPU host code compiled:            50/50
Physical GPU kernels dispatched:     0/50
Physical GPU numerical passes:      0/50
Native compiled GPU passes:         0/50
Checked GPU interpreter passes:     0/50
CPU numerical passes:              50/50
Software Vulkan numerical passes:  47/50
CUDA numerical passes:              0/50
Physical Vulkan numerical passes:   0/50
ROCm numerical passes:              0/50
Unsupported kernels:                3/50
Numerical failures:                 0/50
Skipped kernels:                    0/50
```

Physical counts represent available evidence. All physical qualifications are unverified. The final three counts describe software Vulkan. Three fixtures stopped before comparison. The build count covers 45 definitions in one extension and five FDTD definitions in separately specialized extensions. Without explicit globals the importer rejects three definitions.

[CPU](cpu.json) and [software Vulkan](vulkan-software.json) include field metrics and traces. Each row's result records the isolated comparison. Null static inventory flags carry no execution claim. CPU paths comprised 35 compiled, 10 checked blocks and five checked interpreter results. Software Vulkan paths comprised 35 compiled and 12 checked interpreter results. The original Wave application passed separately on CPU with zero maximum absolute error across both grids and vertices at frames 1, 100 and 300. See [all nine field comparisons](wave-cpu.jsonl). Complete applications demonstrated here total one on CPU and zero on physical GPUs.

## Hardware and distribution

The machine exposed an Intel Xeon Platinum 8573C and no NVIDIA, DRM or KFD device nodes. The [Vulkan adapter](vulkaninfo.txt) was Mesa llvmpipe, a software CPU implementation with FP32, shaderFloat64 and shaderInt64. No physical trace is available.

The export script verified the locked dependency tree and exactly execution-ir, gpu-execution, gpu-execution-macros, warp-import and warp-compat. The exported validate_native revision resolver returned the same 40-character commit from SOURCE_REVISION. Physical standalone execution is unverified.

## Remaining work

* example_mesh.py simulate needs closest-triangle barycentrics and angle-weighted normal signing on device.
* example_mesh_intersect.py intersect needs AABB iteration and triangle intersection, including coplanar cases.
* example_nvdb.py simulate needs device transforms, sparse sampling and gradients. The CPU loader supports a bounded single float grid.
* Ray traversal scans resident triangles linearly. A resident mesh acceleration hierarchy, exhaustive edge and tie cases, concurrent cursors, mutation and lifetime tests remain open.
* General checked 64-bit arithmetic needs an exact integer bank beyond native buffer and opaque handle support. Arbitrary tile synchronization, general printf, imported dynamic dependencies, random-state coverage and the full adversarial matrix remain unqualified.
* Run the remaining headless applications, qualify every physical backend independently and audit transfers and fallback behavior under real drivers.

## Performance

No physical comparison was possible. The synchronized wall times are development telemetry and include runtime overhead. There is no measured speedup, device-only kernel time or cold versus warm comparison. The runner has no same-device NVIDIA benchmark mode. After correctness passes, collect device timestamps, per-launch memory peaks and compiler timings, then run at least five matched warm batches on the same adapter and report medians and dispersion separately from setup and transfers.

## Targeted regression commands

With Python mpmath installed and DW_TEST_DEVICE=vulkan-software the full-range sine test measured 2,305 samples against a high-precision reference. Maximum absolute error was 2.220446049250313e-16, maximum relative error 4.4080628403744083e-16 and maximum ULP distance 2. This is a sample bound.

```sh
export DW_TEST_DEVICE=vulkan-software
cargo test --locked -p gpu-execution --features vulkan --lib contended_exchange_and_cas -- --ignored --nocapture
cargo test --locked -p gpu-execution --features vulkan --test checked device_sine_range -- --ignored --nocapture
cargo test --locked -p gpu-execution --features vulkan --test portable_native software_vulkan -- --ignored --nocapture
```
