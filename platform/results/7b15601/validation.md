# Warp core validation on CPU and software Vulkan

Engine `7b156011c61a8325690dcbc233fd3fe19448a15d` on standalone-gpu-platform. Upstream `f4c57f26f1e3936a89afd283e39fcabf6d548dc7` from NVIDIA Warp 1.17.0. [Reproduction instructions](../../ACCEPTANCE.md).

## What changed

The [initial inventory](../core-1.17.0-9793c3a.json) translated 49 definitions, and the [previous run](../8310d9c/validation.md) validated 47 on llvmpipe. This revision implements the remaining three operations in the checked device interpreter. The three fixtures matched every reference array element exactly.

| Original kernel | Device work | Software dispatches |
|---|---|---:|
| example_mesh.py / simulate | Closest triangle, barycentric coordinates and angle-weighted normal signing | 10 |
| example_mesh_intersect.py / intersect | AABB iterator and triangle separation tests with coplanar axes | 10 |
| example_nvdb.py / simulate | Inverse map, signed voxel keys, sparse tree lookup, trilinear interpolation and gradient | 10 |

The NanoVDB loader decompresses and validates the float tree on the host and uploads it once. Device code computes every sample. The point and AABB queries scan resident triangles. No geometry is downloaded for these queries. Each of the three checked launches reported one 8-byte status readback before the explicit fixture readback. The NanoVDB launch also copied 10,834,480 bytes device to device, primarily to stage the tree in the interpreter input bank. Avoiding this copy and replacing linear triangle traversal with a resident acceleration hierarchy are outstanding performance tasks.

## Measurement scope

The inventory independently checks the 21 original file digests as a set and enumerates all 50 decorated definitions. The driver uses NVIDIA Warp CPU reference processes and separate standalone candidate processes. The FDTD rows include grid sizes 9, 13 and 17 and require all variants to pass. Each variant counts once toward the corresponding kernel, with no pooling across adapters. The full build used 45 definitions and three separate builds of the five FDTD definitions. Unresolved mutable globals require explicit specialization.

The [CPU JSON](cpu.json) and [software Vulkan JSON](vulkan-software.json) contain traces, comparison metrics and per-configuration results. Use each row's result for isolated validation. Static inventory fields left null are unknown. [CPU CSV](cpu.csv) and [software Vulkan CSV](vulkan-software.csv) each contain 50 rows. Dispatch counts include the device work of the isolated launch, excluding fixture setup and array readback.

## Measurements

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
Software Vulkan numerical passes:  50/50
CUDA numerical passes:              0/50
Physical Vulkan numerical passes:   0/50
ROCm numerical passes:              0/50
Unsupported kernels:                0/50
Numerical failures:                 0/50
Skipped kernels:                    0/50
```

Physical counts represent available evidence only. The three final counts describe the attempted development suites. Software Vulkan used 35 compiled and 15 checked interpreter paths. CPU used 35 compiled, 10 checked block and five interpreter paths. Neither run used physical GPU-only mode.

The FFTs passed their preselected relative row 2-norm bounds against complex128, with maximum candidate relative error below 1.04e-7. Against Warp, 196 forward and 198 inverse components exceeded the ordinary pointwise tolerance on each backend. The FFT records preserve those counts. All other comparisons used the original exact or floating-point criteria.

## Applications and regression tests

One headless application passed on each development backend. [CPU Wave](wave-cpu.json) and [software Vulkan Wave](wave-vulkan-software.json) each ran 9,900 launches. Both grids and XYZ vertices matched the original Warp CPU snapshots exactly at frames 1, 100 and 300. Other complete applications remain unverified here. The isolated runner stubs optional host-only imports and does not test external framework interoperability.

[Regression output](regression.txt) includes signed cells, interpolation across a tile boundary, invalid modes, truncated child references, stale resources, reconstruction and coplanar and noncoplanar triangles. Run the new device tests from the repository root with a configured software adapter.

```sh
DW_TEST_DEVICE=vulkan-software cargo test --locked -p gpu-execution --features vulkan,spatial --test resident_geometry -- --ignored --nocapture
```

## Hardware, distribution and performance

The [adapter](vulkaninfo.txt) is llvmpipe on an Intel Xeon Platinum 8573C with FP32, shaderFloat64 and shaderInt64. The environment exposed no DRM, NVIDIA or KFD device nodes. There are no physical-device traces or performance comparisons. Synchronized wall times include host overhead. Device timestamps, per-kernel compilation time, per-launch memory peaks and five matched warm batches against NVIDIA Warp remain unmeasured.

The [standalone export](export.txt) passed the five-crate and locked dependency checks. The exported validate_native revision resolver read the same engine hash from SOURCE_REVISION. Physical execution of the export remains unverified.

## Outstanding qualification

Run the isolated suite on one physical backend with GPU-only enforcement and independently repeat for other hardware. Verify fallback and transfer behavior under each real driver. CPU and llvmpipe results cannot certify any physical backend. Remaining generalization work includes multi-cursor queries, accelerated mesh traversal, broader degenerate geometry and resource mutation coverage, general checked 64-bit arithmetic, arbitrary tile synchronization and diagnostics beyond the supported format. The fixture results do not establish those capabilities.
