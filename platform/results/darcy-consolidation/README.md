# DarcyWarp on the GTX 1050 and i7-8750H

## Release controls on the original diffusion grids

[Current control samples](controls.json) use the same three input hashes as
[the historical shared solver qualification](../reductions-gtx1050/README.md#complete-steady-diffusion-through-the-typed-library).
Use these workloads for performance decisions. The small debug check
below only established API compatibility.

| Cells | Newton / Krylov / restarts | CUDA numerical s | Direct finite-volume Vulkan s | CUDA pool / direct buffers MB |
|---|---|---:|---:|---:|
| 592,515 | 7 / 71 / 0 | 0.671 | 0.479 | 474 / 348 |
| 124,131 high contrast | 8 / 145 / 6 | 0.338 | 0.285 | 83 / 64 |
| 2,955,075 | 7 / 79 / 0 | 3.716 | 2.644 | 2,366 / 1,706 |

GPU jobs ran sequentially on the same GTX 1050. The numerical columns
are warm medians after one cold solve, three repeats on primary and
high contrast, two on large. CUDA includes numerical setup and retrieval.
Direct Vulkan includes device assembly and excludes restore and final
download. Host construction and independent verification are outside
both intervals. Process seconds include all trials. Direct verification
is a separate process. Memory counters cover different allocators.

Use Warp 1.17.0, FP64, seed 561, graph replay, nine levels maximum and
restart 24 (16 for high contrast). Each restore starts from the original
field. All final true linear residuals met their targets, local balance
passed and the maximum active head difference was 1.78e-15 m. The
physical gate accepts RMS at most 1e-12 or relative imbalance at most
1e-11, with the head and local tests also required. No sparse recovery
occurred. Direct measurements use the release finite-volume binary on
main with hydrology support, default reduction and the same DWVK0001
input as the shared implementation.

## Small compatibility check

The test used [DarcyWarp dev](https://github.com/pdurney93/DarcyWarp/commit/b47f31fcc26e6e19bacece9f9ed59962dbcbc29f)
and GPU Execution 9b89c28. The three-layer 33 by 49 confined grid
has 4,650 free rows and a masked central column. CPU, CUDA and Vulkan
started from 12 m with the same boundary values, anisotropy and pumping
(seed 561). The convergence target was 1e-11 relative cell imbalance.
The timing includes independent acceptance. Two warm samples follow
verification and warmup. Other compilation and validation jobs shared
the host, so use these as an integration check.

| Engine | Audited solve ms | Warm workflow ms | Krylov iterations |
|---|---:|---:|---:|
| DarcyWarp native Rust CPU, one worker | 94.1 | 102.4 | 43 PCG |
| NVIDIA Warp 1.17.0 CPU | 285.8 | 296.0 | 44 FGMRES |
| NVIDIA Warp 1.17.0 CUDA | 249.2 | 262.6 | 44 FGMRES |
| GPU Execution portable Vulkan, debug build | 954.1 | 969.2 | 44 FGMRES |

The native CPU solver timer alone averaged 49.9 ms. Its maximum
active head difference from CUDA was 3.35e-12 m or less. The workflows
include case generation, model construction and result handling. The
audited solve excludes those stages. Each GPU used six graph solves
and a three-level FP64 packed Galerkin V-cycle with level cap nine.
The device identity matched across APIs on PCI 0000:01:00.0 with
driver 580.196.07. All 2,251 traced launches used physical Vulkan.
The 1e-8 m active-head gate passed. Vulkan took 3.83 times the
CUDA solve time in this debug build.

Run in separate NVIDIA Warp and GPU Execution portable environments
with Python 3.12 and DARCY_FLOAT=float64. Preserve the CUDA timing
receipt before the Vulkan command replaces it.

```sh
export DARCY_FLOAT=float64
dw_case=(platform/model_workflows.py dw ../DarcyWarp)
options=(--grid 33 49 --levels 9 --repeat 2)
"$WARP_REFERENCE_PYTHON" "${dw_case[@]}" cpu "${options[@]}" --reference --device cpu
"$WARP_REFERENCE_PYTHON" "${dw_case[@]}" gpu "${options[@]}" --reference --device cuda:0
cp gpu/dw/timing.json cuda.json
GPU_EXECUTION_RUNTIME=portable "$GPU_EXECUTION_PYTHON" "${dw_case[@]}" gpu "${options[@]}" --device vulkan:0 --cuda-target cuda.json
```

For native CPU, use the same `darcy_case((33, 49))` arrays with
`create_solver(dim=3, device="cpu", formulation="mf6_6_6_2_npf", ...)`,
`build_from_K_fields` and `solve(acceptance_mode="independent",
npf_final_relative_tolerance=1.e-11)`. The native route selects PCG.

The separate direct finite-volume backend passed both release test
configurations in `bash platform/check-finite-volume.sh device` (54 Rust
test executions including shared tests, plus the Python client). This
does not qualify an MF6 translator for arbitrary regional models.
