# Fresh CPU and software Vulkan validation (b2cc7be)

Engine `b2cc7be2cddeebd15a8b5c82dbd76878c4dd0e4c` on `standalone-gpu-platform`. Upstream NVIDIA Warp `1.17.0` (`v1.17.0`), commit `f4c57f26f1e3936a89afd283e39fcabf6d548dc7`. All matrices, traces, and application sequences below were executed fresh in this environment on this exact revision. Historical `7b15601` results are not reused or attributed here. `b2cc7be` is a documentation-only commit above `d326365be967c3e543e92d5ce2db29c23f9201d6`; the embedded trace `engine_commit` for every recorded launch is `b2cc7be2cddeebd15a8b5c82dbd76878c4dd0e4c`.

## Environment and evidence boundary

- Software Vulkan adapter: Mesa 25.0.7 lavapipe (`llvmpipe (LLVM 15.0.6, 256 bits)`), driver string in every software-Vulkan trace row: `llvmpipe Mesa 25.0.7-2~bpo12+1 (LLVM 15.0.6)`, runtime `wgpu<spirv>` for the hydrology catchment run. Vulkan device type is CPU; every software-Vulkan matrix trace row has `device: "vulkan-software"` and `software: true`, and every CPU trace row has `device: "cpu"` and `software: false`.
- Software Vulkan is CPU emulation, not physical-GPU execution. No physical-GPU kernel was dispatched and no physical-GPU pass is claimed. `GPU_EXECUTION_GPU_ONLY` was disabled by `accept.py` only for the two explicitly permitted development selectors (`cpu`, `vulkan-software`).
- Mesa driver upgrade: the base system Mesa `22.3.6-1+deb12u2` lavapipe had a JIT defect causing `incomplete checked dispatch` on valid checked-interpreter SPIR-V. Upgrading system `mesa-vulkan-drivers` to `25.0.7-2~bpo12+1` (with `libdrm*` `2.4.123-1~bpo12+1` from Debian bookworm-backports) resolved it with zero repository source changes. Root cause and proof are recorded in `native/docs/audits/2026-12-23/multi-cursor-validation.md`.
- Software runs used `XDG_RUNTIME_DIR` set to a mode-700 directory and no `VK_ICD_FILENAMES` override.

## Reproduction commands

Reference environment:

```sh
python3 -m venv /tmp/warp-reference
/tmp/warp-reference/bin/python -m pip install warp-lang==1.17.0 numpy
git clone --branch v1.17.0 --depth 1 https://github.com/NVIDIA/warp.git /tmp/warp117
test "$(git -C /tmp/warp117 rev-parse HEAD)" = f4c57f26f1e3936a89afd283e39fcabf6d548dc7
```

Candidate environment pinned to `platform/requirements-validation.txt` (`numpy==2.2.6`, `mpmath==1.3.0`, `setuptools==80.9.0`, `wheel==0.45.1`, without `warp-lang`). Reference NumPy in the reference venv was `2.5.5`.

At `HEAD = b2cc7be2cddeebd15a8b5c82dbd76878c4dd0e4c`, with clean working tree:

1. Hydrology: `bash platform/check-hydrology.sh` (system `XDG_RUNTIME_DIR` set), plus `DW_TEST_DEVICE=vulkan-software cargo test --locked -p dw-gpu --features vulkan -- --include-ignored`.
2. Source-only export: `bash platform/validate-export.sh` (archives `git rev-parse HEAD` into a fresh temporary directory, excludes hydrology crates, and runs `platform/check-standalone.sh` inside the export).
3. Importer rebuilt at `b2cc7be`: `cargo build --locked -p warp-import` (ensures the importer's build-embedded commit matches runtime `HEAD`).
4. Fresh isolated 50-kernel matrices with fresh output directories and separate fresh `GPU_EXECUTION_CACHE` directories per run:

```sh
XDG_RUNTIME_DIR=/tmp/xdg-runtime GPU_EXECUTION_CACHE=/tmp/accept-cache-cpu-b2cc7be-r1 \
  /tmp/accept-candidate/bin/python platform/accept.py /tmp/warp117/warp/examples/core \
  /tmp/accept-cpu-b2cc7be-r1 --reference /tmp/warp-reference/bin/python --device cpu \
  --importer /tmp/Gpu-execution/target/debug/warp-import

XDG_RUNTIME_DIR=/tmp/xdg-runtime GPU_EXECUTION_CACHE=/tmp/accept-cache-vk-b2cc7be \
  /tmp/accept-candidate/bin/python platform/accept.py /tmp/warp117/warp/examples/core \
  /tmp/accept-vk-b2cc7be --reference /tmp/warp-reference/bin/python --device vulkan-software \
  --importer /tmp/Gpu-execution/target/debug/warp-import
```

Both `accept.py` invocations exited with status `0`.

5. Wave headless application per `platform/WAVE.md`: original Warp CPU reference (`warp-lang==1.17.0`), native Rust examples on `cpu` and `vulkan-software`, and strict compiled `warp-compat` extensions (`WARP_CHECKED=1 WARP_ORDERED=0`, importer `build --strict` for `cpu` and `vulkan`) run through `platform/wave.py translated ... --trace-against <reference>`.

## Hydrology and export results

- `platform/check-hydrology.sh` Rust tests: **80 passed, 0 failed** across `dw-coupling`, `dw-cli`, and `dw-core`.
- `dw catchment --steps 100 --device vulkan-software --compare-cpu` exited `0` with `agrees_with_cpu: true`:
  - device `vulkan-software`, adapter `llvmpipe (LLVM 15.0.6, 256 bits)`, driver `llvmpipe Mesa 25.0.7-2~bpo12+1 (LLVM 15.0.6)`, precision `fp64`, runtime `wgpu<spirv>`;
  - `steps` 100, `accepted_time_s` ~5.0, `newton_iterations` 100, `batches` 500, `systems` 500 on GPU;
  - `absolute_tolerance` `1e-8`;
  - `max_water_error_m3` `3.930722414224874e-11` (CPU `3.930722414224874e-11`), `max_cell_water_error_m3` `9.114375920660223e-13`, `max_relative_solute_error` `1.9373416664978256e-16`;
  - `max_abs_difference_from_cpu`: `groundwater_head_m` `0.0`, `soil_pressure_head_m` `0.0`, `richards_concentration` `0.0`, `surface_qy_m2_s` `0.0`, `surface_depth_m` `4.85722573273506e-17`, `surface_qx_m2_s` `5.735429492448318e-17`, `groundwater_concentration` `2.0328790734103208e-20`, `flood_concentration` `2.220446049250313e-15`.
- `dw-gpu` with `DW_TEST_DEVICE=vulkan-software --features vulkan -- --include-ignored`: **7 passed, 0 failed** (2 default tests and 5 previously ignored FP64 device tests explicitly executed on software Vulkan). Without `DW_TEST_DEVICE` those 5 ignored tests default to hardware Vulkan and correctly fail with `0 hardware Vulkan adapters visible`; that behavior was preserved, not weakened.
- `platform/validate-export.sh` completed with exit success:
  - `Exported b2cc7be2cddeebd15a8b5c82dbd76878c4dd0e4c` to a fresh temporary directory;
  - archive lockfile contained no `dw-*` application dependencies and workspace member check matched exactly the five standalone crates (`execution-ir`, `gpu-execution`, `gpu-execution-macros`, `warp-compat`, `warp-import`);
  - inside the hydrology-free export, `check-standalone.sh` passed: **159 CPU tests passed / 0 failed / 48 ignored**, **12 software-Vulkan ignored device tests passed / 0 failed** (`checked` 2, `grouping` 2, `resident_geometry` 4, `multi_cursor` 3, `cursor_pool` 1), all isolated Python suites (`test_accept.py`, `test_execution_evidence.py`, `test_gpu_only.py` partial/full, CPU `test_loader.py`, and `test_native_grid.py` 4/4 on both `cpu` and `vulkan-software`), and `check-rust.sh` including the external standalone consumer (`Converted affine on CPU / [1.0, 4.0, 7.0, 10.0]`).

## 50-kernel isolated matrix results

| Metric | CPU (`cpu`) | Software Vulkan (`vulkan-software`) |
|---|---:|---:|
| Original kernels discovered (denominator) | 50/50 | 50/50 |
| Upstream file digests verified | 21/21 | 21/21 |
| Translated definitions | 50/50 | 50/50 |
| `result == "passed"` rows | **50/50** | **50/50** |
| Unsupported / failed / error rows | 0 / 0 / 0 | 0 / 0 / 0 |
| Trace rows with matching `engine_commit` and `completed` | 50/50 | 50/50 |
| Physical GPU kernels dispatched | 0 | 0 |
| Physical GPU numerical passes | 0 | 0 |

Translation paths (identical in both inventories): `standard_parallel` 33, `checked_parallel` 15, `single_invocation` 2. Flags recorded by the harness: `allow_checked = true`, `allow_ordered = false`, `issues = []`.

Execution paths and dispatch totals:

- CPU: `compiled_cpu` 35, `checked_cpu_blocks` 10, `checked_cpu_interpreter` 5; per-kernel `dispatches` sum 51 (min 1, max 2). All 50 trace rows have `backend` CPU, `device` `cpu`, `software` `false`, `outcome` `completed`.
- Software Vulkan: `compiled_device` 35, `checked_device_interpreter` 15; per-kernel `dispatches` sum 294 (min 1, max 44). All 50 trace rows have `backend` `vulkan`, `device` `vulkan-software`, `software` `true`, driver `llvmpipe Mesa 25.0.7-2~bpo12+1 (LLVM 15.0.6)`, `outcome` `completed`, and `adapter` `llvmpipe (LLVM 15.0.6, 256 bits)`. `verify_launch` also checked per-kernel trace schema, `translation_id`, `skipped_launches = 0`, `launches = 1`, and absence of `retry_from` or CPU-reference fallbacks.

Numerical comparisons and FDTD variants:

- All non-FFT fields (including unchanged-input, integer, and transpose exact checks) had `outside = 0` under the preselected criteria (`rtol = 0` for exact cases; `1e-5`/`1e-6` for FP32; `1e-12`/`1e-13` for FP64), with `nonfinite = 0` and `nan_mismatches = 0` across all matrix fields and FDTD configurations. The largest non-FFT `max_abs` among tolerance-checked fields was `6.103515625e-05` (within its field's relative tolerance bound; this was not a bitwise-exact field).
- FDTD (`example_fdtd_3d.py`): all five kernels (`update_h`, `update_e`, `compute_em_energy`, `increment_timestep`, `extract_e_x_center_plane`) passed for every specialized grid size 9, 13, and 17, and row results fold all variants so a failure in any variant fails the row. Global-coefficient specializations used fresh interpreters and `WARP_GLOBALS` JSON maps as in `platform/accept.py`.
- FFT (`fft_tiled`, `ifft_tiled`): both passed the preselected unnormalised-transform criterion of eight binary32 epsilons per butterfly stage on relative row 2-norm against NumPy complex128 (bound `8.58306884765625e-6`). Maximum candidate relative L2 was `1.03818225523311e-7` (forward) and `1.0381822551897809e-7` (inverse) on both backends (reference itself vs complex128 was `1.6945137451020256e-6` and `1.6211750387466268e-6`). Against Warp's FP32 output directly, 196 forward and 198 inverse pointwise components exceeded the ordinary pointwise tolerance (`pointwise_outside` preserved in `fields`, while row `outside` is 0). This count is the same phenomenon recorded in the earlier `7b15601` report; it is reported here from the fresh run's own metrics.

Measurement scope per `platform/ACCEPTANCE.md`: `measurement.stats` covers setup through readback and `launch_stats` covers the traced launch and synchronization; values include host overhead and are not GPU timestamps or per-kernel compiler timings. Dispatch counts above are measured per-kernel launch dispatches and exclude fixture setup/readback.

## Wave application results

- Each run advanced 300 frames at 16 substeps/frame (9,900 kernel launches; trace sums are exactly `wave_displace` 4800, `wave_solve` 4800, `grid_update` 300).
- Original source SHA-256 matched `d07adc9c407b39819dbe50ed8dfaf20f570e2839ea8a2be37939ff0055293cda`. Both translated runs reported `Execution modes standard standard standard` and trace `engine_commit` `b2cc7be2cddeebd15a8b5c82dbd76878c4dd0e4c`; translated `cpu` trace used `adapter: cpu`, translated `vulkan-software` used adapter `llvmpipe (LLVM 15.0.6, 256 bits)` with `software` device verification.
- Translated runs reported `device_stats()` `dispatches: 9902` (9,900 application launches plus 2 setup/validation dispatches), `allocations: 3`, `peak_bytes: 327680`.
- Snapshots at frames 1, 100, and 300 (`frame-{1,100,300}.f32`) are **byte-identical** across original Warp CPU reference, native Rust CPU example, native Rust software-Vulkan example, translated CPU extension, and translated software-Vulkan extension. Identical SHA-256 prefixes of those five snapshot files:
  - frame 1: `aa820eac908dc7a0...`
  - frame 100: `f539384d8499ee11...`
  - frame 300: `bd84d0857fc51d7f...`
- All nine field comparisons in each translated `comparison.json` reported `max_abs = 0.0`, `rms = 0.0`, `validated = true`.

## Raw artifacts and integrity digests

Full raw matrices (`cpu.json`, `vulkan-software.json`), CSVs (`cpu.csv`, `vulkan-software.csv`), Wave `comparison.json` files, the catchment JSON line, `SHA256SUMS`, and logs are packaged in the accompanying artifact-library bundle `gpu-execution-b2cc7be-validation-raw.zip` (not committed into Git to avoid multi-hundred-kilobyte generated JSON diffs; committed history is kept to this report and the linked audit note). Individual SHA-256 digests of the raw files:

```text
a692f2449aa669875613bcc5899bb560a1639af7ed861c55a14cf52e1434b495  cpu.csv
0dba3157c97250ee83f3a0740e34f081574af9c0deefcaa48cd91b2f322c4eec  cpu.json
c241ea1f6630ad440fd7e2a494546a3335d7445425a2932ae6c2b40c90aa69b5  hydrology-catchment-vulkan.json
eff74988c9f67bf1d288f726d0c8a6ac7a9599f097f808ea47288fd0a1cc1489  vulkan-software.csv
97425d2e6ae86dc077cde019f8d4d6b0e8ff48300ffd3aeb3cc37499c89517d5  vulkan-software.json
51b6031701e8bb30cb5c77c9fb6bdde6aba03833b732f93e906afa5ed8f91b70  wave-cpu.json
2ae41191403e358293a4b4e9b33f8deed8343e5f53e2106440ebe3f364c098fd  wave-vulkan-software.json
```

## Remaining unqualified items

- Physical GPU hardware qualification (`cuda:0`, `arc`, `vulkan:N`, `rocm`) has not been run and is not claimed; 0 physical-GPU kernels were dispatched.
- Mesa 22.3.6 lavapipe software Vulkan is still affected by the driver defect; software-Vulkan passes above are specific to Mesa 25.0.7 lavapipe.
- CI workflow execution on GitHub remains unclaimed (branch still lacks `.github/workflows` and OAuth `workflow` scope). Local `check-standalone.sh`, hydrology checks, source-only export validation, 50-kernel matrices, and Wave sequences were all executed directly in this environment.
