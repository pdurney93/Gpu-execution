# FloodWarp `dev` implicit / semi-implicit validation (2cfb777)

Engine code commit tested: `2cfb7771b0bfecd9a63d90c8d21bb46e49ed55a8` (`C`) on `standalone-gpu-platform`, descended from `b0d2dd6` via `a39dfa0` (allowlist build support), `9cbbad6`/`befd8e6`/`5a5c50b` (struct row helper overload support plus exact transcription fixups) and `2cfb777` (shape-only array layout metadata). FloodWarp tested: `https://github.com/Lincoln-Environmental/floodwarp` branch `dev` at `702f1b1e577822534adecbacc3862561b2f753ef` (FloodWarp's README names `implicit_gravity=True` "Semi-implicit gravity … on dev").

Every bridge test and model run reported below ran fresh on a clean checkout of `C` (`git status --porcelain` empty), with `target/debug/warp-import` rebuilt at `C` and verified by `strings` to embed `2cfb7771b0bfecd9a63d90c8d21bb46e49ed55a8` with **no `-dirty` suffix**, using fresh per-suite `GPU_EXECUTION_CACHE` directories. Every bridge pytest session ran through a wrapper that started a device kernel trace before `pytest.main` and asserted after completion that the trace is non-empty, every row has `backend == "vulkan"` and `software is True`, and `engine_commits == ["2cfb7771b0bfecd9a63d90c8d21bb46e49ed55a8"]`. Raster model runs asserted the same per-row provenance and recorded it in their JSON files. Results from earlier commits, intermediate transcription commits, and local `-dirty` runs are **not** attributed to `C`.

This report is added by a later documentation-only commit `D` on top of `C`; `git diff 2cfb7771b0bfecd9a63d90c8d21bb46e49ed55a8 D --stat` touches only `platform/results/2cfb777/validation.md`.

## Environment and evidence boundary

- Adapter and driver: Mesa `25.0.7-2~bpo12+1` lavapipe, `libdrm2 2.4.123-1~bpo12+1`. Trace `driver` field: `llvmpipe Mesa 25.0.7-2~bpo12+1 (LLVM 15.0.6)`. Every trace row has `device == "vulkan-software"`, `backend == "vulkan"`, `software: true`, `source_commit == "702f1b1e577822534adecbacc3862561b2f753ef"`.
- Software Vulkan (`device="vulkan-software"`) is **CPU emulation (`software: true`), not physical-GPU execution**. No physical GPU exists in this sandbox and no physical-GPU or CUDA pass is claimed. On the compiled `C` bridge `warp.so` (loaded from `/tmp/caches/c4-raster/.../warp.so`), `wp.get_device("vulkan-software")` reported `is_cpu == False`, `is_cuda == False`, and hardware-only selector `wp.get_device("vulkan")` raised `ValueError: Vulkan unavailable, 0 hardware Vulkan adapters visible` (no silent fallback to lavapipe). Loader `GPU_EXECUTION_GPU_ONLY=1` also rejects `vulkan-software` in `platform/python/warp.py`.
- `XDG_RUNTIME_DIR=/tmp/xdg-runtime` (mode `0700`); system `/usr/share/vulkan/icd.d/lvp_icd.json` active (`VK_ICD_FILENAMES` unset).
- Python: CPython `3.14.11`. Reference oracle (`/tmp/fw-ref`): NVIDIA `warp-lang==1.17.0` on device `"cpu"`, `numpy==2.3.5`, `scipy==1.16.3`, `numba==0.67.0`. Candidate drop-in interpreter (`/tmp/fw-drop`): `numpy==2.3.5`, `scipy==1.16.3`, `numba==0.67.0`, `pytest`, `shapely`, **no `warp-lang` installed** (distribution absent), and `import warp as wp` loads `gpu-execution-warp` via `site-packages/warp.py` then replaces `sys.modules['warp']` with the compiled Rust bridge `warp.so`. Build target for `GPU_EXECUTION_DEVICE=vulkan-software` is `vulkan`; runtime device selector is `vulkan-software`.
- Standard compiler/runtime flags unless noted otherwise: `WARP_FLOAT=f64`, `WARP_CHECKED=1`, `WARP_ORDERED=0`, `WARP_IMPORT_ROOTS=/tmp/floodwarp/src/floodwarp`, `PYTHONPATH=/tmp/floodwarp/src:/tmp/floodwarp`. Cargo builds were serialized (`CARGO_BUILD_JOBS=1`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_PROFILE_DEV_CODEGEN_UNITS=32`) inside a cgroup with `memory.max=3.1 GB`, `memory.high=max`, plus a 4 GB swapfile. Across the C4 runs `memory.events` reported `oom_kill 0`.

## Unmodified tests and provenance of allowlists

Six FloodWarp test files and `tests/local/conftest.py` were copied to `/tmp/dev-tests/` and verified `sha256`-identical to the FloodWarp `702f1b1` checkout: `test_hancock_pressure.py`, `test_hancock_local.py`, `test_warp_gravity.py`, `local/test_pressure.py`, `local/test_auto_switch.py`, `local/test_flow.py`. **No assertion, tolerance, conservation check or rollback check in FloodWarp or its tests was modified.** The only test-harness change was `/tmp/dev-tests/conftest.py` replacing the `device` fixture body (which returns `"cuda:0"` only when `wp.is_cuda_available()`, else `"cpu"`) with `return os.environ.get("DEV_TEST_DEVICE", "cpu")`, so the unmodified tests execute on `device="vulkan-software"` with `DEV_TEST_DEVICE=vulkan-software`.

`WARP_ONLY_KERNELS` is a compile-time kernel-name filter in `warp-compat/build.rs`: all files in `GPU_EXECUTION_SOURCES` are still parsed, audited and resolved for `@wp.func` helpers, `@wp.struct` layouts, constants and cross-module imports, but only definitions whose `finding.name` is listed are emitted into the compiled extension. Unselected kernels are absent from the registry and raise `NotImplementedError: <name>: source is new or changed, rebuild this project's extension` on launch — **there is never a CPU fallback**. Allowlists below were seeded from kernel names actually passed to `wp.launch` while running the same unmodified tests to completion on the NVIDIA Warp 1.17.0 CPU oracle (and common readback kernels `_first`, `_momentum`), then expanded by the `WARP_ONLY_KERNELS` name filter on demand. All five C4 `WARP_ONLY_KERNELS` runs below converged in **a single extension build (attempt 0, zero missing kernel-name lookups)** — auto-expansion was not needed at `C`.

## Engine changes on `standalone-gpu-platform` since `b0d2dd6`

1. `b0d2dd6` (previously pushed): `warp-compat/src/api.rs` `@wp.struct` default factories for Python builtin `int`/`float`/`bool` annotations now use `builtins.int`/`float`/`bool` instead of `numpy.int32`/`float32`, matching NVIDIA Warp struct defaults (`p.numpy_value()` passes `json.dumps` in `Pumps.identity`). This fixed a host-side `TypeError: Object of type int32 is not JSON serializable` failure that previously prevented the pump test from reaching its kernel launch; the same test now fails only on pump kernel translation (below).
2. `a39dfa0`: `WARP_ONLY_KERNELS` build allowlist in `native/rust/warp-compat/build.rs` (with `cargo:rerun-if-env-changed=WARP_ONLY_KERNELS` and an explicit summary warning line), included in the loader cache key `flags` in `platform/python/warp.py`. Added `check_only_kernels` to `platform/test_loader.py`, verifying selected-kernel execution, `NotImplementedError` for unselected kernels, and distinct cached artifacts for two allowlists sharing one cache directory. This keeps generated `warp.so` crates small enough to compile within bounded memory while still auditing full source files for helpers.
3. `5a5c50b` (`9cbbad6` + exact-content fixups `befd8e6`, `5a5c50b`): in checked helper overload resolution (`native/rust/warp-import/src/checked/calls.rs` `accepts`), a struct element loaded from a record array (`p = pumps[i]`, represented as `Value::Row`) is now accepted for a `@wp.struct` parameter annotation in addition to `Value::Object`, using the same strict `std::ptr::eq` class identity check (so a structurally similar but distinct struct type is still rejected). `checked/outline.rs` `compatible` shares helper routines for matching `Value::Row` inputs. Regression test `native/rust/warp-import/tests/row_helper.rs` checks both acceptance of a matching row and rejection of a different struct class. Note: FloodWarp `full_swe_pumps.py` `transfer` still fails deeper inside its `debit` helper on `wp.cast`/`wp.uint64` (below); this change unblocks struct-row helper parameter binding generally, not that specific `debit` body.
4. `2cfb777` (`C`): in `native/rust/warp-import/src/lib.rs`, an immutable rank-1 non-reduction array whose **only** use is `.shape[0]` (`self.lengths`) and which has no element subscript (`indexed` computed before the shape-length bookkeeping insert, and not in `direct`, `neighbours`, or `ranges` read sets) is assigned `Layout::Shaped { rank: 1 }` with `#[independent(1)]` rather than default `Layout::Direct` (which `binding.rs` checks as covering launch dimensions). In `hancock_local.py` `choose(band: _Band, ...)` launched at `dim=1`, `band.cells` has shape `[0]` when `local_capacity_cells == 0` and is only read via `band.cells.shape[0]` (already emitted with a `#[length]` parameter and no `#[covers]` macro attribute), so the host `field.direct` covering check rejected a legal `[0]` array against launch `[1]`. Arrays that are subscripted (`n[i]`, or `if i < n.shape[0]: out[i] = n[i]`) keep `Layout::Direct` covering checks. Regression test `native/rust/warp-import/tests/shape_only.rs` verifies both the independent classification for shape-only arrays and unchanged `Layout::Direct` for indexed arrays. This single bounded change took `tests/test_hancock_local.py` from 19 passed / 1 failed to **20 passed**.

## Verification results at clean `C` on `vulkan-software`

All bridge rows below ran on Mesa 25 lavapipe CPU emulation (`software: true`) and have trace-verified `engine_commit == C` (`launch_count` is bridge `wp.launch_count` for the device; `trace_rows` is the aggregated trace row count).

| Suite (unmodified FloodWarp tests) | Result on `C` `vulkan-software` | Wall time | Launches | Trace rows | Warp 1.17.0 CPU oracle |
|---|---|---|---|---|---|
| `platform/test_loader.py` (loader suite incl. `WARP_ONLY_KERNELS`) | all checks passed (exit 0) | — | — | — | — |
| `cargo test --locked -p warp-import` | **117 passed, 0 failed** | — | — | — | — |
| `tests/test_hancock_pressure.py` | **14 passed, 1 failed, 1 skipped** | 72.93 s | 118,785 | 44 | 15 passed, 1 skipped (15.89 s) |
| `tests/test_hancock_local.py` | **20 passed, 0 failed, 0 skipped** | 76.39 s | 221,907 | 40 | 20 passed |
| `tests/local/test_pressure.py` + `tests/local/test_auto_switch.py` | **18 passed, 0 failed** | 40.83 s | 240,783 | 45 | not separately re-run at C |
| `tests/test_warp_gravity.py` | **2 passed, 0 failed** | 6.67 s | 7,018 | 16 | 2 passed |
| `tests/local/test_flow.py -k "local_pressure or lake_at_rest"` | **1 passed, 1 failed**, 13 deselected | 8.19 s | 21,605 | 31 | 2 passed |

Package-wide audit at `C` (`warp-import audit` on `/tmp/floodwarp/src/floodwarp` with `WARP_FLOAT=f64 WARP_CHECKED=1 WARP_ORDERED=0`): **495 of 548 entries translated** (`332` standard `translated` + `163` `checked_parallel`; 529 definitions plus 19 record overloads), **53 unsupported**, **2 unparsed modules** (`nz/national.py` and `nz/resources.py` using Python 3.14 PEP 758 `except A, B:` syntax unsupported by `rustpython-parser 0.4.0`). Unparsed modules are skipped with explicit warnings in non-strict mode, hashed into loader cache keys, and their kernels raise on launch; `--strict` fails on them.

### What the passing suites exercised (assertions unmodified)

- `test_hancock_local.py` (20/20, matches Warp CPU oracle count): local semi-implicit band subcycling vs native momentum/conservative update, cell release and band rebuild on replay, forcing replacement after restart, whole-grid fallback and return to local band, zero-capacity tiny mask (`local_steps == pressure_steps == 0` and exact mass balance), clipped band mask dilation at edges (`4` shapes), moving band tracking analytic wet-bed shock (transposed and untransposed), shared interface volume/rain/infiltration/restart, explicit substep rejection without double source posting, unsafe/oversize band native-explicit fallback (`2` causes), masked walls and free edge still water, implicit-default and checkpoint distinctness, and graph-matching uncaptured local subcycling. Per-run kernel set: 65 distinct kernels built from 47 `WARP_ONLY_KERNELS` names (0 unsupported selected definitions).
- `test_hancock_pressure.py` (14 passed): masked shoreline lake and disconnected pools, transverse momentum transport (`4` `transpose`/`taper_walls` cases), native explicit front handling (`ritter`, `stoker`, `weak`), pressure forcing receipts and restart, true residual failure retry without committing partial state (`monkeypatch` fault injection), local and global pressure switch agreement against an independent dense solve (`local` False/True), checkpoint/derivative configuration contract (`ValueError` on mixing implicit/explicit and non-uniform/tile configurations), and **full-SWE standing-wave refinement** for `n in (32, 64, 128)` over duration `12.0` s (checks `pressure_steps == steps`, error reduction ratio `< 0.3`, final normalized errors `< 2.0e-4`, and water balance via `_assert_balanced`). The 1 skip is `test_cuda_replay_matches_uncaptured_pressure_and_cpu`, which self-skips because `device.is_cuda` and `is_conditional_graph_supported()` are false — identical to the NVIDIA Warp CPU oracle's 1 skip. Per-run kernel set: 69 distinct kernels built from 50 `WARP_ONLY_KERNELS` names (1 unsupported selected definition, `transfer`, which raised on launch in the pump test; the other 68 kernels ran).
- Local mesh `test_pressure.py` + `test_auto_switch.py` (18/18): 76 kernels compiled from the 9-file source set below (no allowlist needed). Passed moving-water pressure solves with `packed` and `diagonal` preconditioners, subcycled rollback, `auto_switch` compaction/rollback exact state comparisons, step-limit rollback (`assert_array_equal`), and conservation assertions (`< 1e-11`). Compiled 0 unsupported kernels.
- `test_warp_gravity.py` (2/2, matches Warp CPU oracle): validation-only fully-wet `ImplicitBasin` still-lake/dry-guard exact array equality and 5-step standing wave against discrete midpoint frequency (`atol=3.0e-10`), with and without multigrid (`fraction <= 1.01`, mass drift `< 1e-11`, MG vs non-MG difference `< 3.0e-11`). 23 kernels from 18 allowlist names.
- Raster model driver (`create_model(..., solver_method="fv1_hancock", implicit_gravity=..., local_switching=...)`, public `advance(model, end_time=t, use_cuda_graph=None)` at `t = 2.5, 5.0, 7.5, 10.0` s on a `12x16` `dx=dy=5` terrain with `slope=0.01`, Manning `0.035`, rainfall `20/3.6e6`, boundary `qx[:, -1] = 2`):

| Mode | `integration` | `launch_count` | Water residual max (`m3`) | `times`, `depths`, `depth_final`, `series` vs Warp 1.17.0 CPU `.npz` |
|---|---|---|---|---|
| `implicit_local` (`implicit_gravity=True, local_switching=True`) | `local_semi_implicit_gravity_v1` | 2,328 | `1.1102230246251565e-16` | all four arrays bit-exact (`max_abs = 0.0`) |
| `implicit_global` (`implicit_gravity=True, local_switching=False`) | `semi_implicit_gravity_v1` | 2,288 | `1.1102230246251565e-16` | all four arrays bit-exact (`max_abs = 0.0`) |
| `explicit_hancock` (`implicit_gravity=False`) | `unsplit_hancock_strang_drag` | 2,068 | `1.1102230246251565e-16` | all four arrays bit-exact (`max_abs = 0.0`) |

All three used fresh cache `/tmp/caches/c4-raster` and the same 7 source files (86-kernel extension cache entry; explicit mode reused that entry). All traces had `backend == "vulkan"`, `software == True`, `engine_commits == ["2cfb7771b0bfecd9a63d90c8d21bb46e49ed55a8"]`, `source_commit == "702f1b1e577822534adecbacc3862561b2f753ef"`, and `by_path` execution modes only `compiled_device/standard` and `checked_device_interpreter/checked_parallel` (no CPU execution paths). Oracle `.npz` files were generated separately on `/tmp/fw-ref` NVIDIA Warp 1.17.0 `cpu` (independent of engine commit). Driver additionally asserted finite non-negative depths (`min >= 0`) and `resid_max < 1e-9`.

## Failures and unsupported paths at `C` (not concealed, not worked around)

1. **Curve/screw pump `transfer` kernel (`test_pressure_trial_rejection_does_not_double_pump_transfer`, 1 failed in `test_hancock_pressure.py`)**
   - Launch fails immediately with `NotImplementedError` (kernel never executes; no partial pump volume is applied):
     `NotImplementedError: transfer: line 99: record arrays require checked execution and rank one (checked parallel translation failed with debit -> unknown symbol wp.uint64)`
   - Chain: `transfer` (`full_swe_pumps.py:99`) calls `debit` (`fv1_intakes.py:11`). `debit` uses `after = wp.cast(wp.cast(after, wp.uint64) + wp.uint64(1), wp.float64)` to nudge a depth up by one representable ULP when float subtraction rounds down.
   - Verified directly on NVIDIA `warp-lang==1.17.0` CPU that `wp.cast` is **bit-level reinterpretation** (bitcast), not numeric cast: `wp.cast(1.5, wp.uint64)` returned `4609434218613702656` (`0x3ff8000000000000`) and `wp.cast(u + wp.uint64(1), wp.float64)` returned `1.5000000000000002`.
   - Bridge limitation: neither the standard translator (`unsupported call cast`) nor the checked VM implements `wp.cast` float<->`u64` bitcast. In the checked VM, scalar register slots are stored as `f64` with an exact-integer range guard (`<= 2^53`, see `checked/mod.rs`), so a 64-bit IEEE-754 bit pattern (`~4.6e18`) cannot be represented exactly in an `f64` slot. Supporting this safely requires a 64-bit integer/bitcast register path in the checked IR and device lowering — deliberately **not** hacked around by changing semantics or editing `debit`. The same limitation makes `fv1_intakes.py` `withdraw` and `meter` unsupported (also visible in the 53-entry unsupported audit count).

2. **Implicit solute dispersion transport (`test_lake_at_rest_and_motion` in `test_flow.py` failure, after water checks pass)**
   - `local/test_flow.py -k "local_pressure or lake_at_rest"`: `test_local_pressure_wave_convergence` **passed** on `vulkan-software` (local pressure wave convergence criteria unmodified).
   - `test_lake_at_rest_and_motion` passed its water-only lake-at-rest checks (`get_water_depth() + bed` vs `0.2` at `atol=1e-14`, conservative momentum `< 1e-14`) and the first `step_with_receipt` water check (`abs(r.defect()).max() < 1e-14`), then failed at line 63 `a.advance(r, inflow=2.0)` (solute transport): `leaf_transport.py` `_solve_upwind` called `CpuMixture.solve` (`_leaf_cpu.py:105`) launching `_solve`, which is unsupported (`line 40: unresolved local or external constant candidate (checked parallel translation failed with expected numeric value)`; `_solve` uses `wp.where(sweep % 2 == 0, candidate, work)` on 1-D array handles). Separately, `warp.optim.linear.bicgstab` raises `NotImplementedError` on the bridge, so implicit dispersion linear solves via BiCGSTAB are also unsupported. Water-only semi-implicit pressure does not use either path.

3. **Local inertial `li` `LocalInertialSolver.step()` host path with stage/free-outflow boundaries**
   - Driver (`li_dev.py`): `LocalInertialSolver` (`ny=10, nx=12`, irregular bed, interior masked hole, rain `4e-5` m/s and infiltration `1e-5` m/s, `BOUNDARY_FREE_OUTFLOW` and `BOUNDARY_SPECIFIED_STAGE` on `b_qx[:, nx]`), 4 fixed-`dt=0.05` steps plus 8 adaptive `solver.step()` steps, compared in-process against FloodWarp's pure-NumPy `step_local_inertial_numpy` reference.
   - NVIDIA Warp 1.17.0 CPU oracle (`device="cpu"`): completed all 12 steps (`LI-OK`), max difference vs NumPy reference `depth 1.36e-9`, `qx 1.11e-8`, `qy 1.32e-9`.
   - Bridge `vulkan-software` at `C`: failed on the first step inside `step()` at `apply_outflow_limiter_kernel` (`local_inertial_kernels.py:1442`) with bridge checked-VM runtime fault `ValueError: cross-worker read and write conflict` (checked VM fault code 4 in `gpu-execution/src/checked/mod.rs`). `apply_outflow_limiter_kernel`'s docstring argues race-freedom via donor-only face writes, but bridge's checked parallel cross-worker read/write conflict guard flags overlapping worker reads and writes and aborts the launch rather than executing. Running with `WARP_ORDERED=1` at `C` also failed identically because `apply_outflow_limiter_kernel` compiles directly without entering the ordered fallback path (`WARP_ORDERED` is fallback-only in `Compiler::direct`). Earlier FloodWarp `main` `li:host` runs on a simpler scenario passed on `main` at `bcdd477`; that is a different branch/commit and is **not** claimed for `dev` `C`.

4. **Other `dev` gaps visible in the audit**
   - LTS (`lts_*`) kernels in `local_inertial_kernels.py`: 6 kernels fail on unresolved module constant `_LTS_FP32` (`wp.constant(int(WP_FLOAT is wp.float32))`) due to `module_attr` constant-folding limits (module-level `int(...)`/`wp.constant(...)`/`is` folding over `Assign` values not yet supported); `lts_classify_cell_levels_kernel` additionally fails on `int64` atomic/range translation limits, and `lts_momentum` in `enhanced_kernels.py` fails on `wp.atan`.
   - 53 unsupported kernel entries and 2 PEP 758 unparsed files overall on `dev` (explicit rejection on launch; never CPU fallback).
   - `local/test_flow.py` full 15-test file was not run as a full-suite pass; only the two-test filter above was run and reported.
   - Pinned `native/rust/warp-import/tests/flood.rs` ignored tests (`flood_solutions`, `adaptive_restart`) were **not** run on `dev` in this pass (`flood_solutions` tests explicit FV1 scenarios and builds fixed source lists without the allowlist; left unclaimed rather than reported from stale state).
   - Physical GPU (CUDA or hardware Vulkan) execution and CUDA conditional-graph replay remain untested in this sandbox.

## Reproduction environment and exact source/allowlist sets

Common environment:

```sh
export PATH=/root/.cargo/bin:$PATH
export XDG_RUNTIME_DIR=/tmp/xdg-runtime
export GPU_EXECUTION_IMPORTER=/tmp/Gpu-execution/target/debug/warp-import
export GPU_EXECUTION_DEVICE=vulkan-software DEV_TEST_DEVICE=vulkan-software
export WARP_IMPORT_ROOTS=/tmp/floodwarp/src/floodwarp
export WARP_FLOAT=f64 WARP_CHECKED=1 WARP_ORDERED=0
export PYTHONPATH=/tmp/floodwarp/src:/tmp/floodwarp
export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_CODEGEN_UNITS=32
K=/tmp/floodwarp/src/floodwarp
```

Note: `WARP_IMPORT_ROOTS` must be the package directory containing `__init__.py`. In `/tmp/fw-drop`, `gpu-execution-warp` was installed from `./platform/python` (reinstall with `uv pip install --reinstall --no-deps --python /tmp/fw-drop/bin/python ./platform/python` after updating `platform/python/warp.py` so `WARP_ONLY_KERNELS` is included in installed loader cache keys). `warp-lang` must not be installed in `/tmp/fw-drop` (its `warp/` package directory would shadow `warp.py`).

Local mesh run (no `WARP_ONLY_KERNELS`, 76 kernels from 9 files):

```sh
export GPU_EXECUTION_SOURCES="$K/local_fv2.py:$K/local_fv1.py:$K/local_pressure.py:$K/_leaf_pressure.py:$K/_surface_pressure.py:$K/local_subcycling.py:$K/local_active.py:$K/_transport_core/backend/warp_vector.py:$K/_swe_readback.py"
export GPU_EXECUTION_CACHE=<fresh-cache-dir>   # mode 0700
/tmp/fw-drop/bin/python -B -m pytest /tmp/dev-tests/local/test_pressure.py /tmp/dev-tests/local/test_auto_switch.py -q --tb=short --confcutdir=/tmp/dev-tests
```

Raster run (7 files, shared cache across the three modes):

```sh
export GPU_EXECUTION_SOURCES="$K/full_swe_kernels.py:$K/fv2_kernels.py:$K/fv1_plus_kernels.py:$K/hancock_pressure.py:$K/_surface_pressure.py:$K/_swe_readback.py:$K/hancock_local.py"
export GPU_EXECUTION_CACHE=<fresh-cache-dir>
# for mode in implicit_local implicit_global explicit_hancock:
/tmp/fw-drop/bin/python -B <driver dev_raster.py> vulkan-software <out_prefix> <mode>
```

For the four allowlist suites, `GPU_EXECUTION_SOURCES` is colon-separated paths (all relative entries resolved under `$K`; the single absolute path in `test_warp_gravity` resolved as written). Every listed allowlist name was present in those sources and all launched kernels resolved on the first build:

**`test_hancock_pressure.py` (14 relative source files + auto-added `_leaf_pressure.py`, `transport_device.py` = 14 listed below, `WARP_ONLY_KERNELS` 50 names):**

`GPU_EXECUTION_SOURCES` (relative to `$K`):
`hancock_pressure.py:_surface_pressure.py:_swe_readback.py:full_swe_kernels.py:fv2_kernels.py:fv1_plus_kernels.py:full_swe_pumps.py:hancock_structures.py:structure_kernels.py:hancock_local.py:_transport_core/backend/warp_vector.py:_transport_core/transport/warp_multigrid.py:_leaf_pressure.py:transport_device.py`

`WARP_ONLY_KERNELS`:
`begin_hancock,begin_sources,screen,select_step,mark_rows,pack,choose,predict_advection,begin,predict,faces,advance,next_substep,average,assemble_faces,assemble_system,_dot,_sum_partial_f64,_check,select_chebyshev,_diagonal,chebyshev,_coarse,_start,_restrict,_prolong,_smooth,_direction,_product,_correct,midpoint,check_pressure,correct_faces,mark_compressive_stencils,adaptive_predict,donor_budget,limit_donors,euler,validate_trial,end_sources,accept_hancock,finish,contact_faces,_depth,_volume,_sources,snapshot,transfer,_first,_momentum`

**`test_hancock_local.py` (`GPU_EXECUTION_SOURCES` 14 relative files under `$K`, `WARP_ONLY_KERNELS` 47 names):**

`GPU_EXECUTION_SOURCES`:
`hancock_local.py:hancock_pressure.py:full_swe_kernels.py:fv2_kernels.py:fv1_plus_kernels.py:_surface_pressure.py:_swe_readback.py:hancock_structures.py:structure_kernels.py:full_swe_pumps.py:_transport_core/backend/warp_vector.py:_transport_core/transport/warp_multigrid.py:_leaf_pressure.py:transport_device.py`

`WARP_ONLY_KERNELS`:
`begin_hancock,begin_sources,screen,select_step,mark_rows,pack,choose,predict_advection,begin,predict,faces,advance,next_substep,average,assemble_faces,assemble_system,_dot,_sum_partial_f64,_check,select_chebyshev,_diagonal,chebyshev,midpoint,check_pressure,correct_faces,donor_budget,limit_donors,euler,validate_trial,end_sources,accept_hancock,finish,mark_compressive_stencils,adaptive_predict,_coarse,_start,_restrict,_prolong,_smooth,_direction,_product,_correct,_depth,_volume,_sources,_first,_momentum`

**`test_warp_gravity.py` (`GPU_EXECUTION_SOURCES`, `WARP_ONLY_KERNELS` 18 names):**

`GPU_EXECUTION_SOURCES`: `/tmp/floodwarp/validation/warp_gravity.py` plus `$K/_surface_pressure.py:$K/_transport_core/backend/warp_vector.py:$K/_transport_core/transport/warp_multigrid.py:$K/_leaf_pressure.py:$K/_transport_core/transport/adjoint.py:$K/_swe_readback.py`

`WARP_ONLY_KERNELS`:
`_assemble,_rhs,_dot,_sum_partial_f64,_check,_coarse,_start,_restrict,_prolong,_smooth,_direction,_product,_correct,_flux,_commit,_diagonal,_first,_momentum`

**`local/test_flow.py` filter (`GPU_EXECUTION_SOURCES` 15 relative files under `$K`, `WARP_ONLY_KERNELS` 42 names):**

`GPU_EXECUTION_SOURCES`:
`local_fv2.py:local_fv1.py:local_pressure.py:_leaf_pressure.py:_surface_pressure.py:local_subcycling.py:local_active.py:_transport_core/backend/warp_vector.py:_swe_readback.py:leaf_transport.py:_leaf_cpu.py:_leaf_muscl.py:_transport_core/transport/packed_cpu.py:_transport_core/transport/warp_multigrid.py:_transport_core/transport/adjoint.py`

`WARP_ONLY_KERNELS`:
`_begin,_riemann,_draining,_accept,_update,_finish,_load,_solve,_reconstruct,_antidiffusion,_allowances,_ledger,_coeff,_jacobi,batch_dot_kernel,_initialize_tolerance,_face_action,_cell_action,_vcycle,_bicgstab_kernel_1,_bicgstab_kernel_2,_bicgstab_kernel_3,_propose,_start,_faces,_check,_system,_dot,_sum_partial_f64,_links,_refresh,_smooth,_restrict,_prolong,_post,_direction,_product,_correct,_residual,_validate,_advance,_first`

For `li` with `WARP_ORDERED=1`, `GPU_EXECUTION_SOURCES=$K/local_inertial_kernels.py`, `WARP_ONLY_KERNELS` was the 9-kernel seed recorded from `li_dev.py` on Warp CPU (all 9 compiled; `apply_outflow_limiter_kernel` is among them and compiled, then aborted at runtime in the checked cross-worker guard as described above).
