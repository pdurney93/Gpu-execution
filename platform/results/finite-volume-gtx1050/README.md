# Shared direct Vulkan measurements

The GTX 1050 laptop has 4 GB VRAM and an i7-8750H. All results below
use the explicit [Rust finite-volume library](../../../native/rust/vulkan-solver/README.md).
It runs ash command buffers and typed SPIR-V after model preparation.
The checked importer and the CubeCL static solver remain separate routes.
These experiments do not establish cross-vendor or desktop GPU performance.

## Forward results

| Receipt | Workload | Numerical time | Allocated MB | Independent check |
|---|---|---:|---:|---|
| [Primary](primary.json) | 592,515 sites, 590,202 unknowns | 0.494 s | 348.2 | Maximum difference from stored CUDA heads 1.78e-15 m |
| [Dry](dry.json) | 3 × 15 × 23, four transient endpoints | 0.0687 s | 9.2 | Maximum MF6 difference 2.09e-12 m |
| [Freyberg](freyberg.json) | 2,118 unknowns, 25 periods, 40 reaches | 0.704 s | 11.4 | Maximum MF6 difference 0.0524 mm |
| [Lines](compare.json) | 3 × 161 × 257, four transient endpoints | 0.421 s | 111.9 | Independent physical checks on all endpoints |
| [Point](compare.json) | Same input and binary | 7.603 s | 106.0 | Maximum difference from lines 2.55e-10 m |

Warm medians exclude setup, restoration, archiving, downloads of final
fields and independent audits. Primary used three warm repeats and the
others used two. Memory is explicit Vulkan allocation in decimal MB,
including staging. It excludes process memory and driver-private storage.
For the primary, the [earlier graph CUDA, purpose-built Vulkan and shared
CubeCL controls](../reductions-gtx1050/README.md) measured 0.679, 0.489
and 0.499 s. These controls and the new primary were separate runs.

The two 124,131-site runs began with the same dry field and supplied
the same time-dependent source, storage and yield. They used 206 and
3,048 Krylov iterations respectively. The observed factor of 18.1
reflects preconditioner choice and thermal conditions. The point solve
showed software slowdown in 18 samples. Lines are selectable and the
result does not generalize to the static case. The optional independent
MF6 run at 1e-12 closure exceeded the reference driver's 600 s timeout
during step one. **No MF6 pass is claimed for that case.** The repeat
used the unchanged input, original independent physical and local
conservation gates and a direct endpoint comparison.

## Regional replay

| Receipt | Free rows | Newton / Krylov / restarts | Cold solve | Allocated MB |
|---|---:|---:|---:|---:|
| [1503](1503.json) | 1,337,370 | 52 / 1,966 / 54 | 59.43 s | 964.8 |
| [1504](1504.json) | 1,536,322 | 54 / 3,676 / 121 | 122.98 s | 1,107.2 |

These are single cold correctness runs. Both reached 94 °C with
software slowdown. The [driver](../../check_regional_replay.py) checks
the DEM and all input bytes before invoking the shared binary, then
verifies true residuals, work counts and the SHA-256 of the full
checkpoint. Both outputs exactly matched the [independently qualified
reference](https://github.com/pdurney93/DarcyWarp/tree/2e4198052d52769586b2b159605222ea9f1369b9/vulkan/results/regional),
including the 1504 low terms. The 30/30 tight-reference gates for each
belong to those original Rust and native audits. These replays verify
identity and do not count as additional independent qualifications.

## Calibration

The [confined four-step fixture](series.json) agreed with MF6 to
3.58e-12 m. The [convertible four-step fixture](adjoint.json)
had maximum relative field finite-difference error 4.00e-10,
loss derivative error 9.28e-10 and absolute transpose discrepancy
1.78e-10. In both cases the rolling adjoint produced bitwise identical
heads, losses and static gradients to the full sweep. The rolling
mode intentionally omits the tangent and per-step source gradients.

## Reproduction

Read solver_revision and driver_revision in each receipt. Build the
shared crate at the former with locked dependencies and the hydrology
feature. Use a clean DarcyWarp feature checkout at the latter, the
NumPy preparation path, FP64 and MF6 6.6.2. The archived CUDA array and
regional data are external inputs. Use the corresponding model and
hashes in the receipts. For Freyberg run the pinned model's fetch.py
and MF6 before the routing audit. Set the variables below to absolute
paths. Run from the GPU Execution checkout with a Python environment
that supports the independent DarcyWarp auditors.

```sh
export DARCY_FLOAT=float64 DARCYWARP_PREP=numpy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export DW_VK_PCI=0000:01:00.0
python platform/benchmark_transient.py "$DW" "$BIN" compare.json
python platform/check_regional_replay.py "$DW" "$BIN" "$SETUP" "$DW/vulkan/results/regional/1504.json" 1504.json
cd "$DW"
export PYTHONPATH=.
python vulkan/benchmark.py primary.json --binary "$BIN" --reference "$CUDA" --case primary --order auto --repeat 3
python vulkan/convertible.py dry.json --binary "$BIN" --grid 15 23 --dry --transient --mf6 "$MF6"
python vulkan/routed.py "$FREYBERG" freyberg.json --binary "$BIN"
python vulkan/transient_sensitivity.py series.json --binary "$BIN" --shared-k --compare-gradient-only
python vulkan/transient_sensitivity.py adjoint.json --binary "$BIN" --grid 15 23 --convertible --shared-k --compare-gradient-only --fd
```

For the feature checkout's own scripts the raw revision field identifies
the audit driver. It has been renamed driver_revision in the stored
receipts, with solver_revision added from the corresponding clean shared
build. Retain the binary hashes when comparing different builds.

## Reusing a forward trajectory

[Changed directions and observations](sweep.json) exercised the
persistent client on a 3 × 15 × 23 dry-start grid. After an accepted
steady endpoint and three transient steps, one request changed the log
direction, source directions, observations and weights together. It kept
the physical parameters fixed. The accepted heads, new tangents, source
adjoints and accumulated log gradient matched a separately constructed
plan bit for bit. The largest relative directional finite difference
error was 7.37e-10. The loss derivative error was 1.44e-10.

Three alternating repetitions measured 122.28 ms for full replay and
74.10 ms for the two sensitivity sweeps alone. These are wall medians
including IPC and seed replacement, excluding result array retrieval.
Queue submissions fell from 177 to 68. GPU telemetry was unavailable
in this first session client measurement. The larger run uses sampling.

The same direction generator on 3 × 161 × 257 exposed a precision
limit. At the default 1e-11 derivative tolerance the fresh and reused
outputs matched bitwise but the independent transpose test measured
3.50871e-8 absolute discrepancy (1.11450e-8 relative). The required
bound was 2e-9 + 5e-9 × abs(reference), about 1.77412e-8 here. This
is a failed numerical check on both paths. An experimental 1e-13 target
triggered true-residual stagnation. The guard was retained and that
target discarded. The optional 1e-12 setting affects only the tangent
and adjoint solves. No physical gate or verification threshold changed.

Run the small test from the GPU Execution checkout with

```sh
python platform/benchmark_sensitivity_replay.py "$DW" "$BIN" sweep.json --fd
```

The [large sensitivity replay](sweep-large.json) passed at 1e-12 with
3.32e-9 absolute transpose discrepancy. Three alternating repetitions
measured 1.629 s full wall time versus 1.115 s for the new requests,
a 1.46× speedup including transfers. Median submissions dropped from
262 to 133. All fields matched a fresh plan bit for bit. Peak sampled
temperature was 87 °C without reported thermal slowdown. The large case
used physical and transpose checks. Directional finite differences ran
only on the small case.

```sh
DW_VK_TIGHT_DERIVATIVES=1 python platform/benchmark_sensitivity_replay.py "$DW" "$BIN" sweep-large.json --grid 161 257
```

## What to use

Use the typed Rust route when an application can supply Cartesian
faces, schedules and observations. Keep the checked compiler for
general Warp programs, particularly where its rollback guarantees
matter. Keep independent numerical verification in the calling
application. These timings do not imply automatic acceleration of
arbitrary imported models. The next shared primitives worth extracting
are ordered projection with the next dot product, segmented line
factors, gather restriction, and resident observation updates. Measure
those primitives on additional adapters before selecting workgroup
layouts for other vendors.
