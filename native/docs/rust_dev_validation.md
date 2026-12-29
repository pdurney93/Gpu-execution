# Rust CPU verification against dev

> Historical qualification at or before 5b04ed0. The application crates
> and their commands were retired in ffb541d. Use the
> [DarcyWarp CLI and direct worker](../../README.md) for current runs.

> This reference describes the original CPU project. For this checkout,
> start in `native/` and follow the [GPU guide](rust_gpu.md). Historical
> tools and benchmarks link to the original personal fork.

The [current native CPU results](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/review/results.md)
cover the accelerated V and K profiles. The original multigrid timings
below predate acceleration and the additional water balance checks.

This record covers the numerical kernels used by the DarcyWarp development
API at [upstream commit 198deed](https://github.com/Lincoln-Environmental/DarcyWarp/commit/198deedcbc187e7b2cdd0c50cd2d2a4c224f86ff).
Separate tables identify the standalone executable and development API timings.

The test host ran Linux x86-64, Python 3.12.14, Rust 1.100.1, Warp 1.17.0
and MODFLOW 6.6.2. The MF6 executable had SHA-256
`9acdb07cae589555355b5d25b5ec1a7af7a0127ff95339ee14971ec7df6641ab`.
The numerical runs used FP64 unless a case selected a mixed or single
precision path. CUDA was unavailable.

## GPU cycle comparison

- [ ] **High priority.** On the next CUDA host, benchmark tuned V and
  classic K in FP64 before choosing the GPU default or a fallback.
  On the Rust CPU, tuned V was faster on the standard million-cell cases.
  When we increased channel conductivity tenfold, classic K converged
  and tuned V stalled.

Use the [2D unconfined runner](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/working_tests/run_2d_unconfined_warp_vs_mf6.py)
with `ugly_t`, no GHB, seeds 42 and 123, and 250², 500² and 1,000² grids.
For seed 42, multiply conductivity inside the existing diagonal channel
by another 10 on 250² and 500², then by 100 from baseline on 250².
Both CPU profiles failed the last case. Include the 250² ten-week replay.

Compare the [production profiles](rust_cpu.md#solver-profiles) first.
Then hold smoothing, relaxation and restriction constant while varying
the cycle. Test two versus three steady post-sweeps and averaged versus
transpose restriction separately. Record failures and iteration counts.
Check heads, face flows and mass balance against strict MF6 at DarcyWarp
`hclose` values of 1e-4 and 1e-6 m. Report native and strict MF6 timings
separately. Record the GPU model and median of three synchronized solves
after warm-up, with compilation and transfers timed separately.

## Native 2D results

The [standalone command](rust_cpu.md#native-2d-solver) uses Rust for file
I/O, setup, linear and nonlinear iterations, storage, acceptance and output.
An offline release build and its native tests ran with only Rust tools and
the system linker toolchain on the search path. The timed executable also
ran with an empty environment and no helper commands on its search path.
The host had a four-CPU quota. All runs used FP64.

### Steady million-cell model

The [1,000 × 1,000 model](../tests/fixtures/unconfined_2d/truth_1000x1000.npz.lzma)
has 2,998 prescribed cells. All profiles used the same initial head,
conductivity, geometry, recharge and constraints. The reference heads
were compared only after the solve. Times are seconds on a shared Linux
host. The solve includes initialization, the confined startup, all
Picard work, and the final flux audit. Total also includes decompression,
the MF6 head comparison and writing one FP64 NPY file.

| Profile | Workers | Solve | Total | Outer steps | Cycles | Max error vs saved MF6 (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned V | 1 | 7.409 | 7.957 | 6 | 120 | 9.0492e-6 |
| Tuned V | 4 | 2.589 | 3.106 | 6 | 120 | 9.0492e-6 |
| V with input controls | 4 | 3.584 | 4.018 | 9 | 200 | 5.4134e-6 |
| K with input controls | 4 | 10.888 | 11.461 | 9 | 260 | 5.3142e-6 |
| Tuned V with `--hclose 1e-6` | 4 | 3.374 | 3.984 | 8 | 132 | 4.9805e-7 |

The first two rows are medians of three alternating runs each. Solve
times ranged from 7.327 to 7.511 s for one worker and 2.529 to 2.846 s
for four. All six output files were byte-identical. The four-worker median
was 2.86 times faster. The remaining rows are single observations. Other
test work overlapped the tighter run. Use the input-control rows to
compare cycles without changing relaxation or the smoothing work.
The tuned V profile gave up about 3.7 micrometres of maximum head accuracy
relative to K. Its signed free-cell budget discrepancy was 2.49e-8%
and its largest head-equivalent residual was 2.11e-10 m.

The default V profile also passed the active-head test from 50 × 50
through 3,000 × 3,000. Single four-worker solves on 2,000 × 2,000 and
3,000 × 3,000 took 13.07 and 37.58 s respectively. The largest errors
against the corresponding saved MF6 results were 2.84e-6 and 1.60e-6 m.
These checks used uniform conductivity. An irregular grid or a sharp
conductivity contrast can change the best preconditioner.

### MODFLOW 6 timing and precision

MF6 6.6.2 ran as a separate executable. Timing includes its own input
and output and excludes FloPy deck creation. The archived MF6 time of
56.438 s came from the fixture's provenance on a different run. On this
host the original MODERATE setup reproduced the archived heads exactly.

| IMS on the 1,000 × 1,000 model | Outer / inner caps | Outer / total inner used | Engine (s) | Max error vs saved MF6 (m) |
| --- | --- | --- | ---: | ---: |
| SIMPLE stock | 25 / 50 | Exhausted | Failed | — |
| SIMPLE strict | 25 / 50 | Exhausted | Failed | — |
| SIMPLE native closure | 200 / 2,000 | 7 / 3,013 | 68.233 | 3.0580e-4 |
| MODERATE reference | 100 / 500 | 12 / 3,757 | 84.285 | 0 |
| SIMPLE strict closure | 200 / 2,000 | 9 / 7,815 | 165.035 | 6.9358e-8 |

The two SIMPLE retries increased only the iteration caps. Native CG
used 1e-3 m for both head-change tests and an absolute residual threshold
of 0.1. Strict CG used outer 1e-6 m, inner 1e-8 m and `1e-7 STRICT`.
The reference used diagonally scaled CG with outer 1e-6 m, inner 1e-8 m
and `1e-6 RELATIVE_RCLOSE`. The normal runs printed a zero budget
discrepancy at MF6 listing precision. The Rust and IMS residual norms,
stopping criteria and output requests differ. The timings describe this
model and cannot establish a universal speed ratio.

FloPy's original text format rounded 1,996 fixed heads, with a largest
difference of 4.9805e-7 m. Rust preserves the FP64 prescribed heads
exactly. That explains the error floor at the smaller `hclose` in the
first table. The benchmark provides `--full-precision` to write
17 significant digits and require exact reproduction of the input
prescribed heads.

With that option, a readback of the two elevations, both conductivity
arrays, initial and prescribed heads, activity and recharge reproduced
the source arrays exactly. The full-precision SIMPLE runs used the same
200 / 2,000 iteration caps. The following errors are **relative to the
new strict MF6 field**, independent of the rounded reference archive.

| Run | Time (s) | Maximum difference (m) | RMS difference (m) |
| --- | ---: | ---: | ---: |
| MF6 strict, 9 / 7,813 iterations | 170.794 | 0 | 0 |
| MF6 native closure, 7 / 3,013 iterations | 69.371 | 3.058e-4 | 8.104e-5 |
| Rust V, default outer tolerance 1e-4 m | 2.589 | 9.118e-6 | 4.218e-6 |
| Rust V, outer tolerance 1e-6 m | 3.374 | 9.203e-9 | 4.080e-9 |
| Rust V, outer tolerance 1e-8 m | 3.384 | 1.079e-7 | 4.858e-8 |

The timings are MF6 engine time and Rust solve time as defined above.
The closest agreement occurred with the same outer tolerance. MF6 also
has finite iteration error. A tighter Rust solve can move away from
that particular field. Independently recomputing free-cell flow residuals
from the two face directions gave RMS rates of 5.44e-8 m³/day for
strict MF6 and 2.04e-7 and 2.81e-8 m³/day for the Rust 1e-6 and 1e-8
runs respectively. These reruns shared the host with other tests.
The reported agreement is specific to this input and these settings.

Run the following from the repository root. Only the separate MF6 deck
generator needs the Python test dependencies, FloPy and MF6 on `PATH`.

```bash
cargo build --manifest-path rust/Cargo.toml --release --locked
f=tests/fixtures/unconfined_2d/truth_1000x1000.npz.lzma
rust/target/release/dw "$f" --threads 4 --check --hclose 1e-6 --output tight.npy
python -m rust.bench_mf6 --size 1000
python -m rust.bench_mf6 --size 1000 --profiles strict-extended native-extended --full-precision --dw-heads tight.npy
```

Use `--profiles native strict` for the original SIMPLE caps. This returns
a failure status on the million-cell model. Pass `--directory PATH` to
keep the IMS files, listings, binary heads and cell budgets.

### Native weekly run

The 500 × 500 unconfined replay used the existing steady MF6 warm start,
52 seven-day steps, the saved recharge rates, Sy 0.1 and Ss 1e-5 per metre.
The four-worker V solve took 15.55 and 16.53 s in two runs. Their totals
were 19.13 and 20.15 s with the compressed input, reference comparison
and all weekly heads written. A one-worker validation took 40.16 s to
solve. All three produced the same FP64 head file.
The original MF6 transient engine time stored in this separate replay
artifact was 261.24 s. This was a single-layer transient case with
prescribed edges and no general-head boundaries.

* Across 13 million cell-periods, the maximum head difference was
  8.1761e-6 m. Final RMSE was 6.0053e-7 m.
* The [independent audit](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/working_tests/transient_face_flow_audit.py)
  checked 497,503 faces against MF6 FLOW-JA-FACE at each weekly endpoint.
  The largest relative L2 difference was 8.995e-8.
* The native budget discrepancy was 6.021e-6% cumulatively and at most
  3.894e-5% in any period. The existing replay audit, which groups
  prescribed-cell flows differently, gave 5.998e-6% and 3.878e-5%.
  Its largest difference in net rate was 7.46e-9 m³/day. Independent
  integration of specific yield and elastic storage agreed with native
  totals to 4.43e-9 and 1.39e-10 m³/day respectively.

The [native tests](../rust/dw-core/tests/unconfined.rs) include a
saturated analytical parabola with a no-flow gap, wetting and drying
across both contacts, a closed basin, invalid inputs and worker
repeatability. A separate dot-product check covers transpose restriction
on odd and even edges. The [command tests](../rust/dw-cli/tests/native.rs)
exercise the original archive, reference-free input and NPY output.


## Multiple CPU workers

The [full development workflow](rust_cpu.md#run-a-dev-workflow-on-the-cpu)
can use multiple workers on the CPU. The measurements below concern the
Rust kernels selected through the development API. The [dedicated
layered solver](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/benchmark_results/rust_cpu/audit.md) runs separate code.

Both FP32 and FP64 builds type-checked all 468 forward variants.
Of these, 250 allow direct parallel writes, 154 support parallel
calculation with ordered updates, and 64 run serially. These are counts
of compiled variants. Small launches, strided arrays and unresolved
overlaps can also use serial Rust. Dependency-sensitive examples include
lake balances and ordered stream segments. Kernel counts alone cannot
predict the parallel fraction of a particular model.

### One million cells through the development API

The current extension batches classic FP64 K-cycles between fine-grid
checks. A four-worker comparison measured 109.53 s through generated
kernels and 16.20 s with batching. A second batched solve took 15.29 s
and the one-worker run took 26.48 s. All four runs took nine nonlinear
iterations and produced the same million FP64 heads as standalone K,
including the prescribed cells. The SHA-256 of the raw little-endian
head array was `c1d5a963996da962da9b2ca2ff428418842ae2509e2954a3507623148b5806be`.
Use `--compare-kernels` on the command below to check both implementations.

The following table records the earlier development API baseline before
native batching. The [paired FP64 run](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/rust/bench_dev.py) used the steady 1,000 × 1,000
unconfined fixture on a Linux host with a four-CPU quota. The two solves
returned bitwise identical head arrays. Maximum active head error against
the saved MF6 field was 5.3142e-6 m, within the 0.001 m test limit.

| Workers | Solve time | Outer iterations | Relative speed |
| ---: | ---: | ---: | ---: |
| 1 | 176.218 s | 9 | 1.00× |
| 4 | 108.685 s | 9 | 1.62× |

The four-worker solve completed 30,765 direct and 18,472 ordered batches.
This was one warm run per worker count on a shared host. Some test and
compilation work overlapped the single-worker run. The timer covers
`solve` after model construction and a smaller warm-up. MF6 supplied a
reference head field only. Reproduce the comparison from the repository
root with the extension installed.

```bash
DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1 python -m rust.bench_dev --size 1000 --threads 4
```

### Weekly transient groundwater

The four-worker [Picard replay](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/tests/test_unconfined_solvers_500x500.py)
ran 52 weekly periods on the 500 × 500 grid. It passed the strict Picard,
head accuracy, water-balance and production acceptance tests. Each of the
following FP64 arrays was bitwise identical to its saved single-worker
counterpart across all 13 million cell-periods.

* Head
* Total storage rate
* Specific storage contribution
* Specific yield contribution

The convergence flags and nonlinear iteration counts also matched for
each period. The largest absolute final head difference from MF6 was
0.000117097 m and final RMSE was 0.0000330277 m. Comparing 497,503
faces per period gave a maximum relative L2 flow difference of
1.85726e-6. Internal water-balance discrepancy was 0.000199968%
cumulatively and 0.000441129% in the worst week.

The earlier solve took 430.68 seconds and missed the existing 30-second target.
The test suite was running concurrently, so this is an acceptance result
with a timing observation. There was no paired timing run for this case.
The rerun after batching took 412.29 s and reproduced all four stored
fields, the iteration counts and the convergence flags byte for byte.
The native weekly timing above is a separate Picard implementation
compared against MF6. The other regional solvers in the earlier record
were not rerun here.

### Correctness checks

The latest four-worker development run passed 221 tests and 745 subtests
with 29 CUDA skips. It excluded five regional tests. The native suite
passed 22 tests without Python. The overlapping development and integration
checks in `rust/check.sh` passed 117 tests and 116 subtests with three
CUDA skips. The remaining results below describe earlier checks.

All 17 worker tests passed in the FP32 configuration
and separately against the installed Python package in FP64 outside the
checkout. These checks overlap the development run. A separate stress
run reduced the minimum launch size to four lanes for four workers.
It passed 43 tests and 250 subtests covering heat, legacy routing,
unsaturated flow, transport and adjoints, with six CUDA skips. The pool
reported 762,634 direct batches, 37,437 ordered batches and 570 transpose
batches. That threshold override is for testing small fixtures only.

The [worker tests](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/rust/tests/test_threaded_dev.py) compare one, two
and four workers where applicable. They check the following results.

* A 333 × 411 reduction preserves the bits of the serial sum both in eager
  execution and on graph replay. Its three ordered batches include an
  uneven final batch. Strided views and overlapping copies with a
  cross-row dependency take the serial path. A deliberately invalid
  graph raises a worker error on replay. A valid graph then runs on its
  recorded team after the original scope has closed.
* A 4 × 133 × 17 layered NPF solve reproduces the serial heads, face
  rates, cell residuals, tangent and adjoint byte for byte. Its heads
  also match the analytical profile. A dot-product test checks the
  tangent against the transpose.
* The sparse well and recharge comparison checks 70,211 entries with
  repeated destinations. It compares both net source and gross rate.
  The separate transport scatter test has 70,013 entries and checks both
  the forward accumulation and its transpose.
* Explicit SSPRK2 and implicit backward Euler give byte-identical
  transport gradients for 8,509 cells. Advective tracking and the seeded
  random walk give identical positions for 9,023 particles.

The [catchment test](../rust/dw-core/src/land.rs) uses 9,021 surface
cells and 36,084 soil pixels. It checks the worker pool inside a routed
step with and without tracing. Substep counts, face volumes, surface
storage, uptake, soil stores, recharge, delay derivatives and priority
allocation agree with the serial implementation.

## Previous single-worker verification

The remaining results describe the original single-worker development
path. They include a wider set of regional runs than the threaded checks.

| Check | Result |
| --- | --- |
| Kernel inventory | Rust type-checked 468 variants in each of the FP32 and FP64 configurations. This includes both SFR2 routers and the specialized short vertical line sweeps. |
| Development tests with Rust selected on CPU | 183 passed and 745 subtests passed. 29 CUDA tests skipped. Regional comparisons are reported separately below. |
| Rust-specific integration tests | 18 passed, including a separate run from the installed wheel outside the repository with an empty kernel cache. |
| Dedicated Rust library and extension | 13 native library tests passed. The Python regression run passed 97 tests and 116 subtests with three CUDA skips. This run overlaps the integration tests. |

The [integration tests](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/rust/tests/test_dev.py) check that the Rust
selection prevents a Warp launch of a DarcyWarp kernel. They cover heads,
accepted face flows, residuals, the analytical head response to a point
source and its transpose, UZF1, LAK3 and SFR2. They also check implicit
and explicit transport, transposes, mass transfer, advective paths, seeded
random walks, mixed-precision vector operations, strided views and graph
replay. The [development suite](../tests/) covers legacy output records,
native MF6 references, local refinement, heat, transport receipts, restart
and gradient identities. The suite also passed on the default Warp CPU path.

In a separate run, the main test process rejected any direct Warp launch
of a DarcyWarp kernel. It recorded 351 distinct forward kernel names and
16 transpose products. This count groups specializations by function name
and excludes child processes, Rust integration tests and regional runs.
The inventory establishes translation coverage. Numerical validation is
limited to the inputs and overloads actually exercised.

## Steady groundwater

The [field comparison](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/tests/test_comparison_results.py) starts each
K-cycle solve from the DEM and compares the second solve to the saved MF6
field on active cells. The table gives maximum absolute head difference in
metres. The accepted limit is 0.0002 m. Each of the first five grids ran
all four field and boundary combinations.

| Grid | Variable T | Variable T with GHB | Uniform T | Uniform T with GHB |
| --- | ---: | ---: | ---: | ---: |
| 100 × 100 | 0.00003052 | 0.00009968 | 0.00003958 | 0.00006559 |
| 100 × 250 | 0.00008427 | 0.00003901 | 0.00003079 | 0.00005194 |
| 100 × 1,000 | 0.00003853 | 0.00003767 | 0.00003122 | 0.00002738 |
| 250 × 1,000 | 0.00005868 | 0.00006511 | 0.00006486 | 0.00005116 |
| 400 × 400 | 0.00003132 | 0.00008361 | 0.00003699 | 0.00007001 |
| 1,000 × 1,001 | — | 0.00006633 | — | — |

T denotes transmissivity. GHB denotes a general-head boundary. A dash
marks a combination that was not run. The solver and comparison tolerances
were unchanged. These tests compare accuracy, with no timing claim.

The [steady unconfined tests](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/tests/test_2d_unconfined.py) start from
saved solver inputs and compare the converged result to a separate set
of MF6 fields. Their maximum absolute head tolerance is 0.001 m.

| Grid | Maximum absolute difference (m) | RMSE (m) |
| --- | ---: | ---: |
| 1,000 × 1,000 | 5.314e-6 | 2.732e-6 |
| 2,000 × 2,000 | 4.073e-6 | 1.821e-6 |
| 3,000 × 3,000 | 5.808e-6 | 1.814e-6 |

## Weekly transient groundwater

The [regional tests](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/tests/test_unconfined_solvers_500x500.py) used
a newly generated MODFLOW 6.6.2 reference on a 500 × 500 unconfined
grid with 100 m square cells. Each calculation used one backward Euler
step per week for 52 weeks. The face comparison uses 497,503 faces at
each endpoint and divides the L2 norm of the flow difference by the
MF6 flow norm for that week. The maximum permitted ratio is 0.01.

| Nonlinear solver | Final head RMSE (m) | Worst weekly head RMSE (m) | Worst weekly relative L2 face-flow difference |
| --- | ---: | ---: | ---: |
| Picard with K-cycle | 3.303e-5 | 3.303e-5 | 1.85726e-6 |
| FAS | 5.61e-7 | 8.56e-7 | 3.24178e-8 |
| Semismooth Newton with K-cycle | 5.61e-7 | 8.56e-7 | 3.24424e-8 |

FAS and semismooth Newton remain experimental on dev. Both completed
every step without a retry, fallback or forced acceptance. The absolute
budget discrepancy for each of their weekly steps was below 0.1%.
The head errors agree to the precision reported by the tests.

Picard passed strict convergence and the existing production acceptance
checks. Its greatest absolute head difference was 0.0001171 m. The
cumulative water-balance discrepancy was 0.0002000% and the largest
weekly discrepancy was 0.0004411%. These percentages describe internal
water balance.

The separate Picard runtime target of 30 s was missed. Picard took 489 s,
FAS took 609 s and semismooth Newton took 1,887 s on this host. Other tests
were running concurrently. These results do not measure speed relative to
MF6 or the dedicated Rayon solver.

### Signed storage rates

MF6 reports release to the aquifer in cubic metres per day. The 2D
solver reports accumulation per unit area in metres per day. The
[replay analysis](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/working_tests/run_transient_unconfined_replay_analysis.py)
now multiplies the latter by the negative cell area before comparison.
The [regression test](https://github.com/pdurney93/DarcyWarp/blob/051360c01d928ab7b83f6ef497d6ca5b1305a12a/tests/test_storage_replay.py) checks both signs,
the split between yield and specific storage, a fixed-head cell and
a period with zero reference flow.

For Picard, the following ratios use the L2 norm of the difference
divided by the L2 norm of the corresponding MF6 rates. The full-series
column combines all cell and time indices before computing the ratio.

| MF6 storage term | Full series | Worst week |
| --- | ---: | ---: |
| STO-SY | 8.2040e-5 | 3.9612e-4 |
| STO-SS | 8.6878e-5 | 4.0690e-4 |
| Sum | 8.2095e-5 | 3.9602e-4 |

Week 13 had the largest relative error in all three comparisons. The
replay analysis separately reproduced the combined ratio using the
248,502 active, non-fixed cells in each week. The maximum absolute
cell-level rate difference was 0.004814 m³/day.

## Reproduce the checks

Use the [installation guide](rust_cpu.md), place the pinned MF6 executable
on `PATH` and run these commands from the repository root. The regional
comparisons write several GB of reference data. The final two commands
select the steady field combinations in the first table.

```bash
bash rust/check.sh
bash rust/check-dev.sh -m 'not regional_parity'
bash rust/check-dev.sh -m regional_parity
WARP_TRUTH_CASES=100x100,100x250,100x1000,250x1000,400x400 \
  WARP_TRUTH_VARIANTS=all bash rust/check-dev.sh -k warp_heads_within_tolerance
WARP_TRUTH_CASES=1000x1001 bash rust/check-dev.sh -k warp_heads_within_tolerance
```

After the Picard comparison, run the following in the directory containing
its `warp_transient_heads.npz` and the native `mf6_storage_budget_terms.npz`
to reproduce the storage table. The 10,000 m² factor is specific to this grid.

```python
import numpy as np

terms = [("sy_", "record_sto_sy"), ("ss_", "record_sto_ss"), ("", "storage_total")]
with np.load("warp_transient_heads.npz") as dw, np.load("mf6_storage_budget_terms.npz") as mf:
    assert float(dw["dt"]) == float(mf["dt_days"]) == 7
    for prefix, record in terms:
        release = -10_000 * dw[prefix + "storage_terms_per_period"]
        native = mf[record + "_per_period"]
        assert release.shape == native.shape == (52, 500, 500)
        error = (release - native).reshape(52, -1)
        reference = native.reshape(52, -1)
        weekly = np.linalg.norm(error, axis=1) / np.linalg.norm(reference, axis=1)
        full = np.linalg.norm(error) / np.linalg.norm(reference)
        print(record, full, weekly.max(), weekly.argmax() + 1)
```
