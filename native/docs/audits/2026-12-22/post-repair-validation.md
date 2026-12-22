# Post-repair numerical validation

## Scope and source identity

Validated on 2026-12-22 at source revision `80b943597c2231bbd5f61b96ac92622c807eda7f` on `standalone-gpu-platform`. This record is independent of the historical `7b15601` qualification and does not reuse its results.

Implementation commits covered by this record:

- `416425729d08489dad16dfca0ff24e090e4683a6` — global contact-state progress, physical Newton closure, bounded recovery.
- `c605214878d081795ec2886a45c11ea3a30890f0` — datum-invariant Richards vertical geometry.
- `201d46041604eaf12bd6d7926492f2ca069e8557` — analytical contact, storage and fault-injection regressions.
- `3b1d6f3485b160f3ffa8748b33b42efa5ef0ff5d` — one-sided storage return from beyond aquifer bounds.
- `80b943597c2231bbd5f61b96ac92622c807eda7f` — repeated-step inventory and sparse-failure regressions.
- `054bf04e0079cd3ad14c39b4d64676b06b5b39e7` — standalone isolated-environment validation path; script syntax checked, not end-to-end executed here.

Local source SHA-256 values used in the numerical harness:

- `aquifer.rs`: `4990dee48b6818a2240ffd32fa53fd43e966b8963546e3bd8d4c69d23b51458f`
- `richards.rs`: `4685e2980364f0b399253f05951da3556ede4e023a840cec7a46c2c72626b535`
- `balance.rs`: `f21aaf10d477f501453f41a382366cae04911627b6b95fa808adc1696d79e456`
- `check-standalone.sh`: `e2b8af9ce90b442b055da4caf1f2814b860c1e55dfd82be2f81a070c4384108f`

## Executed environment

- `rustc 1.100.1 (20ddd0171 2026-11-25)`
- `cargo 1.100.1 (3acc79c0c 2026-11-05)`
- CPU-only numerical harness. No `/dev/dri`, NVIDIA or KFD device was exposed. No `vulkaninfo` executable was available.

The harness used the committed aquifer, Richards, Newton and sparse equations and mirrored the one-sided storage change. It did not contain the complete repository, exercise the multigrid path, or replace any full-workspace qualification.

## Executed results

`cargo test --all --quiet` in the numerical harness completed successfully:

- Richards: **4 passed, 0 failed**.
- Coupling/transport/contact: **17 passed, 0 failed**.
- Total: **21 passed, 0 failed**.

Coverage included:

- Two-cell combined groundwater/surface inventory against an independent scalar bisection over conductivities `1e-12, 1e-8, 1e-5, 1e-3, 0.01, 0.1, 0.5, 1, 2, 4, 10, 100, 1e3, 1e4`.
- Exact-capacity activation, adjacent-float supplies, area/specific-yield scaling, wet/dry transitions and a stationary cell beside a transitioning cell.
- Eight repeated contact steps with cumulative groundwater-plus-surface inventory closure.
- Unchanged propagation of injected device allocation, invalid zero-correction and GMRES convergence failures.
- Richards rejection of inconsistent vertical geometry without requiring `Debug` on `SoilStep`.
- Identical Richards pressure and face-volume results at vertical datums 0, 100 and 1000 m, with a genuinely inconsistent column still rejected.

The independent combined-storage conservation tolerance was not increased. No analytical solution was inserted into the solver.

## Independent high-precision reference

A separate 80-decimal-digit `mpmath` solve of

`S(h) = 0.25 h + (h - 2)`, `h1 + h2 = 4.6`, and

`Q = [2 K h1 h2 / (h1 + h2)] (h2 - h1)`

produced:

| K | Head 1 (m) | Head 2 (m) |
|---:|---:|---:|
| 1e-12 | 2.100000000000730434782606 | 2.499999999999269565217394 |
| 1e-8 | 2.100000007304347563384508 | 2.499999992695652436615492 |
| 1e-5 | 2.100007304085132854634681 | 2.499992695914867145365319 |
| 1e-3 | 2.100727816952286404906743 | 2.499272183047713595093257 |
| 0.01 | 2.107050567581153186781091 | 2.492949432418846813218909 |
| 0.1 | 2.15364174411342360984156 | 2.44635825588657639015844 |
| 0.5 | 2.229534612764719757056688 | 2.370465387235280242943312 |
| 1 | 2.25725334671879626610759 | 2.34274665328120373389241 |
| 2 | 2.276074275673236209881383 | 2.323925724326763790118617 |
| 4 | 2.287276989129336231217551 | 2.312723010870663768782449 |
| 10 | 2.294708967449258627893929 | 2.305291032550741372106071 |
| 100 | 2.299457994549928145888437 | 2.300542005450071854111563 |
| 1e3 | 2.299945666938301662708601 | 2.300054333061698337291399 |
| 1e4 | 2.29999456536507157097322 | 2.30000543463492842902678 |

## Not executed or qualified

- The complete Cargo workspace and its complete native test suite were not run in this environment.
- The revised `check-standalone.sh` passed `bash -n`, but its Cargo, Mesa, Python-loader and generated-consumer stages were not run end to end here.
- No new 50-kernel CPU or software-Vulkan matrix was generated.
- No source-only export was built or tested.
- No physical GPU, CUDA, ROCm or hardware-Vulkan result was obtained. CPU and any future llvmpipe/lavapipe result must remain labelled software execution.

Full qualification therefore remains pending; this record establishes only the enumerated CPU numerical checks.
