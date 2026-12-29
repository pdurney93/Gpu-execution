# Compiled reductions on the GTX 1050

On the 4 GiB GTX 1050 at 0000:01:00.0 (driver 580.196.07, i7-8750H),
compiling the remaining wide reductions and certifying more graph bindings
cut the warm numerical solve from **20.770 to 2.028 seconds** on unmodified
DarcyWarp [8721f55](https://github.com/pdurney93/DarcyWarp/commit/8721f55a9e808a05707dd93a2cb802a6f2fb8d6f).
That is 10.24× on this workload. The before build already contains the new
importer and 256-lane tile support. The original platform could not run
this revision unmodified.

| Platform and evidence | Numerical s | Wall s | Dispatches | Downloads | Syncs | Peak MB |
|---|---:|---:|---:|---:|---:|---:|
| [dc54ce3](before.json) | 20.770 | 21.770 | 114366 | 13736 | 13744 | 1019 |
| [283f4b4](scatter.json) | 2.338 | 3.049 | 13228 | 499 | 507 | 1074 |
| [26a74e6](after.json) | 2.028 | 2.749 | 11879 | 286 | 294 | 1068 |

Medians of two warm persistent runs with independent acceptance. All had
the same active-head SHA-256, physical RMS 4.75e-15 and maximum error
1.78e-15 m against saved CUDA heads. All seven true residuals passed at
4, 11, 11, 12, 11, 12 and 10 Krylov iterations and zero restarts. Inputs
were restored before each warm run. The first warm solve captured one
additional graph. Numerical time excludes restoration, preparation and
verification. Wall time includes restoration and independent acceptance.
The separate saved-head check has its own timer. Cold samples include
first-use shader compilation. Peak is runtime accounting in decimal MB.

## What changed

Compiled tiles keep the evaluator's ordered folds, including workgroups
crossing 32 MiB packet boundaries and short tails. One 256-thread group
can also run eight independent 32-lane reductions. Scatter uses separate
value generation and ordered indexed gather. A proven inverse membership
map is needed for replay. When proof fails, execution returns to checked
staging. Optional reads of an index that is already unconditionally
validated can share that proof. Invalid bounds, competing writes and
alias changes still require transactional checks or fallback.

Separate [before](before-profile.json) and [after](after-profile.json)
profiles used device acceptance. Interpreted launches fell from 1000 to
20 out of 5749. The table counts dispatches and synchronisations across
the indicated grid. Host completion timers can include earlier GPU work.

| Grid | Dispatches before → after | Syncs before → after |
|---|---:|---:|
| 838 projections | 82962 → 838 | 10894 → 0 |
| 71 Jacobian products with first dot | 10430 → 206 | 1065 → 0 |
| Fine restriction, 295100 | 3124 → 142 | 426 → 0 |
| Normalise RHS, 590202 | 426 → 213 | 71 → 0 |
| Coarse initialisation, 104 | 639 → 71 | 71 → 0 |

The 16 physical row calls still use 2544 dispatches. Each solve has 92
graph condition reads. The next candidates are compact ordered multi-bin
reductions, elimination of repeated staging copies and certified loop
predicates. Enabling the existing [blocked scan and paired folds](blocked.json)
cut dispatches to 10427 but took 2.065 s. [Typed affine replay](typed.json)
took 2.020 s. [Transaction batches with sequences and paired folds](transactions.json)
took 3.817 s with six retries and a different low-bit head hash. All
passed the head and residual gates. These screens do not support a change
of default.

## Link to the original baseline

For the historical [b4f4db03 profile](../darcy-dev-gtx1050/README.md)
the old importer needed a compatibility copy. The first two rows use that
copy and the local profiling driver, with no embedded Git revision.
The original installed warp.so SHA-256 was
`848a84e5ed9940e35f56fee3fe20483743b862d889104c90904429b99408806a`.
The last row uses the unmodified b4f4db03 export. Source digests identify
exports even when the source directory has no tracked Git revision.

| Stage | Numerical s | Dispatches | Downloads | Syncs |
|---|---:|---:|---:|---:|
| [f98bbdf checkout, one warm control](original.json) | 18.407 | 118369 | 11975 | 11983 |
| [Tile development build, 6692cf1 stage](tiles.json) | 3.283 | 16517 | 857 | 865 |
| [dc54ce3, separated packet products](rounded.json) | 2.385 | 12696 | 431 | 439 |
| [26a74e6, stock source](stock.json) | 2.218 | 12389 | 360 | 368 |

The intermediate tile result differed at roundoff scale. For previously
interpreted products the compiler now rounds before accumulation. Keeping
the established single-window contraction restored the original head hash
in both final rows. All runs used device acceptance with the same separate
saved-head comparison.

## Matched backend comparison

[Three interleaved warm solves](paired.json) on 8721f55 gave 0.691 s CUDA
and 2.055 s shared Vulkan with device acceptance, or 33.6% of CUDA
throughput. They used the same driver, initial heads, masked confined
3 × 385 × 513 case, seed 561, restart 24, FP64 physical rows, flexible
GMRES, seven red-black Galerkin levels and final relative tolerance 1e-11.
Peak allocations were 474 MB CUDA and 1068 MB shared Vulkan. The independent
[direct Vulkan experiment](https://github.com/pdurney93/DarcyWarp/blob/626f6faad329f75433e8e050d950c312e24e8eb7/vulkan/results/README.md)
took 0.492 s versus 0.677 s CUDA on this case and GPU with 348 MB of
explicit Vulkan allocations. That separate trial used a specialised
confined solver. The memory counters have different coverage. None of the
screens determines a hardware ceiling. The GPU drives the display and
temperature, boost and driver state can change between runs.

## Reproduce

Build and install the portable Vulkan runtime for the target revision.
Use Warp 1.17.0 in a separate reference interpreter. Set DW to the
DarcyWarp checkout, CUDA_PY to that interpreter, and OUT to a fresh output
directory. From the platform root run the following.

```sh
export DARCY_FLOAT=float64 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$CUDA_PY" platform/model_workflows.py dw "$DW" "$OUT" --reference \
    --device cuda:0 --grid 385 513 --levels 9
export GPU_EXECUTION_COMPILER=flow GPU_EXECUTION_GROUP_TRANSFERS=on
python platform/benchmark_darcy.py "$DW" --reference-python "$CUDA_PY" \
    --grid 385 513 --levels 9 --heads "$OUT/dw/heads.npy" --restart 24 \
    --modes vulkan-on --kinds persistent --repeat 2 --max-temperature 88 \
    --output "$OUT/after.json"
python platform/execution_expansion.py platform/results/reductions-gtx1050/after-profile.json \
    --out "$OUT/expansion.json"
```

For paired runs use `--modes cuda-on vulkan-on --device-acceptance --repeat 3`.
For expansion data use `--profile --device-acceptance --repeat 1`. The
reference heads here were generated on the earlier solver revision. Last
bits can vary on CUDA. Physical shader tests on 26a74e6 passed 30 cases.
Graph staging passed 13 with one alternating-sweep option skipped.
Portable graph checks passed, as did the FloodWarp channel and gravity
fixtures (159 and 2468 launches) and RichardsWarp rollback (561).

## Independent metric windows

At b854af8 the opt-in `GPU_EXECUTION_REDUCER=windows` batches up to four
independent logical windows in the checked single-metric path. Scratch is
still bounded. Each window uses the original 32-way fold including its
own tail. Publication folds the window results in order. Grouped scatter,
mixed reductions and unsuitable layouts retain their separate paths.
A forced 258-lane window test checks cancellation and transactional
rollback on a final invalid access.

On the same 8721f55 solver the [device profile](windows-profile.json)
counted 9,529 dispatches, 286 downloads and 294 synchronisations. The
16 physical launches used 832 dispatches. All 838 projection launches
still replayed one dispatch each without a host readback. The [audited
run](windows.json) gave a 2.005 s median over three warm solves, 3.499 s
wall and 1,039 MB peak. The numerical range was 2.002–2.049 s and all head
hashes matched. A CPU regional comparison was active and independent
acceptance alone took 1.452 s at the median. This establishes a dispatch
reduction. The small timing change is inconclusive, so the batched path
remains optional.

## Direct FP64 product and reduction

[Six interleaved warm samples](fused.json) per variant at 1,000,003
entries on the same GTX 1050. The probe and Python driver are from
9faf2d9954f83dda232e86c8fd1c28eb0ea70742. The bridge uses the recorded
6306ab9e extension built for b854af8, with its reference compiler. See
[build and verification commands](../../../native/docs/direct-vulkan.md#fused-fp64-reduction-controls).
Round samples showed 80–81 °C, 1354 MHz graphics and 3504 MHz memory.

| Path | Dot wall μs | Dot GPU μs | Project wall μs | Project GPU μs |
|---|---:|---:|---:|---:|
| Warp CUDA graph | 546.62 | 543.98 | 629.88 | 627.71 |
| Bridge | 962.56 | — | 1028.28 | — |
| Separate direct Vulkan | 1745.73 | 1639.79 | 1832.95 | 1717.90 |
| Fused ordered | 434.52 | 329.36 | 503.71 | 393.23 |
| Fused shared tree | 537.00 | 435.94 | 590.88 | 503.90 |
| Fused shuffle tree | 450.67 | 348.27 | 511.58 | 420.32 |

These are medians per map plus complete scalar reduction. Projection
updates z by subtracting x/8 and returns the dot of the updated z with x.
It omits Hessenberg updates and solves. Each direct sequence replays once
between restoration and readback. Fusing the first level cuts four dispatches
to three and removes 16 MB of intermediate product traffic. The ordered
implementation took 4.02× less wall time for dot and 3.64× less for
projection. It preserves all stages of the original 256-term left folds.
Neither tree was consistently faster. The driver checked every output
with zero error. A separate synchronization-validation run passed 15 sizes
bit for bit, including 26 cases where the two reduction orders differed.

The 256-thread eight-row layout uses 16 KiB of shared memory. A development
screen also found a faster 512-thread twelve-row layout at 24 KiB on this
card, beyond Vulkan's minimum shared memory guarantee. Unrolling had small
effects. The recorded comparison uses the more portable layout. These
isolated results cannot predict the solver speedup available from graph
fusion, particularly with checked packet ordering and observable products.

## Ordered reductions in the checked compiler

[Ten paired warm trials](coalesced.json) on ec9a71f at 1,000,003 entries.
The two wheels use the same reference compiler policy. The baseline was
built at b854af8 and the candidate at the tree published as ec9a71f.
Their extension digests start with 6306ab9e and b79b41b8, respectively.
Pass both unpacked wheels to `platform/benchmark_direct.py` using
`--bridge OLD --candidate NEW --n 1000003 --repeat 10 --cases dot project --folds serial`
and the same probe, shaders and Warp interpreter as above.

| Median wall μs | Dot | Projection |
|---|---:|---:|
| Warp CUDA graph | 557.81 | 638.51 |
| Earlier bridge | 1001.97 | 1106.43 |
| Compiled shape-bound folds | 827.70 | 943.96 |
| Fused direct Vulkan | 424.38 | 507.88 |

The ordered workgroup path reduces elapsed time by 17.4% and 14.7%.
All samples matched the oracle exactly. Temperature was 81–82 °C in
warm bridge rounds. Each replay keeps the observable product vector
and four dispatches. The three sum stages now bypass the general
replay path after proving the addressing, launch and bindings. They
incur no readback before the benchmark's explicit wait. The direct
probe can discard the intermediate product and combine two dispatches.
These timings do not apply to the separate tile-based FGMRES kernel.

A 256-thread workgroup stages eight contiguous 256-element rows in
16 KiB. An XOR permutation within each row spreads the eight readers
across banks while preserving increasing term order. Fewer than eight
outputs, or smaller workgroup or storage limits, select ordinary left
folds. Width, rank, count, input, output, alias and access checks still
apply. The device suite covered cancellation, late failures, rollback
and output tails. It passed 32 shader tests and 40 host tests.

## Replaying consecutive commands

On DarcyWarp a40ecde with platform 3c98c49, replaying certified command
sequences cut median warm numerical time **7.2%**. Each linked file contains
a cold run and two restored warm solves. Run order was
[plain](sequence-base1.json), [replay](sequence-replay1.json),
[replay](sequence-replay2.json), [plain](sequence-base2.json).
Use the benchmark above with one mode per invocation, `--device-acceptance
--repeat 2` and `--modes vulkan-plain-on` or `--modes vulkan-on`.
Keeping both Vulkan workers resident exhausted VRAM on this display GPU.
Separate processes let each worker release its resources first.

| Four warm samples | Median numerical s | Dispatches | Explicit D2D MB | Peak MB |
|---|---:|---:|---:|---:|
| Plain graph execution | 2.234 | 11879 | 2387.44 | 1072 |
| Command sequences | 2.072 | 11375 | 38.31 | 1109 |

Each warm solve replayed 135 sequences covering 6533 dispatches. Snapshot
and view publication still happen at dependency boundaries. D2D counts
separately issued device copies only. Compiled import and export dispatches
also move data. Both modes performed 92 condition reads, 286 downloads
and 294 synchronisations. All warm samples at 86–88 °C reproduced the
same active-head digest with 1.78e-15 m maximum saved-head error.
These device-acceptance rounds exclude independent audit.

### Expanded checked compiler and segmented windows

On solver a40ecde with platform 28d9440 the warm
[profile](segmented-profile.json) classified all 6,303 calls as
structured (196) or replayed (6,107). No interpreted launch remained.
These are profiler calls, including graph work. Dispatch counts below
measure emitted device work. All modes restored the same initial fields
and met the original true-residual targets. Maximum saved-head error
was 1.78e-15 m. Timings are medians of three warm numerical solves
per mode. Workers ran sequentially in the recorded order.

| Case and acceptance | CUDA graph s | Shared Vulkan s | Dispatches | Downloads / syncs | Peak MB |
|---|---:|---:|---:|---:|---:|
| [592,515 expanded windows, device](expanded-windows.json) | 0.687 | 1.830 | 8821 | 276 / 284 | 952 |
| [592,515 segmented, device](segmented.json) | 0.659 | 1.781 | 8313 | 276 / 284 | 947 |
| [124,131 control, independent](contrast-base.json) | 0.360 | 0.895 | 15176 | 362 / 371 | 287 |
| [124,131 expanded segmented, independent](contrast-expanded.json) | 0.325 | 0.761 | 14500 | 362 / 371 | 219 |

The 592,515-cell segmented profile includes two warm independently
audited runs at 1.792 s median, RMS 4.75e-15. Each had seven Newton
solves, 71 Krylov steps and no restart. Physical rows issued 352
dispatches for 16 calls. Most of their 411 ms host time was waiting
at completion. Both expanded modes returned the same active-head
digest. Earlier trials sometimes favoured ordinary windows. The
segmented run reached 80 °C and the windows run 86 °C. The small time
difference alone cannot establish a faster default.

The contrast case took eight Newton solves, 145 Krylov iterations
and six restarts in every run. The control uses the b06440c driver
with the 4007e87 runtime, before expansion and ordered multiplication
fixes. Its head digest differs. Both passed independent checks.
A pre-fix large shader changed the last bits of 265 of 429 FloodWarp
shoreline values. Preserving product rounding before addition fixed
that regression. The expanded compiler remains opt-in.

For the expanded runs add `GPU_EXECUTION_STRUCTURED_SHADER=large` and
`GPU_EXECUTION_REDUCER=segmented` or `windows` to the paired command
above. Use `--grid 161 257 --contrast 2 --restart 16` with its own
saved CUDA heads for the contrast case. Omit `--device-acceptance`
for independent verification. The raw files record driver, runtime,
source, starting head and reference hashes.

### Typed device-resident products

[Twenty warm rounds](tiled-dot.json) at 109ddd4 used the same
1,000,003 dyadic inputs as the direct controls above. Median wall
times for `TiledDot` were 532.17 μs for dot and 587.77 μs for
projection. Host submission took 12.36 and 12.81 μs respectively.
Each sample includes a final wait. The two dispatches performed no
logical allocations or downloads. Verification of the full vector
and scalar followed the timer and found zero error. Both telemetry
samples showed 82 °C and no software slowdown. Peak logical storage
was 24,250,136 bytes.

This Rust API uses a 32-wide FP64 tree and ordered leaders. It provides
a separate numerical contract from the ordered checked compiler.
The measurements used ordinary CubeCL dispatch, with no sequence
capture. The checked-solver timings above do not use this API.
[Reproduction and semantics](../../../native/docs/rust_gpu.md#fp64-dot-products-and-projection)
include the separate cancellation, tail and shared-memory tests.

### Actual first Arnoldi product

The [direct probe](https://github.com/pdurney93/DarcyWarp/blob/5553db50ca7da198bb181a20b99521e79480d4f1/vulkan/README.md#exporting-a-matched-operator-probe)
exported the first normalized vector, preconditioned vector, signed links,
coefficients and expected outputs on the masked seed-561 problems. The
[Rust example and graph control](../../../native/docs/rust_gpu.md#packed-fp64-operator-and-fused-product)
at ba577a6 reproduced **every FP64 output bit**, including the scalar.
The CUDA and Vulkan paths use the same FP64 tree.

| Free rows | Native wall / GPU μs | Warp CUDA wall / GPU μs | Rust separate wall μs | Rust fused wall μs |
|---|---:|---:|---:|---:|
| [590,202](packed-product.json) | 930 / 848 | 1214 / 1192 | 1089 | 981 |
| [2,949,306](packed-product-large.json) | 4155 / 4024 | 5541 / 5475 | 4494 | 4071 |

Each process performed one warmup and 20 measured replays per
variant. Medians exclude round zero. The direct probe, CUDA graph and
typed Rust example ran in that order, with Rust alternating separate
and fused calls. The GTX 1050 reached 82 °C without sampled slowdown.
Rust used the release example with features `vulkan,warp,views`.
Both typed paths used the same buffers, with peak logical storage of
68.6 and 342.9 MB respectively. Fusion removed one dispatch and a read
of the action vector, saving 9.9% and 9.4% of wall time. No allocation
or download occurred in the timed Rust intervals.

The CUDA control is a graph over the same exported operator and dot.
The production solver uses its own layout. No preconditioner, remaining
projections, convergence checks or importer are timed here. The Rust
baseline for the individual fusion change is the separate product
on identical inputs. Small differences between the two fused Vulkan
implementations merit caution given the different process order,
clocks and timer boundaries.

A separate checked-compiler experiment built packet occupancy masks
with one subgroup ballot per bin. It passed 33 device shader tests,
including rollback, plus FloodWarp and RichardsWarp. Warm numerical
time was 1.862 s versus 1.803 s for the segmented control in a later
profile. The first trial overlapped compilation and took 2.170 s.
The small reduction in physical-row host waits did not establish a
solver benefit. The specialization was removed.

### Frozen two-colour V-cycle

The input is the actual first unscaled right hand side and assembled
hierarchy. The [native producer](https://github.com/pdurney93/DarcyWarp/blob/4b633d2a63dc358f735c0c13ec48cecd7d1ff66a/vulkan/src/packed_product.rs)
verified that replay at a different column offset returned exactly the
solver correction. The [shared API](../../../native/docs/rust_gpu.md)
and Warp graph control took exactly the same FP64RB01 file. Every
measured backend matched the full correction to within 9.08e-16
relative infinity error. The shared path was bitwise repeatable across
replays, without timed allocations or downloads. It used independent
direction-major buffers and a gather transfer, without FP64 atomics.

Warm wall medians in milliseconds exclude sample zero. Each link
includes the cold trial, file and executable hashes, device samples
and exact revisions. GPU time comes from Vulkan timestamps or CUDA
events. The Rust column uses synchronized host wall time.

| Free rows | Native wall / GPU | Warp graph wall / GPU | Shared Rust Vulkan wall | Native / shared dispatches | Shared buffer MB |
|---:|---:|---:|---:|---:|---:|
| [590,202](cycle-primary.json) | 2.301 / 2.122 | 2.194 / 2.127 | 2.673 | 39 / 57 | 79.47 |
| [2,949,306](cycle-large.json) | 10.737 / 10.416 | 9.898 / 9.802 | 10.492 | 46 / 64 | 396.87 |

The graph control is a Warp implementation of the frozen hierarchy,
separate from a complete production solve. The shared API is explicit,
outside checked import. Concurrent CPU compilation and MF6 runs affected
host scheduling, especially in the [small control](cycle-small.json).
Its 6.021 ms shared median included 2.179 ms median host submission,
whereas a separate alternating-order trial took 1.00 to 1.54 ms.
Avoid inferring a hardware limit from those timings.

A trial grouped all 15 bottom sweeps into one 256-lane workgroup.
It passed exact cross-lane and fallback checks, but saved 14 launches
without repeatable wall savings. Its 2.724 and 11.291 ms medians did
not justify maintaining the additional kernel. The rejected executable
and patch hashes identify the diagnostic trial only. The published
implementation uses separate sweeps.

### One complete frozen FGMRES solve

The [shared example](../../../native/rust/gpu-execution/examples/flexible.rs)
and [Warp graph control](../../benchmark_flexible.py) use the same FP64
equation, preconditioner and two ordered MGS passes as the native probe.
No physical solve or hierarchy setup is timed here. The CUDA control uses
the production restart graph with fixture adapters. Rust keeps the small
rotations, back substitution and acceptance decisions on the host.
All times below are warm wall medians in milliseconds on the GTX 1050.
Each shared trial alternates against ordinary one-column execution in
the same process, six warm pairs. The other backends ran separately.
MF6 and compiler jobs were paused during these measurements. The GPU
reached 84 °C without a sampled thermal slowdown.

| Input | Native wall / GPU | CUDA graph | Single replay, ordinary → recorded | Four columns, ordinary → recorded in batches | Downloads, single → four |
|---|---:|---:|---:|---:|---:|
| [Primary, first equation](linear-primary.json) | 20.68 / 19.93 | 22.28 | 22.41 → 19.87 | 20.13 → 19.45 | 5 → 2 |
| [High contrast, fifth equation](linear-restart.json) | 40.57 / 39.57 | 44.21 | 46.17 → 40.44 | 46.55 → 40.68 | 25 → 8 |

Each arrow uses its own paired one-column control. Replay saved 12.4%
on the restarted case. Batching alone took 19.75 and 41.46 ms.
Fusing the true residual and squared norm alone took 21.77 and 46.12 ms
versus 23.19 and 47.22 ms. Timings from separate pairs are noisy.
These effects do not add. Four-column batches launched 24 columns for
23 accepted iterations in the hard case, with one restart. The primary
case needed four iterations and no restart. The host processes products
in order and discards unused columns. Every paired correction was bitwise
repeatable. Independent serial residuals met the original targets and
relative infinity errors against the native correction stayed below
5.6e-15. The largest logical allocation totals were 188.3 and 63.0 MB.

To reproduce, build the release flexible example with the Vulkan feature.
Generate the three files using the native first_product test with
DW_PROBE_NEWTON=0 and DW_PROBE_RESTART=24, or 4 and 16 for the harder
input. Set DW_PROBE_OUTPUT, DW_PROBE_CYCLE and DW_PROBE_LINEAR to the
same prefix followed by .ell, .rb and .fs. Point DW_PROBE_INPUT to
the corresponding original fixture. Run the Warp graph control with
the prefix, output JSON path and --repeat 6. Run the flexible example
with vulkan:0, the same prefix, 6 and one of replay, batch4, replay4 or
fused. Each file includes the exact source revisions and binary hashes.

### Portability checks and discarded experiments

[Screening records](screens.json) distinguish three trials from accepted
solver measurements. They retain input fingerprints and warm samples.

* The original typed implementation through c752f25 returned the correct
  fields on the GTX 1050. The initial system-generation validation layer
  1.3.204 crashed in wgpu adapter enumeration. A process-local LunarG
  1.4.313 loader and validation layer reported nine instances of
  VUID-VkShaderModuleCreateInfo-pCode-08737 on the 942-row example.
  CubeCL 0.11.4 put SubgroupId on a structure member. The historical
  typed products and frozen FGMRES results above used the same lane
  numbering. Their elapsed times describe this driver only. The
  problem affects the typed reduction shaders, independently of the
  checked packet compiler.
* In that build, combining restriction with the first coarse red sweep
  saved 426 and 725 dispatches per solve. Six warm replay samples per
  mode in ABBA order gave 497.17 → 480.84 ms on primary and
  270.15 → 270.00 ms on high contrast. The ranges overlapped. This
  experiment shared the shader validation issue and was left out.
* A checked segmented-reduction trial formed 16 occupancy masks at once
  using padded shared storage. This passed the ordered mask and rollback
  tests. Three independently audited warm primary runs took 1.835 s
  with the serial control and 1.838 s with the transpose. Both used
  8,313 dispatches and 276 downloads. Saving 406 kB of scratch did
  not justify the extra specialization. The serial implementation remains.

A separate change warms private indirect grid storage before graph
capture. It does not run the recorded body or update caller values.
The rebuilt bridge completed both warm sequence replays after an
earlier capture failure. The profile showed zero indirect branches in
that solve. The dedicated branch test exercised both paths, including
disabled launches and non-idempotent increments. The graph-staging
suite reported 19 tests with one skip and no layer diagnostics.
FloodWarp, its gravity case and RichardsWarp passed with 159, 2,468
and 561 launches respectively in the experimental bridge build.

## Complete steady diffusion through the typed library

The [shared Rust example](../../../native/docs/rust_gpu.md#complete-steady-diffusion-example)
at 0d5e913 starts from the masked grid, source, starting field, prescribed
values and conductances. It builds a static Galerkin hierarchy on the CPU.
It runs all large-vector arithmetic, the V-cycle, both MGS passes and
physical residuals on Vulkan. Rust handles small Hessenberg problems,
line search and stopping decisions. No reference solution, frozen
correction, Python iteration loop or CUDA library is required by the solver.
The checked importer remains a separate execution path.

These are sequential trials on the same laptop and identical input fields.
Medians exclude round zero. Each shared process alternated ordinary and
recorded execution from restored starts, three warm pairs on the smaller
grids and two on the largest. The table uses one column per replay.

| Grid | Newton / Krylov / restarts | Warp numerical / inner s | Direct ash s | Shared ordinary / replay s | Shared linear s |
|---|---:|---:|---:|---:|---:|
| [592,515](diffusion-primary.json) | 7 / 71 / 0 | 0.679 / 0.624 | 0.489 | 0.562 / 0.499 | 0.471 |
| [124,131 high contrast](diffusion-restart.json) | 8 / 145 / 6 | 0.337 / 0.319 | 0.274 | 0.321 / 0.289 | 0.281 |
| [2,955,075](diffusion-large.json) | 7 / 79 / 0 | 3.788 / 3.440 | 2.672 | 2.701 / 2.670 | 2.548 |

Warp numerical includes numerical setup and solution retrieval. Inner is
the driver’s separate `seconds` field. First warm runs still captured one
graph. Direct ash includes device coefficient assembly. Shared timing
includes Rust decisions and completion, excludes static setup, restore,
final field download and external verification. All three exclude model
construction and independent audits. Process times include different
numbers of trials. The warm timings cannot predict a cold workflow or
one that rebuilds coefficients at each step.

| Grid | CPU setup within total setup ms | Recording ms | Shared dispatches / reads / bytes | CUDA pool / ash buffers / shared logical MB |
|---|---:|---:|---:|---:|
| Primary | 263 / 582 | 18.6 | 6,065 / 93 / 28,392 | 474 / 348 / 300 |
| High contrast | 57 / 152 | 7.7 | 12,144 / 176 / 38,960 | 83 / 64 / 71 |
| Large | 1,814 / 4,134 | 34.6 | 7,466 / 101 / 31,528 | 2,366 / 1,706 / 1,548 |

The shared peak was 509, 573 and 525 bytes per free row respectively,
with 12, 16 and 13 basis columns. No warm sample allocated a new
logical buffer. Driver pools and command storage are outside the shared
counter. On primary, four-column replay cut reads from 93 to 41 but
launched 76 columns for 71 accepted and took 0.551 s. High contrast
fell from 176 to 71 reads, launched 160 for 145 accepted and took
0.301 s. Single-column replay stays the default.

Every backend matched the iteration counts and met each true residual
target. There was no CUDA sparse recovery. Independent physical RMS
for shared execution was 4.75e-15, 2.05e-14 and 4.75e-15 respectively.
Local balance passed and the maximum difference from CUDA was
1.78e-15 m. The absolute RMS branch of the existing combined gate
passed even though relative cell imbalance exceeded 1e-11. Final
shared fields matched bit for bit between modes and batch lengths.

The smaller grids peaked at 91 °C with no sampled thermal slowdown.
Large shared execution reached 94 °C with 20 samples of software
thermal slowdown. Its two warm replays were 2.651 and 2.690 s.
The 1 ms gap to ash is inconclusive. MF6 jobs were suspended just
for these timing windows. Driver protection remained enabled.

The new integer subgroup ranking passed shader and synchronization
validation with Khronos 1.4.313 on the small diffusion case and frozen
systems of 942, 590,202 and 123,162 rows. Separate tests passed on
44 host and 37 selected GPU cases, including both reduction trees.
Validation was disabled for timing. The files include binary hashes,
linked source revisions, controls, telemetry and raw samples. Follow
the linked build instructions with DarcyWarp 7140477 and the indicated
case. Use `--batch 4 1` for high contrast and `--repeat 2 --batch 1`
for the large case. The direct executable was built at 09d6bbf with
identical Rust and shader sources.

### Sharing topology and accumulating four corrections

[Matched records](indexed.json) compare A (0d5e913 above) and B
(f60844c). The physical kernel, projection and normalization now borrow
one row map and six signed link planes. All prescribed neighbours
retain their indices in the physical calculation and have zero
correction. This removes seven i32 values per free row. Four already
accepted Z terms can update the correction in a single pass in their
original order, independently of the number of columns per replay.

| Case | Warm replay ms A → B | Dispatches A → B | Logical MB A → B | B bytes per free row |
|---|---:|---:|---:|---:|
| Primary | 489.50 → 498.18 | 6,065 → 6,020 | 300.30 → 283.77 | 481 |
| High contrast | 288.85 → 283.48 | 12,144 → 12,045 | 70.57 → 67.13 | 545 |
| Large | 2,557.59 → 2,534.65 | 7,466 → 7,409 | 1,547.51 → 1,464.93 | 497 |

The initial separate B runs took 0.523, 0.322 and 2.793 s. They
appeared slower than the previous controls. Alternating executables
gave the medians above. The primary ranges were 471–522 and 483–521 ms.
The other two cases also had overlapping ranges. Both large-grid
variants and the last two primary processes encountered software
thermal slowdown at 94 °C. Retain this for capacity. These trials
do not demonstrate a consistent speed change.

For the initial B runs, use the same driver with `--batch 1` and
`--baseline` pointing to the matching diffusion JSON above in place
of `--native`. Use four warm pairs on the two smaller cases, one
on large. All independent balance checks passed. For the alternating
trials export the same Cartesian fixture once and run the release
example directly as `flexible vulkan:0 INPUT COUNT diffusion OUTPUT RESTART 1`.
Use ABBA on high contrast and BAAB on primary with COUNT 3 and MF6
paused. Use ABBA with COUNT 1 on large, with two MF6 CPU jobs active.
Each invocation includes an excluded cold pair. The large trial allowed
up to 20 s cooling before each process. All final fields matched their
audited SHA-256 byte for byte and all sample iteration counts, true
residuals and physical gates were checked. No GPU benchmarks overlapped.

Khronos 1.4.313 validation passed on the B build for primary, high
contrast, all three frozen systems and the analytic cases. The current
test binary passed 44 host tests and 36 selected GPU tests. The earlier
37 included the private transposed-mask experiment. A fresh small
graph CUDA and ash comparison also passed.

The [post-change CPU and Vulkan checks](frozen-validation.json) use
the same byte-verified ELL, cycle and equation files as the frozen
comparisons above. Run `flexible cpu PREFIX 1 batch4` and
`flexible vulkan:0 PREFIX 1 replay4`. The primary correction needed
four iterations and the later high-contrast correction needed 23 with
one restart on both devices. The largest relative infinity error
against the direct correction was 8.24e-15. All independently evaluated
norms met their targets. The CPU here is the shared library’s CPU
device. These checks are independent of the DarcyWarp Rust backend.
