# CPU hydraulic receipts

All times are in seconds unless the field specifies another unit. Hosted
runners vary between jobs. Compare implementations within one receipt.
The machines expose two cores with two hardware threads per core.

- [Dry-start Orton Bradley](orton-initial.json) uses the 5 m grid and damped
  predictor, with outputs at thirds of each independent interval. Four
  Rust threads took 63.674 s for 180 s versus 191.015 s on Warp CPU. The
  archived GTX 1050 times are 24.498 s for Vulkan and 23.705 s for CUDA
  graphs. All four accepted 745 steps and rejected one trial.
- [Compact hydraulics](compact.json) includes a 20 s standing wave on the
  512 × 256 corridor and controlled pairs with coherent wet rows. In the
  corridor the Xeon job took 233 ms for explicit and 69 ms for packed
  PCG. The EPYC 9V45 job took 49 ms with packed Chebyshev. Compare the
  [physical GPU receipt](../surface-gtx1050/pressure-corridor.json) with
  the same geometry, exposure screen and duration.
- On the 1024 × 512 grid compact execution was 11.2 times as fast at 2%
  wet and 1.42 times as fast at 50%. The modes converged near full
  occupancy. Results depend on spatial coherence and hardware. A thin
  wet strip traversing many different rows can touch many more segments.
  The paired tests require exact equality of state and integrated volumes.

The cell and face work counts include rejected trials. Projected face
counts cover candidate sites, excluding repeated band substeps. Allocated
bytes estimate the persistent numeric workspace and exclude checkpoints,
allocator overhead and Python. The CPU solver checks full-domain volumes
with compensated sums outside the hydraulic timer.

[Scaling on EPYC 9V74](orton-scaled.json) measured 143.76, 73.58 and
51.14 seconds with one, two and four Rust threads. Warp CPU took 168.45
seconds in the same job. Rust fields were identical across thread counts.
Maximum depth disagreement with Warp was 3.82e-10 m. The four-thread loop
was 3.29 times faster than Warp CPU and took 2.09 times the GTX 1050
Vulkan interval. See [analytical checks](analytical.json) for the same build.

The [row sweep experiment](sweep.json) used only one output at 30 seconds.
Pipelining the five passes in bands improved donor locality but did not
improve the whole advance. That release retained whole passes. See the later three-stage sweep below.

[Reconstruction comparison](limiter.json) uses two release builds in one
job. Caching each directional shock decision for three adjacent limiters
and simplifying the magnitude bounds reduced the predictor from 15.91 s
to 11.32 s. Total time fell from 46.37 s to 41.80 s for the 180 s window.
Both releases produced identical sampled outputs, peak maps and integrated
face volumes. This Xeon run used two cores with SMT. It measured about
10 million nominal active cell-steps per second. The remaining costs were
11.93 s for the corrector including sources and accounting, 8.45 s for the
faces, 7.87 s for the first source pass and 2.15 s for donor budgets.

[AVX2 reconstruction](avx2.json) compares the portable scalar predictor
with runtime dispatch on the same EPYC 7763. The 30 s loop fell from
7.97 s to 7.49 s. At 180 s prediction fell from 14.23 s to 9.48 s and
the entire loop from 55.23 s to 50.55 s. Both paths agreed exactly on
the compared outputs, with 745 accepts and one rejection. The worker
keeps scalar execution on systems without x86-64 AVX2.

[Interior specialization](interior.json) on EPYC 7763 reduced face time
from 12.26 s to 9.40 s. Only row segments fully surrounded by live cells
can omit boundary tests. HLL computes the transverse star flux on demand.
The 180 s loop fell from 50.27 to 47.28 s, with 745 accepts, one rejection
and exact equality on compared outputs.

[Standing basins](basins.json) compare eight simulated seconds in the
same job. On 524,288 cells the PCG solve fell from 0.708 s to 0.369 s
with fixed 2,048-row reductions and unchanged 139 iterations. Total
time fell from 1.482 s to 1.141 s, including the interior specialisation.
Four threads with Chebyshev took 1.006 s. Parallel PCG retained identical
fields and integrated face volumes to one thread. The comparison against
the earlier serial reduction uses absolute and relative tolerance 1e-9.
Chebyshev uses 1e-8. Both solve the same operator with a true residual
test. The timings include the complete gravity screen and correction.

[Soil capacity](capacity.json) compares exact reuse of the unchanged
capacity power term in the two source passes. On EPYC 9V45 the 180 s
loop fell from 34.18 to 28.04 s (37.64 ms per accept, 14.88 million
nominal cell-steps/s). Source preparation fell from 7.54 to 4.55 s and
correction from 11.91 to 8.72 s. This uses the portable release with AVX2
dispatch on four SMT threads across two guest cores. Both 30 s and 180 s
windows retained exactly the same compared values. At 180 s the release
sustained 87% of recorded GTX 1050 Vulkan throughput and 85% of CUDA
graph throughput on the matched 745/1 schedule. The host matters. Use
paired comparisons for attributing speedups.

[Spatial calibration](adjoint.json) compares two iterations of L-BFGS-B
on the Orton Bradley conditional inverse problem. Fixed-order parallel
pullbacks and shared checkpoint controls reduced average reverse time
from 3.089 s to 1.850 s on EPYC 7763. Binding fell from 233 to 148 ms.
The four objective evaluations were identical. This short test checks
speed and reproducibility. It does not establish parameter recovery.

[Refined channel](refined.json) uses the 304,552-cell mesh after a
900 s spin-up. Another 900 s of baseflow, 120 s at the peak and 60 s of
recession took 10.41 s on the automatic schedule, down from 11.46 s.
Explicit subcycling changed from 18.42 s to 17.86 s. Single-rate explicit
was essentially unchanged at 33.46 s. All measured intervals reproduced
the full conservative fields, totals, face volumes and work counts
exactly. Face limits and next-step cell limits were reduced as their
output strips were written. The automatic schedule still uses the
original hydraulic thresholds.

[Compiler comparison](compiler.json) exercised one 30 s output on a Xeon
6973P-C, using the earlier scalar worker. The ordinary locked release took
6.477 s and a rebuild with `-C target-cpu=native` took 6.709 s. Both took
110 steps with a single rejection. One pair shows no advantage to requiring
a particular build host. The installed release retains runtime dispatch.
Use the three-output protocol for GPU comparisons.

[Parallel projection](projection.json) uses the same basins on a Xeon
6973P-C. Distributing pressure assembly and correction cut preparation
on 524,288 cells from 203 to 143 ms and the whole PCG run from 1.311 s
to 1.128 s. The 139 iterations still took 547 ms. At 131,072 cells PCG
took 240 ms overall and Chebyshev took 248 ms. The polynomial path
won on the larger case (1.057 s). In a separate test on the same runner
the Orton Bradley gravity screen kept all 746 trials explicit, including
one rejection. Forced dense took 32.19 seconds and automatic gravity
took 32.72 seconds. All compared hydraulic outputs matched.

[Sampled history and predictor trial](history.json) covers 96 steps on
65,536 cells, observing 512 gauges at twelve endpoints, with one scratch
slot. Grouped reverse and binomial scheduling cut replay from 2,376 to
889 steps and elapsed time from 17.46 s to 11.73 s. Seven gradient
fields were identical. The same candidate packed the predictor divisions
in AVX2. This increased the 180 s Orton predictor time from 7.33 s to
7.61 s and total time from 29.10 s to 29.39 s. We kept the previous
predictor with its AVX2 limiter. Maximum differences were zero for all
eight output fields. The same runner streamed 15.63, 30.58 and 32.66
GB/s with one, two and four threads. This indicates little additional
streaming capacity from SMT. It does not directly measure solver traffic.

[Memory layout](layout.json) compares the complete loops on EPYC 9V45.
Separating the diagonal and right hand side reduced the 524,288-cell
PCG time from 269 to 166 ms and the full run from 691 to 574 ms.
Preparation grew by 5 ms. This preserved exact agreement with the old
PCG result and one thread. On this runner PCG beat Chebyshev at the
largest size, while Chebyshev won on both smaller cases.

On the refined grid a 24-byte signed incidence now holds the span and
orientation. The 304,552-cell series took 8.79 s with automatic
switching, 14.34 s subcycled and 28.27 s explicit, compared with
9.18, 15.14 and 30.87 s before. All three reproduced their own water
fields, totals, face volumes and work counts exactly. The automatic
crest still incurred 266 rejected inner trials for 281 accepted substeps.

[Donor factors](donor.json) measures checking the whole stencil for
unit scales before multiplying the face fluxes. The EPYC 9V45 run
spent 7.87 s on the final update versus 8.60 s previously. The full
180 s interval fell from 27.90 to 27.27 s while the donor check itself
rose from 1.89 to 1.95 s. All 417,188,825 accepted cell-steps could skip
the scaling multiplies. The two workers matched exactly on the eight
compared fields, with a final residual of -7.28e-12 m³. The candidate
ran at 15.30 million nominal cell-steps/s, 89.8% of the physical GTX
1050 Vulkan rate and 86.9% of CUDA graph throughput. This experiment
compared two Rust revisions. See the FloodWarp scaling benchmark for
paired Warp CPU measurements.

[Fused donor budget](fused.json) compares the next change on EPYC 9V74.
After an unlimited step the worker gathers the exact donor test with
the update. If even one cell would drain, the worker discards the
pending update and runs the separate budget and scaled update. The
745 accepted steps all used the fused check. Combined budget and update
fell from 10.94 to 9.20 s, and the Orton loop from 33.29 to 31.38 s.
A regression injects a draining rate across a strip boundary.

On the refined mesh, candidate flux storage can hold the accepted flux
after all cell budgets have been evaluated. This saves 40 bytes per face
and a pass whenever all factors equal one. The paired series took 12.39 s
automatic, 18.49 s subcycled and 37.61 s explicit, down from 12.88, 19.74
and 40.14 s. Both comparisons reproduced the previous outputs exactly.

[Face fluxes](contact.json) covers the runtime AVX2 interior contact
solver. The Xeon 6975P-C spent 4.01 s in that pass, down from 7.16 s.
End-to-end loop time fell from 27.69 to 24.41 s at 180 simulated seconds.
[Four-cell prediction](prediction.json) compares the next change on an
EPYC 7763. Evaluating all four spatial slopes and the midpoint together
cut prediction from 9.70 to 6.67 s and the loop from 33.05 to 29.96 s.
Both trials preserved the full compared outputs. The [matched CPU scaling
run](https://github.com/Lincoln-Environmental/FloodWarp/blob/dev/examples/orton_bradley/rust_simd.json)
on EPYC 9V45 took 55.74, 28.98 and 21.42 s on one, two and four threads.
The best previously screened Warp CPU mode took 137.85 s on the same
host. All runs used 745 accepted steps and one rejection. Performance
varies widely across CPUs with the same number of hardware threads.

[Warm starts and source derivatives](inner.json) compares pressure
initialisation and reverse contraction at the second source. The
refined crest and recession took 9.53 s cold versus 9.17 s warm with
the multigrid preconditioner, and 8.04 versus 8.23 s with diagonal
preconditioning. The 24-step Orton reverse at eight checkpoints fell
from 20.79 to 15.55 s on this Xeon 6973P-C. The largest relative
difference across five parameter and initial-state gradients was
6.01e-16.

[Compact baseflow](channel.json) uses the six-week river mesh and the
first 900 s of forcing. Dividing the sorted active cell and face updates
between workers cut the 1,437-step loop from 2.884 s to 2.500 s.
Forty-five outputs at 20 s impose a different 1,442-step clock.
With separate output arrays and direct encoding, full-window wall time
fell from 4.742 to 3.727 s. Sampling depth and momentum at 64 gauges
took 2.768 s with one final readback. The tests compared every cell,
ledger entry, signed interval volume and gauge across releases within
each schedule. The largest absolute residual was 1.23e-9 m³.

[Interior correction experiment](corrector.json) measured an AVX2
four-cell gather for water, momentum, hydrostatic terms and the
positivity screen. The 180 s loop took 20.736 s before and 20.696 s
after on EPYC 9V45. The correction itself rose from 7.75 to 7.84 s.
The eight output fields agreed exactly. The worker retained the
simpler scalar correction.

[River stencil reuse](river.json) reuses the sorted compact indices when
all wet, boundary and forced cells are unchanged. On the Xeon 6973P-C
this reduced list work from 248 to 36 ms for 45 gauge windows. End-to-end
time fell from 2.697 to 2.463 s. The full fields, volumes, samples and work
counts stayed identical to the previous worker. The same benchmark now
checks the reverse of 12,400 measurements on eight accepted explicit
steps. Skipping zero cotangents and passive ledger updates during prefix
replay reduced reverse time from 1.277 s to 0.827 s. Both builds had a
4.45e-16 or smaller transpose error.

[Dense row sweep](streaming.json) compares the separate and combined passes
on EPYC 9V74. On the full 180 s clock the loop fell from 26.610 s to
25.939 s and at 30 s from 3.834 s to 3.686 s. All eight output fields
and both clocks matched. Streaming throughput at 1/2/4 threads was
27.61/33.87/33.99 GB/s. The combined pass streams 32 rows per task.
It postpones the first row of faces and the two end rows of corrections
until neighbouring strips are ready. Timings for these trials now report
prediction, contact and provisional correction together in `sweep_s`
(17.37 s). The separate phase totals include 6.13 s of first sources
and 2.36 s of compression screening. Any CFL failure discards all
provisional results, and any non-unit donor repeats the full budget
and correction with actual donor factors.

[Packed signed derivatives](packed-actions.json) compare the dense and
active implementations of the explicit river trajectory. With 13,822 of
304,552 leaves deeper than 1 cm initially, the eight-step forward loop
fell from 166 to 27 ms. Tangent wall time fell from 604 to 143 ms and
reverse from 790 to 429 ms including the same 18 step evaluations.
Prediction and both gradient norms and the two directional projections
matched exactly. The transpose discrepancy was 4.45e-16 or less.
On a separate 864-leaf split mesh, rebinds activated the whole floodplain
and restored the advancing wet front. Across samples, tangents and all
input gradients the largest absolute difference was 4.00e-15.

[Regular pressure rows and contact transpose](matrix-contact.json)
compares both changes on EPYC 7763. Across the two 120 s river phases,
multigrid PCG solution fell from 2.075 to 1.576 s and the hydraulic loop
from 11.982 to 11.343 s. Diagonal PCG solution fell from 0.837 to 0.654 s
and the loop from 10.589 to 10.455 s. All state values, signed volumes,
totals, iteration counts and residual ratios agreed exactly for each
preconditioner. The true residual still uses the original incidences.

For 93,816 Orton samples the eight-checkpoint reverse fell from 15.67
to 11.34 s. Sample differences were zero and the largest relative
gradient norm error was 2.21e-15 across five fields. The two-checkpoint
reverse reproduced the same gradient in 15.76 s.

[Compression screening and reverse histories](compression-history.json)
used EPYC 9V74. Four-lane AVX2 compression screening cut that pass from
2.25 to 1.27 s. The 180 s Orton loop fell from 25.32 to 24.31 s and the
30 s loop from 3.66 to 3.51 s. Each pair had identical counts and all
eight final arrays agreed exactly. Sequential transfer rates reached
34.18, 38.54 and 38.56 GB/s at one, two and four threads.

The same pair includes two different reverse optimisations. On eight
river steps, active checkpoints plus a direct transpose of the interior
subface flux and pressure terms cut reverse wall time from 446 to 206 ms
with 18 hydraulic evaluations. The seeded projection differed from the
tangent dot product by 2.22e-16. The largest difference in a separate
wet front test over all samples, tangents and gradients was 2.67e-15.
The 12-step structured pressure fit reused states at its exact live
checkpoint and clock. Mean reverse time went from 40.15 to 19.76 ms
as replay work fell from 78 to 12 steps per evaluation. Final parameters
and the complete objective history were identical.

[Compact pressure support](packed-river.json) compares the full and
compact signed pressure paths on EPYC 9V45. Both solved the same 26,516
rows for 45 successive 20-second output windows. Cell work fell from
152.28 to 15.26 million and face work from 305.87 to 27.59 million.
All fields, gauges and signed volumes matched exactly. Both paths
recorded 451 solves, 3,608 iterations and 495 accepted outer steps.
The loop fell from 10.06 to 2.87 s, including 1.27 s for PCG. The
separate eight-step pressure derivative case had identical samples
and tangents, and gradients agreed within 1e-12 absolute and relative
tolerance. The reverse dropped from 700 to 341 ms at four checkpoints.

[Parallel pressure products](parallel-river.json) tested four threads on
26,516 pressure rows on an EPYC 9V74. Parallel matrix products and Jacobi
smoothing preserved all fields, volumes and iterations. For the 900 s
baseflow, pressure time increased from 1.71 to 2.13 s and the loop from
3.61 to 4.09 s. At the crest, V-cycle PCG took 1.02 versus 0.79 s and
diagonal PCG 0.51 versus 0.33 s. Recession showed the same trend. We
restored the serial matrix kernel for this mesh. The hydrodynamic passes
still use the worker pool.

[Streaming the source and compression passes](screen-rows.json)
changed the EPYC 9V74 time from 3.738 to 3.720 s at 30 s and from
26.41 to 26.23 s at 180 s. Source plus screening took 7.94 and 7.82 s
respectively on the longer clock. All eight arrays agreed exactly.
The change was below 1% overall. We kept the simpler separate passes.

[Signed predictor transpose](signed-predictor.json) uses the shared
limited-slope pullback on regular cells. The quadtree's coupled skew
correction retains its local Jacobian. On a Xeon 6975P-C with four
threads the explicit eight-step reverse fell from 208 to 186 ms and
the projected reverse from 436 to 402 ms. The mixed wet-front sample,
tangent and gradient comparison differed by up to 1.78e-15. The explicit
dot-product difference was 4.44e-16.

[Forward checkpoint reuse on a signed pressure record](signed-roots.json)
reduced reverse evaluations from 18 to 12 with three scratch slots and
to eight with seven. The latter needed 16 pressure solves, down from
26, and took 370 ms versus 452 ms for the ordinary three-slot reverse.
All gradients were identical. The seven-slot action workspace reached
152.54 MB on the 304,552-cell river. This includes allocated scratch
retained from previous actions and excludes the forward worker.

[Lateral strips](lateral.json) compares a one-strip halo against extending
a row only at wet or forced edges. On 524,288 cells and four EPYC 7763
threads the winding channel fell from 122 to 56 ms, isolated ponds
from 110 to 46 ms and expanding fronts from 108 to 71 ms. Automatic
selection took 55, 48 and 72 ms against dense 497, 497 and 728 ms.
Final states and signed volumes agreed exactly. With coherent wet rows,
compact took 13.8 versus dense 180.2 ms at 2%, 150.7 versus 225.9 ms
at 50%, and 294.3 versus 289.9 ms at full coverage. On 2,097,152 cells
at 2% the corresponding times were 45.7 and 695 ms.

[Interval transactions](transactions.json) covers 900 s on the refined
river. Rollback took 0.20 ms with no state upload. An injected step-limit
failure left the previous face ledger intact. Retrying reproduced the
water state, totals and all face volumes exactly. On a Xeon 6975P-C,
45 separate intervals took 3.48 s including 767.48 MB returned over
the CPU worker pipe. A single gauge history returned 17.11 MB in 2.45 s
with identical samples. The underlying loops took 2.46 and 2.41 s.
The maximum budget error was 1.23e-9 m³ or less.

[Shared vector arithmetic](shared-vectors.json) compares the original
x86 AVX2 implementation and the common four-cell kernels on a Xeon
6975P-C. The 30 s pair took 3.049 and 3.058 s. The 180 s pair took
21.258 and 21.113 s. All eight fields and the 745/1 counts agreed
exactly. This small timing difference does not establish an x86 gain.
The paired streaming test measured 18.13, 32.40 and 34.69 GB/s on one,
two and four threads.

[Accepted histories](weekly-actions.json) use the 192-cell reduced channel
and all spatial Manning gradients. On EPYC 9V45, keeping one input in
four reduced the four-day reverse from 814 to 350 ms with a 16 MiB
tape. Keeping all 5,760 inputs required 64 MiB and took 309 ms. At six
weeks and 60,480 steps, a 64 MiB tape at spacing ten took 6.39 s versus
2.96 s at spacing one with 640 MiB. All gradients matched exactly between
memory policies on each case. The six-week transpose difference was
7.65e-14. See the [matched GPU experiment](https://github.com/Lincoln-Environmental/FloodWarp/blob/dev/benchmarks/weekly_gtx1050.md)
for the same control. The CPU still reconstructs one stencil per
reverse step, even with all its inputs available.

On the [24-step spatial Orton trajectory](series-tape.json), eight
ordinary slots took 0.84 s forward plus 7.03 s reverse. Two roots
and a full 1,100 MiB tape took 1.17 plus 6.85 s, using 2.50 GB in total
instead of 1.85 GB. Saving every fourth input with two roots used
1.64 GB and took 0.82 plus 7.71 s. Samples and all five gradient
fields agreed exactly. The extra storage stays optional.

[Coherent occupancy](coverage.json) found a crossover near 80–90% of the
524,288-cell raster on this runner. Compact took 360 versus dense 517 ms
at 64%, 517 versus 543 ms at 80% and 537 versus 527 ms at 90%. Extent
alone cannot predict sparse work on isolated or winding fronts.

[Receding rain and compact pressure rows](incidences.json) on EPYC
9V74 used a short shower over 64% wet rows. Changing the return to
compact execution from 60 to 72% of eligible spans reduced the loop
from 912 to 710 ms, compared with 708 ms for manual compact. The
dense entry threshold remains 80%. The installed test also reactivates
the banks with a second shower.

On the refined mesh, precomputing signed incidences reduced baseflow
pressure preparation from 696 to 562 ms and total time from 4.12 to
4.03 s. Diagonal PCG at the crest took 7.02 versus 7.22 s. V-cycle
PCG stayed at 7.47 s and recession varied by up to 4%. The additional
storage is 24 bytes per equation and 16 per incidence on this host.
All compared states, integrals, samples and hydraulic counts agreed.

[Aligned river neighbours](aligned.json) uses four cached indices only
for interior rows with exact signed unit moments and zero skew. The
shared full-grid controls were replaced by the three local fields.
On EPYC 9V45 the 900 s base, 120 s crest and 60 s recession took
7.63 versus 8.09 s automatic, 12.71 versus 13.04 s subcycled and
22.19 versus 23.81 s explicit. The comparison required identical
work counts, water states, all ledgers and all signed face volumes.
