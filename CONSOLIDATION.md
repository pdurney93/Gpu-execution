# GPU Execution consolidation plan

The production reference is the direct Rust Vulkan finite-volume implementation
in [native/rust/vulkan-solver](native/rust/vulkan-solver), as qualified at
[b46a93c](https://github.com/pdurney93/Gpu-execution/commit/b46a93c6b7f52e7f15d384fb4eb8d97478368c5f).
Work lands directly on pdurney93/Gpu-execution main and pdurney93/DarcyWarp dev.
Keep the DarcyWarp native Vulkan branch and all external references untouched.

## Baseline and decision rules

Use the [direct receipts](platform/results/finite-volume-gtx1050/README.md)
for acceptance. The [reduction controls](platform/results/reductions-gtx1050/README.md)
document the earlier static trials and the reasons to keep ordered reductions.
Warm medians on the physical GTX 1050 were 0.494 s for 592,515 sites,
0.0687 s for four dry transient steps, 0.704 s for the 25-period Freyberg
chain with 40 reaches and 0.421 s for four transient steps with vertical
lines on 124,131 sites. The steady high-contrast control on that grid
has different inputs. The single cold 1503 and 1504 solves were 59.43 and
122.98 s. They verified checkpoint identity, including the 1504 low terms.
The earlier 954 ms importer trial does not qualify production performance.

* Preserve FP64, explicit true residuals, separate V and Z, two-pass
  orthogonalisation, backtracking, physical and component checks, and the
  existing continuation and compensation mechanisms. Preserve the explicit
  recovery paths in DarcyWarp. Avoid changing arithmetic to chase bitwise
  matches. Use existing independent scientific gates.
* Build only locked release workers for qualification. Check the physical
  adapter, model hash, initial heads, settings, counts and independent gates.
  Use identical DEM starts for steady MF6 comparisons. Record setup, solve,
  readback, independent verification, wall time, memory, iterations and
  recovery separately. Keep warm replay and cold application runs distinct.
* Select the validated direct plan on Vulkan. Select vertical lines for
  supported layered transient cases. Retain the measured static smoother.
  Honour explicit settings or reject unsupported ones. Never silently switch
  to CPU, CubeCL or Warp import. Keep the optional importer for general Warp
  programs. Native CUDA and Rust CPU remain separate reference backends.

## Implementation status and remaining work

The [capability matrix](ARCHITECTURE.md) describes the current execution
paths and their limits. Use the [application measurements](platform/results/darcy-consolidation/README.md)
for performance comparisons against the fastest matched Warp CUDA settings.
Reuse the earlier receipts when a change leaves the relevant path untouched.

1. **Groundwater and streams.** DarcyWarp dev constructs direct Vulkan
   plans for native and imported models. Storage and GHB can ground a
   component. The worker supports branched streams, repeated exchanges,
   routed storage and stream-control derivatives. Keep the weak-anchor,
   steady-to-transient and directed-drain switch tests when changing
   acceptance. The 2D unconfined Picard outer iteration remains on the host.
2. **Resident histories.** Hāwea completed 1,807 steps in 43 batches with
   every head saved. The [installed run](platform/results/darcy-consolidation/hawea-cli.json)
   reduced setup to 10.236 s. CUDA setup took 6.634 s. Profile remaining
   host packing, rebinds and output separately before changing the solver.
   Keep restart identity, low head terms and period budgets intact.
3. **Native calibration.** Use NPFLinearization for matrix-free actions
   on accepted steady and transient states. Keep the native Canterbury fit,
   transpose and finite-difference checks and Model Optimizers compatibility.
   MF6 remains a forward reference. Continue testing active-set changes
   with physically admissible directions.
4. **Transport and heat.** Direct explicit and implicit solute paths and
   orthogonal heat are integrated. Keep dry inventory and rollback tests.
   Heat still needs end-to-end improvement, especially around host work.
5. **Regional qualification.** Forward Vulkan runs completed on 1503 and
   1504. The matched CUDA attempts hit thermal limits. Resume only on a
   cooled, monitored system, running each backend separately. Incomplete
   CUDA attempts cannot establish a speed ratio.
6. **Retirement.** The [archive table](ARCHITECTURE.md#retired-routes)
   records the retired crates, preserved reference kernels and original
   receipts. Publish and verify the local archive tags with Git credentials,
   recheck the five remote tips against those tags, then retire those heads.
   Keep main as the only maintained GPU Execution branch.
7. **FloodWarp.** The [matched Hancock cases](platform/results/surface-gtx1050/README.md)
   cover uniform and graded grids, wet fronts, storm forcing, conservation,
   restart and timestep options. Reuse the resident surface solver and
   combined state readback. FloodWarp dev supports raster project loading,
   accepted-clock replay, sparse gauges and resident control changes.
   Analytic hydraulic derivatives, structures and implicit gravity
   remain outside this implementation. Use the corresponding validated
   CUDA equations and fixtures for each extension.
