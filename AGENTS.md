# Working on GPU Execution

Work on pdurney93/Gpu-execution main. Read [the architecture](ARCHITECTURE.md)
and the [integration records](platform/results/darcy-consolidation/README.md)
before proposing a solver. The maintained production finite-volume solver is
in native/rust/vulkan-solver. Keep numerical algorithms there. Keep domain
preparation and independent qualification in the client application.
DarcyWarp dev is the groundwater reference. Leave its experimental Vulkan
branch and all upstream reference repositories unchanged.

* The root Cargo workspace is the optional Warp compiler. Keep its tests
  and compatibility contract separate. Never redirect a failed production
  plan to the compiler or CPU. Preserve explicit overrides and diagnostics.
* Reuse Grid, Period, Plan, Session and their rebind and differentiate APIs.
  Batch steps with compatible topology. Keep storage history and Krylov
  vectors resident. Fetch outputs together. Check every endpoint before
  publishing it. Preserve two-part heads through budgets and checkpoints.
* Use explicit code without lambdas. Preserve attribution, especially
  native/rust/vulkan-solver/ORIGIN.md and native/THIRD_PARTY_NOTICES.md.
* Only locked release builds qualify performance. Run targeted regressions
  for changed behavior. Reuse archived controls for unchanged solvers.
  Compare physical hardware, identical data, settings, convergence and
  work counts. Report preparation, solve, transfer, independent audit,
  cold wall, warm repeats, memory and thermal slowdown separately.
* Validate before committing and publishing incremental changes. Update
  the capability table and receipts as coverage changes. Check archival
  tags and remote branch identities before any branch retirement.

## Production qualification

Use device acceptance for application timings. Keep the local and physical
GPU gates active. Report any required safeguards. Use explicit independent
or periodic verification for scientific qualification and time it separately.
The primary comparator is the fastest validated personal DarcyWarp dev Warp
CUDA path. Run workloads sequentially. Use native NPFLinearization and the
bundled Canterbury model for calibration. Preserve MF6 forward compatibility.
See [the matched application receipts](platform/results/darcy-consolidation/README.md).

For heat and solute transport retain the single shared implementation in
src/transport.rs and shaders/transport.comp under native/rust/vulkan-solver.
Reuse the stationary flux and donor limiter for changing water. Advance
mass at both stages. Check rejected trials and interval rollback before
changing the device state layout. Keep checkpoint and output costs separate.

Share the recorded KrylovGraph and vector.comp for the implicit scalar
operator. Use heat.glsl for signed heat increments and tr_assemble for
solute inventory. Avoid sending dense arrays for uniform thermal steps.
Keep the energy and mass gates distinct. Qualify changes with native
DarcyWarp device="vulkan:0" tests and the matching Warp CUDA case.

For implicit heat advection use limiter.glsl for the directional or
strongest-inflow correction. Retain separate increments in face jumps.
Check a reversing history, a nonuniform mask and failed Newton recovery.

For native DarcyWarp checkpoints keep the ordinary multi-period action
on the original schedule. Only an explicit checkpoint needs a saved
device slot. Exercise test_device_linearization_checkpoint and the
DarcyWarp test_restore_step_without_overwriting_latest_trajectory.
The one-step head buffer and the multi-step archive have different
addresses. Include heat and solute rollback checks when changing
src/engine.rs Checkpoints.

Surface water uses Surface in src/surface.rs and shaders/surface.comp.
Keep the shallow-water flux shared by adjacent cells and preserve trial
isolation for rejected CFL proposals. Run platform/test_surface.py with
the release worker. Compare with FloodWarp's public factory and CUDA
graphs using platform/check_surface.py. Use --graded for changing cell
widths and FLOODWARP_CUDA_RESTART=1 for snapshot tests. Specialize the
pipeline on graded widths, slope limiter, CFL policy and timestep predictor.
Keep dimensions and forcing values dynamic. Qualify sparse changes with
the north-channel fixture and the graded wet-front test. The FloodWarp
public factory lives on Lincoln-Environmental/floodwarp dev. The groundwater Krylov solver and generic Warp importer are
unrelated to the explicit shallow-water integrator.

For a single steady confined period with linearize=True retain the
physical schedule in the initial input and every rebind. The shorter
DWVK0001 layout is for forward solves. Test single_steady_linearization_rebind
and the DarcyWarp native optimizer conductivity fit when changing encoding.

Directed drain sensitivities use Session.solve_linearized on DWVK0006.
Keep the unshifted endpoint slopes, transpose before scaling and retain
the low head in checkpoints. The compressed face layout is incompatible
with try_rebind_faces. Check platform/test_finite_volume.py with
`-k directed`, the Rust plane tests and DarcyWarp's native directed
tests. MF6 remains a forward reference.
