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

## Implementation and gates

1. **Established**. Review history through b46a93c, the session protocol,
   typed Grid and Period API, shaders, release checks and regional replay.
   The direct solver already owns packed multigrid, FGMRES, wetting/drying,
   transient storage, threshold and limited exchanges, routed chains,
   directed drain planes, tangent sweeps and reverse calibration.
   Main now packages the release worker without replacing NVIDIA Warp
   (3db50d2) and writes the existing plan formats (5998de1).
2. **In progress**. Bind normal DarcyWarp construction and MF6 preparation
   to that worker. Map Cartesian and layered faces, CHD, source/gross rates,
   GHB, repeated DRN/RIV entries, SS/SY, prescribed schedules and SFR.
   Preserve reach order, low terms, HDS exports, diagnostics and restart
   identity. Check heads, fluxes and local balance before publishing results.
   Verify direct dispatch on hardware, including failures and rebind.
3. **Next**. Use multi-period resident plans for compatible histories and
   expose existing tangent, reverse and observation replay APIs. Test
   steady-to-transient changes, dry cells, restart, finite differences,
   transpose consistency, Freyberg and regional prepared data. Demonstrate
   the actual dispatch through DarcyWarp. A standalone worker run alone
   does not qualify an application path.
4. **Close proven gaps**. Ordinary plans currently require prescribed
   restraint. Audit and extend this for independently grounded GHB and
   storage cases. The direct channel contract covers chains with one reach
   per free row. Branching, channel storage and stream derivatives require
   extensions. Check pass-through faces, reducing wells, EVT, transport and
   heat against dev before claiming parity. Keep missing features explicit.
5. **Consolidate**. Inventory the old application crates, probes, CubeCL
   static example and dependent workflows. Preserve useful unique kernels,
   tests, licenses and receipts. Tag verified tips before retiring obsolete
   implementations and remote branches. Archive tags exist locally. Remote
   tag publication and branch deletion require authenticated Git access.
   Recheck clean builds, source export, installed packages and CI. Maintain
   AGENTS.md, ARCHITECTURE.md and README.md with the verified results.
6. **FloodWarp follows DarcyWarp qualification**. Establish the fastest
   validated CUDA reference first. Reuse the direct device, buffer,
   command and reduction infrastructure. Implement the surface-water
   equations and validate wet fronts, conservation and timing against CUDA.
   Keep groundwater discretisation and the importer out of this path.

A phase is complete only when its implementation and validation evidence
are on the appropriate branch. Record unqualified cases and failures in
the handover. Do not count historical measurements as new application runs.
