# Full shallow water on GTX 1050

The direct worker uses adaptive MC limiting, Taylor midpoint prediction,
a shared contact-HLL flux, hydrostatic bed corrections, a donor budget
and split Manning and source updates. State and ledgers are FP64. The
default evaluates just the range-checked Manning power in FP32, matching
the FloodWarp factory. Set fp32_power=False for double precision throughout.
On rejection the solver recomputes the trial at 95% of the CFL limit.
A failed interval requires an explicit checkpoint restore. Checkpoints
retain the proposal, forcing, accepted state, maximum and cumulative depths.

## Matched masked dam break

Use FloodWarp dev at 702f1b1e on PYTHONPATH, NVIDIA Warp 1.17 and the
locked release build described in the project README. Run the commands
sequentially on the same physical card. Use the path to the release
finite-volume worker as FINITE_VOLUME_BIN.

```sh
python platform/check_surface.py cuda /tmp/surface-cuda.npz
python platform/check_surface.py vulkan /tmp/surface-vk.npz
python platform/check_surface.py compare /tmp/surface-cuda.npz /tmp/surface-vk.npz
(cd platform && python -m unittest test_surface)
```

The 512 × 256 mesh has unequal uniform widths, a mask hole, spatially
varying bed, two stage boundaries, free outflow, wet and dry regions,
rain, infiltration and friction. Integrate 4 s from the same initial
state with CFL 0.4 and maximum step 0.5 s. Fetch h, hu, hv and peak depth.
The first run includes module loading and graph capture. Restore the
initial state before measuring the warm loop. Compare fields separately.
The internal volume balance gate stays enabled.

Initial release measurement on 30 December 2026, in seconds. Setup here
includes the initial checkpoint. The wall column includes the warm loop
and requested outputs, excluding restore and comparison.

|Implementation|Setup|Restore|Warm numerical|Volume gate|Outputs|Warm wall|
|---|---:|---:|---:|---:|---:|---:|
|FloodWarp factory, dense CUDA graph|0.0989|0.0082|0.2344|separate accounting|0.0019|0.2374|
|Shared Vulkan, 16 trials per batch|0.0923|0.0006|0.2471|0.00058|0.0458|0.2937|

Both took 42 accepted steps and one rejection. Maximum depth difference
was 2.69e-8 m and maximum momentum difference 3.40e-8 m²/s. Net balance
residuals were -2.91e-11 and -4.37e-11 m³ respectively. Vulkan committed
50,912,608 bytes before checkpointing. The initial run did not sample
process peak memory. The independent comparison was outside both timers.

## Scope

Use uniform rectangular meshes, static masks and reflecting, free or
velocity-extrapolated stage faces. Update prescribed stages, rain and
finite-supply loss rates between calls. No automatic conversion of
FloodWarp projects, graded grids, sparse tiles, structures, stage series
or implicit gravity is implied by this result. Only signed net boundary
depth is available per cell. The full face-volume ledger remains pending.

## Profile and targeted optimization

The initial implementation at 69e6a16 spent 78 ms predicting traces,
70 ms on faces and 95 ms on the two source and commit passes in a
timestamped warm replay. Set DW_VK_PROFILE=1 for stage totals on stderr.
The updated kernels share reciprocal depths and use FloodWarp's short
interval expansion for the momentum integral. The common transfer
buffer now prefers host-cached coherent memory. On Linux the worker
also requests 1 MiB pipes when permitted.

On the same card and input the unprofiled release replay took 0.20335 s
numerical (0.20288 s GPU), 0.00048 s volume check, 0.00875 s for both
outputs and 0.21271 s warm wall. Device checkpoint restore took 0.00070 s.
The new shader cache was cold. Model preparation took 0.01847 s. The
initial setup with the revised shaders took 1.0523 s
including 0.9309 s pipeline creation and the initial checkpoint. Committed
bytes before checkpointing were 53,009,760. Reusing the CUDA control
above, 42 steps, one rejection and the maximum field errors were unchanged
at the reported precision. Net volume error was -1.46e-11 m³. Loading
and independently checking the two saved results took 0.126 s outside
the warm timers. These are single measurements on one workload.
