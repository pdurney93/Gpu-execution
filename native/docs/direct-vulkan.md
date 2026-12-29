# Native Vulkan versus graph replay on the GTX 1050

[Raw trials](../../platform/results/direct-gtx1050/) on the same 4 GiB
GTX 1050, PCI 01:00.0, driver 580.196.07, Warp 1.17.0. These are
short release screens on an active display GPU. The initial trials
ran at 84–85 C. Two warm rounds reverse execution order after round
zero. Treat small differences and single-dispatch wall times with
caution. The files include clock readings, first runs and maximum
errors. Background compilation can affect the host measurements.

## What the measurements isolate

Median synchronized wall microseconds. A is native Warp graph launch.
B uses captured Rust operations with checked CubeCL/wgpu sequence
replay where eligible. C runs exported CubeCL addition SPIR-V via ash.
D runs independent GLSL compiled to SPIR-V via ash. C and D reuse one
prerecorded primary command buffer with a compute dependency between
stages, one queue submit and a fence. All paths reset inputs and check
outputs outside the replay interval.

| Elements and operation | A | B | C | D | D throughput / A |
|---|---:|---:|---:|---:|---:|
| 100,003 add ×100, matched export |2592.94|3268.48|2826.56|2822.61|92%|
| 1,031 add ×1000 |1724.64|3334.13|3507.67|3576.86|48%|
| 1,000,003 dot, ordered |544.87|917.42|—|1832.01|30%|
| 1,000,003 projection and dot |629.10|1008.24|—|1838.32|34%|
| 1,000,003 red/black |509.95|1200.33|—|591.97|86%|
| 1,000,003 smoothing sequence |3359.93|4932.79|—|2660.50|126%|
| 5,000,003 add |1265.49|2059.35|1394.72|1340.31|94%|
| 5,000,003 triad |1369.89|1496.97|—|1335.25|103%|
| 5,000,003 seven-point stencil |2960.44|6630.41|—|2996.04|99%|
| 5,000,003 gather |6993.93|8268.10|—|8939.32|78%|
| 5,000,003 face flux |8489.47|15583.57|—|13460.40|63%|
| 5,000,003 flux and update |8932.29|14832.99|—|14181.40|63%|

Only `exact-100003` pairs B with the exporting build (SPIR-V cache
milestone 5387665). The `latest` runs use the da803a8 bridge and retain
the earlier shader for C. The matched 100 additions saved 442 µs
switching execution path and only another 4 µs changing the shader.
That bounds the opportunity for this sequence, including launch,
validation and synchronization differences. It does not separate their
individual costs. Eager CUDA took 2689 µs. At 1,031 elements ×1000
eager CUDA took 25,302 µs. Direct Vulkan still spent 3432 µs on the GPU
versus a CUDA event interval of 1721 µs despite a single submission.

The large add measured 1214 µs between Vulkan timestamps, about
99 GB/s for two reads and a write or 4.12 billion updates/s.
The large flux took 13.32 ms on device versus 8.43 ms between CUDA
events. Its gap survives removal of most host work. Workgroup tree
reduction cut the million-element direct dot to 558 µs. This changes
addition order. The exactly representable test data passed but cannot
establish equivalence for arbitrary FP64 values. Keep the ordered
solver path. Neither stencil nor flux yet has a matched C export.
The data support reducing repeated dispatch and testing more shader
exports before committing to native runtime integration.

## Reproduction

Use the existing release Vulkan and separate CUDA reference environments.
Use trusted local shader files only. The native executable is an isolated
experiment with a fixed binding ABI, including physical storage addresses
for the optional generated case. It is unsuitable for untrusted shaders.

```bash
dir=$(mktemp -d)
src=native/rust/vulkan-probe
cargo build --release --locked --manifest-path "$src/Cargo.toml"
for op in add axpy triad stencil gather relax flux update project dot reduce tree
do
  glslangValidator --target-env vulkan1.1 -V -D${op^^} -o "$dir/$op.spv" "$src/compute.comp"
  spirv-val --target-env vulkan1.1 "$dir/$op.spv"
done
GPU_EXECUTION_RUNTIME=portable .venv/bin/python -Bu platform/benchmark_direct.py \
  --reference-python .venv-reference/bin/python --probe "$src/target/release/vulkan-probe" \
  --shaders "$dir" --n 100003 --repeat 4 --control --output "$dir/results.json"
```

Use `--cases add add:10 add:100 add:1000` for sequence scaling.
For C warm the add case with a private persistent CubeCL cache using
the exporting build, close the worker, then run
`python platform/export_vulkan.py "$cache" "$dir/generated.spv" execute_6bcfe278`.
Validate with spirv-val targeting Vulkan 1.3 and add `--generated`.
The harness checks the qualified binary digest. Compiler changes require
reinspection of entry point, address order, metadata and workgroup size.
Run a separate correctness pass with
`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` as in development.

CUDA event intervals can include idle time. B has no GPU timestamps.
The host submit interval includes replay processing. Memory counters
cover tracked buffers or pool high water, not whole-device residency.
Preparation and recording are separate from warm execution. Zero
optional trace timers mean disabled instrumentation. No hardware
register, occupancy or memory transaction counters were collected.

## Reducing dispatches in the existing compiler

Enable `GPU_EXECUTION_POINTWISE=on` before capture to combine identical
verified single-block maps using only the current lane's element.
Identical bindings and parameters, proof leases and original operation
order are required. The compiler declines indirect accesses, flags,
scatter, reductions, branches and mixed multiply/add chains. Splitting
runs at 256 bounds work per invocation. The feature remains opt-in.
The regression in test_graph_staging covers a 257-launch boundary with
three different starting values.

Same release binary, 100,003 elements, four warm trials per variant,
synchronized µs. The off17 and on17 files reverse the case order.
The graph-enabled CUDA baseline executes the original launch list.

| Adds | Vulkan off | Vulkan on | CUDA in on run | Fused dispatches |
|---:|---:|---:|---:|---:|
|10|487.50|273.52|281.69|1|
|100|3058.11|1127.93|2593.55|1|
|1000|29577.07|9097.62|27604.00|4|

The earlier plain and fused screens gave 28.63 and 10.19 ms for 1000.
All updates matched the oracle exactly. For 1,031 elements ×10 the
fused bridge still took 237 µs against 53 µs for CUDA. The optimization
reduces global communication for strictly local recurrences. It cannot
combine dependent projections, stencil stages or different color
sweeps using this proof. No application speedup is claimed.

Next qualify additional exported kernels, particularly stencil and
flux, and split the interpreted Hancock path into smaller compiled
regions. Check whole-application behavior before enabling fusion by
default. Native conditional loops, a production ash backend, alternate
subgroup reductions and cross-vendor performance remain unqualified.

## Isolated application kernels

[Matched release control](../../platform/results/expansion-gtx1050/control24.json)
on the same GPU at 79 °C. Each graph or command buffer executes 100
dependent launches over 100,003 elements with 128 threads per group.
Four warm rounds alternate order. All values matched the independent
FP64 recurrence exactly, including the final partial workgroup.
Synchronized median wall times are in microseconds.

| Unmodified kernel | CUDA graph | Exporting bridge | Same SPIR-V via ash | Independent GLSL via ash | Current bridge control |
|---|---:|---:|---:|---:|---:|
| DarcyWarp `_prolong` |5622.70|6467.75|5975.16|5977.66|6192.20|
| FloodWarp pressure `_direction` |4583.79|5300.27|4678.11|4847.78|4682.05|

The exporting bridge (5387665) recorded 100 individual replay hits.
The current bridge (G24, `candidate` in this file) replayed one cached
sequence with 100 dispatches and one synchronization. Its flow pass
affects transactional preparation only. Both bridges had one Rust
graph replay per sample. Neither provides per-dispatch timestamps.
Generated and independent Vulkan GPU intervals were 5891 and 5895 µs
for prolongation and 4554 and 4795 µs for the direction update. The
exporting bridge had 493 and 622 µs more wall time than direct replay
of its own binaries. The newer sequence path closes much of that gap.
Neither kernel shows a material benefit from rewriting its shader by
hand. These tests use controlled dyadic input, an irregular parent
table and the taken direction branch. Their timings apply only to
these two kernels.

Use the reproduction commands above with `prolong direction` in the
GLSL build loop. Supply the two unmodified checkouts to the benchmark.
For a fresh export set `GPU_EXECUTION_SPIRV_CACHE` to an empty directory,
use the exporting wheel as `--bridge`, omit `--candidate` and
`--generated`, and let the workers exit. Export and validate both
binaries before running the matched comparison.

```bash
python platform/export_vulkan.py "$cache" "$dir/generated_prolong.spv" execute_666475bf
python platform/export_vulkan.py "$cache" "$dir/generated_direction.spv" execute_34e4287c
for f in "$dir"/generated_*.spv
do
  spirv-val --target-env vulkan1.3 "$f"
done
.venv/bin/python -Bu platform/benchmark_direct.py --darcy "$dw" --flood "$fw" \
  --bridge "$exporting" --candidate "$unpacked" --reference-python .venv-reference/bin/python \
  --probe "$src/target/release/vulkan-probe" --shaders "$dir" --generated \
  --cases prolong:100 direction:100 --n 100003 --repeat 4 --output "$dir/application.json"
```

The runner supplies the matching physical address order, metadata
extent and scalar image. The qualified hashes guard this specific
layout. The independent and exported shaders passed a separate
validation-layer run at 1,031 elements. Applying the installed layer
to the entire process tree also reported unknown device-create
extension structs and a descriptor pool with zero pool sizes in the
wgpu workers. These diagnostics remain unresolved. Performance runs
used no validation layer.

## Fused FP64 reduction controls

Build the standard probe and shaders above, then add these six trusted
variants. The optional shuffle variant requires a 32-lane subgroup
with relative shuffle support in compute. Omit shuffle from both commands
and from verification on other devices.

```bash
for order in serial shared shuffle
do
  for operation in dot project
  do
    file="$dir/${order}_${operation}.spv"
    glslangValidator --target-env vulkan1.1 -V -D${order^^} -D${operation^^} \
      -o "$file" "$src/fold.comp"
    spirv-val --target-env vulkan1.1 "$file"
  done
done
probe="$src/target/release/vulkan-probe"
.venv/bin/python -Bu platform/verify_direct_folds.py "$probe" "$dir" 0000:01:00.0 --shuffle
GPU_EXECUTION_RUNTIME=portable .venv/bin/python -Bu platform/benchmark_direct.py \
  --reference-python .venv-reference/bin/python --probe "$probe" \
  --shaders "$dir" --n 1000003 --repeat 6 --cases dot project \
  --folds serial shared shuffle --output "$dir/folds.json"
```

Replace the verification PCI address with the selected device. The probe
accepts an optional last file containing X then Y in native FP64 order.
Verification includes cancellation, non-dyadic products, partial tiles,
multiple passes, in-place projection updates and repeated command replay.
Use synchronization validation during verification only.

All fused paths write the same updated vector as the separate map,
then reduce rounded products directly into one partial per 256 elements.
The initial product array needs no device traffic. The probe keeps the
unused scratch allocation for other operations. Each subsequent dispatch
consumes the prior level after a compute barrier. There is one host wait
for the recorded sequence, with restoration and verification timed separately.

* `serial` reproduces `reduce_ordered` including a short final row.
  A group loads eight consecutive rows. XOR the low three column bits
  with the row index to distribute simultaneous shared-memory reads.
  The eight writers each perform a left fold. The preferred workgroup
  has 256 threads, falling back to 128 on smaller hardware.
* `shared` and `shuffle` specify a different reduction order at each level.
  Each 32-lane group adds at offsets 16, 8, 4, 2 and 1, with zero padding,
  followed by a left fold of the eight leaders. They share an oracle.
  Only the first level uses the same tree as Warp's 256-element tile.
  These controls do not modify the checked runtime or its packet semantics.
