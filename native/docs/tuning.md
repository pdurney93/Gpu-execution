# Vulkan calibration

Use the same checkout, Rust compiler, build profile and flags for the CLI
and application. No Python, CUDA, network service or model data is needed
by the installed tuner. Run from the repository root with a working Vulkan
driver. Commands write JSON to standard output.

```sh
cargo build --locked --release -p gpu-execution --features vulkan --bin gpu-execution
export PATH="$PWD/target/release:$PATH"
gpu-execution devices
gpu-execution tune --device vulkan:0
gpu-execution profile --device vulkan:0
gpu-execution benchmark --device vulkan:0
```

Choose the selector reported for your adapter. Check the probe results
and driver before interpreting timings. Heap capacity and the usable
single-buffer limit do not measure free VRAM. Unknown capabilities can
be absent. Only use `vulkan-software` for CPU-based Vulkan testing.
Its results have their own namespace.

A first calibration budgets 60 seconds. Repeating it fills missing
entries. The budget is checked between trials, so a running shader,
compilation or readback can take it over the deadline. Exhaustive search
budgets 240 seconds and revisits standard entries. To limit the search
or clear only the selected hardware and runtime profile, use e.g.

```sh
gpu-execution tune --device vulkan:0 --exhaustive --seconds 180
gpu-execution tune --device vulkan:0 --family stencil2d --precision f64 --size large
gpu-execution tune --device vulkan:0 --family graph --size tiny --exhaustive
gpu-execution tune --device vulkan:0 --family readback
gpu-execution tune --device vulkan:0 --family checked --precision f64
gpu-execution tune --device vulkan:0 --family structured_gather --size medium
gpu-execution tune --device vulkan:0 --family ordered_fold --precision f64
gpu-execution tune --device vulkan:0 --family compiled_queue --size medium
gpu-execution tune --device vulkan:0 --family work_queue --size medium
gpu-execution tune --device vulkan:0 --reset
```

The benchmark compares Rust CPU, forced generic Vulkan and the active
Vulkan policy on disposable resident inputs. It samples a subset of
families by default. Use `--exhaustive` or a family filter for others.
Tiny inputs cover single lanes and short tails. Other inputs have about 10k, 100k, 1M and 10M elements, including odd
extents. The size filter selects input size. The cache uses launch worker
count, which can be smaller for reductions and grouped writes. Buckets
end at 128, 16,384, 262,144 and 2,097,152 workers. The final bucket is unbounded
within the runtime's allocation and index limits.

## What changes at execution

The importer and Rust kernel macro classify an eligible launch by
operation family, types, rank and available indexing information.
The generic plan uses 128 lanes with one logical item each. The search
tests permitted power-of-two workgroups, 2D and 3D geometries and up to
four items per lane. It excludes unsafe combinations such as batching
across early exits. A separate candidate for scalar and paired sums
combines the final two passes when 33 to 128 inputs remain, preserving
the 32-way addition order. Indirect launches keep their prepared grids.
Checked programs keep their validation and instruction schedules.

The `checked` family calibrates the shared FP64 evaluator using a
reversed gather, conditional arithmetic and staged stores. A winning
width must also beat the generic launch on a loop with eight or sixteen
iterations per worker. Only that width goes through the second search.
Both outputs must match Rust CPU bit for bit. If the budget expires
before confirmation, the entry is left for a later calibration.
The profile reports times for the first workload. Calibration counts
the extra check in `extended_confirmations`. The search measures
31, 10,003, 100,003 and 524,287 workers. The last size keeps the sample
inside one register window. Larger launches choose a width per active
window, including the final partial window. Only linear workgroups with
one item per lane are eligible. Worker IDs, packet membership and
reduction order stay fixed. A checked window counts as one plan even
when it resumes across multiple dispatches. A conditional indirect
device handle is rejected before staging because checked completion
requires a direct launch. The Python tuning interface accepts
`family="checked"` with `precision="f64"` for the evaluator, including
programs that convert narrower input storage.

The `ordered_fold` family times repeated direct replays of a verified
FP64 map with one output per term and a left-to-right sum per range of
up to 256 terms. The cancellation fixture checks the output array and
every partial sum bit for bit. The tuner compares 32 and 64 lanes with
the 128-lane default. Only term generation changes. Each group retains
the original logical range, shared scratch and serial addition order.
The lookup uses the range count times 256, including the last short
range. Both ordinary and recorded dispatches use this selection.
Recreate a recorded graph after changing the tuning profile.

The `graph` family also supplies the polling interval for a certified
recorded loop. Use `GPU_EXECUTION_INDIRECT_BATCH` for a diagnostic
override of 1, 2, 4, 8, 16 or 32 bodies between host checks. Unset it
to use the saved profile or the deterministic default of eight.
Compare an isolated profile to deterministic defaults with
`benchmark_basin.py --reference-python <python> --tuning-dir <directory>`.

The FP64 `structured_gather` family compares the checked evaluator
against compiled nested loops with linear workgroups. Each row reads
two indirect triples and applies dynamically indexed weights. All
results must agree bit for bit with an independent Rust loop. Trials
include packing, staging and the status check. The generic path wins
ties. Use `GPU_EXECUTION_STRUCTURED_SHADER=auto` or
`Program::with_tuned_structured_shader()` to use a winning profile
on eligible compact loops. The key uses the flattened launch size.
No matching entry, disabled tuning or a fixed workgroup override keeps
the original evaluator. Explicit `0`, `1` and `large` select the
compiler budget independently of profile selection. Larger shaders
are excluded from automatic selection. Confirm the committed path in
the application trace (`compiled_device_structured`).

Two FP64 work-list families jointly calibrate physical workgroup size
and parallel workers per direction. `compiled_queue` uses the compact
shader and `work_queue` exercises two directions in the shared evaluator.
Both use real verified IR with indirect reads, branches, staged writes
and a floating-point maximum. The independent CPU expression checks all
outputs. A requested parallel trial must commit the selected path.
The original unit stride remains the control. In a winning parallel
entry, `group[0]` is the lane count and `batch` the number of groups per
direction. Their product cannot exceed 4,096. A default strategy keeps
the original schedule. Ordinary calibration covers 10,003 and 100,003
records. Select either family or exhaustive search for the million case,
whose single-worker control may exceed the ordinary budget.

Opt in with `GPU_EXECUTION_QUEUE_WIDTH=auto` or
`Program::with_tuned_queue()`. The device uses the largest bound record
count for the capacity bucket and reads no live count back. Missing
entries, disabled tuning or unrelated fixed workgroup overrides keep
the original schedule. Explicit numeric widths override automatic
selection. The compact compiler limit still applies with auto.
Use `--family compiled_queue` or `--family work_queue` with
`gpu-execution benchmark` to verify profile reuse. The same filters
are accepted by the Python bridge. Check whole-solver traces too,
especially `queue_workers`, `execution_path` and `adjusted_launches`.

Candidate runs include synchronization. The Rust reference and generic
path must agree. A candidate must reproduce all observed finite results
bit for bit. The search confirms substantial improvements in reverse
order and keeps the generic plan on close calls. If both comparisons
favor a candidate but the faster batch takes under 12 ms, repeatable
built-in workloads get one longer confirmation, up to four times the
original batch size. Both paths must still match the CPU and the
candidate must retain a 5% margin. Calibration reports the number of
these checks in `extended_confirmations` and how often the generic path
was restored in `reverted`. Single-run trials keep their call counts.
Check `adjusted_launches` and measure the actual solver. A faster
calibration workload can still select a slower schedule for a model.
The tuner does not change accuracy, convergence, boundary conditions
or precision. Shared-memory caching, subgroup arithmetic and occupancy
optimization remain outside the current search.

For an already eligible captured loop, the profile can vary the number
of predicated bodies submitted between host checks. The default is eight.
Calibration compares four and sixteen, adding one, two and thirty-two in
exhaustive mode. Each trial checks 37 active steps and a partial final
batch using integer counters. The key uses the largest body dispatch on
each replay. Each nondefault loop counts once in `adjusted_launches`.
This does not enable capture in additional models or spatial local time
stepping. Use `Strategy::batched(4)` for a fixed Rust override. Profile
format 2 isolates these choices and the new tiny bucket from older runs.

The `readback` family measures 64 pairs of one-element buffers per batch.
The first buffer contains an i32 flag. The second contains an FP32 or
FP64 value. The generic path reads each buffer separately. A paired
request uses one CubeCL read and preserves both types. The two precisions
are calibrated independently. The paired strategy has one host request
and two items. Each selected pair contributes one to `adjusted_launches`
and submits no numerical kernel. `paired_readbacks` counts actual pairs
including manual requests. `d2h_count` still counts both transfers.
The benchmark also records the final batch fence.

The Warp bridge can use this choice after observing a recurring
`.numpy()` read pattern. See the [compatibility guide](warp_compatibility.md)
for invalidation and overrides. Check solver time separately because
fewer waits do not guarantee faster solves.

## Reuse and overrides

Normal execution loads data once per session without benchmarking.
The default `GPU_EXECUTION_TUNING=auto` falls back to the generic plan
when no compatible choice exists. Set `GPU_EXECUTION_TUNING=off` to
disable automatic selection. To force a supported linear workgroup,
set `GPU_EXECUTION_WORKGROUP=64` before opening a device. Clear overrides
before calibration. Set `GPU_EXECUTION_TUNING_DIR` to an absolute directory
for a separate cache. Otherwise the runtime uses `gpu-execution/tuning`
under XDG_CACHE_HOME, LOCALAPPDATA or HOME/.cache.

Versioned JSON includes device and driver identity, limits, backend,
compiler and a digest of engine sources, target and build inputs.
Application paths are excluded. Choices can be specific to a typed
kernel. Cache reads validate the identity, measurements and geometry.
Writers merge under a lock and publish adjacent temporary files.
Invalid files are ignored for execution and protected against overwrite.

Rust users can call `tuning::devices()`, `Device::tune(&options)`,
`tuning_profile()`, `benchmark(&options)` and `reset_tuning()`.
Use `set_strategy(Some(Strategy::linear(128, 2)))` for a session override
and `set_strategy(None)` to clear it. For an individual kernel, pass
a named factory and options to `Device::tune_kernel`. Implement
`tuning::Trial` with independent scratch data on the supplied device,
a reset, one direct generated dispatch, and a finite-checked bit vector
for all results. See [scheduling.rs](../rust/gpu-execution/tests/scheduling.rs).

The optional compatibility module exposes `wp.tuning_devices()`,
`wp.tune("vulkan:0", seconds=60)`, `wp.tuning_profile("vulkan:0")`,
`wp.benchmark("vulkan:0")` and `wp.reset_tuning("vulkan:0")`.
Run calibration outside graph capture. See the
[hardware checks](benchmark.md) for the full acceptance command.
