# Benchmarking resident kernels

Use a recent stable Rust toolchain and a working Vulkan driver. Run from
the repository root. Cargo can build all three precision modes together.
Check the driver on the machine that will run the model.

```sh
cargo build --locked --release -p dw-cli --features vulkan
target/release/dw --list-vulkan
cargo build --locked --release -p gpu-execution --features vulkan --example benchmark
target/release/examples/benchmark cpu f64
target/release/examples/benchmark vulkan:0 f32
target/release/examples/benchmark vulkan:0 mixed
target/release/examples/benchmark vulkan:0 f64
```

Use the hardware index printed by the listing, including for Intel Arc.
FP32 uses FP32 data and accumulation. Mixed uses FP32 fields and update,
then converts the result to FP64 before squaring and summation. Mixed and
FP64 require driver support for 64-bit floating point. An unsupported
request fails. Use `vulkan-software` explicitly to run on Mesa lavapipe.
Save the list of Vulkan adapters alongside the JSON records and report
the driver, build revision, problem size and precision with each result.

Each invocation takes a target, precision, and optional element count
and repeat count (defaults 1,048,583 and 20). For example, try a larger
case after checking storage binding, allocation and memory limits.

```sh
target/release/examples/benchmark vulkan:0 f64 10000001 10 > resident.json
```

## What is measured

One iteration copies a resident vector, gathers two fields in reverse
order, evaluates an affine expression, scatters it to unique rows, masks
every seventh contribution, clears a one-element accumulator and reduces
the squared values. Inputs are binary fractions. Each output element must
match an independent host calculation exactly. The total must agree within
a positive-sum rounding bound for the 32-way tree.

* `construction_s` includes the independent reference calculation.
* `allocation_and_upload_s` ends with a device fence.
* `first_batch_s` includes pipeline preparation, first validation of the
  row map and scratch preparation. On Vulkan this can include a readback.
* `steady_iteration_s` divides the time for a batch, including its final
  fence, by the repeat count. The run fails on additional explicit fences,
  host array transfers or fresh buffer allocations during this batch.
* `readback_s` includes both the scalar and the full output array.
  `end_to_end_s` includes setup and validation. It excludes the Cargo build.

Counters measure explicit runtime operations. The backend can also manage
command buffers, caches, scalar parameters and driver memory internally.
Peak bytes are a high-water mark of tracked application buffer storage,
including live scratch. Report process RSS and hardware memory separately
when available. Neither this bandwidth-oriented case nor software Vulkan
timings predict a complete model's hardware runtime.

A 10,000,001-element FP64 field needs about 76.3 MiB in one binding.
Allow room for five such fields, a row map, reduction scratch, host arrays,
validation and the backend. The importer uses signed 32-bit indices.
Models exceeding a single binding or index space require decomposition.
The engine does not automatically tile these allocations.

## Example measurement on a software driver

These are single release runs at `d1584a2` on a shared Linux host with Mesa
llvmpipe (LLVM 19.1.7, 256 bits) and three Mesa threads. All reported times
are milliseconds per steady iteration. There was no physical GPU available.
These runs measure correctness and resource use. Contention can change
timings substantially.

| Rows | Repeats | Precision | Rust CPU | Mesa Vulkan | Sum absolute error on both |
|---:|---:|---|---:|---:|---:|
| 1,048,583 | 20 | FP32 | 6.38 | 23.84 | 0.03125 |
| 1,048,583 | 20 | mixed | 7.12 | 48.09 | 0 |
| 1,048,583 | 20 | FP64 | 31.89 | 26.62 | 0 |
| 10,000,001 | 3 | FP32 | 92.22 | 374.75 | 0.5625 |
| 10,000,001 | 3 | mixed | 84.79 | 243.87 | 0 |
| 10,000,001 | 3 | FP64 | 96.96 | 239.33 | 0 |

At ten million rows the first iteration read back 40,000,004 bytes of
row indices on Mesa. All measured batches used one final synchronization,
zero new runtime buffer allocations and zero host array transfers.
Peak tracked storage was 241,290,360 bytes for FP32, 282,580,700 bytes
for mixed and 442,580,716 bytes for FP64. All affine outputs were exact.
