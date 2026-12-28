# Replaying the original Warp graph capture example

Use two interpreters as described in [the wave check](WAVE.md). The
reference creates complete FP32 snapshots for frames 1, 100 and 1,000.
The candidate runs the original `Example` constructor and all 1,000
headless `step()` calls. The SHA-256 check pins the upstream Python
file from NVIDIA Warp v1.17.0 at
`f4c57f26f1e3936a89afd283e39fcabf6d548dc7`.

```sh
unset PYTHONPATH
work=$(mktemp -d)
source_file=$("$ref" -c 'from pathlib import Path; import warp; print(Path(warp.__file__).parent / "examples/core/example_graph_capture.py")')
"$ref" -B platform/graph_capture.py "$source_file" "$work/reference"
cargo build --locked -p warp-import
importer=${CARGO_TARGET_DIR:-target}/debug/warp-import
"$importer" build "$source_file" "$work/extension" cpu --strict
PYTHONPATH="$work/extension" "$py" -B platform/graph_capture.py "$source_file" "$work/reference" --device cpu
```

Each step shifts one coordinate array and replays 16 captured launches.
The graph carries the original frequency and amplitude values from the
capture. Check both 128-element coordinate arrays exactly and compare
the entire 128 × 128 pixel grid at each checkpoint. The acceptance
limits are 1e-5 maximum absolute error and 1e-6 RMS. The driver also
prints relative L2 error and the all-step dispatch counters.

On Linux x86-64 the CPU extension used two standard compiled kernels.
The 17,000 dispatches and three allocations had 66,560 bytes peak logical
buffer storage. The three pixel snapshots matched Warp CPU with zero
maximum, RMS and relative L2 error. Both coordinates matched exactly.

The implemented operations are `wp.rand_init(int)`,
`wp.rand_init(int, int)` and nonperiodic `wp.noise(uint32, float)` or
`wp.noise(uint32, vec2)` on FP32 coordinates within the signed 32-bit
lattice range. Tests include negative coordinates, negative offsets
and both signed integer endpoints. Other noise dimensions, stateful
random draws and gradient propagation require separate implementations.
The checks cover headless numerical graph replay. They do not qualify
Matplotlib rendering or native Vulkan command buffer reuse.

## Software Vulkan

```sh
"$importer" build "$source_file" "$work/vk-ext" vulkan --strict
PYTHONPATH="$work/vk-ext" "$py" -B platform/graph_capture.py "$source_file" "$work/reference" --device vulkan-software
```

Mesa llvmpipe (LLVM 19.1.7, 256 bits) matched the CPU oracle exactly
at all three checkpoints. The initial Vulkan test used the regular
`warp-compat/build.rs` and rustc with cached Cargo dependencies.
Both kernels ran in standard mode. The 17,000 launches and additional
array clears accounted for 18,001 dispatches. Device counters reported
nine synchronizations, 1,024 bytes uploaded, 199,680 bytes read back
and 66,560 bytes peak logical storage. No physical GPU was tested.

## Explicit host transfers in GPU-only mode

The Rust bridge accepts `device="cpu", pinned=True` on `empty`, `zeros`
and their `_like` variants for plain transfer buffers. The pin request
is a hint. These arrays report `is_staging=True` and `pinned=False`.
Uploads submit owned values to the device queue. A download completes
before returning because existing NumPy views can already see the
destination. The bridge makes no promise of page locking or asynchronous
downloads. CPU numerical launches remain forbidden in GPU-only mode.

Captures retain the transfer endpoints. Replay reads current source
contents, including edits through an exported NumPy slice. A captured
device fill or copy obeys branch ordering. The per-thread
`wp.graph_stats()` counters distinguish successful outer graph launches,
capture and replay wall time, indirect branches and host predicate reads.
A model's own convergence report count excludes bridge predicate reads.

Run the transfer and rollback tests with the portable wheel installed.

```sh
GPU_EXECUTION_RUNTIME=portable GPU_EXECUTION_GPU_ONLY=1 GPU_EXECUTION_DEVICE=vulkan:0 \
  WARP_FLOAT=f64 WARP_ORDERED=0 WARP_CHECKED=1 python -B platform/test_graph_staging.py
```
