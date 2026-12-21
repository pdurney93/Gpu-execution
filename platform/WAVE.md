# Headless wave comparison

Use two separate virtual environments. Install `warp-lang==1.17.0` and
`numpy==2.3.5` in the reference environment, and only `numpy==2.3.5` in
the candidate environment. Define `ref` and `py` as the absolute paths to
their Python interpreters. Run from the repository root.

```sh
unset PYTHONPATH
work=$(mktemp -d)
source_file=$("$ref" -c 'from pathlib import Path; import warp; print(Path(warp.__file__).parent / "examples/core/example_wave.py")')
"$ref" -B platform/wave.py reference "$source_file" "$work/reference"
mkdir "$work/cpu"
cargo run --locked -p gpu-execution --example wave -- cpu "$work/cpu" 1 100 300
"$py" platform/wave.py compare "$work/reference" "$work/cpu"
```

The native Rust example also runs without Python or the reference
package. Use `cargo run --locked -p gpu-execution --example wave -- cpu`
for a single frame without writing files. An optional output directory
must already exist and snapshots must be new. Each little-endian FP32
file contains grid 0, grid 1 and then all XYZ vertices, in row-major
order. The two grids represent consecutive time levels.

The Python driver checks the source digest against NVIDIA Warp v1.17.0
(commit `f4c57f26f1e3936a89afd283e39fcabf6d548dc7`), then calls the
original `Example(stage_path=None)`, `step()` and `render()`. No Python
numerical source changes are made. The example skips rendering when
the stage path is unset. Rendering is unqualified.

Each frame advances 16 integration substeps on 128 × 128 points. Frames
1, 100 and 300 correspond to 16, 1,600 and 4,800 substeps. The complete
run covers five simulated seconds and 9,900 kernel launches. Check all
81,920 FP32 components per snapshot. Require finite, nonzero displacement,
exact horizontal coordinates and exact agreement between mesh heights
and grid 0. Reject maximum absolute or RMS errors above the bounds
below, expressed in simulation units relative to an imposed amplitude
of 0.5. Report the relative L2 error separately. The moving source adds
energy, so the height norm need not be constant.

| Frame | Maximum absolute | RMS |
| --- | ---: | ---: |
| 1 | 0.00001 | 0.000001 |
| 100 | 0.001 | 0.0001 |
| 300 | 0.003 | 0.0003 |

On Linux x86-64 with Rust 1.100.1 (debug build), the native CPU fields
matched the Warp CPU reference byte for byte at all three checkpoints.
Injecting a 0.01 error into one grid 1 value at frame 100 caused
`compare` to report that field and exit unsuccessfully.

## Translated CPU

Use the same paths and reference snapshots as above. A separate Python
process runs the generated extension. The numerical kernels compile to
the standard Rust pathway and the original Python application code
manages the arrays and launches.

```sh
cargo build --locked -p warp-import
importer=${CARGO_TARGET_DIR:-target}/debug/warp-import
WARP_CHECKED=1 WARP_ORDERED=0 "$importer" build "$source_file" "$work/extension" cpu --strict
PYTHONPATH="$work/extension" "$py" -B platform/wave.py translated "$source_file" "$work/translated" cpu
"$py" platform/wave.py compare "$work/reference" "$work/translated"
```

All three kernels used the standard execution pathway in the Linux CPU
run. All nine field comparisons were byte-identical. Device counters
reported 9,900 dispatches and three allocations with 327,680 bytes peak
logical storage. The Python module supports the `warp.render` import,
but constructing a USD renderer raises `NotImplementedError`.
`ScopedTimer` measures host time in milliseconds without synchronizing
device work. `ScopedDevice` overrides the default on the current thread.

## Software Vulkan

Use the same `source_file`, `py`, `importer` and `work` as above.

```sh
mkdir "$work/native-vk"
cargo run --locked -p gpu-execution --example wave --features vulkan -- vulkan-software "$work/native-vk" 1 100 300
"$py" platform/wave.py compare "$work/reference" "$work/native-vk"
WARP_CHECKED=1 WARP_ORDERED=0 "$importer" build "$source_file" "$work/vk-ext" vulkan --strict
PYTHONPATH="$work/vk-ext" "$py" -B platform/wave.py translated "$source_file" "$work/translated-vk" vulkan-software
"$py" platform/wave.py compare "$work/reference" "$work/translated-vk"
```

The native and translated runs on Mesa llvmpipe (LLVM 19.1.7, 256 bits)
both matched all reference bytes at the three checkpoints. The initial
Vulkan checks linked cached Cargo dependencies directly with rustc. The
Python extension used the regular `warp-compat/build.rs` translations.
The software adapter ran 9,900 kernel launches and 9,902 dispatches
including initialization. On both routes, one upload transferred 196,608
bytes, the nine reads transferred 983,040 bytes and device counters
showed nine synchronizations and 327,680 bytes peak logical storage.

To generate versioned validation evidence on a clean checkout, see
[the core inventory instructions](core-compatibility.md). Use a clean
Warp git source tree and add `--trace-against "$work/reference"` to the
translated command. The fresh output directory will include
`comparison.json` for `platform/warp_core.py --evidence`.

## Individual integration timesteps

The default example produces one mesh every 16 timesteps. To check
exactly 1, 100 and 300 integration timesteps separately, set
`--single-step` in each driver. This supplementary host configuration
sets `app.sim_substeps = 1` after construction, keeping the original
`sim_dt` of 1/960 second. It changes mesh update frequency only. These
snapshots use the `step-` prefix and cannot be submitted as default
frame validation traces.

```sh
"$ref" -B platform/wave.py reference --single-step "$source_file" "$work/steps"
for device in cpu vulkan-software; do
    mkdir "$work/rust-$device"
    cargo run --locked -p gpu-execution --example wave --features vulkan -- --single-step "$device" "$work/rust-$device" 1 100 300
    PYTHONPATH="$work/vk-ext" "$py" -B platform/wave.py translated --single-step "$source_file" "$work/python-$device" "$device"
    for route in rust python; do
        "$py" platform/wave.py compare --single-step "$work/steps" "$work/$route-$device"
    done
done
```

At each timestep above all four candidates matched all Warp CPU
reference bytes. The longer default run retains the original frame
schedule through integration timestep 4,800.
