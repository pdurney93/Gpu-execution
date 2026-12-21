# Warp 1.17 fluid comparison

This driver loads the unchanged upstream `example_fluid.py` at tag
`v1.17.0` (commit `f4c57f26f1e3936a89afd283e39fcabf6d548dc7`).
It checks the file digest, calls the original `Example()` and `step()`
and writes full FP32 fields after frames 1, 5 and 20. No upstream source
or NVIDIA binaries are bundled. The test uses the headless numerical
workflow. Matplotlib animation is untested.

Use isolated interpreters as in [the wave test](WAVE.md). Set `ref` to
an absolute path to Python with `warp-lang==1.17.0` and `numpy==2.3.5`,
and `py` to a separate Python with NumPy. From the workspace root run

```sh
unset PYTHONPATH WARP_IMPORT_ROOTS WARP_FLOAT
export WARP_CHECKED=1 WARP_ORDERED=0
work=$(mktemp -d)
source_file=$("$ref" -c 'from pathlib import Path; import warp; print(Path(warp.__file__).parent / "examples/core/example_fluid.py")')
"$ref" -B platform/fluid.py reference "$source_file" "$work/reference"
cargo run --locked -p warp-import -- build "$source_file" "$work/extension" cpu --strict
PYTHONPATH="$work/extension" "$py" -B platform/fluid.py translated "$source_file" "$work/cpu" cpu
"$py" -B platform/fluid.py compare "$work/reference" "$work/cpu"
```

To exercise Vulkan, retain the reference snapshots and run

```sh
cargo run --locked -p warp-import -- build "$source_file" "$work/vulkan" vulkan --strict
PYTHONPATH="$work/vulkan" "$py" -B platform/fluid.py translated "$source_file" "$work/mesa" vulkan-software
"$py" -B platform/fluid.py compare "$work/reference" "$work/mesa"
```

The device selector for physical hardware is e.g. `vulkan:0`. Keep
distinct output directories. Use `--frames 1` or `--frames 5` on both
the runner and comparison for a partial check. Run the original CLI
without instrumentation separately with e.g.

```sh
PYTHONPATH="$work/extension" "$py" -B "$source_file" --device cpu --headless --num-frames 1
```

## Acceptance and evidence

Every frame has two substeps with 100 captured pressure iterations each.
The trace must account for 210 logical launches per frame, including
200 pressure solves. Device counters can also include auxiliary work.
Each snapshot covers 294,912 FP32 values across both velocity, density
and pressure buffers and the divergence field. All seven fields must
be finite and nonzero, with density in [0, 1]. For each field, bound
the maximum absolute difference divided by its reference peak and the
RMS error divided by its reference RMS. The limits allow increasing
FP32 drift through the repeated pressure and advection updates.

| Frame | Relative peak error | Relative RMS error |
| --- | ---: | ---: |
| 1 | 2e-5 | 2e-6 |
| 5 | 2e-4 | 2e-5 |
| 20 | 2e-3 | 2e-4 |

The initial Rust CPU developer run matched all 21 fields exactly against
Warp CPU. Its 4,200 launches comprised 4,120 standard compiled calls and
80 checked CPU block calls (advection and divergence). The unmodified
headless CLI also completed one CPU frame. These measurements used an
active development checkout. A release certificate requires clean
revision metadata. The driver writes the actual path for each kernel
to `trace.json` and emits each field's numerical errors separately.

After the general guarded-neighbour change in `012c991`, the same traced
CPU test retained exact agreement across all 884,736 checked values.
Divergence took the compiled path, bringing the total to 4,160 compiled
calls and 40 checked block calls for advection. Tracked peak allocation
fell from 4,063,552 to 3,145,928 bytes and the allocation count from
15 to 11. These counters exclude Python, compiler and process overhead.

The subsequent Mesa llvmpipe run (Mesa 25.0.7, LLVM 19.1.7) used compiled
Vulkan kernels for all 4,200 logical launches, including advection.
All 21 field comparisons passed. The largest absolute difference was
`5.61e-45` in frame 1 divergence. The run recorded 4,287 dispatches
including auxiliary work and 1,179,648 bytes of peak logical storage
across seven allocations.
