# Warp core compatibility matrix

Use Python 3.10+ and the Rust importer. The script reads the original source
without loading Warp, CUDA, or any package imported by the examples.

```sh
git clone --depth 1 --branch v1.17.0 https://github.com/NVIDIA/warp.git ../warp117
cargo build --locked -p warp-import
python3 platform/warp_core.py ../warp117/warp/examples/core core.json
```

Supply `--importer PATH` if Cargo uses a different target directory. Each
run requires a new output path. The script checks a digest of the exact
21 filenames and contents at [v1.17.0](https://github.com/NVIDIA/warp/tree/f4c57f26f1e3936a89afd283e39fcabf6d548dc7/warp/examples/core).
Python's AST independently locates the 50 decorated functions in 19 files.
Two host-only files stay in the list. Missing or extra definitions, parse
errors and failed builds fail the run. Add `--strict` to require translation
of all 50 definitions as well.

At engine revision `afe620ee91d35e85c79dcc9e15e9ffef5ec11452`, the importer
discovered and parsed all 50. Translation succeeded for 0. The first
diagnostics requested explicit types for 47 kernels and rejected three FFT
decorators as forward-only. The baseline and new scans enable checked
translation, disable ordered execution, and unset float aliases and
additional import roots.

## Reading the matrix

* `translations` counts the selected lowering per primary definition.
  A checked translation can later run compiled blocks or an interpreter.
  The recorded `runs[].execution_path` identifies the actual route.
  Record overloads and precision variants never increase the denominator.
* A null stage is unknown. A translated kernel resolved its argument
  types. Explicit type diagnostics indicate failed resolution. Other
  failures leave that stage unknown.
* Add `--build both` to build generated Rust for CPU and type-check the
  Vulkan host code with Cargo. A failed aggregate build leaves individual
  outcomes unknown. No shader or numerical result follows from Cargo alone.
* Add `--evidence RUN.json ...` for revision-matched schema 3 comparisons.
  Use a clean Warp source checkout, and import the example modules as
  `core.example_*` to match the inventory root. Enable tracing only around
  the launches being validated. The importer joins by module, kernel,
  translation ID, precision, specialization and mode. Compare isolated
  kernels, sequences and full simulations separately. A sequence pass
  does not certify each individual kernel.
* A kernel trace cannot establish API coverage or an unmodified host
  workflow. These stages remain null until qualified independently.
  Numerical and rendering tests require their own evidence.

## Overloads and precision variants

The schema 3 inventory keeps the primary entry in each definition and
any additional record bindings in `record_overloads`. Each binding has
its own translation ID, status, and `specializations` map. Keys are
`fixed` for a single ABI or `fp32` and `fp64` for a dual-precision ABI.
A successful comparison updates just the matching specialization and
its enclosing binding. An overload result never certifies its primary.
Inventory summaries report child counts in `record_overload_counts` and
execution totals in `record_overload_results`. Runtime-created overloads
outside the static registration subset remain unknown.

## Attach the wave comparison

Use the [headless wave procedure](WAVE.md) to generate trusted reference
snapshots. For versioned traces, build the extension against the pinned
Git checkout of Warp. Run the candidate with the same source path.

```sh
core=../warp117/warp/examples/core
WARP_CHECKED=1 WARP_ORDERED=0 "$importer" build "$core/example_wave.py" "$work/traced-ext" cpu --strict
PYTHONPATH="$work/traced-ext" "$py" -B platform/wave.py translated "$core/example_wave.py" "$work/traced" cpu --trace-against "$work/reference"
python3 platform/warp_core.py "$core" traced.json --importer "$importer" --evidence "$work/traced/comparison.json"
```

The driver verifies counts for all three original kernels, snapshots the
two grids and mesh, and records nine field comparisons. A numerical
mismatch is preserved in `comparison.json` and exits unsuccessfully.
Stopping a trace adds a synchronization, so time the untraced run
separately.

## Measured checkpoint

The [d30ece2 matrix](results/core-1.17.0-d30ece2.json) records 26/50
translations, comprising 21 standard parallel, two single-invocation and
three checked. All 26 passed Rust CPU compilation and Vulkan host type
checking. The [CPU wave comparison](results/wave-cpu-d30ece2.json)
records 9,900 compiled CPU launches and zero differences in all nine
fields at frames 1, 100 and 300. This certifies participation of three
kernels in the wave sequence. The matrix has no isolated numerical
validation or Vulkan dispatch evidence at this revision.

## Geometry and particle checks

The [2a48371 inventory](results/core-1.17.0-2a48371.json) records 34/50
translations. All 34 compiled on CPU and passed Vulkan host type checking.
The following comparison runs the original ray marcher at 128 × 64,
initializes 62,500 SPH particles and evaluates four 64³ distance fields.
SPH neighbor interactions and isosurface extraction remain outside this check.

Use the reference and candidate interpreters from [WAVE.md](WAVE.md).
Run from the workspace root with the pinned Warp checkout.

```sh
work=$(mktemp -d)
core=../warp117/warp/examples/core
unset PYTHONPATH GPU_EXECUTION_GPU_ONLY
"$ref" -B platform/geometry.py "$core" "$work/ref"
cargo build --locked -p warp-import
"${CARGO_TARGET_DIR:-target}/debug/warp-import" build "$core/example_raymarch.py" "$work/ext" vulkan --also "$core/example_sph.py" --also "$core/example_marching_cubes.py"
for device in cpu vulkan-software; do
    PYTHONPATH="$work/ext" "$py" -B platform/geometry.py "$core" "$work/ref" --device "$device" || exit 1
done
```

Maximum absolute differences from Warp CPU across all components were

| Output | Rust CPU | Mesa llvmpipe | Absolute tolerance |
| --- | ---: | ---: | ---: |
| RGB pixels | 0 | 2.99e-7 | 2e-6 |
| Initial positions | 0 | 3.82e-6 | 8e-6 |
| Distance fields | 3.58e-7 | 4.77e-7 | 2e-6 |
