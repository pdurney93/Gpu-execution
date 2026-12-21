# GPU execution

Run Rust numerical kernels on CPU or Vulkan through CubeCL and SPIR-V.
The [execution engine](native/rust/gpu-execution) has no hydrology
dependencies. An optional [Warp importer](native/docs/warp_compatibility.md)
generates Rust from supported Python kernel definitions. Use the generated
crate directly or build a Python extension for existing `import warp as wp`
applications. Both routes run without NVIDIA Warp or CUDA.

The importer is experimental. Original groundwater and shallow water
solvers have run on Rust CPU and Mesa software Vulkan. See the
[development log](DEVELOPMENT.md) for the tested cases and remaining gaps.
Physical NVIDIA, AMD and Intel adapters still need testing.

The [22 December 2026 execution audit](native/docs/audits/2026-12-22/README.md)
records numerical comparisons, known correctness issues and standalone
checks for revision `8be14a4d`.

The [parallel work plan](PARALLEL_WORK_PLAN.md) separates native Rust solver
development from the standalone Vulkan platform and Warp frontend.

## Standalone distribution

The default Cargo members are the five platform crates. To extract the
committed sources without the historical solver crates, model tests or
fixtures, use Bash, Git, tar and Cargo. Choose a new directory.

```sh
bash platform/export.sh ../gpu-platform
cd ../gpu-platform
cargo run --locked -p gpu-execution --example affine -- cpu
```

Follow the [standalone guide](platform/README.md) for the native Rust
API, Python extension, Vulkan selection and tests. In the full checkout
`--workspace` also includes the historical crates.

## Run the examples

Run from the checkout root with stable Rust, Cargo and a system linker.

```bash
cargo run --locked -p gpu-execution --example particles -- cpu
cargo run --locked -p gpu-execution --features warp --example imported
cargo run --locked -p dw-cli -- catchment --steps 100
cargo run --locked -p dw-cli -- native/tests/fixtures/unconfined_2d/truth_50x50.npz.lzma --check
```

For Arc, check what the Vulkan driver actually exposes before starting a model.

```bash
cargo build --locked -p dw-cli --release --features vulkan
target/release/dw --list-vulkan
target/release/dw --probe arc
target/release/dw catchment --steps 100 --device arc --compare-cpu
```

The explicit `vulkan-software` device can use Mesa lavapipe on a CPU.
Use `vulkan:0`, `vulkan:1` and so on to select a physical adapter.
FP32 kernels can run without double precision. The `arc` selector and
the native groundwater examples require FP64. The generic runtime
rejects an unsupported precision. See the [benchmark](native/docs/benchmark.md)
for an FP32, FP64 and mixed-precision workload with transfer counters.
See [Vulkan calibration](native/docs/tuning.md) for automatic scheduling,
profile reuse and synchronized comparisons.

## Bring an existing project

The experimental [importer](native/rust/warp-import) reads a forward subset of
NVIDIA Warp source with a Rust parser. It can emit one function, convert
a project to a Rust crate, or build an optional [host module](native/rust/warp-compat)
for existing Python scripts. Keep each model's original source tree.
Replace the paths below with the project and its entry point.

```bash
cargo build --locked -p warp-import
target/debug/warp-import inventory /path/to/model report.json --build cpu
target/debug/warp-import audit /path/to/model
target/debug/warp-import convert /path/to/model outputs/kernels
cargo build --manifest-path outputs/kernels/Cargo.toml --features vulkan
target/debug/warp-import build /path/to/model outputs/compat vulkan
GPU_EXECUTION_DEVICE=cpu PYTHONPATH="$PWD/outputs/compat" python /path/to/model/run.py
```

Read `conversion.tsv` in the generated crate. Unsupported functions are
reported and omitted. Use `--strict` with audit or convert to fail on gaps.
For projects that declare a `WP_FLOAT` alias set `WARP_FLOAT=f64` or
`WARP_FLOAT=f32` to match the application's actual precision.

The optional extension needs the application's Python environment and
NumPy. Neither the Rust solvers nor the static importer need an interpreter
or NVIDIA Warp. Full application compatibility is a work in progress.
The [compatibility guide](native/docs/warp_compatibility.md) covers package
imports, graph replay, unsupported patterns and reference test commands.

For large CPU launches with one independent scalar output per worker,
set `GPU_EXECUTION_CPU_THREADS=3` before startup to try a shared worker
pool. Imported Warp kernels and the Python extension support this option.
The default is serial. Values are capped at the process's available
parallelism. Small launches, reductions, ordered operations and kernels
without an ownership proof retain their existing schedules.

## Sources and licences

The original root [Apache 2.0 licence](LICENSE) remains in place.
The Rust crates under [native/](native) are [AGPL-3.0-only](native/LICENSE).
The numerical components and reference fixtures originate from the personal
DarcyWarp fork at `051360c0` and the GPU work through `6d40dec6`.
Keep the [third-party attributions](native/THIRD_PARTY_NOTICES.md) and
the source licences of any model you convert.
