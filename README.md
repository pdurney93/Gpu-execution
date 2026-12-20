# GPU execution

Write a numerical kernel once in Rust. Run it on the CPU, Intel Arc or
another FP64 Vulkan device, or opt into CUDA or ROCm. The
[gpu-execution crate](native/rust/gpu-execution) has no hydrology dependencies.
GPU support is experimental. Physical adapters have not been tested.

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
The hardware selector rejects a software adapter. A GPU must pass the
double-precision arithmetic and readback probe.

## Bring an existing project

The experimental [importer](native/rust/warp-import) reads a forward subset of
NVIDIA Warp source with a Rust parser. It can emit one function, convert
a project to a Rust crate, or build an optional [host module](native/rust/warp-compat)
for existing Python scripts. Keep each model's original source tree.
Replace the paths below with the project and its entry point.

```bash
cargo build --locked -p warp-import
target/debug/warp-import audit /path/to/model
target/debug/warp-import convert /path/to/model outputs/kernels
cargo build --manifest-path outputs/kernels/Cargo.toml --features vulkan
target/debug/warp-import build /path/to/model outputs/compat vulkan
GPU_EXECUTION_DEVICE=arc PYTHONPATH="$PWD/outputs/compat" python /path/to/model/run.py
```

Read `conversion.tsv` in the generated crate. Unsupported functions are
reported and omitted. Use `--strict` with audit or convert to fail on gaps.
For projects that declare a `WP_FLOAT` alias set `WARP_FLOAT=f64` or
`WARP_FLOAT=f32` to match the application's actual precision.

The optional extension needs the application's Python environment and
NumPy. Neither the Rust solvers nor the static importer need an interpreter
or NVIDIA Warp. Full application compatibility is a work in progress.
The original bindings and reference workflows remain on the private
`feature/rust-gpu` branch.

## Sources and licences

The original root [Apache 2.0 licence](LICENSE) remains in place.
The Rust crates under [native/](native) are [AGPL-3.0-only](native/LICENSE).
The numerical components and reference fixtures originate from the personal
DarcyWarp fork at `051360c0` and the GPU work through `6d40dec6`.
Keep the [third-party attributions](native/THIRD_PARTY_NOTICES.md) and
the source licences of any model you convert.
