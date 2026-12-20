# GPU execution

This private project runs double-precision numerical solvers in Rust. The
[GPU crate](native/rust/dw-gpu) uses CubeCL to compile the same kernels for
Vulkan, CUDA and ROCm. It provides [multigrid cycles](native/rust/dw-core/src/kcycle/backend.rs)
and [sparse linear solves](native/rust/dw-core/src/sparse.rs) that other
models can use. The included examples use groundwater, soil, surface flow
and tracer transport.

The native solver and its Python extension run without NVIDIA Warp. The
optional live FloodWarp comparison uses the producer's own dependencies.
Physical GPU performance and driver compatibility remain unverified.

## Try a groundwater model

The project root for all solver commands is [`native/`](native).
With stable Rust, Cargo and a system linker, run the following from a fresh
checkout. The CPU case checks saved MODFLOW 6 reference heads.

```bash
cd native
cargo run --manifest-path rust/Cargo.toml --locked -p dw-cli -- \
  tests/fixtures/unconfined_2d/truth_50x50.npz.lzma --device cpu --check
```

For Intel Arc, use a Vulkan driver that exposes shader FP64. From the
same directory run

```bash
cargo build --manifest-path rust/Cargo.toml --locked --release -p dw-cli --features vulkan
rust/target/release/dw --list-vulkan
rust/target/release/dw --probe arc
rust/target/release/dw tests/fixtures/unconfined_2d/truth_50x50.npz.lzma --device arc --check
```

Use `vulkan` for another hardware adapter or `vulkan-software` for a
software driver such as Mesa lavapipe. The FP64 probe checks arithmetic
and readback. The solver rejects an unavailable device or unsupported
precision. Some drivers emulate FP64.

## Run the coupled example

From `native/`, use a dedicated Python 3.12 environment. The wheel builder
requires Git, Rust and maturin. Choose `--features cpu` for a CPU-only build.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.8,<2'
python rust/build-native-wheels.py --features vulkan --release
python -m pip install rust/target/native-wheels/*.whl
python -I examples/native_catchment.py --device cpu
python -I examples/native_catchment.py --device arc --compare-cpu --report arc.json
```

The [coupling guide](native/docs/native_coupling.md) describes the
independent Richards solver, native local-inertia surface solver, public
FloodWarp integration and published SHANZ contact interface. The private
RichardsWarp and SHANZ applications have not been tested end to end.

## Verify a device

From `native/` run `bash rust/check-gpu.sh arc` to check the Rust kernels
and all five groundwater profiles. With the wheels and pytest 9 installed,
run `bash rust/check-native.sh arc` for the Python integration tests.
See the [device guide](native/docs/rust_gpu.md) for the optional vendor
builds, larger grids and measured software Vulkan results.

## Source and licences

The [native project](native/) contains selected sources and regression
fixtures from the personal DarcyWarp fork at `051360c0` and the 17 GPU
changes through `6d40dec6`. The replay commits identify their originals
in `Source-commit` trailers. No separate DarcyWarp checkout is required.

The repository's [Apache 2.0 licence](LICENSE) is unchanged. Files under
`native/` retain the [DarcyWarp licence](native/LICENSE), their individual
SPDX terms and [third-party notices](native/THIRD_PARTY_NOTICES.md).
The Rust crates are AGPL-3.0-only.
