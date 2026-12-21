# GPU execution standalone source

Use a recent stable Rust toolchain, Cargo and a system linker. Run these
commands at the workspace root. The native CPU build needs neither Python
nor GPU drivers. Cargo downloads dependencies on first use.

## Rust

```sh
cargo run --locked -p gpu-execution --example affine -- cpu
cargo run --locked -p gpu-execution --features warp --example imported -- cpu
cargo test --locked --workspace --features warp,views
```

The first example checks all four outputs against `[1, 4, 7, 10]`.
See `native/rust/gpu-execution/examples/affine.rs`. A `#[kernel]` function
takes a worker index, slices for device buffers and optional scalars.
The macro generates a launcher taking a device, worker count and buffers
in argument order. Upload once, launch as often as needed and read back
when the host needs results. This is a restricted numerical Rust subset.
The second example compiles embedded Warp source in a Rust macro.

To build your own project, add a path dependency on
`native/rust/gpu-execution` and copy the example to `src/main.rs`.
Keep the extracted workspace together. Generated code, Cargo metadata
and runtime cache keys use its relative layout.

## Vulkan

Install a Vulkan loader and driver. List adapters before selecting a
physical index. These commands select Mesa software Vulkan explicitly.
For hardware use the reported physical device, for example `vulkan:0`.

```sh
cargo run --locked -p gpu-execution --features vulkan --bin gpu-execution -- devices
cargo run --locked -p gpu-execution --features vulkan --example affine -- vulkan-software
```

## Python

Use a separate CPython 3.10+ environment with NumPy. Keep NVIDIA Warp
in its own environment. These POSIX commands enable the compiled extension
for a single process. The example checks the implementation and all four
values. Select the same target for both the default device and launch.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy
cargo run --locked -p warp-import -- build platform/affine.py outputs/compat cpu --strict
GPU_EXECUTION_DEVICE=cpu PYTHONPATH="$PWD/outputs/compat" python platform/affine.py cpu
```

For Vulkan, replace `cpu` in the build command with `vulkan` and both
instances in the launch command with the chosen device. Rebuild after
changing kernels. The bridge supports a subset of forward Warp programs.
Strict builds reject unsupported definitions. To generate a Rust library
instead, run the following commands. Cargo updates the copied workspace
lockfile on the first build of the generated crate.

```sh
cargo run --locked -p warp-import -- convert platform/affine.py outputs/kernels --strict
cargo build --manifest-path outputs/kernels/Cargo.toml
```

## Source boundaries

The export records the source commit in `SOURCE_REVISION` and lists the
five workspace packages in `members.txt`. The importer conservatively
identifies unpacked builds without Git metadata as unversioned for trace
certification. Compile it again after moving the workspace. A generated
crate refers to the runtime by absolute path.

The platform crates are AGPL-3.0-only under
`native/LICENSE`. Retain file-specific notices on adapted examples. Preserve the repository's root Apache licence, the
historical attributions in `native/THIRD_PARTY_NOTICES.md` and the licences
in `native/third_party_licenses`. Some notices concern components outside
this distribution. No NVIDIA Warp binary, CUDA toolkit or external model
source is bundled. Respect the licence of every input you convert.
