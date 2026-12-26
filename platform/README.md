# GPU execution standalone source

[Isolated acceptance suite](ACCEPTANCE.md) · [Measured results and remaining device limitations](results/7b15601/validation.md)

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

### Test a generated crate from a separate Rust binary

Run `bash platform/check-rust.sh` to compare the native affine example
and a standalone Rust consumer of unchanged `platform/affine.py` on CPU.
The importer reads the file as data. No Python interpreter runs. The
script keeps the generated library untouched and leaves the Cargo client
in a fresh directory under `outputs/`. Both launches must give the
expected four values. The client manifest excludes the library from its
workspace because converted crates already define a workspace of their own.

## Vulkan

Install a Vulkan loader and driver. List adapters before selecting a
physical index. These commands select Mesa software Vulkan explicitly.
For hardware use the reported physical device, for example `vulkan:0`.

```sh
cargo run --locked -p gpu-execution --features vulkan --bin gpu-execution -- devices
cargo run --locked -p gpu-execution --features vulkan --example affine -- vulkan-software
```

## Python

[Run an existing repository, preflight kernels and collect traces](REPOSITORIES.md)

For automatic compilation and persistent caching, use the optional
Python loader described in `platform/python/README.md` from the workspace root.

```sh
cargo build --locked -p warp-import
export GPU_EXECUTION_IMPORTER="$PWD/target/debug/warp-import"
python3 -m venv .venv-gpu
. .venv-gpu/bin/activate
python -m pip install ./platform/python
python platform/affine.py cpu
```

Set `GPU_EXECUTION_DEVICE` before import to choose a Vulkan backend.
For multi-file projects set `GPU_EXECUTION_SOURCES` to your kernels directory.
Keep the Rust workspace available.

### Build the extension explicitly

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

## Validation entry points

Run scripts with Bash; no executable-bit or Git metadata is required by the
standalone checks. The five-crate standalone path works in a full checkout,
a detached worktree, and a source-only export containing `SOURCE_REVISION`.
It never selects `dw-cli` or another hydrology package.

```sh
bash platform/check-standalone.sh   # five standalone crates, CPU and Mesa
bash platform/check-hydrology.sh    # full-repository hydrology only
bash platform/check-ci.sh           # combined repository and export checks
bash platform/validate-export.sh    # fresh source-only export, then standalone
```

Prerequisites are a recent stable Rust toolchain, Cargo, a system linker,
Python 3.10+, NumPy and mpmath. Software Vulkan checks additionally require
a Vulkan loader and Mesa's Vulkan driver. These are software-adapter checks,
not physical-GPU qualification. Full isolated acceptance also needs the
pinned NVIDIA Warp 1.17.0 source and a separate reference environment with
`warp-lang==1.17.0` and NumPy, as described in `ACCEPTANCE.md`.

Physical qualification is independently selectable and enforced with
`GPU_EXECUTION_GPU_ONLY=1`; see `validate_native.py` and `ACCEPTANCE.md`.
No physical result is inferred from CPU or Mesa execution.

## Hardware qualification

Use Python 3.10+ and a new output directory. Run once per reported
adapter. This script needs only the Python standard library. It builds
the release CLI by default. Use `--debug` for development or
`--executable /path/to/gpu-execution` for a prebuilt Vulkan CLI.

```sh
python3 platform/qualify.py vulkan:0 outputs/card0
python3 platform/qualify.py vulkan-software outputs/mesa --debug
```

The script enumerates adapters, calibrates the medium elementwise
workload, reloads an isolated profile and compares generic and selected
Vulkan strategies with Rust CPU in separate benchmark stages. It checks
integer and FP32 data plus FP64 and mixed precision when supported.
The numerical check compares every output bit. The script also checks
dispatch counts and whether non-default choices reached each timed
launch. Only successful runs write `passed.json`. Raw device,
calibration, profile and benchmark JSON remain available after failure.
Use `--seconds 180` for a longer per-stage budget.

The report includes device limits and any reported heap capacity.
Neither measures current free memory. The isolated cache lives under
the output directory's `profile/`. To reuse it, set
`GPU_EXECUTION_TUNING_DIR` to that absolute path for matching builds.
This check qualifies a specific workload and device. Other workloads
and drivers need separate verification.

## Resident interaction benchmark

```sh
cargo run --locked -p gpu-execution --example interactions -- cpu 1025 10
cargo run --locked -p gpu-execution --features vulkan --example interactions -- vulkan-software 1025 10
```

Each particle accumulates a 3D spring force from every other particle.
The anisotropic stiffness matrix couples adjacent coordinates. The native
Rust kernel performs a quadratic number of pair evaluations and writes
one FP32 vector per particle. A separate linear-time integer computation
checks every component using the position sum. It also checks that total
internal force vanishes. The input range of 2 to 16,384 particles keeps
every partial sum exactly representable.

The last argument counts warm launches. The first launch includes first-use
shader costs. The warm batch must use one synchronization with no host
transfers. The final readback and verification occur outside the batch.
JSON reports timing, transfers, dispatches and peak logical buffer bytes.
For performance measurements add `--release` before `--example` and
record the adapter and build profile. Compilation with Cargo precedes the
reported end-to-end interval.

## Sparse iteration and synchronization

```sh
cargo run --locked -p gpu-execution --example csr_iteration -- cpu 100003
cargo run --locked -p gpu-execution --features vulkan --example csr_iteration -- vulkan-software 100003
```

Run 16 fixed-point iterations using compressed sparse rows with one,
two or four columns per row. The matrix has row sum 1/2. The manufactured
solution after step `k` is the target field plus `2^-k`. One run waits
after every launch. The second waits once at the end. Both start with
the same input and check the complete final field exactly. The first
launch and cold index checks precede the measured runs. Changes in
synchronization counts are deterministic. Use repeated trials to assess
elapsed time under comparable load.
