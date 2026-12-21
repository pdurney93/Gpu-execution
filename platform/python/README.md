# GPU Execution Python loader

This optional package supplies `import warp as wp` in its own virtual
environment. Use a separate installation of NVIDIA Warp for reference
runs. Do not install the two packages together or leave another Warp
extension on `PYTHONPATH`.

## Install and run

From the root of the GPU Execution repository or standalone export, use
stable Rust, Cargo, a system linker and CPython 3.10+. These commands
assume a POSIX shell and Cargo's default target directory.

```sh
cargo build --locked -p warp-import
export GPU_EXECUTION_IMPORTER="$PWD/target/debug/warp-import"
python3 -m venv .venv-gpu
. .venv-gpu/bin/activate
python -m pip install ./platform/python
python platform/affine.py cpu
python platform/test_loader.py
```

The wheel contains the Python loader. Keep the Rust workspace and
`warp-import` executable available. Rebuild the executable after changing
or moving the engine. You can put it on `PATH` in place of setting
`GPU_EXECUTION_IMPORTER`.

Select the backend before the first import. With a suitable driver,
run one of the following commands. The default is CPU. Vulkan requests
fail if the selected adapter cannot be used.

```sh
GPU_EXECUTION_DEVICE=vulkan:0 python platform/affine.py vulkan:0
GPU_EXECUTION_DEVICE=vulkan-software python platform/affine.py vulkan-software
```

## Require a physical GPU

Set both variables before importing Warp and keep them set for the process.
The affine example uses the configured device when called without arguments.

```sh
GPU_EXECUTION_GPU_ONLY=1 GPU_EXECUTION_DEVICE=vulkan:0 python platform/affine.py
```

The installed loader requires an indexed physical Vulkan adapter or `arc`
in this mode. The Rust extension rejects CPU and software Vulkan requests,
including explicit device scopes and allocations. `wp.get_devices()` lists
only physical adapters. Host orchestration, compilation and explicit host
readback still use the CPU. Omit the flag or set it to `0` for normal
device selection. Rebuild the importer and extension after this change.

Run `python platform/test_gpu_only.py` to check loader selection. Set
`GPU_ONLY_EXTENSION` to a directory containing the compiled `warp.so` or
`warp.pyd` to include binding checks without launching kernels.

## Source selection and caching

The first import compiles supported kernels defined in the entry script
and resolves static helper imports. For kernels in separate modules, set
`GPU_EXECUTION_SOURCES` to a file or directory containing them. Supply
multiple paths separated by the operating system path separator. Avoid
pointing it at a whole virtual environment. In a REPL or a program with
no kernel definitions, the default is a host-only extension. Interactive
kernel definitions and hot reloading in a running process are unsupported.

```sh
GPU_EXECUTION_SOURCES="$PWD/platform/affine.py" python -c 'import warp as wp; wp.init(); print(wp.__file__)'
```

Set `WARP_CHECKED=1` to allow checked execution or `GPU_EXECUTION_PROFILE=release`
for an optimized build. Existing importer settings including `WARP_FLOAT`,
`WARP_IMPORT_ROOTS` and `WARP_ORDERED` apply. Unsupported launches raise
errors. No reference Warp package or CUDA component is included.

Fresh processes invoke `warp-import inputs` to resolve dependencies and
hash their contents together with the compiler executable, platform
sources, manifests, lockfile, backend, profile and relevant environment
settings. On a cache hit the extension loads without running Cargo.
The bridge also verifies each translated kernel's full binding identity
at decoration time. Restart the interpreter after changing inputs.

Use only trusted source trees, toolchains and private cache directories.
The loader checks for corruption before loading a shared library. A
checksum cannot protect a cache controlled by another user. To change
cache location, set `GPU_EXECUTION_CACHE`. By default the directory is
`$XDG_CACHE_HOME/gpu-execution-warp` or `~/.cache/gpu-execution-warp`.
Entries persist until removed. Use a fresh cache after changing toolchains
or system build configuration. The wheel and Rust crates are AGPL-3.0-only.

## Run an unchanged upstream example

Point `wave` at the original `warp/examples/core/example_wave.py` from
NVIDIA Warp v1.17.0. Keep that checkout outside the package search path.
The loader resolves this entry script automatically. No generated
extension directory or changes to the numerical source are needed.

```sh
wave=/absolute/path/to/warp/examples/core/example_wave.py
GPU_EXECUTION_DEVICE=cpu python -B "$wave" --device cpu --stage-path None --num-frames 1
GPU_EXECUTION_DEVICE=vulkan-software python -B "$wave" --device vulkan-software --stage-path None --num-frames 1
```

Both commands ran in fresh processes on Linux with CPython 3.12 and the
installed wheel, including a second run from the cache. Software Vulkan
used Mesa llvmpipe. These are headless launch checks. For full-field
comparisons use the workspace's `platform/wave.py` harness and set
`GPU_EXECUTION_SOURCES="$wave"` for the translated run.
