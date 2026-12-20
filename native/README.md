# Native FP64 solvers

Start with the [build and verification commands](../README.md). Use this
directory as the working directory for the solver guides.

* The [GPU guide](docs/rust_gpu.md) covers Intel Arc, Vulkan, CUDA, ROCm
  and the software Vulkan tests.
* The [coupling guide](docs/native_coupling.md) covers the Python
  extension, surface contact, rollback and solute transport.
* The [Rust CPU reference](docs/rust_cpu.md) describes input files,
  solver profiles and physical acceptance checks.

For the Warp-free Python path use [the two-wheel build](docs/native_coupling.md#install-outside-the-checkout).
The original `pyproject.toml` still declares the legacy Warp dependency
for users testing both implementations.

This directory retains the [original licence](LICENSE) and
[third-party notices](THIRD_PARTY_NOTICES.md). Source files with
individual SPDX identifiers retain those terms.
