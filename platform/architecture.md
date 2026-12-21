# Standalone execution architecture

The distribution is the five-crate workspace emitted by `platform/export.sh`.
The export preserves the engine paths used by code generation and removes
the application packages, driver tests and fixtures. The Rust toolchain,
a linker and Cargo dependencies suffice for CPU execution. Neither Python
nor NVIDIA Warp is linked to a native executable.

## From source to launch

1. `warp-import` parses Python as data with RustPython. It resolves module
   declarations, explicit import roots, overloads, array element types,
   record paths and helper calls. Bracket and factory annotations feed the
   same signature resolver. Array rank excludes vector lanes. A 2D array
   of FP32 triples occupies three consecutive scalars per logical record.
   A Python host scalar expression can have different precision from a
   kernel expression. Keep stable Python literal arithmetic in binary64
   until binding. Reject unresolvable globals, including command-line
   reassignments. A source hash alone cannot validate their runtime values.
2. Standard translation emits Rust with a launch contract. Native Rust
   authors write this same restricted form using `#[kernel]`. The macro
   generates CPU and CubeCL implementations plus checks on extents,
   aliasing, ownership and capabilities. A grouped row can contain many
   workers. A return must end only its logical invocation. The current
   grouped lowering rejects returns inside nested loops.
3. Dynamic programs may instead use the register machine in `execution-ir`.
   It has explicit control transfers and memory operations. Checked CPU
   blocks or a device interpreter execute these programs. A compiled
   interpreter shader does not establish direct compilation of its input.
   Ordered work, a single invocation and specialized paths have distinct
   costs and parallelism. Inspect the inventory and runtime trace together.
4. `gpu-execution` owns typed buffers, transfers, execution, tuning and
   device counters. CPU and Vulkan share the launch interface. Vulkan
   uses CubeCL, its SPIR-V compiler and wgpu. Do not infer shader creation
   or dispatch from a Cargo build. Distinguish validation dispatches,
   masked skips, host reads and completion barriers.
5. `warp-compat` provides Python host objects and generated dispatch.
   Registration must compare the full translation including field bindings,
   layouts and alternate specializations. The optional loader selects a
   source set on first import. Use a separate environment for the oracle.
   See [loader limitations](python/README.md).

## Compiler decisions and next experiments

Retain CubeCL for standard kernels. Native and imported wave already share
a directly compiled path. The cost of checked advection arises before
SPIR-V emission, where the compiler cannot prove bounds for all indirect
reads. Replacing the backend alone would leave that problem intact.
Extend typed access analysis with per-axis ranges, signed offsets and
proofs derived from dominating branches. Preserve dynamic checks where a
proof fails. Benchmark with identical fields and dispatch counters.
Make binding layout, precision and capability metadata common to both
lowerings before expanding the checked instruction set.

Priorities are general runtime binding of scalar globals, FP32 reduction
and scatter semantics, integer widths, vector and matrix operations,
geometry handles and the remaining core examples. The FDTD script
reassigns its grid constants from command-line input. Compiling the
defaults unconditionally would allow stale coefficients. DEM and SPH
need spatial queries. FFT tiles require explicit synchronization and
workgroup semantics. None earns application credit from partial coverage.

Reverse mode should follow forward qualification. Record launch arguments,
storage versions, views and aliases, then traverse launches in reverse.
For a first slice, test the scalar chain rule, vector dot products, a
reduction and two launches against analytic gradients, central differences
and Warp CPU. A tape must diagnose a required primal overwritten before
replay. No gradient or rendering compatibility is claimed here.

## Reference implementations examined

The numerical reference is [NVIDIA Warp 1.17.0](https://github.com/NVIDIA/warp/tree/f4c57f26f1e3936a89afd283e39fcabf6d548dc7).
In `warp/_src`, `context.py` registers functions, kernels and module
specializations and manages devices, launches and graph objects.
`ModuleHasher` and `ModuleBuilder` separate dependency identity from code
generation. `codegen.py` uses `Adjoint` for AST traversal, overload
resolution, value typing and forward/reverse emission. Compare
`emit_Call` with `emit_IfExp` for side effects. `types.py`, `builtins.py`
and `native/{builtin,vec,mat,quat}.h` define storage, signatures and
numerical behavior. `tape.py` records launches and obtains array adjoints.
Upstream `test_factory_style_array_annotations.py`, `test_codegen.py`,
`test_array.py`, `test_vec_assign_copy.py`, `test_quat.py` and
`test_grad.py` are targets for differential tests. Reading them confers
no test credit.

The [1.20.1 stable source](https://github.com/NVIDIA/warp/tree/74026ae841bef9dd2d33328078cd34da60c8ec2a)
includes a deterministic struct-array read fix and reusable solver
workspaces. [Development](https://github.com/NVIDIA/warp/tree/92a7c8f9b9850b7b52b4fb6a4a0ebdda6aaf6624)
changes closure and global resolution and caches source line directives.
Keep version-specific behavior separate from the 1.17 oracle.

| Examined source | Design consequence |
|---|---|
| [AMD Warp](https://github.com/AMD-Ecosystem/warp/tree/c5bac6df09ed8f0a8d50e4f4712fad60a4e41a2a) | HIPRTC include discovery in `warp/_src/build.py` illustrates toolchain-specific setup. Keep it outside language semantics. |
| [warp-metal](https://github.com/innate-inc/warp-metal/tree/508beafae9213826b669f6298cf8b54dfc2c4417) and [fork](https://github.com/innate-inc/warp/tree/ce15f6bb2545e2d6c4a4c1fac8e40bb800db7265) | The bootstrap checks an exact version before overlaying Python modules. The fork tracks unsupported Metal built-ins at launch. Use explicit opt-in and device diagnostics. |
| [CubeCL](https://github.com/tracel-ai/cubecl/tree/7a2b1c1e044c5b3529902ad5c4f4820e33419627) | The SPIR-V crate separates lowering, operations and target handling. Retain the locked 0.11.4 runtime while qualifying changes. |
| [Taichi](https://github.com/taichi-dev/taichi/tree/ba0e81dce559fb63a5958bf82feb1d00c55c02fe) | Its separate SPIR-V builder and code generator show the additional responsibilities of direct emission. |
| [Rust GPU](https://github.com/Rust-GPU/rust-gpu/tree/d61f8dea6da90c68b5c88b64d943e78ddbdcd03f) | A rustc backend and shader builder could widen native Rust input. They would still need Warp semantics and launch validation. |

These are source comparisons. The external backends were not benchmarked.
See [third-party notices](../native/THIRD_PARTY_NOTICES.md) for adaptations.
Preserve AGPL-3.0-only on the Rust workspace. The Apache licence at the
repository root does not change it. No Warp wheel, CUDA toolkit, libdevice
or MathDx binary belongs in the source export.

## Reserved acceptance applications

Only remote revisions were selected. Leave both source trees unseen until
a candidate is frozen. Record any host configuration and require unchanged
numerical source. Report unsupported dependencies separately from numerical
differences. After using a failure for development, replace that holdout.

- [Newton](https://github.com/newton-physics/newton/tree/9d80dcf92b812be8472d29d45cb12b8d8064e7c2) for rigid-body simulation.
- [PhysicsNeMo](https://github.com/NVIDIA/physicsnemo/tree/c34108443f3bb5f491d4e4d587606cfcb1ad3322) for scientific machine learning with Warp operations.
