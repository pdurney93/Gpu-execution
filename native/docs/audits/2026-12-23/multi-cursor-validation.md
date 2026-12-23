# Multi-cursor spatial implementation evidence

## Revision

Implementation and tests end at `de672db67d57580007086b2d2d6318a9174f8ad3` on `standalone-gpu-platform`.

- `94c4fc00dc6220cd78968f741e784c2202e73363`: independent device cursor states.
- `001e973872971aa81e52a91c10bd21f3c64926de`: checked cursor allocation and resource metadata.
- `4e96d9d5314eb5587c4915eef6c685edfad3411a`: brute-force and importer regressions.
- `3f7963ae158f7e95a29eb5e34e67d6b8a740dc6b` and `0686a21c305e48982f6dd3c65cd0ab96a90b1331`: restore unrelated baseline comparisons and tests after committed-diff review.
- `5bdfa498dd2bd0e3373814f532d324fe843f61d7`: mixed grid/mesh cursor and cross-kind rollback regressions.
- `af2b69ad49b485dc3705d96341796f6187f06941`: restore the original six-row repeated-query fixture after committed-diff review.
- `ba0fd69bde8be773d48458a9267ed322e4cfd16e`: reject empty device meshes consistently with the native CPU constructor.
- `c25e0a2daeeff84fc4a5b54383e5873c40a98dd3` and `ea02867d2b461a9004297ea2c8c7c76f2a0b0ddf`: empty/degenerate mesh regressions and canonical fixture formatting.
- `d28650571c0e568f9aa3329fb8ff104bcd1be46b`: replace resource-offset and state-owner cursor identity with opaque device cursor tokens.
- `d18f7f1063d2c2ef394d74617b9f58882d63cb11`: include multi-cursor tests in standalone software-Vulkan qualification.
- `d797adbabd9f10b9e99a8462aef7e74a7ed37939`: alias-lifetime and stale-overwrite differential regressions.
- `b1246a229c4c1b23ca873aab88b2a005de3e6c85`: remove static construction-site pool sizing.
- `daf2f34f27654ca0b0688c75b4face5ff0c21422` and `53c6d4fb774321ee64a6dc42bcda5909a6ed964f`: restrict cursor liveness to physical output rows and restore unrelated evaluator lines after committed-diff review.
- `a8a6b8c2311643ba193ef0d5b3351ae7bf657c39` and `8bed6a8f4fe4793f4dfe123054d3a93cd559d2c2`: size capacity from physical output registers rather than the retained scheduling window and restore unrelated dispatcher test lines after committed-diff review.
- `ebd2af7c5ac24ad36189abf28b098291880ec792`: repeated-construction regression with three live cursor generations from one site.
- `4201dd03107877048762e96d642f914ba88da492`: include the cursor-pool regression in standalone software-Vulkan qualification.
- `e3d696e4d64185b4b5729b6892c6fd3079e1c7a1` and `741741a6777d5b3738641838d54fe8972b82f269`: use non-overlapping mutable output references so both cursor integration tests compile.
- `fb8f075fdd76347258d81717bcc6fbe267f48d7f`: use the mutable Cube register bank required by cursor lookup.
- `6d8c2857f66898232ebb18f43f15ef55c8605e8f` and `de672db67d57580007086b2d2d6318a9174f8ad3`: normalize selection-owned append reservations to update bindings and restore an unrelated importer baseline line after committed-diff review.

## Implementation boundary

The previous device dispatcher rejected more than one hash-grid or mesh-AABB cursor construction site. The revised path retains independent state across interpreter ticks and reserves checked per-worker scratch storage from the physical output-register count, not the number of static construction sites or the retained scheduling window. Resource lookup still rejects stale handles, and output publication remains transactional.

Cursor state values on device are opaque per-worker tokens above the resource-directory range, not resource offsets. Tokens are looked up with their cursor kind and resolve to the stored resource handle for traversal. Tokens increase monotonically and are never recycled within a launch. Slots are reclaimed only when their token is absent from other physical output registers; the destination row of a new query is excluded from this reference check. This permits cursor aliases to share traversal state, keeps aliases valid when the original register is rebound, and prevents a resource handle or old token from resolving a replacement cursor.

The program counter, reduction packets and cursor scratch storage are not cursor aliases and are excluded from liveness scanning. With R physical output registers and R slots, the R-1 output rows other than a new query's destination can contain at most R-1 distinct token values. Reclamation therefore leaves a slot available regardless of how many times a construction site executes. Ordinary numeric values that coincide with old tokens can conservatively extend slot lifetime but cannot defeat this bound. The pool remains finite and supports at most R live cursor tokens per worker; this is not a claim of unbounded dynamic cursor-object support.

A compact program's larger retained scheduling window remains relevant to worker sizing and reduction grouping, but it neither contributes cursor capacity nor adds rows to the liveness scan. The CPU ABI already owned independent native cursors and is unchanged. No execution-backend substitution was introduced.

`Resident::mesh` rejects empty point or index buffers consistently with the native CPU constructor.

## Added tests

`gpu-execution/tests/multi_cursor.rs` contains CPU tests and explicitly ignored device tests. Cases cover:

- nested cursors, repeated queries, exhausted cursors and state-register reuse;
- empty grids, dimensions below three, wrapped-cell candidates and independent brute-force oracles;
- repeated launches and stale-resource rollback;
- mixed grid/mesh cursors, state-register reuse across cursor kinds and cross-kind rollback;
- empty mesh construction and a zero-area mesh AABB candidate;
- shared traversal through a cursor alias and independent replacement after rebinding the original state register;
- overwriting a cursor register with its resource handle, rejecting `NEXT` with no output publication.

`gpu-execution/tests/cursor_pool.rs` adds CPU and explicitly ignored device regressions that:

- assert that the generated program contains exactly one hash-grid construction site;
- execute that site three times to construct A, B and A again while retaining earlier generations through aliases;
- drain all three cursors independently and compare candidate sums and counts with the wrapped-cell brute-force oracle;
- repeat the complete launch and use 50 physical output registers with a retained scheduling window of 67.

`platform/check-standalone.sh` includes both `multi_cursor` and `cursor_pool` in its `vulkan-software` ignored-test run. `warp-import/tests/spatial_queries.rs` continues to cover checked translation of nested, repeated and mixed cursors.

## Executed in the cloud session

Initial source-only checks before the public checkout:

- Rust 1.100.1 `rustfmt` checking of `cursor_pool.rs`; `bash -n` on the updated standalone script.
- Host compilation and execution of the generated cursor-pool test instruction stream: 71 instructions, valid branch targets and register operands, one construction PC executed three times, and three distinct retained tokens.
- Host simulation of the allocator: rejection by the former one-site pool, A/B/A alias retention, program-counter exclusion, monotonic token generation, and 160,000 seeded adversarial constructions across one to eight output registers with aliases, overwrites and numeric token coincidences.
- Committed-patch review of the allocator, capacity metadata, new regression and standalone selection. Unrelated upload transcription changes were reverted; the net runtime changes are confined to cursor allocation and its comments/metadata.

Revision-matched checks from a clean public Git checkout:

- Focused `cursor_pool` and `multi_cursor` CPU execution: 4 passed, 0 failed, 4 explicitly ignored accelerator tests.
- Complete standalone CPU command from `platform/check-standalone.sh`: 159 passed, 0 failed, 48 explicitly ignored tests across `execution-ir`, `gpu-execution`, `gpu-execution-macros`, `warp-import`, and `warp-compat`.
- `cargo check --locked -p gpu-execution --features vulkan,spatial` passed after the mutable-register signature repair.
- The checked append regression passed with both `flags.compact_indices` and generated `compiled_rows`, followed by the complete standalone CPU result above.
- An independent software-Vulkan `axis` device test passed, confirming that lavapipe can execute non-checked kernels in this environment.
- The checked software-Vulkan suite was initially attempted on system Mesa `22.3.6-1+deb12u2` and stopped with `incomplete checked dispatch`, not a numerical mismatch. A one-instruction checked kernel also reported zero completed lanes, and the same minimal failure reproduced on historical revision `7b156011c61a8325690dcbc233fd3fe19448a15d`. Root-cause isolation and the subsequent Mesa driver upgrade that resolved this failure are recorded below; no result is attributed to newer code by inference.

Final committed source identities reviewed against the tested checkout: `machine.rs` blob `585b0214ce0ddfe57664518beed8cc1f4afaf3e8`, `multi_cursor.rs` blob `9abe2811a3f54fbbd59bf252fb86f81fe7fd6a7e`, `cursor_pool.rs` blob `34367bce0a8ad09da454683293f6fe731e30bc82`, and importer `checked/mod.rs` blob `fb040211937bd671903446c2136fedb5c4170153`. The standalone script remains blob `0754fd494b40a579b9179f66468d7247440a7856`.

## Checked Vulkan dispatch root cause and resolution

Environment follow-up at code revision `d326365be967c3e543e92d5ce2db29c23f9201d6` (crate and test source identical to the checkout above):

### Root cause: Mesa 22.3.6 lavapipe JIT defect, not the checked evaluator or cursor pool

On system Mesa `22.3.6-1+deb12u2` (Debian bookworm), the checked software-Vulkan dispatch failed with `incomplete checked dispatch: expected 4, got 0`. Isolation steps:

1. The identical `tick` interpreter logic executed correctly on the CubeCL CPU backend (`cubecl/cpu`) with report `[0,4]`.
2. The emitted SPIR-V binary (`module.spv`, `LocalSize 128 1 1`) passed Khronos `spirv-val --target-env vulkan1.3` with zero errors. Disassembly showed correct `END` (`pc = -1`) backedge phis, loop exit condition, and post-loop stores/atomics.
3. The failure reproduced on **raw Vulkan** (`vkCreateShaderModule`, `vkCreateComputePipelines`, `vkCmdDispatch`, `vkQueueWaitIdle` via `libvulkan` directly), with CubeCL and wgpu completely removed.
4. Failure boundary tracked lavapipe's SIMD chunk occupancy, not instruction semantics. At `n=4`, `LocalSize` 1, 2, 4, and 8 passed, while 16, 32, 64, 128, and 256 failed. At `LocalSize=128`, `n <= 120` failed and `n >= 121` passed—the exact point where the last 8-lane SIMD chunk becomes entirely masked out.
5. A minimal 6 KB SPIR-V module containing only `END` plus one untaken `LOAD` branch failed on Mesa 22.3.6: lane 0 wrote `pc = -1` to `regs[0]`, proving loop and post-loop execution, yet `report[1]` remained 0. Replacing only that branch's `OpAtomicLoad` with `OpLoad`, or changing only its memory-semantics operand from 66 (`Acquire | UniformMemory`, emitted by CubeCL `Atomic::load()`) to 64 (`Relaxed | UniformMemory`), made it pass. Replacing the epilogue `report[1]` `OpAtomicIAdd` with non-atomic load/add/store did not fix it. This matches Mesa 22.3 llvmpipe's coroutine-based compute execution (`cs_co_variant` in `lp_state_cs.c`, LLVM 15 JIT) miscompiling the loop CFG when an Acquire `OpAtomicLoad` is present.

### Resolution: driver upgrade only, zero repository code changes

Installed official Debian bookworm-backports packages (all dependencies satisfied and `dpkg` configured cleanly):

- `mesa-vulkan-drivers 25.0.7-2~bpo12+1`
- `libdrm2`, `libdrm-amdgpu1`, `libdrm-common` `2.4.123-1~bpo12+1`

System `/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so` sha256 (`ec746632947ef2ccb20930a674f026176ad00cc61a7d0f01f285dfc7e4104024`) matches the extracted package library byte-for-byte. No kernel source, assertion, physical tolerance, execution backend, or `platform/check-standalone.sh` command was changed or weakened. The temporary `minimal_checked.rs` diagnostic and debug markers were removed; the working tree was clean at `d326365`. Cached `.deb` files are retained outside the repository (`/mnt/agents/temp/`) for sandbox re-provisioning.

### Post-upgrade qualification at `d326365` (software Vulkan, not physical GPU)

With Mesa 25 as the default system ICD and no `VK_ICD_FILENAMES` override (`XDG_RUNTIME_DIR` set to a mode-700 directory), `bash platform/check-standalone.sh` completed end-to-end with exit success:

- Standalone Rust CPU suites: **159 passed, 0 failed, 48 explicitly ignored**.
- Software-Vulkan ignored tests (`DW_TEST_DEVICE=vulkan-software`): **12 passed, 0 failed**:
  - `checked`: 2 passed;
  - `grouping`: 2 passed;
  - `resident_geometry`: 4 passed;
  - `multi_cursor`: 3 passed;
  - `cursor_pool`: 1 passed.
- Temporary single-instruction `[END]` checked Vulkan diagnostic passed on Mesa 25 (removed after verification; not committed).
- Isolated Python suites all reported `OK` / pass: `test_accept.py` (4), `test_execution_evidence.py` (2), partial and full `test_gpu_only.py` (2 and 3), CPU `test_loader.py`, and `test_native_grid.py` on both `cpu` and `vulkan-software` (4/4 each, exercising compiled native grid extensions).
- `platform/check-rust.sh` completed, including the standalone external consumer build and execution (`Converted affine on CPU / [1.0, 4.0, 7.0, 10.0]`).

The software adapter reports device type CPU (`llvmpipe (LLVM 15.0.6, 256 bits)`, Mesa 25.0.7 lavapipe). These are **software Vulkan CPU-emulation results**, not physical-GPU results.

## Not executed or not qualified

- Mesa 22.3.6 lavapipe remains affected by the driver JIT defect above; software-Vulkan qualification is claimed specifically on Mesa 25.0.7 lavapipe.
- No physical-GPU execution or hardware-specific result is claimed.
- Hydrology tests, source-only export validation, fresh 50-kernel CPU and software-Vulkan matrices, and Wave sequences have since been executed at `b2cc7be` and passed; see [the fresh validation report](../../../../platform/results/b2cc7be/validation.md). Full application-scale hydrology workflows beyond those scripted suites and physical-GPU runs remain outside this evidence.
- The branch still has no standalone Actions workflow. Public read access enabled the clean checkout; subsequent commits used the authorized repository integration.
