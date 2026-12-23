# Multi-cursor spatial implementation evidence

## Revision

Implementation and tests end at `4201dd03107877048762e96d642f914ba88da492` on `standalone-gpu-platform`.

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

- Rust 1.100.1 `rustfmt` checking of `cursor_pool.rs`; `bash -n` on the updated standalone script.
- Host compilation and execution of the generated cursor-pool test instruction stream: 71 instructions, valid branch targets and register operands, one construction PC executed three times, and three distinct retained tokens.
- Host simulation of the allocator: rejection by the former one-site pool, A/B/A alias retention, program-counter exclusion, monotonic token generation, and 160,000 seeded adversarial constructions across one to eight output registers with aliases, overwrites and numeric token coincidences.
- Committed-patch review of the allocator, capacity metadata, new regression and standalone selection. Unrelated upload transcription changes were reverted; the net runtime changes are confined to cursor allocation and its comments/metadata.
- Byte-for-byte identity of checked and committed sources: `cursor_pool.rs` blob `3ae9a3620aa5e3cda40c097f05d0a8027a366138` and `check-standalone.sh` blob `0754fd494b40a579b9179f66468d7247440a7856`. Final committed allocator and dispatcher blobs are `c6a65e1a43f244626861885901bc8ce9b294d5fe` and `f490c807b3661814fb614ec82107a0eb56516695`.

These are source, simulation and test-IR checks, not compilation of the repository or numerical execution of the runtime.

## Not executed

- Full Cargo workspace compilation or tests.
- The new CPU oracle test, existing CPU/device integration tests, importer tests or cube compilation.
- Software Vulkan/Mesa or physical-GPU cursor tests.
- Standalone export, end-to-end validation, or a fresh 50-kernel acceptance matrix.

A direct Git checkout remains unavailable without a supported Git credential, and the branch has no standalone Actions workflow. Mesa software Vulkan is installed, but no exact revision-matched build exists. No CPU, Mesa, physical-GPU, or full-workspace pass is claimed for this revision.
