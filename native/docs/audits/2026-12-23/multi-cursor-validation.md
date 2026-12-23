# Multi-cursor spatial implementation evidence

## Revision

Implementation and tests end at `d797adbabd9f10b9e99a8462aef7e74a7ed37939` on `standalone-gpu-platform`.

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

## Implementation boundary

The previous device dispatcher rejected more than one hash-grid or mesh-AABB cursor construction site. The revised path counts static sites, reserves checked per-worker scratch storage, and retains state across interpreter ticks. Resource lookup still rejects stale handles, and output publication remains transactional.

Cursor state values on device are opaque per-worker tokens above the resource-directory range, not resource offsets. Tokens are looked up with their cursor kind and resolve to the stored resource handle for traversal. Tokens increase monotonically and are never recycled within a launch. Slots are reclaimed only when their token is absent from other live registers; the destination row of a new query is excluded from this reference check. This permits cursor aliases to share traversal state, keeps aliases valid when the original register is rebound, and prevents a resource handle or old token from resolving a replacement cursor.

Slots remain a finite static-site pool. Pool exhaustion or liveness that cannot be proven from registers produces an explicit spatial error, not an alternate cursor result. This finite-pool boundary is not a claim of unbounded dynamic cursor-object support.

The CPU ABI already owned independent native cursors and is unchanged. No execution-backend substitution was introduced.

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

`platform/check-standalone.sh` now includes `--test multi_cursor` in its `vulkan-software` ignored-test run. `warp-import/tests/spatial_queries.rs` continues to cover checked translation of nested, repeated and mixed cursors.

## Executed in the cloud session

- Rust 1.100.1 `rustfmt` parsing and formatting checks of the changed Rust sources; `bash -n` on the standalone script.
- Host-compiled simulation of the revised cursor allocator: shared alias references, replacement with an alias still live, token uniqueness and monotonicity, kind-specific lookup, and non-reclamation by stale tokens.
- Executable static checks of the new test instruction streams: branch targets, termination, construction-site counts and output stores.
- Committed-patch review confirming that only the GPU cursor section changed in `machine.rs`, only the ignored-test selection changed in `check-standalone.sh`, and only new tests were appended to `multi_cursor.rs`.
- Byte-for-byte identity of the checked and committed sources: `machine.rs` blob `4c2304b56b26d11635bdbad34633b188739be17b`, `multi_cursor.rs` blob `bc39db263fb34da902921e033c6135c54db7e533`, and script blob `a05f6e309566a4db4c215d2922c79a454b577e0e`.

These are source, simulation and test-IR checks, not compilation of the repository or numerical execution of the runtime.

## Not executed

- Full Cargo workspace compilation or tests.
- The new CPU oracle tests, importer tests or cube compilation.
- Software Vulkan/Mesa or physical-GPU cursor tests.
- Standalone export, end-to-end validation, or a fresh 50-kernel acceptance matrix.

A direct Git checkout remains unavailable without a supported Git credential, and the branch has no standalone Actions workflow. Mesa software Vulkan is installed, but no exact revision-matched build exists. No CPU, Mesa, physical-GPU, or full-workspace pass is claimed for this revision.
