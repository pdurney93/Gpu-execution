# Multi-cursor spatial implementation evidence

## Revision

Implementation and tests end at `ea02867d2b461a9004297ea2c8c7c76f2a0b0ddf` on `standalone-gpu-platform`.

- `94c4fc00dc6220cd78968f741e784c2202e73363`: independent device cursor states.
- `001e973872971aa81e52a91c10bd21f3c64926de`: checked cursor allocation and resource metadata.
- `4e96d9d5314eb5587c4915eef6c685edfad3411a`: brute-force and importer regressions.
- `3f7963ae158f7e95a29eb5e34e67d6b8a740dc6b` and `0686a21c305e48982f6dd3c65cd0ab96a90b1331`: restore unrelated baseline comparisons and tests after committed-diff review.
- `5bdfa498dd2bd0e3373814f532d324fe843f61d7`: mixed grid/mesh cursor and cross-kind rollback regressions.
- `af2b69ad49b485dc3705d96341796f6187f06941`: restore the original six-row repeated-query fixture after committed-diff review.
- `ba0fd69bde8be773d48458a9267ed322e4cfd16e`: reject empty device meshes consistently with the native CPU constructor.
- `c25e0a2daeeff84fc4a5b54383e5873c40a98dd3` and `ea02867d2b461a9004297ea2c8c7c76f2a0b0ddf`: empty/degenerate mesh regressions and canonical fixture formatting.

## Implementation boundary

The previous device dispatcher rejected more than one hash-grid or mesh-AABB cursor construction site. The revised path counts static sites, reserves checked per-worker scratch storage, associates each live cursor state register with its own slot, and retains state across interpreter ticks. Resource lookup still rejects stale handles, and output publication remains transactional.

The CPU ABI already owned independent native cursors and is unchanged. No execution-backend substitution was introduced.

`Resident::mesh` previously accepted empty point or index buffers even though the native CPU constructor rejected them. Device construction now returns `invalid triangle storage` for either empty input before allocating or launching geometry work.

## Added tests

`gpu-execution/tests/multi_cursor.rs` contains CPU tests and explicitly ignored device tests. Cases cover:

- two nested cursors and a third repeated query;
- exhausted cursors and reuse of a state register;
- empty grids and dimensions below three;
- wrapped-cell candidate semantics, independently reconstructed with a brute-force oracle;
- repeated launches and stale-resource rollback;
- nested grid and mesh-AABB cursors with independent wrapped-cell and triangle-AABB oracles;
- replacement of a grid cursor by a mesh cursor on the same state register;
- rejection of a grid `NEXT` operation on a mesh cursor, with all output buffers unchanged;
- empty mesh construction on both execution paths;
- a zero-area triangle that remains a valid AABB candidate and is counted by the independent oracle.

The grid oracle deliberately follows Warp's wrapped-cell candidate iteration. It does not substitute a Euclidean nearest-neighbour predicate.

`warp-import/tests/spatial_queries.rs` checks checked translation of nested and repeated grid cursors and mixed grid/mesh cursors.

## Executed in the cloud session

- Rust 1.100.1 `rustfmt` parsing, formatting, and `rustfmt --check` of the changed Rust sources.
- Static register, branch-target, allocation-overflow, cursor-ownership, and committed-diff review.
- Executable static checks of the generated mixed-cursor IR: branch targets, register bounds, termination, and cursor-construction counts.
- Independent degenerate-mesh oracle checks, yielding face-ID sums of 2 and 1 for the two queries.
- Restoration of unrelated edits, the original repeated-query fixture, and canonical formatting detected by diff and byte-identity reviews.
- Byte-for-byte verification of the committed sources: mesh test blob `9dcfb3ff1e4e7977ccb54947be3bca3f087d61bf`, 17,947 bytes; resident constructor blob `9070ac40f614a9f39155191e28a1409e1ded1430`, 3,318 bytes.

These are source and test-oracle checks, not compilation or numerical execution of the runtime.

## Not executed

- Full Cargo workspace compilation or tests.
- The new CPU oracle tests or importer tests.
- Software Vulkan/Mesa or physical-GPU cursor tests.
- Standalone export, end-to-end validation, or a fresh 50-kernel acceptance matrix.

A direct Git checkout was attempted but the sandbox has no supported Git credential; browser access is also unauthenticated. Mesa software Vulkan is installed, but no exact revision-matched build exists. The branch has no standalone Actions workflow. No CPU, Mesa, physical-GPU, or full-workspace pass is claimed for this revision.
