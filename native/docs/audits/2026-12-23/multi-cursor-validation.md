# Multi-cursor spatial implementation evidence

## Revision

Implementation and tests end at `0686a21c305e48982f6dd3c65cd0ab96a90b1331` on `standalone-gpu-platform`.

- `94c4fc00dc6220cd78968f741e784c2202e73363`: independent device cursor states.
- `001e973872971aa81e52a91c10bd21f3c64926de`: checked cursor allocation and resource metadata.
- `4e96d9d5314eb5587c4915eef6c685edfad3411a`: brute-force and importer regressions.
- `3f7963ae158f7e95a29eb5e34e67d6b8a740dc6b` and `0686a21c305e48982f6dd3c65cd0ab96a90b1331`: restore unrelated baseline comparisons and tests after committed-diff review.

## Implementation boundary

The previous device dispatcher rejected more than one hash-grid or mesh-AABB cursor construction site. The revised path counts static sites, reserves checked per-worker scratch storage, associates each live cursor state register with its own slot, and retains state across interpreter ticks. Resource lookup still rejects stale handles, and output publication remains transactional.

The CPU ABI already owned independent native cursors and is unchanged. No execution-backend substitution was introduced.

## Added tests

`gpu-execution/tests/multi_cursor.rs` contains a CPU test and an explicitly ignored device test. Cases cover:

- two nested cursors and a third repeated query;
- exhausted cursors and reuse of a state register;
- empty grids and dimensions below three;
- wrapped-cell candidate semantics, independently reconstructed with a brute-force oracle;
- repeated launches and stale-resource rollback.

The oracle deliberately follows Warp's wrapped-cell candidate iteration. It does not substitute a Euclidean nearest-neighbour predicate.

`warp-import/tests/spatial_queries.rs` checks checked translation of nested and repeated grid cursors and mixed grid/mesh cursors.

## Executed in the cloud session

- Rust 1.100.1 `rustfmt` parsing and formatting of the changed Rust sources.
- Static register, branch-target, allocation-overflow, and committed-diff review.
- Restoration of unrelated edits detected by that diff review.

These are source checks, not compilation or numerical execution.

## Not executed

- Full Cargo workspace compilation or tests.
- The new CPU oracle test or importer tests.
- Software Vulkan/Mesa or physical-GPU cursor tests.
- Standalone export, end-to-end validation, or a fresh 50-kernel acceptance matrix.

The sandbox still lacks an authenticated complete checkout, and the branch has no standalone Actions workflow. No CPU, Mesa, physical-GPU, or full-workspace pass is claimed for this revision.
