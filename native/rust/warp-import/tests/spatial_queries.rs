// SPDX-License-Identifier: AGPL-3.0-only
use warp_import::audit_modes;

fn accepts_checked(source: &str) -> bool {
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/spatial_queries.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    report.findings[0]
        .result
        .as_ref()
        .is_ok_and(|translation| translation.checked)
}

#[test]
fn nested_and_repeated_hash_grid_queries_use_checked_cursors() {
    let source = "@wp.kernel\ndef neighbors(grid: wp.uint64, points: wp.array[wp.vec3], out: wp.array[int]):\n    i = wp.tid()\n    first = wp.hash_grid_query(grid, points[i], 1.0)\n    second = wp.hash_grid_query(grid, points[i], 2.0)\n    total = 0\n    for j in first:\n        for k in second:\n            total += j + k\n    first = wp.hash_grid_query(grid, points[i], 0.5)\n    for j in first:\n        total += j\n    out[i] = total\n";
    assert!(accepts_checked(source));
}

#[test]
fn mixed_grid_and_mesh_cursors_use_checked_cursors() {
    let source = "@wp.kernel\ndef intersect_neighborhood(grid: wp.uint64, mesh: wp.uint64, points: wp.array[wp.vec3], lower: wp.array[wp.vec3], upper: wp.array[wp.vec3], out: wp.array[int]):\n    i = wp.tid()\n    neighbors = wp.hash_grid_query(grid, points[i], 1.0)\n    faces = wp.mesh_query_aabb(mesh, lower[i], upper[i])\n    total = 0\n    for j in neighbors:\n        for face in faces:\n            total += j + face\n    out[i] = total\n";
    assert!(accepts_checked(source));
}
