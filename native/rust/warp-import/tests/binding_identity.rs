// SPDX-License-Identifier: AGPL-3.0-only
//! The bridge must bind the original argument paths, even when flattening
//! yields the same numerical program in two different modules.
use warp_import::{audit_modes, select, Translation};

fn rotate(field: &str) -> Translation {
    let source = format!(
        r#"
import warp as wp

@wp.struct
class Plane:
    data: wp.array3d(dtype=int)

@wp.struct
class Mesh:
    left: Plane
    right: Plane

@wp.kernel
def rotate3(x: Mesh, y: wp.array3d(dtype=int), bias: int):
    d, r, c = wp.tid()
    col = (c + 1) % y.shape[2] + bias
    y[d, r, col] = x.{field}.data[d, r, c] + 10000*d + 100*r + c
"#
    );
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("rotate.py");
    std::fs::write(&path, &source).unwrap();
    let module = audit_modes(&path, &source, None, None, Some("0"), Some("1")).unwrap();
    select(module.findings, "rotate3").unwrap()
}

#[test]
fn field_paths_survive_flattening_and_retranslation() {
    let left = rotate("left");
    let right = rotate("right");
    assert_ne!(left.binding_key(), right.binding_key());
    assert_ne!(left.translation_id(), right.translation_id());
    assert_eq!(left.binding_key(), rotate("left").binding_key());

    // Keep testing independence from code generation if the backend
    // starts emitting different Rust for these fields in the future.
    let mut rebound = left.clone();
    for argument in &mut rebound.arguments {
        if argument.field.as_deref() == Some("left.data") {
            argument.field = Some("right.data".into());
        }
    }
    assert_ne!(left.binding_key(), rebound.binding_key());
}
