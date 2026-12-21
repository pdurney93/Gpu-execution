// SPDX-License-Identifier: AGPL-3.0-only
use std::path::Path;
use warp_import::{audit_modes, select, translate, Result, Translation};

fn checked(source: &str) -> Result<Translation> {
    let report = audit_modes(
        Path::new("tests/vector_lanes.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )?;
    select(report.findings, "read")
}

#[test]
fn named_lanes_match_constant_indexing() {
    let src = r#"
@wp.kernel
def read(a:wp.array2d[wp.vec4], b:wp.array2d[float], offset:wp.vec4):
    i, j = wp.tid()
    v = a[i, j]
    b[i, j] = a[i, j].x + v.y + offset.z - v.w
"#;
    let indexed = src
        .replace(".x", "[0]")
        .replace(".y", "[1]")
        .replace(".z", "[2]")
        .replace(".w", "[3]");
    let direct = translate(src, "read").unwrap();
    assert!(!direct.checked);
    assert_eq!(direct.rust, translate(&indexed, "read").unwrap().rust);
    let src = r#"
@wp.kernel
def read(a:wp.array[wp.vec2d], idx:wp.array[int], b:wp.array[wp.float64]):
    i = wp.tid()
    v = a[idx[idx[i]]]
    b[i] = v.y + a[idx[idx[i]]].x
"#;
    let checked_lane = checked(src).unwrap();
    assert!(checked_lane.checked);
    let indexed = src.replace(".x", "[0]").replace(".y", "[1]");
    assert_eq!(checked_lane.rust, checked(&indexed).unwrap().rust);
}

#[test]
fn reject_invalid_swizzles_scalars_and_tuples() {
    let src = r#"
@wp.kernel
def read(a:wp.array[wp.vec2], b:wp.array[float]):
    i = wp.tid()
    v = a[i]
    b[i] = v.x
"#;
    for invalid in [
        "v.z",
        "v.xy",
        "v.r",
        "b[i].x",
        "(1.0, 2.0).x",
        "wp.vec2(1.0, False).x",
    ] {
        let bad = src.replace("v.x", invalid);
        assert!(checked(&bad).is_err(), "{invalid}");
    }
    assert!(checked(&src.replace("v = a[i]", "v = (1.0, 2.0)")).is_err());
    assert!(checked(&src.replace("v.x", "wp.vec2(1.0, 2.0).x")).is_ok());
}

#[test]
fn preserve_record_fields_named_like_lanes() {
    let src = r#"
@wp.struct
class Input:
    x: float

@wp.kernel
def read(data: Input, b:wp.array[float]):
    b[wp.tid()] = data.x
"#;
    let binding = translate(src, "read").unwrap();
    assert_eq!(binding.arguments[0].field.as_deref(), Some("x"));
}
