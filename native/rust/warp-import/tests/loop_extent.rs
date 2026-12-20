// SPDX-License-Identifier: AGPL-3.0-only
use warp_import::{translate, Layout};

const INPUT: &str = r#"
import warp as wp
@wp.kernel
def collect(x:wp.array(dtype=wp.float64), y:wp.array(dtype=wp.float64), w:int, h:int, enabled:int, skip:int, stride:int):
    i=wp.tid()
    n=w*h
    total=wp.float64(0.)
    for j in range(i,n,stride):
        if enabled!=0 and skip==0:
            total+=x[j]
    y[i]=total
"#;

#[test]
fn guard_requires_full_path_and_index_evidence() {
    let kernel = translate(INPUT, "collect").unwrap();
    assert_eq!(kernel.arguments[0].layout, Layout::Optional);
    assert!(kernel
        .rust
        .contains("#[loop_input((v_enabled!=0i32) && (v_skip==0i32),v_w,v_h)]"));
    for (before, after) in [
        ("n=w*h", "n=w*h\n    n+=stride"),
        ("for j in range", "total=x[0]\n    for j in range"),
        ("total+=x[j]", "total+=x[j+1]"),
        ("total+=x[j]", "total+=x[j]\n        total+=x[j]"),
        ("n=w*h", "enabled=1\n    n=w*h"),
        ("range(i,n,stride)", "range(-1,n,stride)"),
    ] {
        let changed = INPUT.replace(before, after);
        assert_ne!(changed, INPUT);
        if let Ok(other) = translate(&changed, "collect") {
            assert_ne!(other.arguments[0].layout, Layout::Optional, "{changed}");
        }
    }
}
