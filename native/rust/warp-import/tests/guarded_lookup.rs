// SPDX-License-Identifier: AGPL-3.0-only
use warp_import::translate;

const SOURCE: &str = r#"
@wp.func
def fetch(data: wp.array2d[wp.vec2], row: int, col: int):
    if row < 0 or row >= 3:
        return wp.vec2()
    if col < 0 or col >= 4:
        return wp.vec2()
    return data[row, col]

@wp.kernel
def sample(data: wp.array2d[wp.vec2], out: wp.array[wp.vec2], row: int):
    i = wp.tid()
    out[i] = fetch(data, row, i)
"#;

#[test]
fn helper_bounds_apply_only_to_the_proven_false_edge() {
    let sample = translate(SOURCE, "sample").unwrap();
    assert!(!sample.checked && !sample.single && !sample.ordered);
    for unsafe_source in [
        SOURCE.replace("row < 0", "col < 0"),
        SOURCE.replace("row >= 3", "col >= 3"),
        SOURCE.replace("row < 0 or", "row < 0 and"),
        SOURCE.replace("row < 0", "row < -1"),
        SOURCE.replace("return data", "row = 9\n    return data"),
        SOURCE.replacen("return wp.vec2()", "return data[row, col]", 1),
        SOURCE.replace("data[row, col]", "data[row + 1, col]"),
    ] {
        assert!(
            translate(&unsafe_source, "sample").is_err(),
            "{unsafe_source}"
        );
    }
}
