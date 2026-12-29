// SPDX-License-Identifier: AGPL-3.0-only
use warp_import::{audit_modes, Translation};

fn translate(src: &str, precision: &str) -> Result<Translation, String> {
    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("example.py");
    std::fs::write(&file, src).unwrap();
    let audit = audit_modes(&file, src, Some(precision), None, Some("0"), Some("1"))?;
    assert_eq!(audit.findings.len(), 1);
    audit.findings.into_iter().next().unwrap().result
}

#[test]
fn helper_width_is_guarded_by_identity_not_spelling() {
    let src = r#"
import warp as wp
@wp.func
def finish(dst: wp.array(dtype=wp.float64), slot: int, width: int):
    if width == 1:
        dst[slot] = wp.float64(slot)
    else:
        wp.tile_store(dst, wp.tile_sum(wp.tile(wp.float64(slot))), offset=slot)
@wp.kernel
def k(dst: wp.array(dtype=wp.float64), width: int, span: int):
    i = wp.tid()
    finish(dst, i, span)
"#;
    let t = translate(src, "f64").unwrap();
    assert_eq!(t.scalar_tiles.len(), 1);
    assert_eq!(t.scalar_tiles["span"], 1);
    assert!(t.rust.contains("(1..=1).contains(&v_span)"));
    let computed = src.replace("finish(dst, i, span)", "finish(dst, i, span + i)");
    assert!(translate(&computed, "f64").is_err());
    let mutated = src.replace("i = wp.tid()", "i = wp.tid()\n    span = i + 1");
    assert!(translate(&mutated, "f64").is_err());
}

#[test]
fn precision_tests_do_not_freeze_a_shadowed_host_conversion() {
    let src = r#"
import warp as wp
FLAG = wp.constant(int(WP_FLOAT is wp.float32))
@wp.kernel
def k(dst: wp.array(dtype=int)):
    dst[wp.tid()] = FLAG
"#;
    let a = translate(src, "f32").unwrap();
    let b = translate(src, "f64").unwrap();
    assert_ne!(a.binding_key(), b.binding_key());
    let shadow = src.replace("FLAG =", "def int(x):\n    return 7\nFLAG =");
    assert!(translate(&shadow, "f64").is_err());
}

#[test]
fn checked_flags_do_not_allow_mixed_stores() {
    let src = r#"
import warp as wp
@wp.kernel
def k(status: wp.array(dtype=int), idx: wp.array(dtype=int)):
    i = wp.tid()
    if status[idx[i]] == 0:
        wp.atomic_max(status, idx[i], 1)
"#;
    assert!(translate(src, "f64").unwrap().checked);
    let mixed = format!("{src}    status[0] = 0\n");
    assert!(translate(&mixed, "f64").is_err());
}

#[test]
fn selected_arrays_must_have_matching_elements_and_rank() {
    let src = r#"
import warp as wp
@wp.kernel
def k(x: wp.array(dtype=float), y: wp.array(dtype=float)):
    i = wp.tid()
    a = wp.where(i == 0, x, y)
    a[i] = a[i] + 1.0
"#;
    assert!(translate(src, "f64").unwrap().checked);
    for other in ["wp.array(dtype=int)", "wp.array2d(dtype=float)"] {
        let bad = src.replace("y: wp.array(dtype=float)", &format!("y: {other}"));
        assert!(translate(&bad, "f64").is_err());
    }
}

#[test]
fn infinite_host_sentinel_has_a_valid_rust_spelling() {
    let src = r#"
import warp as wp
MISSING = wp.constant(float("inf"))
@wp.kernel
def k(out: wp.array(dtype=wp.float32)):
    out[wp.tid()] = MISSING
"#;
    let t = translate(src, "f64").unwrap();
    assert!(t.rust.contains("f32::INFINITY"));
    assert!(!t.rust.contains("inff32"));
}

#[test]
fn fixed_tile_quotient_with_independent_epilogue() {
    let source = r#"
import warp as wp
WIDTH = 256
@wp.kernel
def project(src: wp.array(dtype=wp.float64), partials: wp.array(dtype=wp.float64), history: wp.array(dtype=wp.float64)):
    i = wp.tid()
    value = src[i]
    wp.tile_store(partials, wp.tile_sum(wp.tile(value)), offset=i // WIDTH)
    if i == 0:
        history[0] += value
"#;
    for width in ["WIDTH", "256"] {
        let text = source.replace("// WIDTH", &format!("// {width}"));
        let t = translate(&text, "f64").unwrap();
        assert!(t.checked);
        assert_eq!(t.fixed_tile, Some(256));
    }
    for bad in [
        source.replace("i // WIDTH", "(i + 1) // WIDTH"),
        source.replace("history[0] += value", "history[0] = partials[0]"),
        source.replace("history[0] += value", "partials[0] = value"),
        source.replace("value = src[i]", "WIDTH = i + 1\n    value = src[i]"),
        source.replace("WIDTH = 256", "WIDTH = 0"),
    ] {
        assert!(translate(&bad, "f64").is_err(), "{bad}");
    }
}

#[test]
fn checked_signed_constant_accepts_the_minimum_without_wrapping() {
    let source = r#"
import warp as wp
MASK = wp.constant(-2147483648)
@wp.kernel
def flag(out: wp.array(dtype=int)):
    i = wp.tid()
    out[i] = i ^ MASK
"#;
    let t = translate(source, "f64").unwrap();
    assert!(t.rust.contains("-2147483648"), "{}", t.rust);
    for invalid in ["2147483648", "-2147483649", "--2147483648"] {
        assert!(translate(&source.replace("-2147483648", invalid), "f64").is_err());
    }
}
