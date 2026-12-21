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

#[test]
fn all_direct_accesses_must_be_under_a_nonempty_guard() {
    let source = r#"import warp as wp
@wp.func
def size(v:wp.array(dtype=wp.vec2d),i:int):
    if v.shape[0]!=0:
        return v[i]
    return wp.vec2d(wp.float64(1.))
@wp.kernel
def areas(v:wp.array(dtype=wp.vec2d),s:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    lengths=size(v,i)
    amount=lengths[0]*lengths[1]
    if s.shape[0]>0:
        amount+=s[i]
    out[i]=amount
"#;
    let code = warp_import::translate(source, "areas").unwrap().rust;
    assert_eq!(code.matches("#[optional]").count(), 2);
    let unsafe_inputs = source.replace("out[i]=amount", "out[i]=amount+s[i]+v[i][0]");
    let mixed = warp_import::translate(&unsafe_inputs, "areas")
        .unwrap()
        .rust;
    assert!(!mixed.contains("#[optional]"));
}

#[test]
fn every_column_access_needs_a_dominating_selector_guard() {
    let source = r#"import warp as wp
@wp.kernel
def rows(table:wp.array2d(dtype=int),one:int,two:int):
    i=wp.tid()
    if 0<=one:
        table[one,i]=i
    if two>=0 and i!=0:
        table[two,i]=i
"#;
    let ok = warp_import::translate(source, "rows").unwrap();
    assert_eq!(
        ok.arguments[0].layout,
        Layout::GuardedColumns {
            selectors: vec!["one".into(), "two".into()]
        }
    );
    for bad in [
        source.replace("0<=one", "0<=two"),
        source.replace("two>=0 and", "two>=0 or"),
        source.replace("    if 0<=one:", "    one-=1\n    if 0<=one:"),
        source.replace("    if two>=0", "    table[0,i]=0\n    if two>=0"),
    ] {
        if let Ok(t) = warp_import::translate(&bad, "rows") {
            assert!(
                !matches!(t.arguments[0].layout, Layout::GuardedColumns { .. }),
                "{bad}"
            );
        }
    }
}

#[test]
fn null_neighbour_requires_every_read_to_be_guarded() {
    let source = r#"import warp as wp
@wp.func
def test_mask(xs:wp.array(dtype=wp.uint8), j:int):
    if xs.shape[0]!=0 and j>=0:
        return xs[j]!=wp.uint8(0)
    return False
@wp.kernel
def choose(xs:wp.array(dtype=wp.uint8), out:wp.array(dtype=int)):
    i=wp.tid()
    if test_mask(xs,i-1):
        out[i]=1
"#;
    let safe = translate(source, "choose").unwrap();
    assert_eq!(safe.arguments[0].layout, Layout::Optional);
    assert!(safe.rust.contains("#[independent(1)] v_xs"));
    let required = source.replace("out[i]=1", "out[i]=int(xs[i+1])");
    let other = translate(&required, "choose").unwrap();
    assert_ne!(other.arguments[0].layout, Layout::Optional);
}
