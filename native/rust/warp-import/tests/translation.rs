// SPDX-License-Identifier: AGPL-3.0-only
use std::{fs, process::Command};
use warp_import::{audit, audit_with, translate};

const SOURCE: &str = r#"
# This file is parsed as data, never imported during conversion.
raise RuntimeError("host code must not run")
import warp as wp
_TILE = 8

@wp.kernel
def tiles(a: wp.array(dtype=wp.float64), count: int, out: wp.array(dtype=wp.float64)):
    block = wp.tid()
    start = block * _TILE
    end = wp.min(start + _TILE, count)
    total = wp.float64(0.0)
    for j in range(start, end):
        total += a[j]
    out[block] = total

@wp.kernel
def scatter(a: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32)):
    i = wp.tid()
    a[slots[i]+1] = i

@wp.kernel(enable_backward=False)
def adjust(buf: wp.array(dtype=wp.float64)):
    buf[wp.tid()] += wp.float64(1.0000000000009095)
"#;

#[test]
fn shared_range_input_needs_no_per_worker_extent_only_when_proven() {
    let code = r#"
@wp.kernel
def prefix(a: wp.array(dtype=wp.float64), count: int, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    total = wp.float64(0.)
    for j in range(count):
        total += a[j]
    out[i] = total
"#;
    let kernel = translate(code, "prefix").unwrap();
    assert!(kernel.rust.contains("#[range_input(v_count)]"));
    assert_eq!(
        kernel.arguments[0].layout,
        warp_import::Layout::Shaped { rank: 1 }
    );
    for mixed in [
        code.replace("wp.float64(0.)", "a[i]"),
        code.replace("wp.float64(0.)", "a[2]"),
        code.replace("range(count)", "range(i, count)"),
    ] {
        let kernel = translate(&mixed, "prefix").unwrap();
        assert!(kernel.rust.contains("#[span(v_count)]"), "{}", kernel.rust);
    }
}

#[test]
fn scan_is_independent_and_never_evaluates_host_code() {
    let report = audit(SOURCE).unwrap();
    assert_eq!(report.len(), 3);
    let tiled = report[0].result.as_ref().unwrap();
    assert!(tiled.rust.contains("#[span(v_count)]"));
    assert!(tiled.rust.contains("8i32"));
    assert!(report[1]
        .result
        .as_ref()
        .unwrap_err()
        .contains("scatter writes"));
    assert!(report[1].result.as_ref().unwrap_err().starts_with("line "));
    let adjusted = report[2].result.as_ref().unwrap();
    assert!(adjusted.rust.contains("1.0000000000009095f64"));
    assert!(!adjusted.rust.contains("RuntimeError"));
    assert!(translate(SOURCE, "missing").is_err());
    assert!(translate(&SOURCE.repeat(2), "adjust").is_err());
}

#[test]
fn repeated_discarded_tid_components_do_not_fail_tid_binding() {
    let source = "@wp.kernel\ndef copy(x: wp.array[float], y: wp.array[float]):\n    i, _, _ = wp.tid()\n    y[i] = x[i]\n";
    let error = translate(source, "copy").unwrap_err();
    assert!(
        error.contains("a write must cover every launch axis"),
        "{error}"
    );
}

#[test]
fn reject_types_races_mutable_controls_and_unsupported_atomics() {
    for body in [
        "a[i] = a[i + 1]",
        "a[i] = a[0] + wp.float64(1.0)",
        "wp.atomic_add(a, i, wp.float64(1.0))",
        "a[i] = arbitrary(a[i])",
        "a[i] = a[i] + 1",
        "a[i] = a[i] + wp.float32(1.0)",
    ] {
        let source = format!(
            "@wp.kernel\ndef f(a: wp.array(dtype=wp.float64)):\n    i = wp.tid()\n    {body}\n"
        );
        assert!(translate(&source, "f").is_err(), "{body}");
    }
}

#[test]
fn aliases_require_explicit_precision_and_constants_are_part_of_identity() {
    let alias = SOURCE.replace("wp.float64", "WP_FLOAT");
    assert!(translate(&alias, "tiles").is_err());
    let t = audit_with(&alias, Some("f64")).unwrap();
    assert!(t[0].result.is_ok());
    let a = translate(SOURCE, "tiles").unwrap();
    let b = translate(&SOURCE.replace("_TILE = 8", "_TILE = 4"), "tiles").unwrap();
    assert_ne!(a.rust, b.rust);
}

#[test]
fn project_conversion_emits_a_report_and_protects_previous_output() {
    let root = std::env::temp_dir().join(format!("conversion-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    fs::write(root.join("model.py"), SOURCE).unwrap();
    let output = root.join("generated");
    let tool = || Command::new(env!("CARGO_BIN_EXE_warp-import"));
    let strict = tool()
        .arg("audit")
        .arg(&root)
        .arg("--strict")
        .output()
        .unwrap();
    assert!(!strict.status.success());
    let run = || {
        tool()
            .arg("convert")
            .arg(&root)
            .arg(&output)
            .output()
            .unwrap()
    };
    assert!(run().status.success());
    let mapping = fs::read_to_string(output.join("conversion.tsv")).unwrap();
    assert_eq!(mapping.lines().count(), 4);
    assert!(mapping.contains("kernel_0001::adjust"));
    assert!(mapping.contains("unsupported"));
    assert!(!run().status.success());
    assert_eq!(fs::read_to_string(root.join("model.py")).unwrap(), SOURCE);
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn inventory_keeps_custom_nested_and_reexported_definitions() {
    let root = std::env::temp_dir().join(format!("warp-inventory-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let src = root.join("source.py");
    fs::write(
        &src,
        r#"from backend import wp
@wp.func
def local(x: int):
    return x + 1

@wp.kernel
def success(x: wp.array(dtype=wp.int32)):
    x[wp.tid()] = 42

@scheduled_kernel
def custom():
    local(1)

def factory():
    @wp.kernel
    def nested():
        pass
    return nested
"#,
    )
    .unwrap();
    let json = root.join("inventory.json");
    assert!(Command::new(env!("CARGO_BIN_EXE_warp-import"))
        .arg("inventory")
        .arg(src)
        .arg(&json)
        .status()
        .unwrap()
        .success());
    let report: serde_json::Value = serde_json::from_slice(&fs::read(json).unwrap()).unwrap();
    let counts = &report["summary"]["counts"];
    assert_eq!(counts["discovered"], 3);
    assert_eq!(counts["helper"], 1);
    assert_eq!(counts["translated"], 1);
    assert!(report["summary"]["compiled"].is_null());
    assert_eq!(report["definitions"][2]["calls"][0], "local");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn helpers_retain_array_hazards_and_reject_unknown_native_semantics() {
    let src = r#"
@wp.func
def shift(a:wp.array(dtype=wp.float64), j:int):
    a[j] = a[j+1]

@wp.kernel
def bad(values:wp.array(dtype=wp.float64)):
    i=wp.tid()
    shift(values,i)

@wp.func_native("return y * y;")
def mystery(y:wp.float64)->wp.float64:
    pass

@wp.kernel
def unknown(output:wp.array(dtype=wp.float64)):
    i=wp.tid()
    output[i]=mystery(output[i])
"#;
    assert!(translate(src, "bad")
        .unwrap_err()
        .contains("in-place neighbour"));
    assert!(translate(src, "unknown")
        .unwrap_err()
        .contains("portable forward intrinsic"));
    let valid = src.replace("return y * y;", "return y;");
    assert!(!translate(&valid, "unknown")
        .unwrap()
        .rust
        .contains("mystery"));
}

#[test]
fn reject_reduction_aliases() {
    let src = r#"
@wp.kernel
def shared(v:wp.array(dtype=wp.float64)):
    i=wp.tid()
    wp.atomic_min(v,2,v[2])
"#;
    assert!(translate(src, "shared").is_err());
    assert!(translate(&src.replace("v[2]", "v[i]"), "shared").is_err());
    assert!(translate(&src.replace("v[2]", "v[3]"), "shared").is_ok());
}

#[test]
fn vector_arithmetic_checks_width_element_and_indexing() {
    let src = r#"
@wp.kernel
def scaled(a:wp.array(dtype=wp.vec3d), b:wp.array(dtype=wp.vec3d)):
    i=wp.tid()
    a[i] += (b[i] - a[i]) * wp.float64(0.25)
"#;
    assert!(translate(src, "scaled").is_ok());
    let local = src.replace(
        "a[i] += (b[i] - a[i]) * wp.float64(0.25)",
        "x = b[i]\n    x *= x[0]\n    x /= wp.float64(2.)\n    a[i] = x",
    );
    let code = translate(&local, "scaled").unwrap().rust;
    assert_eq!(code.matches("let __gpu_scale=").count(), 2);
    assert_eq!(code.matches("*=__gpu_scale").count(), 3);
    assert_eq!(code.matches("/=__gpu_scale").count(), 3);
    assert!(translate(&local.replace("wp.float64", "wp.float32"), "scaled").is_err());
    for bad in [
        src.replace("b:wp.array(dtype=wp.vec3d)", "b:wp.array(dtype=wp.vec2d)"),
        src.replace("wp.float64", "wp.float32"),
        src.replace(" - a[i]", " - a[i+1]"),
        src.replace(" - a[i]", " * a[i]"),
    ] {
        assert!(translate(&bad, "scaled").is_err());
    }
}

#[test]
fn require_an_invariant_guard_for_same_slot_reductions() {
    let src = r#"
@wp.kernel
def count(ctrl:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if i > 0 and ctrl[2] >= wp.float64(0.):
        wp.atomic_add(ctrl,2,wp.float64(1.))
"#;
    assert!(translate(src, "count").is_ok());
    for invalid in [
        src.replace("1.)", "-1.)"),
        src.replace("and", "or"),
        src.replace(" >= ", " == "),
        src.replace("atomic_add", "atomic_sub"),
        format!("{src}    v=ctrl[2]\n"),
        format!("{src}    wp.atomic_add(ctrl,2,wp.float64(1.))\n"),
    ] {
        assert!(translate(&invalid, "count").is_err());
    }
}

#[test]
fn require_literal_bounds_for_all_histogram_outcomes() {
    let src = r#"
@wp.func
def classify(a:wp.float64, b:int):
    if b < 0:
        if a < wp.float64(0.):
            return wp.vec2d(a,wp.float64(2.))
    return wp.vec2d(a,wp.float64(0.))

@wp.kernel
def counts(x:wp.array(dtype=wp.float64),bins:wp.array(dtype=int)):
    i=wp.tid()
    tag=classify(b=i,a=x[i])
    wp.atomic_add(bins,1+int(tag[1]),1)
"#;
    let code = translate(src, "counts").unwrap().rust;
    assert!(code.contains("reduce_at(v_bins,3,"));
    for invalid in [
        src.replace("wp.float64(2.)", "a"),
        src.replace("wp.float64(2.)", "wp.float64(-1.)"),
        src.replace("b=i", "a=i"),
        src.replace("    wp.atomic_add", "    tag[1]=x[i]\n    wp.atomic_add"),
    ] {
        assert!(translate(&invalid, "counts").is_err());
    }
}

#[test]
fn branch_facts_expire_when_a_predicate_operand_changes() {
    let src = r#"
@wp.kernel
def read(y:wp.array(dtype=wp.float64)):
    i=wp.tid()
    a=i==0
    b=i==1
    if a!=b:
        value=wp.vec2d(y[i])
    if a!=b and i<2:
        y[i]=value[0]
"#;
    assert!(translate(src, "read").is_ok());
    assert!(translate(
        &src.replace("    if a!=b and", "    a=not a\n    if a!=b and"),
        "read"
    )
    .is_err());
    assert!(translate(&src.replace(" and ", " or "), "read").is_err());
}

#[test]
fn uniformly_disabled_histogram_needs_no_scratch_or_padding() {
    let src = r#"
@wp.func
def choose(i:int, tag:int, x:wp.array(dtype=wp.float64), ctrl:wp.array(dtype=wp.float64)):
    if tag < 4:
        x[i] = ctrl[0]
    else:
        wp.atomic_add(ctrl,6,x[i])

@wp.kernel
def update(x:wp.array(dtype=wp.float64), mode:int, ctrl:wp.array(dtype=wp.float64)):
    i=wp.tid()
    choose(i,mode,x,ctrl)
"#;
    let code = translate(src, "update").unwrap().rust;
    let branch = code
        .find("if v_mode<4i32 {return __without_reduction_update")
        .unwrap();
    assert!(branch < code.find(".scratch_empty").unwrap());
    let local = src.replace("choose(i,mode,x", "choose(i,i+mode,x");
    assert!(!translate(&local, "update")
        .unwrap()
        .rust
        .contains("__without_reduction"));
}

#[test]
fn lane_bounds_follow_only_unchanged_range_variables() {
    let source = r#"
@wp.func
def select_lane(vector:wp.vec3d,index:int):
    return vector[index+1]

@wp.kernel
def update(a:wp.array(dtype=wp.vec3d),y:wp.array(dtype=wp.vec2d)):
    i=wp.tid()
    v=wp.vec2d()
    for axis in range(2):
        v[axis]=select_lane(a[i],axis)
    y[i]=v
"#;
    assert!(translate(source, "update").is_ok());
    for invalid in [
        source.replace("index+1", "index+2"),
        source.replace("a[i],axis", "a[i],i"),
        source.replace("range(2)", "range(3)"),
        source.replace("        v[axis]", "        axis+=1\n        v[axis]"),
    ] {
        assert!(translate(&invalid, "update").is_err());
    }
}

#[test]
fn foreign_packages_require_explicit_roots_and_track_source_edits() {
    let root = std::env::temp_dir().join(format!("warp-roots-{}", std::process::id()));
    let client = root.join("client");
    let foreign = root.join("external");
    for package in [&client, &foreign] {
        fs::create_dir_all(package).unwrap();
        fs::write(package.join("__init__.py"), "").unwrap();
    }
    let code = r#"
from external import operators as op
@wp.kernel
def apply(a:wp.array(dtype=wp.float64)):
    i=wp.tid()
    a[i]=op.twice(a[i])
"#;
    let path = client.join("apply.py");
    fs::write(&path, code).unwrap();
    let other = foreign.join("operators.py");
    let helper = "raise RuntimeError()\n@wp.func\ndef twice(x:wp.float64):\n    return x+x\n";
    fs::write(&other, helper).unwrap();
    assert!(
        warp_import::audit_path(&path, code, None).unwrap().findings[0]
            .result
            .is_err()
    );
    let first = warp_import::audit_path_with_roots(&path, code, None, foreign.to_str()).unwrap();
    assert_eq!(first.dependencies.len(), 1);
    let a = &first.findings[0].result.as_ref().unwrap().rust;
    fs::write(&other, helper.replace("x+x", "x-x")).unwrap();
    let second = warp_import::audit_path_with_roots(&path, code, None, foreign.to_str()).unwrap();
    assert_ne!(a, &second.findings[0].result.as_ref().unwrap().rust);
    let repeated = std::env::join_paths([&foreign, &foreign]).unwrap();
    assert!(warp_import::audit_path_with_roots(&path, code, None, repeated.to_str()).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn segmented_writes_require_an_immutable_partition() {
    let code = r#"
@wp.kernel
def fill(offsets:wp.array(dtype=int),ids:wp.array(dtype=int),data:wp.array(dtype=int)):
    i=wp.tid()
    for j in range(offsets[i],offsets[i+1]):
        cell=ids[j]
        data[cell]=i
"#;
    assert!(translate(code, "fill")
        .unwrap()
        .rust
        .contains("#[segmented("));
    for bad in [
        code.replace("i+1", "i+2"),
        code.replace("ids[j]", "ids[i+j]"),
        code.replace("        data[cell]", "        cell+=1\n        data[cell]"),
        format!("{code}    offsets[i]=0\n"),
        format!("{code}    ids[i]=0\n"),
        format!("{code}    data[i]=0\n"),
    ] {
        assert!(translate(&bad, "fill").is_err());
    }
}

#[test]
fn a_split_grid_needs_both_immutable_coordinates_from_one_stride() {
    let source = r#"
@wp.kernel
def transpose_chunks(data:wp.array2d(dtype=int),stride:int,out:wp.array3d(dtype=int)):
    i=wp.tid()
    column,layer=i%stride,i//stride
    for slot in range(3):
        out[column,layer,slot]=data[i,slot]+data[column,slot]
"#;
    let result = translate(source, "transpose_chunks").unwrap();
    assert!(result.rust.contains("#[record_grid(1,"));
    assert!(result.rust.contains("#[record_input(1,"));
    for invalid in [
        source.replace("i//stride", "i//3"),
        source.replace("    for slot", "    layer=0\n    for slot"),
        source.replace(
            "    for slot",
            "    if i>1:\n        column+=1\n    for slot",
        ),
        source.replace("    for slot", "    layer,column=0,0\n    for slot"),
        source.replace("out[column,layer,slot]", "out[column,0,slot]"),
        format!("{source}        out[layer,column,slot]=0\n"),
    ] {
        assert!(
            translate(&invalid, "transpose_chunks").is_err(),
            "{invalid}"
        );
    }
}

#[test]
fn selector_sources_are_immutable_and_forwarded_with_their_bounds() {
    let code = r#"
@wp.func
def read(v:wp.vec3d,key:int):
    return v[key+1]
@wp.kernel
def pick(tags:wp.array(dtype=wp.uint8),values:wp.array(dtype=wp.vec3d),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    lane=int(tags[i])
    out[i]=read(values[i],lane)
"#;
    let translated = translate(code, "pick").unwrap();
    assert!(translated.rust.contains("#[lane_limit(2)]"));
    for mutation in [
        code.replace("    out[i]", "    lane+=1\n    out[i]"),
        code.replace("    out[i]", "    lane,other=4,lane\n    out[i]"),
        code.replace("    return v", "    key+=1\n    return v"),
        code.replace("tags[i]", "tags[i+1]"),
        format!("{code}    tags[i]=wp.uint8(1)\n"),
    ] {
        assert!(translate(&mutation, "pick").is_err(), "{mutation}");
    }
}

#[test]
fn transitive_helpers_share_their_declaring_struct_and_track_leaf_edits() {
    let root = std::env::temp_dir().join(format!("warp-nested-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("__init__.py"), "").unwrap();
    let leaf = root.join("leaf.py");
    let source = r#"
from . import entry
@wp.struct
class Grid:
    x:wp.array(dtype=int)
SHIFT=wp.constant(4)

@wp.func
def value(a:Grid,i:int):
    return a.x[i]+SHIFT
"#;
    fs::write(&leaf, source).unwrap();
    fs::write(
        root.join("intermediate.py"),
        r#"
from .leaf import Grid as G
from . import leaf as op
from . import host
@wp.func
def shifted(x:G,i:int):
    return op.value(x,i)
"#,
    )
    .unwrap();
    fs::write(root.join("host.py"), "raise RuntimeError()").unwrap();
    let file = root.join("entry.py");
    let code = r#"
from .leaf import Grid
from .intermediate import shifted
@wp.kernel
def run(a:Grid,y:wp.array(dtype=int)):
    i=wp.tid()
    y[i]=shifted(a,i)
"#;
    fs::write(&file, code).unwrap();
    let first = warp_import::audit_path(&file, code, None).unwrap();
    assert_eq!(first.dependencies.len(), 2);
    let before = &first.findings[0].result.as_ref().unwrap().rust;
    fs::write(&leaf, source.replace("constant(4)", "constant(7)")).unwrap();
    let after = warp_import::audit_path(&file, code, None).unwrap();
    assert_ne!(*before, after.findings[0].result.as_ref().unwrap().rust);
    // The module only re-exports this alias. Nothing in that module
    // references it directly, and unrelated host imports remain unused.
    fs::write(
        root.join("intermediate.py"),
        "from .leaf import value as renamed\nfrom . import host\n",
    )
    .unwrap();
    let forwarded = code
        .replace(
            "from .intermediate import shifted",
            "from . import intermediate as api",
        )
        .replace("shifted(a,i)", "api.renamed(a,i)");
    fs::write(&file, &forwarded).unwrap();
    let report = warp_import::audit_path(&file, &forwarded, None).unwrap();
    assert_eq!(report.dependencies.len(), 2);
    assert!(report.findings[0].result.is_ok());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn reject_cross_column_writes_and_reads() {
    let source = r#"
import warp as wp
@wp.kernel
def transposed(values:wp.array2d(dtype=wp.float64)):
    i=wp.tid()
    values[0,i]=values[i,0]
@wp.kernel
def shifted(values:wp.array2d(dtype=wp.float64)):
    i=wp.tid()
    values[0,i]=values[1,i+1]
@wp.kernel
def unguarded(values:wp.array2d(dtype=wp.float64),row:int):
    i=wp.tid()
    values[row,i]=wp.float64(1.)
"#;
    for name in ["transposed", "shifted"] {
        assert!(translate(source, name).is_err());
    }
    assert!(translate(source, "unguarded")
        .unwrap()
        .rust
        .contains("required_row(v_row)"));
}

#[test]
fn preserve_integer_proofs_when_mutating_float_parameters() {
    let source = r#"
import warp as wp
@wp.kernel
def bump(a:wp.array(dtype=wp.vec3d),bound:int):
    i=wp.tid()
    value=a[i]
    for k in range(1,3):
        value[k]+=wp.float64(1.)
    a[i]=value
"#;
    translate(source, "bump").unwrap();
    for invalid in ["-1,3", "1,4", "bound,3"] {
        assert!(translate(&source.replace("1,3", invalid), "bump").is_err());
    }
    let modified = source.replace("value=a[i]", "bound+=1\n    value=a[i]");
    assert!(translate(&modified, "bump").is_err());
}

#[test]
fn helper_defaults_use_literal_types_and_consume_all_actuals() {
    let template = r#"
import warp as wp
@wp.func
def offset(x:int,n:int=2,factor:int=-3):
    return (x+n)*factor
@wp.kernel
def evaluate(output:wp.array(dtype=int)):
    i=wp.tid()
    output[i]=offset(i,factor=5)
"#;
    let generated = translate(template, "evaluate").unwrap().rust;
    assert!(generated.contains("2i32") && generated.contains("5i32"));
    for invalid in [
        "offset(i,other=2)",
        "offset(i,x=3)",
        "offset(i,2,n=3)",
        "offset(i,factor=4.5)",
        "offset(n=1)",
    ] {
        assert!(
            translate(&template.replace("offset(i,factor=5)", invalid), "evaluate").is_err(),
            "{invalid}"
        );
    }
    let incomplete = template.replace("offset(i,factor=5)", "offset(n=54321)");
    let reason = translate(&incomplete, "evaluate").unwrap_err();
    assert!(reason.contains("missing required argument x"), "{reason}");
    assert!(!reason.contains("54321"));
    for expr in ["i", "read_default()", "2.0", "True"] {
        assert!(translate(
            &template.replace("n:int=2", &format!("n:int={expr}")),
            "evaluate"
        )
        .is_err());
    }
}

#[test]
fn backend_feature_is_independent_of_device_selection() {
    for adapter in [
        "arc",
        "vulkan:0",
        "vulkan:1",
        "vulkan:12",
        "vulkan",
        "vulkan-software",
    ] {
        assert_eq!(warp_import::build_backend(adapter).unwrap(), "vulkan");
    }
    for adapter in ["vulkan:", "vulkan:-1", "vulkan:0,cuda", "software"] {
        assert!(warp_import::build_backend(adapter).is_err());
    }
    for adapter in ["cpu", "cuda", "rocm"] {
        assert_eq!(warp_import::build_backend(adapter).unwrap(), adapter);
    }
}

#[test]
fn strict_reports_every_discovered_kernel() {
    let source = r#"
import warp as wp
from warp import kernel as decorate
@wp.kernel
def ok(x:wp.array(dtype=int)):
    x[wp.tid()]=42
def factory():
    @wp.kernel
    def ok(x:wp.array(dtype=int)):
        x[wp.tid()]=11
    return ok
class Holder:
    @decorate
    def inner(x:wp.array(dtype=int)):
        pass
@custom_kernel
def other():
    pass
@wp.kernel
async def unsupported():
    pass
"#;
    let found = audit(source).unwrap();
    assert_eq!(found.len(), 5);
    assert!(found[0].result.is_ok());
    assert_eq!(found[1].name, "factory.ok");
    assert_eq!(found[2].name, "Holder.inner");
    for item in &found[1..] {
        assert!(item.result.is_err());
    }
    let root = std::env::temp_dir().join(format!("coverage-strict-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let src = root.join("test.py");
    let out = root.join("generated");
    fs::write(&src, source).unwrap();
    for name in ["audit", "convert"] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_warp-import"));
        cmd.arg(name).arg(&src);
        if name == "convert" {
            cmd.arg(&out);
        }
        let result = cmd.arg("--strict").output().unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stdout).contains("Translated 1 of 5"));
    }
    assert_eq!(
        fs::read_to_string(out.join("conversion.tsv"))
            .unwrap()
            .lines()
            .count(),
        6
    );
    let report = root.join("report.json");
    assert!(Command::new(env!("CARGO_BIN_EXE_warp-import"))
        .arg("inventory")
        .arg(&src)
        .arg(&report)
        .status()
        .unwrap()
        .success());
    let data: serde_json::Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    assert_eq!(data["summary"]["counts"]["discovered"], 5);
    assert_eq!(data["summary"]["counts"]["translated"], 1);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn vector_return_paths_must_agree_on_width_and_type() {
    let source = r#"import warp as wp
import numpy as np
EPS=float(16*np.finfo(np.float64).eps)
@wp.func
def components(x:wp.vec2d,k:int)->tuple[wp.vec2d,wp.float64]:
    if k==0:
        return x,wp.float64(EPS)
    return -x,wp.float64(1.)
@wp.kernel
def apply(a:wp.array(dtype=wp.vec2d),result:wp.array(dtype=wp.float64)):
    i=wp.tid()
    v,c=components(a[i],i)
    result[i]=v[0]+c
"#;
    let t = translate(source, "apply").unwrap();
    assert!(t.rust.contains("3.552713678800501e-15f64"), "{}", t.rust);
    for invalid in [
        source.replace("return -x,", "return wp.vec3d(wp.float64(0.)),"),
        source.replace("return -x,", "return wp.vec2f(wp.float32(1.)),"),
        source.replace("return -x,", "return wp.float64(0.),"),
        source.replace("tuple[wp.vec2d", "tuple[wp.vec3d"),
        source.replace("EPS=float", "float=wp.float32\nEPS=float"),
        source.replace("np.finfo", "other.finfo"),
    ] {
        assert!(translate(&invalid, "apply").is_err(), "{invalid}");
    }
}

#[test]
fn return_only_discards_hazards_on_terminated_kernel_paths() {
    let source = r#"
@wp.kernel
def update(x:wp.array(ndim=1), y:wp.array(ndim=1), mask:wp.array(dtype=int)):
    i=wp.tid()
    if mask[i]==0:
        y[i]=type(x[0])(2.)
        return
    y[i]=x[i]
"#;
    let safe = translate(source, "update").unwrap();
    assert!(safe.aliases.is_empty());
    assert!(safe.arguments[1].writable);
    for change in [
        "",
        "if mask[i]<0:\n            return",
        "y[i]=x[i]\n        return",
    ] {
        let modified = source.replace("return", change);
        let unsafe_path = translate(&modified, "update").unwrap();
        assert!(unsafe_path.aliases.contains(&(0, 1, None)), "{change}");
    }
    let alternate = source.replace(
        "        return\n    y[i]=x[i]",
        "    else:\n        y[i]=x[i]",
    );
    assert!(translate(&alternate, "update").unwrap().aliases.is_empty());
    let join = format!("{alternate}    y[i]=x[i]\n");
    assert_eq!(translate(&join, "update").unwrap().aliases, [(0, 1, None)]);
}

#[test]
fn inventory_cannot_replace_source_or_prior_report() {
    let root = tempfile::tempdir().unwrap();
    let src = root.path().join("model.py");
    fs::write(&src, SOURCE).unwrap();
    let report = root.path().join("report.json");
    let run = |path: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_warp-import"))
            .arg("inventory")
            .arg(&src)
            .arg(path)
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(!run(&src));
    assert_eq!(fs::read_to_string(&src).unwrap(), SOURCE);
    assert!(run(&report));
    assert!(!run(&report));
    assert!(serde_json::from_slice::<serde_json::Value>(&fs::read(report).unwrap()).is_ok());
    #[cfg(unix)]
    {
        let link = root.path().join("link");
        let missing = root.path().join("missing");
        std::os::unix::fs::symlink(&missing, &link).unwrap();
        assert!(!run(&link));
        assert!(!missing.exists());
    }
}

#[test]
fn structural_constants_require_single_exact_integer_definitions() {
    let source = r#"
EDGE = 3
SIZE = EDGE * 7
MASK = (SIZE - 1) | 1
@wp.kernel
def scaled(out:wp.array(dtype=int)):
    out[wp.tid()] = MASK
"#;
    let t = translate(source, "scaled").unwrap();
    assert!(t.rust.contains("21i32"));
    for invalid in [
        "EDGE * 2147483647",
        "EDGE / 2",
        "unknown(EDGE)",
        "EDGE\nSIZE += 1",
        "EDGE\nif flag:\n    SIZE = 5",
    ] {
        assert!(
            translate(&source.replace("EDGE * 7", invalid), "scaled").is_err(),
            "{invalid}"
        );
    }
    assert!(translate(&source.replace("SIZE", "mutable_input"), "scaled").is_err());
}

#[test]
fn static_numerical_literals_reject_unresolved_or_shadowed_calls() {
    let source = r#"
import warp as wp
import numpy as numbers
_K=wp.constant(wp.float64(float(numbers.float32(1.)-numbers.float32(.495))))
_R=0.4

@wp.kernel
def apply(a:wp.array(dtype=wp.int32),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    out[i]=wp.float64(wp.sign(a[i]))*wp.float64(_R)+_K
"#;
    let rust = translate(source, "apply").unwrap().rust;
    assert!(rust.contains("0.4f64"));
    assert!(rust.contains("0.5049999952316284f64"));
    for change in [
        "other.float32(.495)",
        "numbers.unknown(.495)",
        ".495",
        "numbers.float32(1.e100)",
    ] {
        assert!(translate(&source.replace("numbers.float32(.495)", change), "apply").is_err());
    }
    for shadow in ["float = other", "numbers = other", "def float(x): return x"] {
        let value = source.replace("_K=wp", &format!("{shadow}\n_K=wp"));
        assert!(translate(&value, "apply").is_err());
    }
}

#[test]
fn unused_struct_parameters_retain_host_positions() {
    let code = r#"
import warp as wp
@wp.struct
class Params:
    a:wp.array(dtype=wp.float64)
@wp.kernel
def setup(p:Params, q:Params, out:Params):
    i=wp.tid()
    out.a[i]=wp.float64(1.0)
"#;
    let setup = translate(code, "setup").unwrap();
    assert_eq!(setup.arity, 3);
    assert_eq!(setup.arguments.len(), 1);
    assert_eq!(setup.arguments[0].position, 2);
    for invalid in ["p", "unknown(q)", "p.missing[i]"] {
        assert!(translate(&code.replace("wp.float64(1.0)", invalid), "setup").is_err());
    }
}

#[test]
fn cpu_reference_sums_disable_both_early_fusion_and_pairing() {
    use warp_import::{audit_with_sum_order, select, SumOrder};
    let source = r#"
@wp.kernel
def sums(x:wp.array(dtype=wp.float64),a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64)):
    i = wp.tid()
    wp.atomic_add(a,0,x[i])
    wp.atomic_add(b,0,x[i]*x[i])
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("sums.py");
    fs::write(&file, source).unwrap();
    let audit =
        audit_with_sum_order(&file, source, None, None, None, None, SumOrder::Input).unwrap();
    let input = select(audit.findings, "sums").unwrap();
    assert_eq!(input.rust.matches("sum_in_order_at").count(), 2);
    assert!(!input.rust.contains("n.div_ceil(32)"));
    assert!(!input.rust.contains("sum_pair("));
    let usual = translate(source, "sums").unwrap();
    assert!(usual.rust.contains("sum_pair("));
    assert!(usual.rust.contains("n.div_ceil(32)"));
}

#[test]
fn layered_scatter_requires_a_stable_partition_and_validated_gathers() {
    let code = r#"
@wp.kernel
def update(rows:wp.array(dtype=int), parent:wp.array(dtype=int), src:wp.array(dtype=wp.float64),
           out:wp.array(dtype=wp.float64), width:int, stride:int):
    i=wp.tid()
    layer=i//rows.shape[0]
    col=rows[i%rows.shape[0]]
    peer=parent[col]
    out[layer*width+col]+=src[layer*stride+peer]
"#;
    let kernel = translate(code, "update").unwrap();
    assert!(!kernel.checked && !kernel.ordered && kernel.rust.contains("mapped_layers"));
    for invalid in [
        code.replace("stride+peer", "stride+col"),
        code.replace("width+col", "width+peer"),
        code.replace("i%rows", "i%parent"),
        code.replace("    peer=", "    col=0\n    peer="),
        code.replace("    peer=", "    width=1\n    peer="),
        code.replace("    peer=", "    layer=0\n    peer="),
    ] {
        assert!(translate(&invalid, "update").is_err(), "{invalid}");
    }
}

#[test]
fn require_a_nonempty_loop_for_an_escaping_float() {
    let src = r#"
@wp.kernel
def march(x:wp.array[wp.vec3], out:wp.array[float], n:int):
    i = wp.tid()
    for j in range(2):
        d = wp.normalize(x[i]).x
    out[i] = d
"#;
    translate(src, "march").unwrap();
    for bound in ["0", "-1", "n"] {
        assert!(translate(
            &src.replace("range(2)", &format!("range({bound})")),
            "march"
        )
        .is_err());
    }
}

#[test]
fn guarded_union_grid_emits_per_axis_cover_bounds() {
    let guarded = r#"
@wp.kernel
def mix(qx: wp.array2d(dtype=wp.float64), qy: wp.array2d(dtype=wp.float64), bnd: wp.array2d(dtype=wp.int32)):
    j, i = wp.tid()
    if j < qx.shape[0]:
        qx[j, i] = wp.float64(bnd[j, i])
    if i < qy.shape[1]:
        qy[j, i] = wp.float64(i)
"#;
    let t = warp_import::translate(guarded, "mix").unwrap();
    assert_eq!(t.rust.matches("#[cover_bounds(").count(), 3, "{}", t.rust);

    let unguarded = guarded.replace("    if i < qy.shape[1]:\n        qy[j, i] = wp.float64(i)", "    qy[j, i] = wp.float64(i)");
    let t = warp_import::translate(&unguarded, "mix").unwrap();
    assert!(t.rust.contains("#[covers(2)] v_qy"), "{}", t.rust);
    assert!(t.rust.contains("cover_bounds(2,"), "{}", t.rust);
}

#[test]
fn fused_reduction_reads_a_prefix_of_a_larger_array() {
    let src = r#"import warp as wp
@wp.kernel
def score(a: wp.array(dtype=wp.float64), source: wp.array(dtype=wp.float64),
          maximum: wp.array(dtype=wp.float64), first: wp.array(dtype=wp.float64)):
    i = wp.tid()
    wp.atomic_max(maximum, 0, a[i])
    if i == 0:
        first[0] = source[0]
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("score.py");
    fs::write(&file, src).unwrap();
    let audit = warp_import::audit_modes(&file, src, None, None, Some("0"), Some("1")).unwrap();
    let t = audit.findings.into_iter().next().unwrap().result.unwrap();
    assert!(
        t.rust.contains("#[minimum(1)] #[independent(1)] v_source"),
        "{}",
        t.rust
    );
    assert!(t.rust.contains("__map_score"));
}

#[test]
fn portable_audit_preserves_disabled_reverse_and_rejects_ambiguous_names() {
    let src = r#"import warp as wp
@wp.kernel(enable_backward=False)
def twice(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = x[i] + x[i]
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("twice.py");
    fs::write(&file, src).unwrap();
    let audit = warp_import::derivative::module_audit(&file, src, None, None).unwrap();
    let t = audit.findings.into_iter().next().unwrap().result.unwrap();
    let plan = warp_import::derivative::module_forward(t).unwrap();
    assert_eq!(plan.arity, 2);
    assert!(warp_import::derivative::product(&file, src, "twice", None, None, &[]).is_err());
    let duplicate = src.repeat(2);
    fs::write(&file, &duplicate).unwrap();
    let audit = warp_import::derivative::module_audit(&file, &duplicate, None, None).unwrap();
    assert_eq!(audit.findings.len(), 2);
    assert!(audit.findings.into_iter().all(|f| f.result.is_err()));
}

#[test]
fn guarded_segment_does_not_validate_unused_offset_as_a_record() {
    let src = r#"import warp as wp
@wp.kernel
def widths(offsets: wp.array(dtype=wp.int32), points: wp.array(dtype=wp.vec3d),
           width: wp.array(dtype=wp.float64)):
    i = wp.tid()
    first = offsets[i]
    last = offsets[i + 1]
    result = wp.float64(0.0)
    if last - first > 1:
        result = points[last - 1][0] - points[first][0]
    width[i] = result
"#;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("segments.py");
    fs::write(&file, src).unwrap();
    let audit = warp_import::audit_modes(&file, src, None, None, Some("0"), Some("1")).unwrap();
    assert!(audit.findings.into_iter().next().unwrap().result.unwrap().checked);
}

#[test]
fn portable_reduction_requires_matching_lane_and_tile_stores() {
    let source = r#"import warp as wp
@wp.kernel
def reduce(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64), lanes: int):
    thread = wp.tid()
    group = thread // lanes
    total = x[thread]
    if lanes == 1:
        y[group] = total
    else:
        wp.tile_store(y, wp.tile_sum(wp.tile(total)), offset=group)
"#;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reductions.py");
    let plan = |text: &str| {
        fs::write(&path, text).unwrap();
        let audit = warp_import::derivative::module_audit(&path, text, None, None).unwrap();
        let t = audit.findings.into_iter().next().unwrap().result.unwrap();
        warp_import::derivative::module_forward(t).unwrap().product.launch
    };
    let valid = plan(source);
    assert!(valid.paired);
    assert_eq!(valid.width, Some(2));
    assert!(valid.scalar_tiles.is_empty());

    for mismatch in [
        source.replace("y[group] = total", "y[group] = -total"),
        source.replace("y[group] = total", "y[thread] = total"),
        source.replace("thread // lanes", "thread // 2"),
    ] {
        let guarded = plan(&mismatch);
        assert!(!guarded.paired);
        assert_eq!(guarded.scalar_tiles, [(2, 1)]);
    }
}
