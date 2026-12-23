// SPDX-License-Identifier: AGPL-3.0-only
use warp_import::{audit_modes, translate};

#[test]
fn bracket_and_call_signatures_agree() {
    for (array, shape, index) in [
        ("array", "i", "i"),
        ("array1d", "i", "i"),
        ("array2d", "i,j", "i,j"),
        ("array3d", "i,j,k", "i,j,k"),
    ] {
        let source = format!(
            "@wp.kernel\ndef copy(x: wp.{array}[float], y: wp.{array}[float]):\n    {shape} = wp.tid()\n    y[{index}] = x[{index}]\n"
        );
        let a = translate(&source, "copy").unwrap();
        let b = translate(&source.replace("[float]", "(dtype=wp.float32)"), "copy").unwrap();
        assert_eq!(a.rust, b.rust);
        assert_eq!(a.arguments[0].rank, shape.split(',').count());
        assert_eq!(a.arguments[0].ty, "f32");
    }
}

#[test]
fn vector_aliases_use_default_fp32_storage() {
    for width in 2..=4 {
        let source = format!(
            "@wp.kernel\ndef copy(x: wp.array[wp.vec{width}], y: wp.array[wp.vec{width}]):\n    i = wp.tid()\n    y[i] = x[i]\n"
        );
        let a = translate(&source, "copy").unwrap();
        let b = translate(
            &source.replace(&format!("vec{width}"), &format!("vec{width}f")),
            "copy",
        )
        .unwrap();
        assert_eq!(a.rust, b.rust);
        assert_eq!(a.arguments[0].width, width);
        assert_eq!(a.arguments[0].ty, "f32");
    }
}

#[test]
fn reject_ambiguous_element_types() {
    let src = "@wp.kernel\ndef bad(x: wp.array[float, int]):\n    x[wp.tid()] = 0.0\n";
    assert!(translate(src, "bad").is_err());
}

#[test]
fn uint64_is_a_recognized_scalar_annotation() {
    let source = "@wp.kernel\ndef identity(x: wp.uint64, y: wp.uint64):\n    i = wp.tid()\n    y[i] = x[i]\n";
    let error = translate(source, "identity").unwrap_err();
    assert!(!error.contains("use explicit wp.float64"));
}

#[test]
fn guarded_host_reassignment_needs_specialization() {
    let source = "import math\nN_GRID = 16\nDX = 8.5 / (N_GRID - 1)\nDT = 0.95 * DX / math.sqrt(3.0)\nif __name__ == '__main__':\n    N_GRID = 32\n    DX = 8.5 / (N_GRID - 1)\n    DT = 0.95 * DX / math.sqrt(3.0)\n@wp.kernel\ndef scale(x: wp.array[float], y: wp.array[float]):\n    i = wp.tid()\n    y[i] = x[i] * (DT / DX)\n";
    assert!(translate(source, "scale").is_err());
}

#[test]
fn scalar_sine_and_exponential_translate() {
    let source = "@wp.kernel\ndef wave(x: wp.array[float], y: wp.array[float]):\n    i = wp.tid()\n    y[i] = wp.sin(x[i]) * wp.exp(-x[i])\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    assert!(report.findings[0].result.is_ok());
}

#[test]
fn checked_scalar_tile_reduction_uses_atomic_lane_contributions() {
    let source = "@wp.kernel\ndef reduce(x: wp.array[float], y: wp.array[float]):\n    i = wp.tid()\n    value = wp.tile_sum(wp.tile(x[i]))\n    wp.tile_atomic_add(y, value)\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    assert!(
        report.findings[0].result.as_ref().is_ok_and(|t| t.checked),
        "{:?}",
        report.findings[0].result
    );
}

#[test]
fn checked_lower_bound_handles_runtime_array_values() {
    let source = "@wp.kernel\ndef lookup(cdf: wp.array[float], samples: wp.array[float], out: wp.array[int]):\n    i = wp.tid()\n    out[i] = wp.lower_bound(cdf, samples[i])\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    assert!(
        report.findings[0]
            .result
            .as_ref()
            .is_ok_and(|translation| translation.checked),
        "{:?}",
        report.findings[0].result
    );
}

#[test]
fn checked_mesh_position_uses_the_cpu_spatial_abi() {
    let source = "@wp.kernel\ndef evaluate(mesh: wp.uint64, faces: wp.array[int], uv: wp.array[wp.vec2], out: wp.array[wp.vec3]):\n    i = wp.tid()\n    p = wp.mesh_eval_position(mesh, faces[i], uv[i][0], uv[i][1])\n    out[i] = p\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    let translation = report.findings[0].result.as_ref().unwrap();
    assert!(translation.checked);
    assert!(translation.rust.contains("checked::Program"));
}

#[test]
fn checked_hash_grid_point_ids_use_the_cpu_spatial_abi() {
    let source = "@wp.kernel\ndef reorder(grid: wp.uint64, out: wp.array[int]):\n    i = wp.tid()\n    out[i] = wp.hash_grid_point_id(grid, i)\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    assert!(report.findings[0].result.as_ref().unwrap().checked);
}

#[test]
fn checked_hash_grid_queries_advance_native_cursors() {
    let source = "@wp.kernel\ndef count_neighbors(grid: wp.uint64, points: wp.array[wp.vec3], out: wp.array[int]):\n    i = wp.tid()\n    query = wp.hash_grid_query(grid, points[i], 1.0)\n    count = 0\n    for j in query:\n        count += 1\n    out[i] = count\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    assert!(report.findings[0].result.as_ref().unwrap().checked);
}

#[test]
fn checked_static_tile_transpose_lowers_array_accesses() {
    let source = "@wp.kernel\ndef transpose(x: wp.array2d[wp.vec2f], y: wp.array2d[wp.vec2f]):\n    i, j = wp.tid()\n    tile = wp.tile_load(x, shape=(2, 2), offset=(i * 2, j * 2), storage=\"shared\")\n    transposed = wp.tile_transpose(tile)\n    wp.tile_store(y, transposed, offset=(j * 2, i * 2))\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    assert!(
        report.findings[0]
            .result
            .as_ref()
            .is_ok_and(|translation| translation.checked),
        "{:?}",
        report.findings[0].result
    );
}

#[test]
fn checked_static_vec2f_fft_lowers_a_butterfly_network() {
    let source = "@wp.kernel\ndef fft(x: wp.array2d[wp.vec2f], y: wp.array2d[wp.vec2f]):\n    i = wp.tid()\n    tile = wp.tile_load(x, shape=(1, 8), offset=(i, 0))\n    wp.tile_fft(tile)\n    wp.tile_store(y, tile, offset=(i, 0))\n";
    for shape in ["(1, 8)", "(3, 4)", "(2, 1)"] {
        let source = source.replace("(1, 8)", shape);
        let report = audit_modes(
            &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
            &source,
            None,
            None,
            Some("0"),
            Some("1"),
        )
        .unwrap();
        assert!(
            report.findings[0]
                .result
                .as_ref()
                .is_ok_and(|translation| translation.checked),
            "{:?}",
            report.findings[0].result
        );
    }
}

#[test]
fn transform_array_annotations_use_seven_scalar_components() {
    let source = "@wp.kernel\ndef copy(x: wp.array[wp.transform], y: wp.array[wp.transform]):\n    i = wp.tid()\n    y[i] = x[i]\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    let translation = report.findings[0].result.as_ref().unwrap();
    assert!(translation.checked);
    assert_eq!(translation.arguments[0].width, 7);
    assert_eq!(translation.arguments[0].ty, "f32");
}

#[test]
fn checked_transform_point_uses_quaternion_and_translation_components() {
    let source = "@wp.kernel\ndef apply(xforms: wp.array[wp.transform], points: wp.array[wp.vec3f], out: wp.array[wp.vec3f]):\n    i = wp.tid()\n    out[i] = wp.transform_point(xforms[i], points[i])\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    assert!(
        report.findings[0]
            .result
            .as_ref()
            .is_ok_and(|translation| translation.checked),
        "{:?}",
        report.findings[0].result
    );
}

#[test]
fn checked_normalize_handles_float_vectors() {
    let source = "@wp.kernel\ndef normalize_vectors(x: wp.array[wp.vec3f], y: wp.array[wp.vec3f]):\n    i = wp.tid()\n    y[i] = wp.normalize(x[i])\n";
    let report = audit_modes(
        &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/annotations.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )
    .unwrap();
    let translation = report.findings[0].result.as_ref().unwrap();
    assert!(translation.rust.contains("norm"));
}

#[test]
fn native_uint64_arrays_avoid_float_registers() {
    let source = "@wp.kernel\ndef mix(x: wp.array[wp.uint64], mask: wp.uint64, y: wp.array[wp.uint64]):\n    i = wp.tid()\n    y[i] = x[i] ^ mask\n";
    let result = translate(source, "mix").unwrap();
    assert!(!result.checked);
    for argument in &result.arguments {
        assert_eq!(argument.ty, "u64");
    }
    assert!(!result.rust.contains("as f64"));
}

#[test]
fn module_getattr_dtype_aliases_resolve_across_packages() {
    let base = std::env::temp_dir().join(format!("warp-getattr-dtype-{}", std::process::id()));
    let package = base.join("pkg");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(package.join("__init__.py"), "").unwrap();
    let config = r#"
import os
PRECISION_MODE = os.environ.get("WARP_IMPORT_TEST_GETATTR_MODE_UNSET", "fp64")
def __getattr__(name: str):
    if name == "BED_FLOAT":
        import warp as wp
        return wp.float64 if PRECISION_MODE in ("fp64", "mixed") else wp.float32
    if name == "STAGE_FLOAT":
        import warp as wp
        return wp.float64
    raise AttributeError(name)
"#;
    std::fs::write(package.join("config.py"), config).unwrap();
    let code = r#"
import pkg.config as cfg
from pkg.config import BED_FLOAT, STAGE_FLOAT as SF
from .config import BED_FLOAT as LOCAL_BED
@wp.kernel
def copy(a: wp.array2d(dtype=BED_FLOAT), b: wp.array2d(dtype=cfg.STAGE_FLOAT), c: wp.array2d(dtype=SF), d: wp.array2d(dtype=LOCAL_BED)):
    i, j = wp.tid()
    b[i, j] = wp.float64(a[i, j])
"#;
    let path = package.join("solver.py");
    std::fs::write(&path, code).unwrap();
    let roots = package.to_str();
    let report = warp_import::audit_path_with_roots(&path, code, Some("f64"), roots).unwrap();
    assert_eq!(report.findings.len(), 1);
    assert!(
        report.findings[0].result.is_ok(),
        "{:?}",
        report.findings[0].result
    );
    let resolved = report.findings[0].result.as_ref().unwrap();
    assert_eq!(resolved.arguments[0].ty, "f64");
    assert_eq!(resolved.arguments[1].ty, "f64");
    assert_eq!(resolved.arguments[2].ty, "f64");
    assert_eq!(resolved.arguments[3].ty, "f64");

    // Explicit FP32 precision selects the other branch of the same __getattr__.
    let fp32 = config.replace(
        "os.environ.get(\"WARP_IMPORT_TEST_GETATTR_MODE_UNSET\", \"fp64\")",
        "\"fp32\"",
    );
    std::fs::write(package.join("config.py"), fp32).unwrap();
    let fp32_report = warp_import::audit_path_with_roots(&path, code, Some("f32"), roots).unwrap();
    assert!(
        fp32_report.findings[0].result.is_ok(),
        "{:?}",
        fp32_report.findings[0].result
    );
    let fp32_resolved = fp32_report.findings[0].result.as_ref().unwrap();
    assert_eq!(fp32_resolved.arguments[0].ty, "f32");
    assert_eq!(fp32_resolved.arguments[1].ty, "f64");

    let unknown = r#"
MODE = "unknown"
def __getattr__(name):
    if name == "BED_FLOAT" and MODE == "fp64":
        import warp as wp
        return wp.float64
    raise AttributeError(name)
"#;
    std::fs::write(package.join("config.py"), unknown).unwrap();
    let failed = warp_import::audit_path_with_roots(&path, code, Some("f64"), roots).unwrap();
    assert!(failed.findings[0].result.is_err());
    std::fs::remove_dir_all(base).unwrap();
}
