// SPDX-License-Identifier: AGPL-3.0-only
//! Parse NVIDIA Warp source as data. This crate never evaluates a Python
//! statement, imports a module or copies free-form source into generated code.
#![forbid(unsafe_code)]
use rustpython_parser::{
    ast::{self, Constant, Expr, Ranged, Stmt},
    Parse,
};
use std::collections::{HashMap, HashSet};
mod adapters;
pub mod derivative;
mod alias_order;
mod bands;
mod bins;
mod checked;
mod column_grid;
mod compaction;
pub mod discovery;
mod expression;
mod finite;
mod flow;
mod fold;
mod gathers;
mod grid;
mod guards;
mod imports;
mod interval;
mod intrinsics;
mod layer_map;
pub mod link;
mod loop_extents;
mod module_attr;
use imports::{qualified, Imports};
pub use imports::{Audit, Dependency, RecordOverload, Resolution};
mod ordered;
mod orientation;
mod partition;
mod ranges;
mod reduction;
#[path = "../revision.rs"]
pub mod revision;
mod scatter;
mod segments;
mod serial;
pub const ENGINE_REVISION: &str = env!("WARP_ENGINE_REVISION");
mod registrations;
mod rows;
mod spans;
mod sweeps;
mod symbols;
mod tiles;
mod values;
pub use execution_ir::MAX_RECORD_WIDTH;
use symbols::{Aliases, Symbols};
pub use values::vector;

pub type Result<T> = std::result::Result<T, String>;

/// Pick a compilation target without changing the runtime device selector.
pub fn build_backend(device: &str) -> Result<&'static str> {
    match device {
        "cpu" => Ok("cpu"),
        "cuda" | "cuda:0" => Ok("cuda"),
        "rocm" => Ok("rocm"),
        "arc" | "vulkan" | "vulkan-software" => Ok("vulkan"),
        other => {
            if let Some(index) = other.strip_prefix("vulkan:") {
                if index.parse::<usize>().is_ok() && index.as_bytes().iter().all(u8::is_ascii_digit)
                {
                    return Ok("vulkan");
                }
            }
            Err(format!("invalid device selector {other}"))
        }
    }
}
type Ty = &'static str;

/// Portable change detector for reports. The dispatch registry still compares
/// the full binding identity, never just this non-cryptographic checksum.
pub fn translation_id(code: &str) -> String {
    let mut stamp = 0xcbf29ce484222325u64;
    for b in code.bytes() {
        stamp ^= u64::from(b);
        stamp = stamp.wrapping_mul(0x100000001b3);
    }
    format!("fnv1a64-{stamp:016x}")
}

/// Typed binding policy shared by the standalone Rust and Python backends.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum Layout {
    Direct,
    Shaped {
        rank: usize,
    },
    /// A two-dimensional table used only with nonnegative row selectors.
    GuardedColumns {
        selectors: Vec<String>,
    },
    Optional,
    Packed {
        rows: String,
        unique: bool,
    },
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Argument {
    /// Zero denotes a scalar. Array rank excludes vector components.
    pub rank: usize,
    pub width: usize,
    pub position: usize,
    /// A dotted by-value field path, or `[Class].member` for a
    /// read-only column of a one-dimensional numerical record array.
    pub field: Option<String>,
    /// Zero-based lane and number of lanes of a by-value vector.
    pub component: Option<(usize, usize)>,
    pub name: String,
    pub layout: Layout,
    pub ty: Ty,
    pub array: bool,
    pub uniform: bool,
    pub writable: bool,
}

impl Argument {
    pub fn record_column(&self) -> Option<(&str, &str)> {
        self.field.as_deref()?.strip_prefix('[')?.split_once("].")
    }
    fn parameter(&self) -> String {
        let ty = if self.array {
            let access = if self.writable { "mut " } else { "" };
            format!("&{access}gpu_execution::Buffer<{}>", self.ty)
        } else {
            self.ty.into()
        };
        format!(",v_{}:{ty}", self.name)
    }
}
fn wrapper_args(args: &[Argument]) -> (String, String) {
    let mut parameters = String::new();
    let mut inputs = String::new();
    for a in args {
        parameters.push_str(&a.parameter());
        inputs.push_str(&format!(",v_{}", a.name));
    }
    (parameters, inputs)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Translation {
    /// Static factory specializations following the first compiled case.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub factory: Option<(String, i32, Vec<(i32, Translation)>)>,
    /// Singleton record handle, optional source argument, and record class.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transfer: Option<(usize, Option<usize>, String)>,
    pub parameters: Vec<String>,
    pub single: bool,
    /// Logical invocations execute in increasing order to preserve atomic results.
    pub ordered: bool,
    /// Parallel execution with dynamic bounds and ownership checks.
    pub checked: bool,
    /// The host has generated arithmetic blocks for this program. They
    /// may still enter the checked evaluator for an instruction or resume.
    pub checked_cpu_blocks: bool,
    /// Read-after-write hazards and any safe in-place specializations.
    pub aliases: Vec<(usize, usize, Option<String>)>,
    /// One direct dispatch with all array extents checked at binding time.
    pub indirect: bool,
    pub requires_empty: Option<String>,
    /// Both entry points share a single discovery and one source identity.
    pub float32: Option<Box<Translation>>,
    /// Argument position, selected dtype and compiled implementation.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub dtype_variants: Vec<(usize, Ty, Translation)>,
    #[serde(skip)]
    pub(crate) primal: Option<derivative::Primal>,
    pub generic: Option<usize>,
    pub arity: usize,
    pub tile_width: Option<usize>,
    /// Inclusive lower bound for an immutable width with upper bound one.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub scalar_tiles: std::collections::BTreeMap<String, i32>,
    pub partial_tile: bool,
    pub fixed_tile: Option<usize>,
    pub name: String,
    pub rank: usize,
    pub arguments: Vec<Argument>,
    pub rust: String,
}

impl Translation {
    /// Exact key for bridge registration and lookup. Flattened records can
    /// produce identical Rust despite reading different fields. Serialize
    /// the entire translation, including argument paths, launch constraints
    /// and alternate specializations. Keep this structure free of unordered
    /// maps so separate builds produce the same key.
    pub fn binding_key(&self) -> String {
        serde_json::to_string(self).expect("translation contains only JSON-compatible values")
    }

    /// Report the same identity used by the compiled registry.
    pub fn translation_id(&self) -> String {
        translation_id(&self.binding_key())
    }

    /// Precision of the typed bindings. Accumulators internal to a
    /// particular algorithm may be wider than its storage type.
    pub fn precision(&self) -> &'static str {
        let mut f32 = false;
        let mut f64 = false;
        for a in &self.arguments {
            f32 |= a.ty == "f32";
            f64 |= a.ty == "f64";
        }
        match (f32, f64) {
            (true, true) => "mixed",
            (true, false) => "fp32",
            (false, true) => "fp64",
            (false, false) => "integer",
        }
    }
}
#[derive(Debug)]
pub struct Finding {
    pub kind: &'static str,
    pub name: String,
    pub line: usize,
    pub result: Result<Translation>,
}

/// Index Python byte offsets once per file for fast diagnostics.
#[derive(Default)]
pub struct SourceLines(Vec<usize>);
impl SourceLines {
    pub fn new(source: &str) -> Self {
        let mut starts = vec![0];
        for (offset, _) in source.match_indices('\n') {
            starts.push(offset + 1);
        }
        Self(starts)
    }
    pub fn line(&self, node: &impl Ranged) -> usize {
        match self.0.binary_search(&node.start().to_usize()) {
            Ok(n) => n + 1,
            Err(n) => n,
        }
    }
}

fn ident(e: &Expr) -> Option<&str> {
    if let Expr::Name(n) = e {
        Some(n.id.as_str())
    } else {
        None
    }
}

fn warp(e: &Expr) -> Option<&str> {
    if let Expr::Attribute(a) = e {
        if matches!(ident(&a.value), Some("wp" | "warp")) {
            return Some(a.attr.as_str());
        }
    }
    None
}

fn decorator(expr: &Expr) -> bool {
    let name = if let Expr::Call(c) = expr {
        c.func.as_ref()
    } else {
        expr
    };
    warp(name) == Some("kernel")
}

/// Visit all discovered kernel definitions independently, so an unsupported
/// kernel does not hide other translation results.
pub fn audit(source: &str) -> Result<Vec<Finding>> {
    audit_with(source, None)
}

/// Explicit specialization for a project-wide WP_FLOAT alias.
pub fn audit_with(source: &str, wp_float: Option<&str>) -> Result<Vec<Finding>> {
    audit_with_globals(source, wp_float, &HashMap::new())
}

/// Host constants are restricted to integer values. The resulting code
/// must match the compiled definition before it can be launched.
pub fn audit_with_globals(
    source: &str,
    wp_float: Option<&str>,
    globals: &HashMap<String, i32>,
) -> Result<Vec<Finding>> {
    Ok(audit_module(None, source, wp_float, globals, None, Modes::default())?.findings)
}

pub fn audit_path(path: &std::path::Path, source: &str, wp_float: Option<&str>) -> Result<Audit> {
    audit_path_with_roots(path, source, wp_float, None)
}
/// Extra roots are explicit absolute Python package directories, joined
/// with the platform path separator. Python import hooks are never run.
pub fn audit_path_with_roots(
    path: &std::path::Path,
    source: &str,
    wp_float: Option<&str>,
    roots: Option<&str>,
) -> Result<Audit> {
    audit_configured(path, source, wp_float, roots, None)
}
pub fn audit_configured(
    path: &std::path::Path,
    source: &str,
    wp_float: Option<&str>,
    roots: Option<&str>,
    ordered: Option<&str>,
) -> Result<Audit> {
    audit_modes(path, source, wp_float, roots, ordered, None)
}
#[derive(Clone, Copy, Default)]
struct Modes<'a> {
    only: Option<&'a HashSet<String>>,
    differentiated: Option<&'a str>,
    forward_only: bool,
    sums: SumOrder,
    ordered: bool,
    checked: bool,
}
/// Reduction order for statically mapped floating-point sums.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SumOrder {
    #[default]
    Tree,
    /// CPU reference using materialized contributions in logical index order.
    Input,
}

pub fn audit_modes(
    path: &std::path::Path,
    source: &str,
    wp_float: Option<&str>,
    roots: Option<&str>,
    ordered: Option<&str>,
    checked: Option<&str>,
) -> Result<Audit> {
    audit_with_sum_order(
        path,
        source,
        wp_float,
        roots,
        ordered,
        checked,
        SumOrder::Tree,
    )
}

pub fn audit_with_sum_order(
    path: &std::path::Path,
    source: &str,
    wp_float: Option<&str>,
    roots: Option<&str>,
    ordered: Option<&str>,
    checked: Option<&str>,
    sums: SumOrder,
) -> Result<Audit> {
    audit_selected(path, source, wp_float, roots, ordered, checked, sums, None)
}

/// Keep helper resolution and discovery complete when a build selects a
/// subset. Skip lowering top-level entry points outside the requested set.
pub fn audit_selected(
    path: &std::path::Path,
    source: &str,
    wp_float: Option<&str>,
    roots: Option<&str>,
    ordered: Option<&str>,
    checked: Option<&str>,
    sums: SumOrder,
    only: Option<&HashSet<String>>,
) -> Result<Audit> {
    let checked = match checked {
        None | Some("0") => false,
        Some("1") => true,
        _ => return Err("WARP_CHECKED must be 0 or 1".into()),
    };
    let enabled = match ordered {
        None | Some("0") => false,
        Some("1") => true,
        _ => return Err("WARP_ORDERED must be 0 or 1".into()),
    };
    audit_module(
        Some(path),
        source,
        wp_float,
        &HashMap::new(),
        roots,
        Modes {
            only,
            sums,
            ordered: enabled,
            differentiated: None,
            forward_only: false,
            checked,
        },
    )
}
// RustPython 0.4 predates Python 3.14. Normalize only bare exception
// name lists in host files the parser rejected. Never rewrite kernel input.
pub fn exception_names(source: &str) -> Option<String> {
    for line in source.lines() {
        if line.trim_start().starts_with('@') {
            return None;
        }
    }
    let mut output = String::new();
    let mut changed = false;
    for line in source.split_inclusive('\n') {
        let body = line.trim();
        if let Some(rest) = body.strip_prefix("except ") {
            if let Some(names) = rest.strip_suffix(':') {
                let mut simple = names.contains(',');
                for name in names.split(',') {
                    if syn::parse_str::<syn::Ident>(name.trim()).is_err() {
                        simple = false;
                    }
                }
                if simple {
                    output.push_str(&line.replacen(body, &format!("except ({names}):"), 1));
                    changed = true;
                    continue;
                }
            }
        }
        output.push_str(line);
    }
    changed.then_some(output)
}

fn parse_module(source: &str, wp_float: Option<&str>) -> Result<(Option<Ty>, ast::Suite)> {
    let alias = match wp_float {
        Some("f32") => Some("f32"),
        Some("f64") => Some("f64"),
        None => None,
        _ => return Err("WARP_FLOAT must be f32 or f64".into()),
    };
    let ast = ast::Suite::parse(source, "<warp>").or_else(|original| {
        // Keep the original diagnostics if the narrowly scoped retry fails.
        exception_names(source)
            .and_then(|text| ast::Suite::parse(&text, "<warp>").ok())
            .ok_or(original)
    }).map_err(|err| {
        format!(
            "line {}: {}",
            source[..err.offset.to_usize().min(source.len())]
                .lines()
                .count()
                .max(1),
            err.error
        )
    })?;
    Ok((alias, ast))
}

/// Module-scoped numeric specializations for ahead-of-time compilation.
/// Decimal strings avoid losing binary64 round-trip precision in JSON.
#[derive(Clone, Copy, Debug)]
pub enum ScalarBinding {
    Int(i32),
    Float(f64),
}

pub fn scalar_bindings(path: &std::path::Path) -> Result<HashMap<String, ScalarBinding>> {
    let Some(raw) = std::env::var_os("WARP_GLOBALS") else {
        return Ok(HashMap::new());
    };
    scalar_bindings_cached(path, &raw)
}

fn scalar_bindings_cached(path: &std::path::Path, raw: &std::ffi::OsStr) -> Result<HashMap<String, ScalarBinding>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<
            HashMap<(std::path::PathBuf, std::ffi::OsString), HashMap<String, ScalarBinding>>,
        >,
    > = std::sync::OnceLock::new();
    let key = (path.to_path_buf(), raw.to_os_string());
    let cache = CACHE.get_or_init(Default::default);
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
    }
    let result = scalar_bindings_uncached(path, raw)?;
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 256 {
            guard.clear();
        }
        guard.insert(key, result.clone());
    }
    Ok(result)
}

fn scalar_bindings_uncached(path: &std::path::Path, raw: &std::ffi::OsStr) -> Result<HashMap<String, ScalarBinding>> {
    let mut modules: HashMap<String, HashMap<String, String>> =
        serde_json::from_str(raw.to_str().ok_or("invalid WARP_GLOBALS encoding")?)
            .map_err(|e| format!("invalid WARP_GLOBALS: {e}"))?;
    let file = path.canonicalize().map_err(|e| e.to_string())?;
    let mut result = HashMap::new();
    for (name, value) in modules.remove(file.to_str().ok_or("invalid module path")?).unwrap_or_default() {
        let scalar = if let Ok(k) = value.parse::<i32>() {
            ScalarBinding::Int(k)
        } else if value.contains(['.', 'e', 'E']) {
            let x = value.parse::<f64>().map_err(|_| format!("invalid value for {name}"))?;
            if !x.is_finite() {
                return Err(format!("non-finite value for {name}"));
            }
            ScalarBinding::Float(x)
        } else {
            return Err(format!("expected i32 or floating point value for {name}"));
        };
        result.insert(name, scalar);
    }
    Ok(result)
}

fn audit_module(
    path: Option<&std::path::Path>,
    source: &str,
    wp_float: Option<&str>,
    globals: &HashMap<String, i32>,
    roots: Option<&str>,
    modes: Modes<'_>,
) -> Result<Audit> {
    let (alias, ast) = parse_module(source, wp_float)?;
    let mut constants = globals.clone();
    let mut imports = match path {
        Some(p) => Imports::read(p, &ast, roots)?,
        None => Imports::default(),
    };
    let bindings = path.map(scalar_bindings).transpose()?.unwrap_or_default();
    let mut symbols = Symbols::collect(&ast, alias, &mut constants, &bindings);
    symbols.origin = path.map(std::path::Path::to_path_buf);
    imports.attach(&mut symbols, alias, &mut constants);
    let mut overloads = vec![];
    let lines = SourceLines::new(source);
    let mut findings = Vec::new();
    for s in &ast {
        let Stmt::FunctionDef(f) = s else {
            continue;
        };
        if modes.differentiated.is_some_and(|key| key != f.name.as_str()) {
            continue;
        }
        let custom = match f.decorator_list.as_slice() {
            [dec] => match qualified(dec) {
                Some(name) => symbols.registrations.get(&name),
                None => None,
            },
            _ => None,
        };
        if !f.decorator_list.iter().any(decorator) && custom.is_none() {
            continue;
        }
        let start = lines.line(f);
        let mut c = Compiler {
            symbols: Some(&symbols),
            lines: Some(&lines),
            alias,
            constants: constants.clone(),
            line: start,
            sums: modes.sums,
            allow_ordered: modes.ordered,
            allow_checked: modes.checked,
            portable: modes.forward_only,
            ..Default::default()
        };
        let translated = if modes
            .only
            .is_some_and(|names| !names.contains(f.name.as_str()))
        {
            Err("kernel not selected for this build".into())
        } else if modes.differentiated.is_some() {
            if f.decorator_list.iter().any(|d| matches!(d, Expr::Call(call)
                if call.keywords.iter().any(|kw| kw.arg.as_ref().is_some_and(|s| s.as_str()=="enable_backward")
                    && matches!(kw.value, Expr::Constant(ref v) if v.value == Constant::Bool(false))))) {
                Err("backward disabled for this kernel".into())
            } else {
                c.checked = true;
                c.differentiated = true;
                c.precisions(f)
            }
        } else if let Some(registration) = custom {
            let owner = registration
                .scope
                .as_ref()
                .map_or(&symbols, |scope| &scope.0);
            for (parameter, class) in registration.alternatives() {
                let Some((decl, decl_scope)) = owner.structure(class.id.as_str()) else {
                    continue;
                };
                let mut typed = f.clone();
                let Some(arg) = typed
                    .args
                    .args
                    .iter_mut()
                    .find(|a| a.def.arg.as_str() == parameter)
                else {
                    continue;
                };
                if arg.def.annotation.as_deref().and_then(ident) != Some("Any") {
                    continue;
                }
                // Resolve the type in the decorator's defining scope, including
                // re-exports. The caller need not import the record itself.
                let mut local = symbols.clone();
                let mut annotation = class.clone();
                if let Some(scope) = &registration.scope {
                    let private = format!("__gpu_record_{}", class.id);
                    if symbols.structure(&private).is_some() {
                        continue;
                    }
                    let (target, original) = match owner.imported.get(class.id.as_str()) {
                        Some((idx, key)) => (owner.dependencies[*idx].clone(), key.clone()),
                        None => (scope.clone(), class.id.to_string()),
                    };
                    local
                        .imported
                        .insert(private.clone(), (local.dependencies.len(), original));
                    local.dependencies.push(target);
                    annotation.id = private.into();
                }
                arg.def.annotation = Some(Box::new(Expr::Name(annotation)));
                let mut alt = Compiler {
                    symbols: Some(&local),
                    lines: Some(&lines),
                    alias,
                    constants: constants.clone(),
                    line: start,
                    sums: modes.sums,
                    allow_ordered: modes.ordered,
                    allow_checked: modes.checked,
                    portable: modes.forward_only,
                    ..Default::default()
                };
                let result = match alt.specialize(&typed) {
                    Ok(t) => Ok(t),
                    Err(e) => Err(format!("line {}: {e}", alt.line)),
                };
                overloads.push(RecordOverload {
                    parameter: parameter.into(),
                    class: decl.name.to_string(),
                    origin: decl_scope.origin.clone().unwrap_or_default(),
                    finding: Finding {
                        kind: "record_overload",
                        name: f.name.to_string(),
                        line: start,
                        result,
                    },
                });
            }
            match registration.typed(f) {
                Ok(typed) => c.specialize(&typed),
                Err(err) => Err(err),
            }
        } else if let Some((typed, transfer)) = modes
            .checked
            .then(|| adapters::singleton(f, &symbols))
            .flatten()
        {
            c.specialize(&typed).map(|mut t| {
                t.transfer = Some(transfer);
                t
            })
        } else {
            c.specialize(f)
        };
        let result = match translated {
            Ok(t) => Ok(t),
            Err(e) => Err(format!("line {}: {e}", c.line)),
        };
        findings.push(Finding {
            kind: if custom.is_some() {
                "custom_kernel"
            } else {
                "kernel"
            },
            name: f.name.to_string(),
            line: start,
            result,
        });
    }
    let mut dependencies = Vec::new();
    let mut resolution = Resolution::default();
    if modes.checked {
        adapters::factories(
            &ast,
            &symbols,
            &lines,
            alias,
            &constants,
            modes.forward_only,
            &mut findings,
        );
        for (outer, f, scope) in discovery::local_kernels(&ast) {
            let start = lines.line(f);
            if findings.iter().any(|item| item.line == start) {
                continue;
            }
            let mut integers = globals.clone();
            let mut local = Symbols::collect(&scope, alias, &mut integers, &bindings);
            local.origin = symbols.origin.clone();
            let mut linked = match path {
                Some(p) => Imports::read(p, &scope, roots)?,
                None => Imports::default(),
            };
            linked.attach(&mut local, alias, &mut integers);
            let mut compiler = Compiler {
                symbols: Some(&local),
                lines: Some(&lines),
                alias,
                constants: integers,
                line: start,
                sums: modes.sums,
                allow_ordered: modes.ordered,
                allow_checked: modes.checked,
                portable: modes.forward_only,
                ..Default::default()
            };
            let result = compiler.specialize(f).map_err(|e| format!("line {}: {e}", compiler.line));
            findings.push(Finding {
                name: format!("{}.{}", outer.name, f.name),
                line: start,
                kind: "kernel",
                result,
            });
            resolution.extend(linked.resolution);
            discovery::add_dependencies(&mut dependencies, linked.dependencies);
        }
    }
    discovery::complete(&ast, &lines, &symbols, &mut findings);
    resolution.extend(imports.resolution);
    discovery::add_dependencies(&mut dependencies, imports.dependencies);
    Ok(Audit {
        findings,
        overloads,
        dependencies,
        resolution,
    })
}

pub fn translate(source: &str, name: &str) -> Result<Translation> {
    select(audit(source)?, name)
}

pub fn select(findings: Vec<Finding>, name: &str) -> Result<Translation> {
    let mut matches = findings.into_iter().filter(|v| v.name == name);
    let result = matches
        .next()
        .ok_or_else(|| format!("no module-level @wp.kernel named {name}"))?;
    if matches.next().is_some() {
        return Err(format!("ambiguous kernel name {name}"));
    }
    result.result
}

fn dtype(expr: &Expr, alias: Option<Ty>, aliases: &Aliases) -> Result<Ty> {
    if let Some(name) = qualified(expr) {
        if let Some(&(ty, 0)) = aliases.get(&name) {
            return Ok(ty);
        }
    }
    if ident(expr) == Some("WP_FLOAT") {
        return alias.ok_or_else(|| "specify WARP_FLOAT=f64 or f32 to resolve WP_FLOAT".into());
    }
    match (warp(expr), ident(expr)) {
        (Some("vec2d"), _) => Ok("vec2d"),
        (Some("vec3d"), _) => Ok("vec3d"),
        (Some("vec4d"), _) => Ok("vec4d"),
        (Some("vec2" | "vec2f"), _) => Ok("vec2f"),
        (Some("vec3" | "vec3f"), _) => Ok("vec3f"),
        (Some("vec4" | "vec4f" | "quat" | "quatf"), _) => Ok("vec4f"),
        (Some("transform"), _) => Ok("transform"),
        (Some("transformd"), _) => Ok("transformd"),
        (Some("vec2s"), _) => Ok("vec2s"),
        (Some("vec3s"), _) => Ok("vec3s"),
        (Some("vec4s"), _) => Ok("vec4s"),
        (Some("vec2i"), _) => Ok("vec2i"),
        (Some("vec3i"), _) => Ok("vec3i"),
        (Some("vec4i"), _) => Ok("vec4i"),
        (Some("float64"), _) => Ok("f64"),
        (Some("float32"), _) | (_, Some("float")) => Ok("f32"),
        (Some("int32"), _) | (_, Some("int")) => Ok("i32"),
        (Some("int64"), _) => Ok("i64"),
        (Some("bool"), _) | (_, Some("bool")) => Ok("bool"),
        (Some("uint32"), _) => Ok("u32"),
        (Some("uint64"), _) => Ok("u64"),
        (Some("int16"),_)=>Ok("i16"),
        (Some("uint16"),_)=>Ok("u16"),
        (Some("uint8"), _) => Ok("u8"),
        _ => Err("use explicit wp.float64, wp.float32, wp.int32, wp.int64, wp.uint64, wp.uint8, wp.uint16, wp.int16 or wp.uint32".into()),
    }
}

fn array_element(expr: &Expr, alias: Option<Ty>, aliases: &Aliases) -> Result<Ty> {
    if matches!(qualified(expr).as_deref(), Some("Any" | "typing.Any")) {
        return Ok("generic");
    }
    dtype(expr, alias, aliases)
}

fn parameter(expr: &Expr, alias: Option<Ty>, aliases: &Aliases) -> Result<(Ty, usize)> {
    if let Some(name) = qualified(expr) {
        if let Some(&item) = aliases.get(&name) {
            return Ok(item);
        }
    }
    let Some((element, rank)) = array_annotation(expr)? else {
        return Ok((dtype(expr, alias, aliases)?, 0));
    };
    let ty = match element {
        Some(e) => array_element(e, alias, aliases)?,
        None => "generic",
    };
    Ok((ty, rank))
}

// Parse the annotation once for built-in and user-defined element types.
// Duplicate and unsupported keywords must fail in both paths.
fn array_annotation(expr: &Expr) -> Result<Option<(Option<&Expr>, usize)>> {
    let (base, args, keywords) = match expr {
        Expr::Call(c) => (&c.func, c.args.as_slice(), c.keywords.as_slice()),
        Expr::Subscript(s) => (&s.value, std::slice::from_ref(s.slice.as_ref()), &[][..]),
        _ => return Ok(None),
    };
    let mut ndim = match warp(base) {
        Some("array") => None,
        Some("array1d") => Some(1),
        Some("array2d") => Some(2),
        Some("array3d") => Some(3),
        _ => return Err("unsupported array annotation".into()),
    };
    let mut ty = match args {
        [] => None,
        [e] => Some(e),
        _ => return Err("invalid array annotation".into()),
    };
    for kw in keywords {
        match kw.arg.as_ref().map(|v| v.as_str()) {
            Some("dtype") if ty.is_none() => ty = Some(&kw.value),
            Some("ndim") if ndim.is_none() => {
                let Expr::Constant(v) = &kw.value else {
                    return Err("expected constant ndim".into());
                };
                let Constant::Int(i) = &v.value else {
                    return Err("expected integer ndim".into());
                };
                ndim = Some(i.to_string().parse().map_err(|_| "invalid ndim")?);
            }
            _ => return Err("unexpected or duplicate array annotation".into()),
        }
    }
    let rank = ndim.unwrap_or(1);
    if !(1..=3).contains(&rank) {
        return Err("invalid array rank".into());
    }
    Ok(Some((ty, rank)))
}
fn record_parameter(
    expr: &Expr,
    alias: Option<Ty>,
    module: &Symbols<'_>,
) -> Result<(Ty, usize, usize)> {
    if let Some((element, rank)) = array_annotation(expr)? {
        if let Some(name) = element.and_then(ident) {
            if let Some(&(width, ty)) = module.constructors.get(name) {
                return Ok((ty, rank, width));
            }
        }
    }
    let (ty, rank) = parameter(expr, alias, &module.types)?;
    if let Some((width, kind)) = vector(ty) {
        return Ok((kind, rank, width));
    }
    Ok((ty, rank, 1))
}

#[derive(Default)]
struct Compiler<'a> {
    differentiated: bool,
    portable: bool,
    effects: flow::Effects,
    column_grid: Option<column_grid::Plan>,
    layer_map: Option<layer_map::Plan>,
    segments: Option<segments::Plan>,
    generic: Option<usize>,
    scalar_names: HashMap<String, String>,
    row_aliases: HashMap<String, String>,
    ranges: ranges::Ranges,
    range_indices: HashMap<String, (String, String)>,
    segment_locals: HashMap<String, (usize, rows::Segment)>,
    segment_links: HashMap<String, String>,
    segmented: HashMap<String, rows::Segment>,
    bypass: Option<String>,
    exclude: Option<String>,
    single_precision: bool,
    fixed_generic: Option<Ty>,
    loop_depth: usize,
    symbols: Option<&'a Symbols<'a>>,
    depth: u8,
    pure: bool,
    // A component projection must never duplicate a state mutation.
    random_draws: HashSet<usize>,
    tail_call: bool,
    local_return: bool,
    return_value: Option<Ty>,
    fusing: bool,
    slots: HashMap<String, std::collections::BTreeSet<usize>>,
    constant_writes: HashSet<String>,
    guard_read: Option<usize>,
    nonnegative: HashSet<guards::Slot>,
    unstable: HashSet<guards::Slot>,
    lines: Option<&'a SourceLines>,
    alias: Option<Ty>,
    line: usize,
    indices: Vec<String>,
    members: HashMap<(String, String), String>,
    structures: HashMap<String, &'a ast::StmtClassDef>,
    handles: HashMap<String, String>,
    arrays: HashMap<String, Ty>,
    ranks: HashMap<String, usize>,
    uniform: HashSet<String>,
    reductions: HashMap<String, std::collections::BTreeMap<usize, &'static str>>,
    indexed: HashSet<String>,
    tile_width: Option<String>,
    tile_outputs: HashSet<String>,
    bands: bands::Scope,
    gathers: HashMap<String, gathers::Reads>,
    lookups: HashMap<String, gathers::OptionalLookup>,
    lookup_reads: HashSet<usize>,
    width_guard: Option<gathers::WidthGuard>,
    sweeps: sweeps::Lines,
    finite: finite::Analysis,
    intervals: interval::Facts,
    orientation: orientation::Reads,
    band_accesses: HashMap<String, bands::Access>,
    regions: HashMap<usize, partition::Region>,
    grouped: Option<fold::Fold>,
    combine: Option<tiles::Combine>,
    active_region: Option<partition::Region>,
    partitions: HashMap<String, partition::Access>,
    leaders: HashMap<String, String>,
    partial_tile: bool,
    positive: HashSet<String>,
    stride_axes: std::collections::BTreeSet<(String, usize, usize)>,
    index_limits: HashMap<String, usize>,
    lane_sources: HashMap<String, String>,
    lane_limits: HashMap<String, usize>,
    clamped: HashMap<String, usize>,
    ones: HashSet<String>,
    tables: HashMap<String, rows::Table>,
    column_tables: HashMap<String, rows::ColumnTable>,
    fixed: HashMap<String, usize>,
    expanded: bool,
    sums: SumOrder,
    allow_ordered: bool,
    allow_checked: bool,
    checked: bool,
    ordered: bool,
    ordered_targets: HashSet<String>,
    ordered_checked: bool,
    scatter: Option<scatter::Plan>,
    append_plan: Option<compaction::Append>,
    checked_single: bool,
    extra_rows: HashMap<String, String>,
    extended: HashMap<String, String>,
    literal_args: HashMap<String, usize>,
    row_guards: HashSet<String>,
    guarded_lengths: HashMap<String, usize>,
    all_reads_guarded: HashMap<String, bool>,
    sibling_guards: HashMap<String, Option<std::collections::BTreeSet<String>>>,
    required_lengths: HashMap<String, usize>,
    row: Option<(String, String)>,
    vectors: HashMap<String, usize>,
    grids: HashMap<String, grid::Grid>,
    grid_ranges: HashMap<String, grid::Axis>,
    excluded_indices: HashMap<usize, usize>,
    full_grid: HashSet<String>,
    linear: HashSet<String>,
    flat: HashMap<String, String>,
    columns: HashMap<String, String>,
    products: HashMap<String, usize>,
    tuple_products: HashSet<String>,
    products_from: HashMap<String, String>,
    projection: Option<(usize, usize)>,
    results: Vec<values::Field>,
    declarations: std::collections::BTreeMap<String, Ty>,
    mutable_inputs: std::collections::BTreeSet<String>,
    axes: std::collections::BTreeSet<(String, usize)>,
    explicit_axes: HashSet<(String, usize)>,
    locals: HashMap<String, Ty>,
    params: HashSet<String>,
    writes: alias_order::Writes,
    order: alias_order::Order,
    neighbours: HashSet<String>,
    constants: HashMap<String, i32>,
    upper_bounds: HashMap<String, String>,
    // Scalar upper bound and whether every use has a proven nonnegative start.
    iterators: HashMap<String, (String, bool)>,
    spans: HashMap<String, (String, bool)>,
    single: bool,
    packed: HashMap<String, String>,
    lengths: std::collections::BTreeSet<String>,
    optional: HashSet<String>,
    guarded: HashSet<String>,
    direct: HashSet<String>,
    branch: Option<String>,
    in_branch: bool,
    branch_only: HashMap<String, bool>,
    extent_vars: HashMap<String, loop_extents::Extent>,
    loop_ranges: HashMap<String, loop_extents::Extent>,
    loop_reads: HashMap<String, Option<loop_extents::Requirement>>,
    conditional_access: HashMap<String, Option<String>>,
    active_shape_bounds: Vec<(usize, String)>,
    access_bounds: HashMap<String, Vec<std::collections::BTreeSet<Option<String>>>>,
    nonstandard_access: HashSet<String>,
    access_standard: bool,
}

fn is_tid(e: &Expr) -> bool {
    matches!(e,Expr::Call(c) if warp(&c.func)==Some("tid") && c.args.is_empty() && c.keywords.is_empty())
}

fn items(expr: &Expr) -> &[Expr] {
    match expr {
        Expr::Tuple(v) => &v.elts,
        _ => std::slice::from_ref(expr),
    }
}

fn checked_name(s: &str) -> Result<&str> {
    if !s.is_ascii()
        || !s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        || s.starts_with("__gpu_")
        || syn::parse_str::<syn::Ident>(&format!("v_{s}")).is_err()
    {
        return Err("unsupported identifier".into());
    }
    Ok(s)
}

fn collect_shape_guards<'e>(
    test: &'e Expr,
    indices: &[String],
    out: &mut Vec<(usize, &'e Expr)>,
) {
    match test {
        Expr::BoolOp(b) if b.op == ast::BoolOp::And => {
            for part in &b.values {
                collect_shape_guards(part, indices, out);
            }
        }
        Expr::Compare(c) if c.ops.as_slice() == [ast::CmpOp::Lt] && c.comparators.len() == 1 => {
            if let Some(axis) = indices.iter().position(|i| Some(i.as_str()) == ident(&c.left)) {
                // Only shape-derived bounds become size_* parameters.
                let rhs = &c.comparators[0];
                if let Expr::Subscript(sub) = rhs {
                    if matches!(sub.value.as_ref(), Expr::Attribute(a) if a.attr.as_str() == "shape") {
                        out.push((axis, rhs));
                    }
                }
            }
        }
        _ => {}
    }
}

impl Compiler<'_> {
    fn shape_cover_bounds(&self, name: &str, rank: usize, policy: &str) -> Option<String> {
        if policy != "covers"
            || rank < 2
            || self.indices.len() != rank
            || self.nonstandard_access.contains(name)
        {
            return None;
        }
        let axes = self.access_bounds.get(name)?;
        if axes.len() != rank {
            return None;
        }
        let mut any_guarded = false;
        let mut parts = Vec::with_capacity(rank);
        for (d, set) in axes.iter().enumerate() {
            if set.is_empty() || set.contains(&None) {
                parts.push(format!("\"__gpu_shape[{d}]\""));
            } else {
                any_guarded = true;
                let mut values: Vec<&str> = set.iter().filter_map(|v| v.as_deref()).collect();
                values.sort_unstable();
                values.dedup();
                let mut expr = values[0].to_owned();
                for next in &values[1..] {
                    expr = format!("({expr}).max({next})");
                }
                parts.push(format!("\"{expr}\""));
            }
        }
        if !any_guarded {
            return None;
        }
        Some(format!("#[cover_bounds({rank}, {})] ", parts.join(", ")))
    }

    fn local_declarations(&self) -> String {
        let mut code = String::new();
        // Parameters are uniform inputs. Mutations belong to a per-lane copy.
        for key in &self.mutable_inputs {
            code.push_str(&format!("let mut v_{key}=v_{key};\n"));
        }
        for (key, t) in &self.declarations {
            let zero = if *t == "bool" {
                "false".to_string()
            } else {
                format!("0{t}")
            };
            code.push_str(&format!("let mut v_{key}={zero};\n"));
        }
        code
    }
    fn specialize(&mut self, f: &ast::StmtFunctionDef) -> Result<Translation> {
        // Prefer a shared ABI covering both precisions, including checked
        // lowering. An untyped Warp array may still have exactly one legal
        // specialization, for example a store of an explicit FP64 value.
        let mut result = self.lower(f);
        let fixed = |ty| {
            Compiler {
                fixed_generic: Some(ty),
                sums: self.sums,
                symbols: self.symbols,
                lines: self.lines,
                alias: self.alias,
                constants: self.constants.clone(),
                allow_checked: self.allow_checked,
                portable: self.portable,
                allow_ordered: self.allow_ordered,
                ..Default::default()
            }
            .lower(f)
        };
        // Indexed copies can carry counts too large to represent in f64.
        // Limit extra compilation to kernels with an array-to-array store.
        if let Ok(t) = &mut result {
            if self.portable {
                return result;
            }
            if t.generic.is_some()
                && f.body.iter().any(|stmt| {
                    matches!(stmt, Stmt::Assign(a)
                        if matches!(a.value.as_ref(), Expr::Subscript(_))
                        && matches!(a.targets.as_slice(), [Expr::Subscript(_)]))
                })
            {
                for ty in ["i32", "i64"] {
                    if let Ok(variant) = fixed(ty) {
                        t.dtype_variants.push((t.generic.unwrap(), ty, variant));
                    }
                }
            }
            if t.dtype_variants.is_empty() {
                self.index_variants(f, t);
            }
            // Compile componentwise vector arithmetic only when all array
            // operands have the same generic type. Validate every lane at
            // binding time, just as for explicitly typed vector kernels.
            if let Some(slot) = t.generic {
                if t.dtype_variants.is_empty() && t.float32.as_ref().is_some_and(|other|
                    t.arguments.iter().zip(&other.arguments).all(|(a,b)| a.array
                        && a.ty == "f64" && b.ty == "f32" && a.width == 1))
                    && f.body.iter().any(|s| matches!(s, Stmt::Assign(a)
                        if matches!(a.targets.as_slice(), [Expr::Subscript(_)])
                        && matches!(a.value.as_ref(), Expr::BinOp(op)
                            if matches!(op.op, ast::Operator::Add | ast::Operator::Sub)
                            && matches!(op.left.as_ref(), Expr::Subscript(_))
                            && matches!(op.right.as_ref(), Expr::Subscript(_)))))
                {
                    for dtype in ["vec2d", "vec3d", "vec4d", "vec2f", "vec3f", "vec4f"] {
                        if let Ok(variant) = fixed(dtype) {
                            t.dtype_variants.push((slot, dtype, variant));
                        }
                    }
                }
            }
        } else if self.generic.is_some() {
            for ty in ["f64", "f32"] {
                if let Ok(translation) = fixed(ty) {
                    // An explicit value stored to an untyped array constrains
                    // the destination, but need not constrain read-only inputs.
                    if let Some(mixed) = self.mixed_inputs(f, &translation, ty) {
                        return Ok(mixed);
                    }
                    return Ok(translation);
                }
            }
        }
        result
    }
    // A generic table and a separate vector of indices have independent
    // element types. Specialize the index alone and keep both table precisions.
    fn index_variants(&self, f: &ast::StmtFunctionDef, main: &mut Translation) {
        let Some(other) = &main.float32 else { return };
        let generic: Vec<_> = main.arguments.iter().zip(&other.arguments)
            .filter(|(a, b)| a.array && !a.writable && a.field.is_none()
                && a.ty == "f64" && b.ty == "f32" && a.width == 1)
            .map(|(a, _)| (a.position, a.rank))
            .collect();
        if !generic.iter().any(|&(_, rank)| rank > 1) {
            return;
        }
        let indices: Vec<_> = generic.iter().filter(|(_, rank)| *rank == 1).collect();
        let [&(position, _)] = indices.as_slice() else { return };
        let mut typed = f.clone();
        for (ty, dtype) in [("u16", "uint16"), ("i32", "int32")] {
            let source = format!("wp.array(dtype=wp.{dtype})");
            let Ok(expr) = Expr::parse(&source, "<index specialization>") else { continue };
            let Some(arg) = typed.args.args.get_mut(position) else { return };
            arg.def.annotation = Some(Box::new(expr));
            let mut compiler = Compiler {
                sums: self.sums,
                symbols: self.symbols,
                lines: self.lines,
                alias: self.alias,
                constants: self.constants.clone(),
                allow_checked: self.allow_checked,
                allow_ordered: self.allow_ordered,
                ..Default::default()
            };
            if let Ok(variant) = compiler.lower(&typed) {
                main.dtype_variants.push((position, ty, variant));
            }
        }
    }

    fn mixed_inputs(
        &self,
        f: &ast::StmtFunctionDef,
        fixed: &Translation,
        ty: Ty,
    ) -> Option<Translation> {
        let mut typed = f.clone();
        let mut input = false;
        let mut output = false;
        let dtype = if ty == "f64" { "float64" } else { "float32" };
        for arg in &fixed.arguments {
            if !arg.array || arg.field.is_some() || arg.width != 1 {
                continue;
            }
            let param = typed.args.args.get_mut(arg.position)?;
            let annotation = param.def.annotation.as_deref_mut()?;
            let Some((element, rank)) = array_annotation(annotation).ok()? else {
                continue;
            };
            if element.is_some_and(|e| !matches!(qualified(e).as_deref(), Some("Any" | "typing.Any"))) {
                continue;
            }
            if arg.writable {
                let source = format!("wp.array(dtype=wp.{dtype}, ndim={rank})");
                *annotation = Expr::parse(&source, "<array specialization>").ok()?;
                output = true;
            } else {
                input = true;
            }
        }
        if !input || !output {
            return None;
        }
        let mut compiler = Compiler {
            sums: self.sums,
            symbols: self.symbols,
            lines: self.lines,
            alias: self.alias,
            constants: self.constants.clone(),
            allow_checked: self.allow_checked,
            portable: self.portable,
            allow_ordered: self.allow_ordered,
            ..Default::default()
        };
        let pair = compiler.lower(&typed).ok()?;
        pair.float32.is_some().then_some(pair)
    }
    fn lower(&mut self, f: &ast::StmtFunctionDef) -> Result<Translation> {
        if self.portable {
            self.checked = true;
            return self.precisions(f);
        }
        let direct = self.direct(f);
        // A constant store can force the direct entry point to one
        // worker even when the program explicitly uses thread identity.
        // Likewise a length-guarded slot can require a zero-sized binding,
        // which the fixed minimum on a scalar entry point cannot accept.
        let mut limited = false;
        if let Ok(entry) = &direct {
            // A lane may guard a read with i < buffer.shape[0]. A shorter
            // buffer needs per-access bounds checks instead of launch coverage.
            let scatter = entry.arguments.iter().any(|arg| {
                matches!(arg.layout, Layout::Packed { unique: true, .. })
            });
            limited = entry.arguments.iter().any(|arg| {
                // Flattened grid indices can also read the next endpoint
                // of a row. An exact-length vector cannot cover both.
                if self.linear.contains(&arg.name) && self.neighbours.contains(&arg.name) {
                    return true;
                }
                // Face grids can be one cell shorter along either axis.
                // The guard can use another grid's shape via a local.
                if arg.writable && arg.rank > 1 && !self.explicit_axes.is_empty()
                    && self.branch_only.get(&arg.name) == Some(&true)
                    && self.shape_cover_bounds(&arg.name, arg.rank, "covers").is_none()
                    && !self.tables.contains_key(&arg.name)
                {
                    return true;
                }
                // A conditional extra column may be selected by another
                // table's width. Check columns on the path actually taken.
                if self.tables.contains_key(&arg.name) &&
                    self.explicit_axes.contains(&(arg.name.clone(), 1)) {
                    return true;
                }
                if arg.writable && self.tables.get(&arg.name).is_some_and(|t| {
                    t.required_if.is_some() || self.axes.contains(&(arg.name.clone(), 0))
                }) {
                    return true;
                }
                if self.lengths.contains(&arg.name)
                    && self.required_lengths.contains_key(&arg.name)
                    && !arg.writable
                {
                    return true;
                }
                if !self.direct.contains(&arg.name) {
                    return false;
                }
                // A branch can select one of several differently sized inputs
                // when packing results or writing through a scatter map.
                let conditional = self.branch_only.get(&arg.name) == Some(&true);
                // A launch can cover faces while a guarded subset touches
                // cells. Check each executed access when their extents differ.
                let partial = conditional && !arg.writable && (scatter || !self.lengths.is_empty()
                    || (arg.field.is_some() && entry.arguments.iter().any(|other|
                        other.writable && other.layout == Layout::Direct
                            && self.branch_only.get(&other.name) == Some(&false))));
                if arg.layout == Layout::Direct && (self.lengths.contains(&arg.name) || partial)
                {
                    return true;
                }
                // An optional output may share a buffer with an active output.
                // Only the checked ABI can bind such writers to the same storage.
                arg.writable && conditional
                    && matches!(self.conditional_access.get(&arg.name), Some(Some(_)))
                    && entry.arguments.iter().any(|other| {
                        other.writable && other.name != arg.name && other.ty == arg.ty
                            && other.rank == arg.rank && other.width == arg.width
                    })
            });
            if entry.single
                && entry.tile_width.is_none()
                && entry.fixed_tile.is_none()
                && !self.checked_single
            {
                limited |= !serial::candidate(f);
                for name in &self.lengths {
                    limited |= self.slots.contains_key(name);
                }
            }
        }
        if !self.allow_checked || (direct.is_ok() && !limited) {
            return direct;
        }
        let mut checked = Compiler {
            fixed_generic: self.fixed_generic,
            sums: self.sums,
            symbols: self.symbols,
            lines: self.lines,
            alias: self.alias,
            constants: self.constants.clone(),
            line: self.line,
            checked: true,
            ..Default::default()
        };
        match checked.precisions(f) {
            Ok(t) => Ok(t),
            Err(_) if direct.is_ok() => direct,
            Err(e) => Err(format!(
                "{} (checked parallel translation failed with {e})",
                direct.unwrap_err()
            )),
        }
    }
    fn direct(&mut self, f: &ast::StmtFunctionDef) -> Result<Translation> {
        let primary = self.precisions(f);
        if primary.is_err() {
            let mut grouped = Compiler {
                fixed_generic: self.fixed_generic,
                sums: self.sums,
                allow_checked: self.allow_checked,
                symbols: self.symbols,
                lines: self.lines,
                alias: self.alias,
                constants: self.constants.clone(),
                line: self.line,
                scatter: Some(scatter::Plan::default()),
                ..Default::default()
            };
            if let Ok(t) = grouped.precisions(f) {
                return Ok(t);
            }
        }
        if primary.is_err() && serial::candidate(f) {
            let mut control = Compiler {
                fixed_generic: self.fixed_generic,
                sums: self.sums,
                allow_checked: self.allow_checked,
                symbols: self.symbols,
                lines: self.lines,
                alias: self.alias,
                constants: self.constants.clone(),
                line: self.line,
                checked_single: true,
                single: true,
                ..Default::default()
            };
            match control.precisions(f) {
                Ok(t) => return Ok(t),
                Err(error) if !self.allow_ordered => {
                    self.line = control.line;
                    return Err(error);
                }
                Err(_) => {}
            }
        }
        if primary.is_ok() || !self.allow_ordered {
            return primary;
        }
        let mut alternative = Compiler {
            fixed_generic: self.fixed_generic,
            sums: self.sums,
            allow_checked: self.allow_checked,
            symbols: self.symbols,
            lines: self.lines,
            alias: self.alias,
            constants: self.constants.clone(),
            line: self.line,
            ordered: true,
            ..Default::default()
        };
        match alternative.precisions(f) {
            Ok(t) => Ok(t),
            Err(error)
                if !alternative.ordered_targets.is_empty()
                    || (primary.as_ref().err() != Some(&error)
                        && !error.starts_with("ordered execution requires")) =>
            {
                Err(format!(
                    "{} (ordered translation at {} also failed with {error})",
                    primary.unwrap_err(),
                    alternative.line
                ))
            }
            Err(_) => primary,
        }
    }
    fn precisions(&mut self, f: &ast::StmtFunctionDef) -> Result<Translation> {
        let mut main = self.translate(f)?;
        if main.ordered {
            // Ordered execution can observe writes by previous workers.
            self.order.back_edge(0, &self.writes.all);
        }
        self.alias_plans(f, &mut main);
        if self.generic.is_some() {
            let mut second = Compiler {
                sums: self.sums,
                allow_checked: self.allow_checked,
                portable: self.portable,
                symbols: self.symbols,
                lines: self.lines,
                alias: self.alias,
                constants: self.constants.clone(),
                single_precision: true,
                differentiated: self.differentiated,
                checked_single: self.checked_single,
                single: self.checked_single,
                ordered: self.ordered,
                checked: self.checked,
                scatter: self.scatter.as_ref().map(scatter::Plan::fresh),
                ..Default::default()
            };
            let mut f32 = second.translate(f)?;
            main.rust.push_str(&f32.rust);
            f32.rust.clear();
            main.float32 = Some(Box::new(f32));
        }
        Ok(main)
    }
    fn translate(&mut self, f: &ast::StmtFunctionDef) -> Result<Translation> {
        self.effects = flow::Effects::of(&f.body);
        let mut name = checked_name(f.name.as_str())?.to_string();
        if self.exclude.is_some() {
            name = format!("__without_reduction_{name}");
        }
        if self.single_precision {
            name.push_str("__f32");
        }
        if syn::parse_str::<syn::Ident>(&name).is_err() {
            return Err("kernel name conflicts with Rust syntax".into());
        }
        if f.decorator_list.len() != 1 {
            return Err("stacked kernel decorators are unsupported".into());
        }
        if let Expr::Call(c) = &f.decorator_list[0] {
            if !c.args.is_empty() {
                return Err("only forward kernels are supported".into());
            }
            for k in &c.keywords {
                match (k.arg.as_deref(), &k.value) {
                    (Some("enable_backward"), Expr::Constant(v))
                        if v.value == Constant::Bool(false) => {}
                    (Some("grid_stride"), Expr::Constant(v))
                        if matches!(v.value, Constant::Bool(_)) => {}
                    (Some("module"), Expr::Constant(v)) if matches!(&v.value, Constant::Str(name) if !name.is_empty()) =>
                        {}
                    _ => return Err("only forward kernels are supported".into()),
                }
            }
        }
        let a = &f.args;
        if !a.kwonlyargs.is_empty()
            || a.kwarg.is_some()
            || a.vararg.is_some()
            || !a.posonlyargs.is_empty()
            || f.returns.is_some()
            || !f.type_params.is_empty()
        {
            return Err("expected a plain typed kernel signature".into());
        }
        let mut stmts = symbols::without_doc(&f.body);
        // Pure thread-index binding can follow one or more uniform
        // rejection gates. Keep the gates before all work and map loads.
        let mut skip = 0;
        while let Some(Stmt::If(guard)) = stmts.get(skip) {
            if !guard.orelse.is_empty()
                || !matches!(guard.body.as_slice(),[Stmt::Return(r)] if r.value.is_none())
            {
                break;
            }
            skip += 1;
        }
        let mut guards = &stmts[..0];
        let binding = match stmts.get(skip) {
            Some(Stmt::Assign(a))
                if a.targets.len() == 1
                    && is_tid(&a.value)
                    && !matches!(a.targets[0], Expr::Subscript(_)) =>
            {
                Some(a)
            }
            _ => None,
        };
        if let Some(tid) = binding {
            guards = &stmts[..skip];
            self.line = self.lines.unwrap().line(tid);
            for e in items(&tid.targets[0]) {
                let raw = ident(e).ok_or("expected thread index name")?;
                // Python's `_` is a throwaway binding, so it may appear
                // more than once in a tuple unpacking of the 3-D tid.
                // Retain each coordinate in the generated index list while
                // giving discarded components distinct internal names.
                let id = if raw == "_" {
                    format!("__gpu_discarded_tid_{}", self.indices.len())
                } else {
                    checked_name(raw)?.to_string()
                };
                if self.locals.insert(id.clone(), "i32").is_some() {
                    return Err("repeated thread index".into());
                }
                self.indices.push(id);
            }
            stmts = &stmts[skip + 1..];
        } else {
            // A 1D kernel may use wp.tid() directly inside an expression.
            self.indices.push("__gpu_inline".into());
        }
        let rank = self.indices.len();
        if !(1..=3).contains(&rank) {
            return Err("expected 1 to 3 wp.tid() indices".into());
        }
        let mut arguments = vec![];
        for (position, arg) in a.args.iter().enumerate() {
            self.line = self.lines.unwrap().line(&arg.def);
            let id = checked_name(arg.def.arg.as_str())?.to_string();
            if !self.params.insert(id.clone())
                || self.locals.contains_key(&id)
                || arg.default.is_some()
            {
                return Err("unexpected default or repeated argument name".into());
            }
            let annotation = arg
                .def
                .annotation
                .as_deref()
                .ok_or("expected a typed argument")?;
            if let Some(key) = qualified(annotation) {
                if let Some((class, scope)) = self.module().structure(&key) {
                    arguments.extend(self.flatten(position, &id, class, scope, &f.body)?);
                    continue;
                }
            }
            if let Some((Some(element), rank)) = array_annotation(annotation)? {
                if let Some((class, scope)) =
                    qualified(element).and_then(|key| self.module().structure(&key))
                {
                    if !self.checked || rank != 1 {
                        return Err("record arrays require checked execution and rank one".into());
                    }
                    arguments.extend(self.columns(position, &id, class, scope)?);
                    continue;
                }
            }
            if let Ok((ty, 0)) = parameter(annotation, self.alias, &self.module().types) {
                if let Some((width, scalar)) = vector(ty) {
                    if !self.checked && self.effects.modifies(&id) {
                        return Err("mutating a vector argument requires checked execution".into());
                    }
                    self.products.insert(id.clone(), width);
                    for index in 0..width {
                        let name = values::lane_name(&id, index);
                        self.locals.insert(name.clone(), scalar);
                        arguments.push(Argument {
                            rank: 0,
                            width: 1,
                            position,
                            field: None,
                            component: Some((index, width)),
                            name,
                            layout: Layout::Direct,
                            ty: scalar,
                            array: false,
                            writable: false,
                            uniform: false,
                        });
                    }
                    continue;
                }
            }
            let input = self.argument(position, None, id.clone(), annotation, self.module())?;
            if !input.array && input.ty == "i32" && !self.effects.modifies(&id) {
                self.scalar_names.insert(id.clone(), id);
            }
            arguments.push(input);
        }
        if self.checked {
            return checked::compile(self, f, name, arguments);
        }
        let mut requires_empty = None;
        let selected = self.empty_schedule(stmts);
        if let Some((arg, subset)) = &selected {
            requires_empty = Some(arg.clone());
            stmts = subset;
        }
        let mut gate = None;
        let span = if let [Stmt::If(outer)] = stmts {
            if self.ordered && outer.orelse.is_empty() {
                gate = Some(outer.test.as_ref());
                self.span(&outer.body)
            } else {
                None
            }
        } else {
            self.span(stmts)
        };
        if let Some(plan) = &span {
            plan.validate()?;
            self.expanded = true;
            self.locals.insert(plan.thread.into(), "i32");
            self.indices[0] = plan.thread.to_string();
            stmts = plan.body;
        }
        let mut signature = (0..rank)
            .map(|i| format!("tid_{i}: usize"))
            .collect::<Vec<_>>();
        let mut body = String::new();
        for (i, id) in self.indices.iter().enumerate() {
            signature.push(format!("#[extent({i})] len_{i}: i32"));
            body.push_str(&format!("let v_{id} = tid_{i} as i32;\n"));
        }
        for arg in &mut arguments {
            if arg.ty == "bool" {
                if arg.array {
                    return Err("packed bool array storage is unsupported".into());
                }
                body.push_str(&format!("let v_{0}=v_{0}!=0i32;\n", arg.name));
                arg.ty = "i32";
            }
        }
        self.local_return = self.ordered || self.scatter.is_some() || self.fusing;
        if self.scatter.is_some() {
            self.scatter = Some(scatter::Plan::with_guard(stmts));
        }
        if guards.is_empty() && requires_empty.is_none() {
            self.layer_map = layer_map::Plan::detect(self, stmts);
            self.column_grid = column_grid::Plan::detect(self, stmts);
            self.segments = segments::Plan::detect(self, stmts);
            self.local_return |= self.segments.is_some();
        }
        let mut prelude = self.statements(guards)?;
        let mut prelude_exit = !guards.is_empty() || gate.is_some();
        if let Some(plan) = &span {
            if let Some(test) = gate {
                let (predicate, t) = self.expr(test)?;
                if t != "bool" {
                    return Err("expected a boolean scheduling condition".into());
                }
                prelude.push_str(&format!("if !({predicate}){{__gpu_done0 = true;}}\n"));
            }
            // Repeated setup may not reserve slots or call an impure helper.
            self.pure = true;
            prelude.push_str(&self.statements(plan.prefix)?);
            self.pure = false;
        }
        // A uniform early exit can precede the optional active-index lookup.
        // Evaluate it before touching a potentially empty map.
        while let Some(Stmt::If(guard)) = stmts.first() {
            if !guard.orelse.is_empty() || !matches!(guard.body.as_slice(), [Stmt::Return(_)]) {
                break;
            }
            prelude_exit = true;
            prelude.push_str(&self.statements(&stmts[..1])?);
            self.note_excluded_index(&guard.test);
            stmts = &stmts[1..];
        }
        // A CPU worker can observe mutable controls before the range. Expand
        // only when those reads are independent of every item in the batch.
        let mut setup_reads = HashSet::new();
        if span.is_some() && !self.ordered {
            setup_reads.extend(self.slots.keys().cloned());
            setup_reads.extend(self.indexed.iter().cloned());
            setup_reads.extend(self.uniform.iter().cloned());
            setup_reads.extend(self.neighbours.iter().cloned());
            setup_reads.extend(self.direct.iter().cloned());
            setup_reads.extend(self.packed.keys().cloned());
            setup_reads.extend(self.tables.keys().cloned());
        }
        let mut mapping = String::new();
        if let Some((alias, consumed)) = self.optional_rows(stmts) {
            mapping = alias;
            stmts = &stmts[consumed..];
        }
        if let Some(plan) = &span {
            if !matches!(&self.row,Some((_,rows)) if plan.matches(rows)) {
                return Err("expected a checked row mapping over the batched range".into());
            }
        }
        self.tail_call = matches!(stmts, [Stmt::Expr(_)]);
        self.plan_partitions(stmts);
        let code = if let Some(grouped) = self.fold_groups(stmts)? {
            grouped
        } else if let Some(tiled) = self.tiled(stmts)? {
            tiled
        } else {
            self.statements(stmts)?
        };
        if !setup_reads.is_disjoint(&self.writes.all) {
            return Err("batch setup reads an array changed by the loop".into());
        }
        if prelude_exit && (self.tile_width.is_some() || self.combine.is_some()) {
            return Err("early exits must not bypass a tile collective".into());
        }
        if !self.fusing
            && self.sums == SumOrder::Tree
            && !self.reductions.is_empty()
            && !self.single
            && self.exclude.is_none()
            && self.tile_width.is_none()
            && self.grouped.is_none()
            && self.combine.is_none()
        {
            // The first analysis identified the complete channel set, including
            // helper effects. Re-lower returns as item-local exits for the loop.
            // Retain the materialized tree if that control flow is unsupported.
            let mut fused = Compiler {
                allow_checked: self.allow_checked,
                fixed_generic: self.fixed_generic,
                sums: self.sums,
                symbols: self.symbols,
                lines: self.lines,
                alias: self.alias,
                constants: self.constants.clone(),
                single_precision: self.single_precision,
                fusing: true,
                ..Default::default()
            };
            if let Ok(t) = fused.translate(f) {
                return Ok(t);
            }
        }
        body.push_str(&self.initialize_channels(&arguments));
        body.push_str(&self.local_declarations());
        if self.local_return {
            body.push_str("let mut __gpu_done0=false;\n");
        }
        body.push_str(&prelude);
        if let (true, Some(plan)) = (self.ordered, &span) {
            // Preserve one prelude per original CPU worker. Device ranges
            // in this schedule contain one item. Bound the final partial
            // group using subtraction before adding the lane offset.
            signature.push(format!("#[cpu_batch({})] logical_batch:i32", plan.batch));
            let thread = plan.thread;
            body.push_str(&format!(
                "if !__gpu_done0 {{
                let __gpu_items=i32::min(logical_batch,len_0-(tid_0 as i32));
                for __gpu_item in 0i32..__gpu_items {{
                    let tid_0=tid_0+(__gpu_item as usize);
                    let v_{thread}=tid_0 as i32;
                    __gpu_done0=false;
                    {mapping}{code}
                }}
            }}\n"
            ));
        } else if self.local_return && prelude_exit {
            body.push_str(&format!("if !__gpu_done0 {{ {mapping}{code} }}\n"));
        } else {
            body.push_str(&mapping);
            body.push_str(&code);
        }
        for (key, axis) in &self.axes {
            let rank = self.ranks[key];
            signature.push(format!(
                "#[axis(v_{key},{rank},{axis})] size_{key}_{axis}:i32"
            ));
        }
        if self.ordered
            && (self.ordered_targets.is_empty()
                || rank != 1
                || self.single
                || self.tile_width.is_some())
        {
            return Err("ordered execution requires a one-dimensional kernel with atomics".into());
        }
        if self.checked_single
            && (self.tile_width.is_some()
                || !self.reductions.is_empty()
                || self.expanded
                || rank != 1)
        {
            return Err("sequential controls cannot also use parallel mappings".into());
        }
        if let Some(group) = &self.scatter {
            group.validate(self, f)?;
        }
        if self.writes.is_empty() {
            return Err("kernel has no array output".into());
        }
        if let Some(plan) = &self.append_plan {
            if rank != 1
                || self.single
                || self.tile_width.is_some()
                || self.grouped.is_some()
                || self.combine.is_some()
                || !self.reductions.is_empty()
            {
                return Err("stable append requires a one-dimensional independent launch".into());
            }
            plan.validate(f)?;
        }
        if let Some(plan) = &self.segments {
            plan.validate(self)?;
            self.order.back_edge(0, &self.writes.all);
            body = plan.kernel(&body);
        }
        if let Some(plan) = &self.layer_map {
            plan.validate()?;
        }
        let fixed_tile = if let Some(plan) = &self.combine {
            signature.push(format!(
                "#[tile_width] #[literal({})] combine_width:i32",
                plan.width
            ));
            Some(plan.width)
        } else {
            None
        };
        for name in &self.lengths {
            signature.push(format!("#[length(v_{name})] length_{name}: i32"));
        }
        for arg in &mut arguments {
            arg.writable = self.writes.contains(&arg.name);
            if let Some(plan) = &self.segments {
                if let Some(decl) = plan.declaration(arg) {
                    signature.push(decl);
                    continue;
                }
            }
            if let Some(plan) = &self.layer_map {
                if arg.array {
                    if !self.reductions.is_empty()
                        || self.single
                        || self.ordered
                        || self.tile_width.is_some()
                        || arg.rank != 1
                        || arg.width != 1
                    {
                        return Err("incompatible layered mapping".into());
                    }
                    signature.push(plan.declaration(arg)?);
                    continue;
                }
            }
            if let Some(plan) = &self.column_grid {
                if arg.array {
                    if !self.reductions.is_empty()
                        || self.single
                        || self.ordered
                        || self.tile_width.is_some()
                    {
                        return Err("incompatible column ownership and reduction".into());
                    }
                    signature.push(plan.declaration(arg)?);
                    continue;
                }
            }
            let reduction = self.reductions.contains_key(&arg.name);
            if requires_empty.as_ref() == Some(&arg.name) {
                if arg.writable
                    || self.indexed.contains(&arg.name)
                    || self.slots.contains_key(&arg.name)
                {
                    return Err("empty schedule must be unused in the alternative mapping".into());
                }
                arg.layout = Layout::Optional;
                signature.push(format!("#[empty] v_{}: &[i32]", arg.name));
                continue;
            }
            if matches!(&self.append_plan,Some(plan) if plan.owns(&arg.name)) {
                arg.layout = Layout::Shaped { rank: 1 };
                signature.push(format!("#[independent(1)] v_{}:&[{}]", arg.name, arg.ty));
                continue;
            }
            if let Some(combine) = &self.combine {
                if combine.input == arg.name {
                    arg.layout = Layout::Shaped { rank: combine.rank };
                    signature.push(format!(
                        "#[partials(v_{},{},{})] v_{}:&[{}]",
                        combine.count, combine.rank, combine.width, arg.name, arg.ty
                    ));
                    continue;
                }
            }
            if let Some(fold) = &self.grouped {
                if fold.destination == arg.name {
                    arg.layout = Layout::Shaped { rank: 2 };
                    signature.push(format!(
                        "#[table({})] v_{}:&mut [f64]",
                        fold.columns, arg.name
                    ));
                    continue;
                }
            }
            if let Some(selector) = self.leaders.get(&arg.name) {
                if self.indexed.contains(&arg.name)
                    || self.uniform.contains(&arg.name)
                    || self.slots.contains_key(&arg.name)
                    || self.direct.contains(&arg.name)
                    || self.reductions.contains_key(&arg.name)
                    || self.ordered_targets.contains(&arg.name)
                    || self.tile_outputs.contains(&arg.name)
                {
                    return Err("thread-zero output cannot also be used by other threads".into());
                }
                arg.layout = Layout::Shaped { rank: 1 };
                signature.push(format!(
                    "#[leader({selector})] v_{}: &mut [{}]",
                    arg.name, arg.ty
                ));
                continue;
            }
            if self.checked_single && arg.array {
                let rank = self.ranks[&arg.name];
                let required = self.required_lengths.get(&arg.name).copied().unwrap_or(0);
                let access = if arg.writable { "mut " } else { "" };
                arg.layout = Layout::Shaped { rank };
                arg.uniform = false;
                let width = arg.width;
                signature.push(format!(
                    "#[serial_array({rank},{width})] #[minimum({required})] v_{}: &{access}[{}]",
                    arg.name, arg.ty
                ));
                continue;
            }
            if self.ordered_targets.contains(&arg.name) {
                if self.constant_writes.contains(&arg.name)
                    || self.packed.contains_key(&arg.name)
                    || self.direct.contains(&arg.name)
                    || self.tables.contains_key(&arg.name)
                    || self.segmented.contains_key(&arg.name)
                    || self.spans.contains_key(&arg.name)
                {
                    return Err("ordered atomic target cannot have other mappings".into());
                }
                let required = self.required_lengths.get(&arg.name).copied().unwrap_or(0);
                let rank = self.ranks[&arg.name];
                arg.layout = Layout::Shaped { rank };
                if let Some(group) = &self.scatter {
                    signature.push(group.signature(arg)?);
                    continue;
                }
                signature.push(format!(
                    "#[ordered_target({rank})] #[minimum({required})] v_{}: &mut [{}]",
                    arg.name, arg.ty
                ));
                continue;
            }
            arg.uniform = self.uniform.contains(&arg.name);
            // Arrays referenced only through shape[0] (never subscripted) do not
            // impose a per-launch covering extent. Compute this before adding
            // shape lengths to the indexed bookkeeping set below.
            let shape_only = !reduction
                && !arg.writable
                && arg.rank == 1
                && self.lengths.contains(&arg.name)
                && !self.indexed.contains(&arg.name)
                && !self.direct.contains(&arg.name)
                && !self.neighbours.contains(&arg.name)
                && !self.ranges.has_reads(&arg.name);
            if !reduction && self.lengths.contains(&arg.name) {
                self.indexed.insert(arg.name.clone());
            }
            let output_policy = self.output_check(&arg.name)?;
            let slots = self.slots.get(&arg.name);
            let required = slots
                .and_then(std::collections::BTreeSet::last)
                .copied()
                .unwrap_or(0)
                + 1;
            if reduction {
                if self.constant_writes.contains(&arg.name) || self.indexed.contains(&arg.name) {
                    return Err(
                        "reduction targets cannot also have ordinary writes or dynamic indexing"
                            .into(),
                    );
                }
                if let Some(offsets) = slots {
                    for n in offsets {
                        if self.reductions[&arg.name].contains_key(n)
                            && self.unstable.contains(&(arg.name.clone(), *n))
                        {
                            return Err(
                                "a reduction target cannot be read at its accumulation index"
                                    .into(),
                            );
                        }
                    }
                }
                arg.uniform = false;
            } else if slots.is_some()
                && (required > 1 || arg.writable || self.indexed.contains(&arg.name))
            {
                arg.uniform = false;
                if self.indexed.contains(&arg.name) || required > 1 {
                    self.neighbours.insert(arg.name.clone());
                }
            }
            // One invocation can safely update a scalar it has just read.
            if self.single && arg.writable && !reduction {
                arg.uniform = false;
            }
            if arg.uniform && !arg.writable && self.indexed.contains(&arg.name) {
                self.neighbours.insert(arg.name.clone());
                arg.uniform = false;
            }
            if arg.uniform && (self.indexed.contains(&arg.name) || arg.writable) {
                return Err("a control array cannot also be indexed by thread".into());
            }
            if arg.writable && !self.single && self.neighbours.contains(&arg.name) {
                return Err("in-place neighbour reads are not race-free".into());
            }
            let ty = match (arg.array, arg.writable) {
                (true, true) => format!("&mut [{}]", arg.ty),
                (true, false) => format!("&[{}]", arg.ty),
                _ => arg.ty.into(),
            };
            let sweep = self.line_check(&arg.name)?;
            if self.grids.contains_key(&arg.name)
                && arg.writable
                && arg.width == 1
                && (self.neighbours.contains(&arg.name)
                    || self.direct.contains(&arg.name)
                    || self.tables.contains_key(&arg.name)
                    || self.column_tables.contains_key(&arg.name)
                    || self.band_accesses.contains_key(&arg.name)
                    || !sweep.is_empty()
                    || self.packed.contains_key(&arg.name)
                    || self.gathers.contains_key(&arg.name))
            {
                return Err("cannot mix split record axes and other storage mappings".into());
            }
            let optional_direct = !arg.writable
                && arg.rank == 1
                && rank == 1
                && self.direct.contains(&arg.name)
                && !self.neighbours.contains(&arg.name)
                && slots.is_none()
                && !self.spans.contains_key(&arg.name)
                && !self.packed.contains_key(&arg.name)
                && self.all_reads_guarded.get(&arg.name) == Some(&true);
            let uniform = if let Some(check) = output_policy {
                arg.layout = Layout::Shaped { rank: 1 };
                check
            } else if !sweep.is_empty() {
                arg.layout = Layout::Shaped {
                    rank: self.ranks[&arg.name],
                };
                sweep
            } else if self.positive.contains(&arg.name) {
                "#[positive] ".into()
            } else if self.band_accesses.contains_key(&arg.name) {
                arg.layout = Layout::Shaped {
                    rank: self.ranks[&arg.name],
                };
                self.band_policy(&arg.name)?
            } else if self.partitions.contains_key(&arg.name) {
                arg.layout = Layout::Shaped { rank: 1 };
                self.partition_attribute(&arg.name)?
            } else if self.tile_outputs.contains(&arg.name) {
                if self.indexed.contains(&arg.name) || self.uniform.contains(&arg.name) {
                    return Err("tile outputs must be write-only".into());
                }
                arg.layout = Layout::Shaped { rank: 1 };
                String::new()
            } else if let Some(lookup) = self.lookups.get(&arg.name) {
                if self.writes.contains(&lookup.map)
                    || arg.writable
                    || self.direct.contains(&arg.name)
                    || self.neighbours.contains(&arg.name)
                    || self.packed.contains_key(&arg.name)
                    || self.tile_width.is_some()
                {
                    return Err(
                        "optional lookup requires dedicated read-only vector storage".into(),
                    );
                }
                arg.layout = Layout::Shaped { rank: 1 };
                format!(
                    "#[optional_lookup(v_{},{},{})] ",
                    lookup.map, arg.width, lookup.guarded
                )
            } else if arg.rank > 1
                && (arg.width > 1 || arg.writable && self.grids.contains_key(&arg.name))
            {
                if arg.uniform || reduction || self.ordered || self.tile_width.is_some() {
                    return Err("invalid record grid layout".into());
                }
                arg.layout = Layout::Shaped { rank: arg.rank };
                self.record_policy(&arg.name)?
            } else if arg.width > 1 {
                if arg.uniform || reduction {
                    return Err("expected ordinary vector array access".into());
                }
                arg.layout = Layout::Shaped { rank: 1 };
                let mut policy = String::new();
                if let Some(rows) = self.packed.get(&arg.name) {
                    if self.writes.contains(rows)
                        || (arg.writable
                            && (self.direct.contains(&arg.name)
                                || self.neighbours.contains(&arg.name)))
                    {
                        return Err("cannot mix mapped vector writes with other indexing".into());
                    }
                    policy = if self.optional.contains(rows) {
                        format!("#[row_map(v_{rows},1,1)] ")
                    } else {
                        format!("#[scatter(v_{rows})] ")
                    };
                }
                if let Some(reference) = self.extended.get(&arg.name) {
                    let lanes = self.vectors.get(reference).copied().unwrap_or(1);
                    policy.push_str(&format!("#[second_block(v_{reference},{lanes},2)] "));
                }
                if optional_direct {
                    policy.push_str("#[optional] ");
                }
                let marker = if self.direct.contains(&arg.name)
                    || arg.writable && !self.packed.contains_key(&arg.name)
                {
                    "vectors"
                } else {
                    "vector_input"
                };
                format!("{policy}#[{marker}({})] ", arg.width)
            } else if let Some(plan) = self.segmented.get(&arg.name) {
                if self.packed.contains_key(&arg.name)
                    || self.tables.contains_key(&arg.name)
                    || self.direct.contains(&arg.name)
                    || self.spans.contains_key(&arg.name)
                    || self.linear.contains(&arg.name)
                    || arg.uniform
                    || reduction
                    || self.writes.contains(&plan.offsets)
                    || self.writes.contains(&plan.rows)
                {
                    return Err(
                        "a segment requires immutable offsets and rows with a single mapping"
                            .into(),
                    );
                }
                arg.layout = Layout::Shaped { rank: 1 };
                let mut policy = format!("#[segmented(v_{},v_{})] ", plan.offsets, plan.rows);
                if let Some(test) = &plan.required_if {
                    policy.push_str(&format!("#[required_if({test})] "));
                }
                policy
            } else if self.linear.contains(&arg.name) {
                if self.packed.contains_key(&arg.name)
                    || self.tables.contains_key(&arg.name)
                    || arg.uniform
                    || reduction
                {
                    return Err("mixed linear access policy".into());
                }
                arg.layout = Layout::Shaped { rank: 1 };
                String::new()
            } else if self.full_grid.contains(&arg.name) {
                if arg.uniform || reduction || self.packed.contains_key(&arg.name) {
                    return Err("invalid flattened layout".into());
                }
                arg.layout = Layout::Shaped { rank };
                "#[full_grid] ".into()
            } else if let Some(columns) = self.column_tables.get(&arg.name) {
                if self.tables.contains_key(&arg.name)
                    || self.direct.contains(&arg.name)
                    || arg.uniform
                    || reduction
                {
                    return Err("mixed writing through rows and columns".into());
                }
                arg.layout = if columns.height == 0
                    && !columns.selectors.is_empty()
                    && !columns.selectors.values().any(std::ops::Not::not)
                {
                    Layout::GuardedColumns {
                        selectors: columns.selectors.keys().cloned().collect(),
                    }
                } else {
                    Layout::Shaped { rank: 2 }
                };
                let mut policy = format!("#[columns({})] ", columns.height);
                for (selector, optional) in &columns.selectors {
                    let attr = if *optional {
                        "optional_row"
                    } else {
                        "required_row"
                    };
                    policy.push_str(&format!("#[{attr}(v_{selector})] "));
                }
                policy
            } else if let Some(table) = self.tables.get(&arg.name) {
                if self.packed.contains_key(&arg.name)
                    || self.direct.contains(&arg.name)
                    || self.spans.contains_key(&arg.name)
                    || arg.uniform
                    || reduction
                {
                    return Err("incompatible row binding".into());
                }
                let width = table.width;
                let ndim = self.ranks[&arg.name];
                arg.layout = Layout::Shaped { rank: ndim };
                if let Some(origin) = &table.origin {
                    format!("#[offset_table(v_{origin},2,{width})] ")
                } else if let Some(rows) = &table.map {
                    if self.writes.contains(rows) {
                        return Err("a row map must be immutable".into());
                    }
                    let mut extra = String::new();
                    if table.optional && ndim == 1 {
                        extra.push_str("#[optional] ");
                    }
                    if !arg.writable && !self.neighbours.contains(&arg.name) {
                        if let Some(predicate) = &table.required_if {
                            extra.push_str(&format!("#[required_if({predicate})] "));
                        }
                    }
                    format!("{extra}#[row_map(v_{rows},{ndim},{width})] ")
                } else {
                    let optional = table.optional
                        && !arg.writable
                        && !self.neighbours.contains(&arg.name)
                        && self.all_reads_guarded.get(&arg.name) == Some(&true);
                    let marker = if optional { "#[optional] " } else { "" };
                    format!("{marker}#[table({width})] ")
                }
            } else if let Some(rows) = self.packed.get(&arg.name) {
                if self.writes.contains(rows)
                    || self.direct.contains(&arg.name)
                    || arg.uniform
                    || reduction
                    || self.spans.contains_key(&arg.name)
                {
                    return Err(
                        "a packed map must be immutable and cannot alias direct writes".into(),
                    );
                }
                arg.layout = Layout::Packed {
                    rows: rows.clone(),
                    unique: arg.writable,
                };
                let policy = if arg.writable { "scatter" } else { "gather" };
                format!("#[{policy}(v_{rows})] ")
            } else if self.exclude.is_some()
                && arg.array
                && !arg.writable
                && arg.rank == 1
                && !arg.uniform
                && slots.is_none()
                && !self.indexed.contains(&arg.name)
                && !self.ranges.has_reads(&arg.name)
            {
                // An excluded reduction can leave an entirely unused scalar
                // counter in the variant's ABI. It has no per-lane extent.
                arg.layout = Layout::Shaped { rank: 1 };
                "#[independent(1)] ".into()
            } else if optional_direct
                || (self.optional.contains(&arg.name)
                    && !self.direct.contains(&arg.name)
                    && !arg.writable)
            {
                arg.layout = Layout::Optional;
                "#[optional] ".into()
            } else if arg.uniform && self.allow_checked && arg.rank == 1 && arg.width == 1 {
                // A Warp read at index zero accepts a larger, nonempty buffer.
                // Preserve the exact scalar contract of native #[uniform].
                arg.layout = Layout::Shaped { rank: 1 };
                "#[minimum(1)] #[independent(1)] ".to_owned()
            } else if arg.uniform {
                "#[uniform] ".to_owned()
            } else if let Some((count, bounded)) = self.spans.get(&arg.name) {
                if arg.writable {
                    return Err("a range input cannot be written".into());
                }
                if *bounded
                    && arg.rank == 1
                    && arg.width == 1
                    && !self.direct.contains(&arg.name)
                    && !self.neighbours.contains(&arg.name)
                    && slots.is_none()
                    && self.ranges.only_prefix(&arg.name)
                {
                    // Every worker reads the same prefix, independent of launch length.
                    arg.layout = Layout::Shaped { rank: 1 };
                    format!("#[range_input(v_{count})] ")
                } else {
                    format!("#[span(v_{count})] ")
                }
            } else if let (Some(Some(rule)), true) = (
                self.loop_reads.get(&arg.name),
                !arg.writable
                    && !reduction
                    && !self.direct.contains(&arg.name)
                    && self.neighbours.contains(&arg.name),
            ) {
                rule.attribute(arg)
            } else if arg.array
                && !reduction
                && (self.ranks[&arg.name] > 1
                    || self.neighbours.contains(&arg.name)
                    || self.ranks[&arg.name] != rank)
            {
                let ndim = self.ranks[&arg.name];
                let policy = if arg.writable
                    || self.direct.contains(&arg.name) && !self.neighbours.contains(&arg.name)
                {
                    "covers"
                } else {
                    "independent"
                };
                // A neighbour mask can be shorter than the face or
                // edge launch. Its independent dimension checks still
                // apply. Only permit a null binding when every read is
                // dominated by a test of this buffer's leading length.
                arg.layout = if ndim == 1
                    && arg.width == 1
                    && !arg.writable
                    && policy == "independent"
                    && self.all_reads_guarded.get(&arg.name) == Some(&true)
                    && !self.required_lengths.contains_key(&arg.name)
                {
                    Layout::Optional
                } else {
                    Layout::Shaped { rank: ndim }
                };
                if let Some(bounds) = self.shape_cover_bounds(&arg.name, ndim, policy) {
                    bounds
                } else {
                    format!("#[{policy}({ndim})] ")
                }
            } else if rank == 1
                && slots.is_none()
                && !reduction
                && (!arg.writable
                    || (arg.width == 1
                        && self.direct.contains(&arg.name)
                        && !self.optional.contains(&arg.name)))
            {
                if let Some(Some(predicate)) = self.conditional_access.get(&arg.name) {
                    arg.layout = Layout::Optional;
                    format!("#[required_if({predicate})] ")
                } else if shape_only {
                    arg.layout = Layout::Shaped { rank: 1 };
                    "#[independent(1)] ".into()
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            // The finalizer receives a scalar for one complete logical tile.
            // Its Rust launcher checks the post-fold dimensions.
            if self.tile_width.is_some() && self.single && arg.writable {
                arg.layout = Layout::Shaped { rank: 1 };
            }
            let required = self.required_lengths.get(&arg.name).copied().unwrap_or(1);
            if let Some(channels) = self.reductions.get(&arg.name) {
                if slots.is_some() || self.lengths.contains(&arg.name) {
                    signature.push(format!(
                        "#[minimum({required})] #[independent(1)] v_{}: &[{}]",
                        arg.name, arg.ty
                    ));
                }
                for slot in channels.keys() {
                    let prefix = if self.fusing {
                        "#[reduction_channel] "
                    } else {
                        ""
                    };
                    signature.push(format!("{prefix}v___gpu_acc_{slot}_{}:{ty}", arg.name));
                }
            } else {
                let prefix = if slots.is_some() && required > 1 {
                    format!("#[minimum({required})] ")
                } else {
                    String::new()
                };
                let mut checks = prefix;
                checks.push_str(&self.range_checks(arg)?);
                if arg.width == 1 && !arg.writable && self.grids.contains_key(&arg.name) {
                    checks.push_str(&self.record_policy(&arg.name)?);
                }
                checks.push_str(&self.selection_checks(&arg.name)?);
                checks.push_str(&self.gather_checks(&arg.name)?);
                checks.push_str(&self.orientation_checks(&arg.name)?);
                if let Some(n) = self.lane_limits.remove(&arg.name) {
                    if arg.writable || arg.ty != "u8" || !arg.array {
                        return Err("vector selectors require an immutable byte array".into());
                    }
                    checks.push_str(&format!("#[lane_limit({n})] "));
                }
                for (input, rank, axis) in &self.stride_axes {
                    if *input == arg.name {
                        checks.push_str(&format!("#[positive_axis({rank},{axis})] "));
                    }
                }
                if let Some(fold) = &self.grouped {
                    if fold.width == arg.name {
                        checks.push_str(&format!("#[fold_span(v_{})] ", fold.span));
                    }
                }
                if self.tile_width.as_ref() == Some(&arg.name) {
                    checks.push_str(if self.partial_tile {
                        "#[tile_tail] "
                    } else {
                        "#[tile_width] "
                    });
                }
                if let Some(n) = self.index_limits.get(&arg.name) {
                    checks.push_str(&format!("#[index_limit({n})] "));
                }
                // The CPU launcher can hand a worker exclusive ownership of its
                // own scalar. Exclude offsets, reductions, mapped and batched
                // launches and all optional or shape-dependent outputs.
                if arg.writable
                    && rank == 1
                    && arg.array
                    && arg.rank == 1
                    && arg.width == 1
                    && arg.layout == Layout::Direct
                    && self.direct.contains(&arg.name)
                    && self.writes.all.len() == 1
                    && checks.is_empty()
                    && uniform.is_empty()
                    && !self.neighbours.contains(&arg.name)
                    && !self.single
                    && !self.ordered
                    && !self.checked_single
                    && !self.ordered_checked
                    && !self.expanded
                    && !self.fusing
                    && span.is_none()
                    && self.grouped.is_none()
                    && self.scatter.is_none()
                    && self.combine.is_none()
                    && self.tile_width.is_none()
                    && self.append_plan.is_none()
                    && self.reductions.is_empty()
                {
                    checks.push_str("#[cpu_point] ");
                }
                signature.push(format!("{checks}{uniform}v_{}: {ty}", arg.name));
            }
            arg.uniform |= reduction;
        }
        if self.finite.pending() {
            return Err("unvalidated shifted write".into());
        }
        if !self.sweeps.selections.is_empty() {
            return Err("line selection cannot be validated on this mapping".into());
        }
        if !self.lane_limits.is_empty() {
            return Err("vector selector cannot be validated on this mapping".into());
        }
        if self.fusing {
            if self.reductions.is_empty() {
                return Err("empty fused reduction".into());
            }
            body = self.fused_body(&arguments, &body);
        }
        let outer_name = name.clone();
        if span.is_some() {
            if self.single || self.tile_width.is_some() || self.exclude.is_some() {
                return Err("incompatible batched mapping".into());
            }
            name = format!("__batched_{name}");
        }
        let ordered_name = name.clone();
        if self.checked_single {
            signature.push("#[serial_array(1,1)] #[minimum(1)] v___gpu_error:&mut [i32]".into());
            name = format!("__checked_{name}");
        } else if self.ordered_checked {
            signature.push("#[ordered_target] #[minimum(1)] v___gpu_error:&mut [i32]".into());
            name = format!("__checked_{name}");
        }
        let wrapper = !self.reductions.is_empty();
        let kernel_name = if let Some(plan) = &self.append_plan {
            plan.signature(&mut signature);
            format!("__select_{name}")
        } else if !wrapper {
            name.clone()
        } else {
            format!("__map_{name}")
        };
        let mode = if self.ordered {
            "(ordered)"
        } else if self.single {
            "(single)"
        } else if rank == 1 {
            ""
        } else {
            "(exact)"
        };
        let mut rust=format!("#[gpu_execution::kernel{mode}]\n#[allow(non_snake_case,unused_variables,unused_mut,unused_parens,unused_assignments)]\npub fn {kernel_name}({}) {{\n{body}}}\n",signature.join(", "));
        if let Some(plan) = &self.append_plan {
            rust.push_str(&plan.wrapper(&name, &arguments));
        } else if self.exclude.is_some() {
            if wrapper {
                return Err("specialization still requires a reduction".into());
            }
            rust = rust.replacen("pub fn ", "fn ", 1);
        } else if wrapper {
            let fast = self.without_reduction(f, &arguments);
            let mut shortcut = String::new();
            if let Some((predicate, entry)) = fast {
                rust.push_str(&entry.rust);
                let mut args = String::new();
                for a in &arguments {
                    args.push_str(&format!(",v_{}", a.name));
                }
                shortcut = format!(
                    "if {predicate} {{return {}(device,dim{args});}}\n",
                    entry.name
                );
            }
            rust.push_str(&self.reduction_wrapper(&name, rank, &arguments, &shortcut));
        }
        if self.checked_single {
            rust.push_str(&self.serial_wrapper(&ordered_name, &name, &arguments));
            name = ordered_name;
        } else if self.ordered_checked {
            rust.push_str(&self.ordered_wrapper(&ordered_name, &name, &arguments));
            name = ordered_name;
        }
        if let Some(plan) = span {
            rust.push_str(&plan.launcher(&outer_name, &name, &arguments));
            name = outer_name;
        }
        // The host ABI is part of the registry key even when two functions
        // differ only in their field order or unused arguments.
        for arg in &arguments {
            if let Some(field) = &arg.field {
                rust.push_str(&format!(
                    "// field {}.{} of {}\n",
                    arg.position, field, a.args.len()
                ));
            }
        }
        syn::parse_file(&rust).map_err(|e| format!("invalid Rust translation: {e}"))?;
        let mut tile_width = None;
        if let Some(width) = &self.tile_width {
            for a in &arguments {
                if &a.name == width && a.field.is_none() {
                    tile_width = Some(a.position);
                }
            }
            if tile_width.is_none() {
                return Err("expected explicit tile width".into());
            }
        }
        let mut parameters = Vec::new();
        for parameter in &a.args {
            parameters.push(parameter.def.arg.to_string());
        }
        // A read-only rank-1 input that is only ever read while an optional
        // sibling length guard is nonzero never needs to be bound when that
        // sibling is None. Host length metadata stays unchanged.
        if self.generic.is_none() && !self.checked {
            let optional_guards: HashSet<String> = arguments
                .iter()
                .filter(|g| {
                    g.array
                        && !g.writable
                        && g.rank == 1
                        && g.field.is_none()
                        && matches!(g.layout, Layout::Optional)
                })
                .map(|g| g.name.clone())
                .collect();
            for a in &mut arguments {
                if a.array
                    && !a.writable
                    && a.rank == 1
                    && a.width == 1
                    && a.field.is_none()
                    && !a.uniform
                    && matches!(a.layout, Layout::Shaped { rank: 1 })
                    && !self.required_lengths.contains_key(&a.name)
                    && !self.lengths.contains(&a.name)
                    && !self.reductions.contains_key(&a.name)
                {
                    if let Some(Some(guards)) = self.sibling_guards.get(&a.name) {
                        if guards
                            .iter()
                            .any(|name| name != &a.name && optional_guards.contains(name))
                        {
                            a.layout = Layout::Optional;
                        }
                    }
                }
            }
        }
        // Named command parameters and declared ranks participate in the
        // dispatch identity even if the scalar arithmetic is unchanged.
        rust.push_str(&format!("// parameters {parameters:?}\n"));
        for arg in &arguments {
            rust.push_str(&format!(
                "// binding {} {} {} {} {:?}\n",
                arg.position, arg.rank, arg.width, arg.uniform, arg.layout
            ));
        }
        let mut indirect = rank == 1
            && !self.checked_single
            && !self.ordered
            && self.scatter.is_none()
            && self.reductions.is_empty()
            && self.append_plan.is_none()
            && !self.expanded
            && self.grouped.is_none()
            && self.combine.is_none()
            && tile_width.is_none()
            && self.segments.is_none()
            && self.positive.is_empty()
            && self.index_limits.is_empty();
        for a in &arguments {
            if a.array
                && (a.rank != 1
                    || a.uniform
                    || a.layout != Layout::Direct
                    || self.required_lengths.get(&a.name).copied().unwrap_or(0) > 1)
            {
                indirect = false;
            }
        }
        Ok(Translation {
            factory: None,
            transfer: None,
            indirect,
            parameters,
            single: self.single,
            ordered: self.ordered,
            checked: false,
            checked_cpu_blocks: false,
            aliases: vec![],
            requires_empty,
            tile_width,
            scalar_tiles: Default::default(),
            partial_tile: self.partial_tile,
            fixed_tile,
            generic: self.generic,
            float32: None,
            dtype_variants: Vec::new(),
            primal: None,
            arity: a.args.len(),
            name,
            rank,
            arguments,
            rust,
        })
    }

    // CubeCL 0.11 lacks continue. Lower it into an iteration-local flag,
    // guarding only the remainder of the affected loop, including branches.
    fn loop_body(&mut self, stmts: &[Stmt]) -> Result<String> {
        self.loop_depth += 1;
        let depth = self.loop_depth;
        let read_start = self.order.scope();
        let mut body = self.statements(stmts)?;
        self.order.back_edge(read_start, &self.writes.all);
        if flow::Effects::of(stmts).continues {
            body.insert_str(0, &format!("let mut __gpu_skip{depth}=false;\n"));
        }
        if self.return_value.is_some() && values::returns(stmts) {
            body.push_str(&format!("if __gpu_done{} {{break;}}\n", self.depth));
        }
        self.loop_depth -= 1;
        Ok(body)
    }
    fn statements(&mut self, stmts: &[Stmt]) -> Result<String> {
        let mut code = String::new();
        let skip = format!("__gpu_skip{}", self.loop_depth);
        let mark = format!("{skip} = true;");
        let mut guarded = false;
        let returned = format!("__gpu_done{}", self.depth);
        let exit = format!("{returned} = true;");
        let mut after_return = false;
        let mut facts = guards::Facts::default();
        let mut consumed = false;
        for (position, s) in stmts.iter().enumerate() {
            if consumed {
                consumed = false;
                facts.invalidate(s);
                continue;
            }
            self.line = self.lines.unwrap().line(s);
            self.intervals.statement = s.start().to_usize();
            let leader = match s {
                Stmt::If(test) => self.leader(test)?,
                _ => None,
            };
            let stmt = if let Some(record) = self.select_record(s, stmts.get(position + 1))? {
                consumed = true;
                record
            } else if let Some(store) = leader {
                store
            } else {
                match s {
                    Stmt::Return(r) if self.return_value.is_some() => self.capture_return(
                        r.value.as_deref().ok_or("expected helper return value")?,
                    )?,
                    Stmt::Return(r) if r.value.is_none() && self.local_return => {
                        if self.loop_depth > 0 {
                            return Err("procedure return inside a loop".into());
                        }
                        exit.clone()
                    }
                    Stmt::Return(r) if r.value.is_none() => "return;".into(),
                    Stmt::Assign(a) if a.targets.len() == 1 => {
                        if self.ordered && position > 0 {
                            match self.append(stmts.get(position - 1), a)? {
                                Some(code) => code,
                                None => self.assign(&a.targets[0], &a.value, None)?,
                            }
                        } else {
                            self.assign(&a.targets[0], &a.value, None)?
                        }
                    }
                    Stmt::AugAssign(a) => self.assign(&a.target, &a.value, Some(a.op))?,
                    Stmt::If(test)
                        if self.exclude.is_some()
                            && self.scalar_test(&test.test) == self.exclude =>
                    {
                        self.statements(&test.body)?
                    }
                    Stmt::If(test) => {
                        let guard = self.nonnegative_guard(&test.test);
                        if let Some((node, _)) = &guard {
                            self.guard_read = Some(*node);
                        }
                        let cond = self.condition(&test.test)?;
                        self.guard_read = None;
                        let before = self.locals.clone();
                        facts.restore(&test.test, &mut self.locals);
                        let mut inserted = None;
                        if let Some((_, slot)) = guard {
                            if self.nonnegative.insert(slot.clone()) {
                                inserted = Some(slot);
                            }
                        }
                        let outer = self.branch.clone();
                        let predicate = self.uniform_test(&test.test);
                        self.branch = match (&outer, &predicate) {
                            (Some(a), Some(b)) => Some(format!("({a}) && ({b})")),
                            _ => outer.clone().or(predicate.clone()),
                        };
                        let blocks = self.extra_rows.clone();
                        self.assume_second_block(&test.test);
                        let row_guards = self.row_guards.clone();
                        self.assume_rows(&test.test);
                        let previous = self.guarded_lengths.clone();
                        self.assume_length(&test.test);
                        let valid = self.bands.nonnegative.clone();
                        self.bands.assume(&test.test);
                        self.finite.assume(&test.test, &mut self.bands.nonnegative);
                        let width = self.width_guard.clone();
                        if let Some(guard) = self.width_guard(&test.test) {
                            self.width_guard = Some(guard);
                        }
                        let added = self.sign_guard(&test.test);
                        let interior = self.sweeps.assume(&test.test);
                        let incoming = self.writes.reaching.clone();
                        let can_exit = self.depth == 0 && self.loop_depth == 0 && !self.expanded;
                        let outer_shape_bounds = self.active_shape_bounds.clone();
                        let mut raw_bounds = Vec::new();
                        collect_shape_guards(&test.test, &self.indices, &mut raw_bounds);
                        for (axis, rhs) in raw_bounds {
                            let Expr::Subscript(sub) = rhs else { continue };
                            let Expr::Attribute(attr) = sub.value.as_ref() else { continue };
                            let Some(key) = self.reference(&attr.value) else { continue };
                            let Some(ndim) = self.ranks.get(&key).copied() else { continue };
                            if let Expr::Constant(k) = sub.slice.as_ref() {
                                if let Constant::Int(int) = &k.value {
                                    if let Ok(shape_axis) = int.to_string().parse::<usize>() {
                                        let code = format!("(v_{key}.dimensions({ndim}, &__gpu_shape)?[{shape_axis}] as i64)");
                                        self.active_shape_bounds.push((axis, code));
                                    }
                                }
                            }
                        }
                        let parent_branch = std::mem::replace(&mut self.in_branch, true);
                        let yes = self.statements(&test.body)?;
                        self.in_branch = parent_branch;
                        self.active_shape_bounds = outer_shape_bounds;
                        let then_stores = std::mem::replace(&mut self.writes.reaching, incoming);
                        self.sweeps.restore(interior);
                        if added.is_some() {
                            if let Some(scope) = &mut self.orientation.active {
                                scope.guard = None;
                            }
                        }
                        self.width_guard = width;
                        self.bands.nonnegative = valid;
                        self.guarded_lengths = previous;
                        self.row_guards = row_guards;
                        self.extra_rows = blocks;
                        self.branch = outer.clone();
                        if let Some(slot) = inserted {
                            self.nonnegative.remove(&slot);
                        }
                        let defined = std::mem::replace(&mut self.locals, before.clone());
                        facts.remember(&test.test, &before, &defined);
                        let mut statement = format!("if {cond} {{\n{yes}}}");
                        if !test.orelse.is_empty() {
                            let first = self.reductions.is_empty();
                            if let Some(condition) = predicate {
                                self.branch = Some(if let Some(prefix) = &outer {
                                    format!("({prefix}) && !({condition})")
                                } else {
                                    format!("!({condition})")
                                });
                            }
                            self.in_branch = true;
                            let no = self.statements(&test.orelse)?;
                            self.in_branch = parent_branch;
                            self.branch = outer;
                            if first && !self.reductions.is_empty() {
                                if let Some(predicate) = self.scalar_test(&test.test) {
                                    self.bypass = Some(predicate);
                                }
                            }
                            let other = std::mem::replace(&mut self.locals, before);
                            for (id, ty) in defined {
                                if other.get(&id) == Some(&ty) {
                                    self.locals.insert(id, ty);
                                }
                            }
                            statement.push_str(&format!(" else {{\n{no}}}"));
                        }
                        if can_exit && alias_order::exits(&test.orelse) {
                            self.writes.reaching.clear();
                        }
                        if !(can_exit && alias_order::exits(&test.body)) {
                            self.writes.reaching.extend(then_stores);
                        }
                        // Branch-local range proofs do not apply at a join.
                        self.clamped.clear();
                        statement
                    }
                    Stmt::For(f) => self.range(f)?,
                    Stmt::While(w) if w.orelse.is_empty() => {
                        let condition_reads = self.order.scope();
                        let test = self.condition(&w.test)?;
                        let before = self.locals.clone();
                        let body = self.loop_body(&w.body)?;
                        self.order.back_edge(condition_reads, &self.writes.all);
                        self.locals = before;
                        format!("while {test} {{\n{body}}}")
                    }
                    Stmt::Break(_) if self.loop_depth > 0 => "break;".into(),
                    Stmt::Continue(_) if self.loop_depth > 0 => mark.clone(),
                    Stmt::Continue(_) if self.expanded && self.local_return => exit.clone(),
                    Stmt::Continue(_) if self.expanded => "return;".into(),
                    Stmt::Expr(e) => self.procedure(&e.value)?,
                    _ => {
                        return Err(
                            "unsupported statement, expected assignment, if or return".into()
                        )
                    }
                }
            };
            facts.invalidate(s);
            if after_return && guarded {
                code.push_str(&format!("if !{returned} && !{skip} {{\n{stmt}}}"));
            } else if after_return {
                code.push_str(&format!("if !{returned} {{\n{stmt}}}"));
            } else if guarded {
                code.push_str(&format!("if !{skip} {{\n{stmt}}}"));
            } else {
                code.push_str(&stmt);
            }
            if self.local_return || self.loop_depth != 0 {
                let effect = flow::Effects::of(std::slice::from_ref(s));
                if self.local_return
                    && (effect.exits || self.expanded && self.loop_depth == 0 && effect.continues)
                {
                    after_return = true;
                }
                if self.loop_depth != 0 && effect.continues {
                    guarded = true;
                }
            }
            code.push('\n');
        }
        Ok(code)
    }
}

/// Discover source files without following project symlinks, build outputs
/// or virtual environments. Supplying a single file also supports .warp.
pub fn sources(path: &std::path::Path) -> Result<Vec<std::path::PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_owned()]);
    }
    let mut files = vec![];
    for entry in std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.')
            || matches!(
                name.as_ref(),
                "target" | "venv" | "__pycache__" | "site-packages" | "node_modules"
            )
        {
            continue;
        }
        let ty = entry.file_type().map_err(|e| e.to_string())?;
        if ty.is_dir() {
            files.extend(sources(&entry.path())?);
        } else if ty.is_file() && (name.ends_with(".py") || name.ends_with(".warp")) {
            files.push(entry.path());
        }
    }
    files.sort();
    Ok(files)
}
#[cfg(test)]
mod scalar_binding_cache_tests {
    use super::*;

    #[test]
    fn cached_scalar_bindings_match_uncached_and_invalidate_on_raw_change() {
        let dir = std::env::temp_dir().join(format!("warp-import-globals-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("module_kernel.py");
        std::fs::write(&file, b"# test
").unwrap();
        let canonical = file.canonicalize().unwrap().to_string_lossy().into_owned();
        let raw1 = format!(r#"{{"{canonical}": {{"COUNT": "7", "SCALE": "0.25"}}}}"#);
        let raw2 = format!(r#"{{"{canonical}": {{"COUNT": "9", "SCALE": "0.5"}}}}"#);

        let uncached = scalar_bindings_uncached(&file, raw1.as_ref()).unwrap();
        let cached1 = scalar_bindings_cached(&file, raw1.as_ref()).unwrap();
        let cached1_again = scalar_bindings_cached(&file, raw1.as_ref()).unwrap();
        assert_eq!(cached1.len(), uncached.len());
        assert_eq!(cached1.len(), 2);
        assert!(matches!(cached1.get("COUNT"), Some(ScalarBinding::Int(7))));
        assert!(matches!(cached1.get("SCALE"), Some(ScalarBinding::Float(x)) if *x == 0.25));
        assert!(matches!(cached1_again.get("COUNT"), Some(ScalarBinding::Int(7))));

        let cached2 = scalar_bindings_cached(&file, raw2.as_ref()).unwrap();
        assert!(matches!(cached2.get("COUNT"), Some(ScalarBinding::Int(9))));
        assert!(matches!(cached2.get("SCALE"), Some(ScalarBinding::Float(x)) if *x == 0.5));

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
