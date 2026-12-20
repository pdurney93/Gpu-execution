// SPDX-License-Identifier: AGPL-3.0-only
//! Static inventory. Absence of execution evidence is unknown, never a pass.
use super::audit_path;
use rustpython_parser::{
    ast::{self, Expr, Ranged, Stmt, Visitor},
    Parse,
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::Path,
    process::Command,
};
use warp_import::{sources, Result};

type Counts = BTreeMap<String, usize>;
fn add(map: &mut Counts, key: &str) {
    *map.entry(key.into()).or_default() += 1;
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn path(expr: &Expr) -> String {
    match expr {
        Expr::Name(n) => n.id.to_string(),
        Expr::Attribute(a) => format!("{}.{}", path(&a.value), a.attr),
        Expr::Call(c) => path(&c.func),
        _ => String::new(),
    }
}
fn category(name: &str) -> &'static str {
    if name.starts_with("atomic_") {
        "atomic"
    } else if name.starts_with("tile") {
        "tile"
    } else if name.starts_with("capture")
        || name.starts_with("ScopedCapture")
        || name.starts_with("Graph")
    {
        "graph"
    } else if name.starts_with("array")
        || name.starts_with("indexedarray")
        || name.starts_with("fabricarray")
    {
        "array"
    } else if matches!(
        name,
        "kernel"
            | "func"
            | "overload"
            | "func_native"
            | "struct"
            | "constant"
            | "Kernel"
            | "Function"
    ) {
        "registration"
    } else if matches!(
        name,
        "min"
            | "max"
            | "sqrt"
            | "pow"
            | "log"
            | "exp"
            | "tan"
            | "tanh"
            | "sin"
            | "cos"
            | "abs"
            | "clamp"
            | "floor"
            | "ceil"
            | "isnan"
            | "isinf"
            | "isfinite"
            | "dot"
            | "norm"
            | "length"
            | "select"
            | "where"
            | "round"
            | "sign"
            | "mod"
            | "lerp"
            | "log2"
            | "exp2"
            | "acos"
            | "asin"
            | "atan2"
    ) {
        "math"
    } else {
        "other"
    }
}
#[derive(Default)]
struct Inventory<'a> {
    file: String,
    source: &'a str,
    lines: warp_import::SourceLines,
    prefix: String,
    current: Option<usize>,
    in_device: bool,
    aliases: BTreeMap<String, String>,
    items: Vec<Value>,
    dependencies: Vec<BTreeSet<String>>,
    operations: BTreeMap<String, Counts>,
    counts: Counts,
    status: BTreeMap<usize, Option<String>>,
    stamps: BTreeMap<usize, String>,
    ordered: std::collections::BTreeSet<usize>,
    empty: BTreeMap<usize, String>,
    issues: Vec<Value>,
    registrations: Vec<Value>,
    imports: BTreeMap<String, Vec<String>>,
}
impl Inventory<'_> {
    fn line(&self, node: &impl Ranged) -> usize {
        self.lines.line(node)
    }
    fn resolve(&self, expr: &Expr) -> String {
        let raw = path(expr);
        let first = raw.split('.').next().unwrap_or("");
        if let Some(prefix) = self.aliases.get(first) {
            format!("{prefix}{}", &raw[first.len()..])
        } else {
            raw
        }
    }
    fn record(&mut self, kind: &str, name: &str, line: usize) -> usize {
        add(&mut self.counts, kind);
        let id = self.items.len();
        self.items.push(json!({"kind":kind,"file":self.file,"name":format!("{}{name}",self.prefix),"line":line}));
        self.dependencies.push(BTreeSet::new());
        id
    }
    fn operation(&mut self, group: &str, name: &str) {
        add(self.operations.entry(group.into()).or_default(), name);
    }
    fn visit_module(&mut self, body: Vec<Stmt>) {
        self.aliases.clear();
        self.aliases.insert("wp".into(), "warp".into());
        for s in &body {
            match s {
                Stmt::Import(v) => {
                    for a in &v.names {
                        if let Some(local) = &a.asname {
                            self.aliases.insert(local.to_string(), a.name.to_string());
                        }
                    }
                }
                Stmt::ImportFrom(v) => {
                    for a in &v.names {
                        let local = a.asname.as_ref().unwrap_or(&a.name);
                        // Project backends frequently re-export the Warp module as wp.
                        if local.as_str() == "wp" && a.name.as_str() == "wp" {
                            continue;
                        }
                        let module = v.module.as_deref().unwrap_or("");
                        self.aliases
                            .insert(local.to_string(), format!("{module}.{}", a.name));
                    }
                }
                Stmt::Assign(v) => {
                    for t in &v.targets {
                        let name = path(t);
                        if !name.is_empty()
                            && name == name.to_uppercase()
                            && !matches!(v.value.as_ref(), Expr::Call(c) if self.resolve(&c.func)=="warp.constant")
                        {
                            self.record("module_constant_candidate", &name, self.line(s));
                        }
                    }
                }
                _ => {}
            }
        }
        for s in body {
            self.visit_stmt(s);
        }
    }
}
impl Visitor for Inventory<'_> {
    fn visit_stmt_function_def(&mut self, mut f: ast::StmtFunctionDef) {
        let mut kind = None;
        let mut decorators = vec![];
        for dec in &f.decorator_list {
            let value = self.resolve(dec);
            match value.as_str() {
                "warp.kernel" => kind = Some("kernel"),
                "warp.func" => kind = Some("helper"),
                "warp.func_native" => kind = Some("native"),
                other if other.ends_with("_kernel") && kind.is_none() => {
                    kind = Some("custom_kernel")
                }
                _ => {}
            }
            decorators.push(value);
        }
        let previous = (self.current, self.in_device);
        let line = self.line(&f);
        if kind.is_none() && self.status.contains_key(&line) {
            kind = Some("custom_kernel");
        }
        if let Some(kind) = kind {
            let id = self.record(kind, &f.name, line);
            self.items[id]["decorators"] = json!(decorators);
            let mut params = vec![];
            for arg in f
                .args
                .posonlyargs
                .iter()
                .chain(&f.args.args)
                .chain(&f.args.kwonlyargs)
            {
                if let Some(ty) = &arg.def.annotation {
                    let label = self.source[ty.range()].to_string();
                    params.push(json!({"name":arg.def.arg.as_str(),"type":label}));
                    if label.contains("array") {
                        self.operation("layout", &label);
                    }
                }
            }
            self.items[id]["parameters"] = json!(params);
            if kind == "kernel" || kind == "custom_kernel" {
                add(&mut self.counts, "discovered");
                add(&mut self.counts, "parsed");
                let finding = self.status.remove(&line);
                let translated = matches!(finding, Some(None));
                if translated {
                    add(&mut self.counts, "translated");
                    self.items[id]["translation_id"] = json!(self.stamps.remove(&line));
                    let mode = if self.ordered.contains(&line) {
                        "ordered"
                    } else {
                        "standard"
                    };
                    add(&mut self.counts, mode);
                    self.items[id]["execution_mode"] = json!(mode);
                    if let Some(arg) = self.empty.remove(&line) {
                        add(&mut self.counts, "requires_empty");
                        self.items[id]["requires_empty"] = json!(arg);
                    }
                }
                let issue = match finding {
                    Some(issue) => issue,
                    None => {
                        Some("custom, aliased or nested registration is not translated".to_string())
                    }
                };
                self.items[id]["status"] = json!({"discovered":true,"parsed":true,"translated":translated,
                    "compiled":null,"executed":null,"validated":null,"diagnostic":issue});
            }
            self.current = Some(id);
            self.in_device = true;
        } else {
            self.current = None;
            self.in_device = false;
        }
        let len = self.prefix.len();
        self.prefix.push_str(&f.name);
        self.prefix.push('.');
        for stmt in std::mem::take(&mut f.body) {
            self.visit_stmt(stmt);
        }
        self.prefix.truncate(len);
        (self.current, self.in_device) = previous;
        self.generic_visit_stmt_function_def(f);
    }
    fn visit_stmt_class_def(&mut self, c: ast::StmtClassDef) {
        for d in &c.decorator_list {
            if self.resolve(d) == "warp.struct" {
                self.record("struct", &c.name, self.line(&c));
            }
        }
        let len = self.prefix.len();
        self.prefix.push_str(&c.name);
        self.prefix.push('.');
        self.generic_visit_stmt_class_def(c);
        self.prefix.truncate(len);
    }
    fn visit_expr_call(&mut self, c: ast::ExprCall) {
        let callee = self.resolve(&c.func);
        if let Some(i) = self.current {
            if !callee.is_empty() {
                self.dependencies[i].insert(callee.clone());
            }
        }
        if let Some(name) = callee.strip_prefix("warp.") {
            let class = category(name);
            self.operation(class, name);
            if !self.in_device {
                self.operation("host_calls", name);
            }
            if class == "registration" {
                add(&mut self.counts, &format!("{name}_calls"));
                self.registrations
                    .push(json!({"file":self.file,"line":self.line(&c),"call":name}));
            }
        } else if !self.in_device
            && matches!(
                callee.rsplit('.').next(),
                Some(
                    "numpy"
                        | "fill_"
                        | "zero_"
                        | "assign"
                        | "reshape"
                        | "flatten"
                        | "view"
                        | "contiguous"
                )
            )
        {
            self.operation("host_method_candidates", callee.rsplit('.').next().unwrap());
        }
        self.generic_visit_expr_call(c);
    }
    fn visit_keyword(&mut self, k: ast::Keyword) {
        self.visit_expr(k.value);
    }
    fn visit_expr_bin_op(&mut self, b: ast::ExprBinOp) {
        if self.in_device {
            self.operation("arithmetic", &format!("{:?}", b.op));
        }
        self.generic_visit_expr_bin_op(b);
    }
}

// RustPython 0.4 predates Python 3.14. Normalize only bare exception
// name lists in host files the parser rejected. Never rewrite kernel input.
fn exception_names(source: &str) -> Option<String> {
    if source.contains("kernel") || source.contains("@wp.") || source.contains("@warp.") {
        return None;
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

pub fn run(root: &Path, out: &Path, build: Option<&str>) -> Result<()> {
    let alias = env::var("WARP_FLOAT").ok();
    let mut inv = Inventory::default();
    let files = sources(root)?;
    let mut texts = vec![];
    for file in &files {
        let mut text = fs::read_to_string(file).map_err(err)?;
        if text.contains("except ") {
            if let Some(fixed) = exception_names(&text) {
                if ast::Suite::parse(&text, "<host>").is_err() {
                    text = fixed;
                    add(&mut inv.counts, "host_exception_syntax_normalized");
                }
            }
        }
        texts.push(text);
    }
    for (file, source) in files.iter().zip(&texts) {
        inv.source = source;
        inv.lines = warp_import::SourceLines::new(source);
        inv.file = if root.is_file() {
            file.file_name().unwrap().to_string_lossy().into_owned()
        } else {
            file.strip_prefix(root).map_err(err)?.display().to_string()
        };
        add(&mut inv.counts, "files");
        match ast::Suite::parse(source, "<inventory>") {
            Ok(body) => {
                inv.status.clear();
                inv.stamps.clear();
                inv.ordered.clear();
                inv.empty.clear();
                if source.contains("kernel") {
                    let report = audit_path(file, source, alias.as_deref())?;
                    for dep in &report.dependencies {
                        if let Ok(relative) = dep.path.strip_prefix(root) {
                            inv.imports
                                .entry(inv.file.clone())
                                .or_default()
                                .push(relative.display().to_string());
                        }
                    }
                    for f in report.findings {
                        if let Ok(t) = &f.result {
                            if let Some(key) = &t.requires_empty {
                                inv.empty.insert(f.line, key.clone());
                            }
                            if t.ordered {
                                inv.ordered.insert(f.line);
                            }
                            inv.stamps
                                .insert(f.line, warp_import::translation_id(&t.rust));
                        }
                        inv.status.insert(f.line, f.result.err());
                    }
                }
                inv.visit_module(body);
            }
            Err(e) => {
                inv.issues
                    .push(json!({"file":inv.file,"parse_error":e.to_string()}));
                for (n, line) in source.lines().enumerate() {
                    if line.trim_start().starts_with("@wp.kernel")
                        || line.trim_start().starts_with("@warp.kernel")
                    {
                        add(&mut inv.counts, "discovered");
                        let id = inv.record("unparsed_kernel", "?", n + 1);
                        inv.items[id]["status"] = json!({"discovered":true,"parsed":false,"translated":false,"compiled":null,"executed":null,"validated":null});
                    }
                }
            }
        }
    }
    let mut compiled = None;
    if let Some(backend) = build {
        let dest = out.with_extension("crate");
        if !matches!(backend, "cpu" | "vulkan") {
            return Err("expected cpu or vulkan".into());
        }
        super::scan(root, false, Some(&dest))?;
        let mut cmd = Command::new("cargo");
        cmd.args(["build", "--manifest-path"])
            .arg(dest.join("Cargo.toml"));
        if backend == "vulkan" {
            cmd.args(["--features", "vulkan"]);
        }
        if cmd.status().map_err(err)?.success() {
            compiled = Some(inv.counts.get("translated").copied().unwrap_or_default());
        } else {
            inv.issues.push(json!({"build_error":"aggregate crate build failed, individual compilation unknown"}));
        }
    }
    for (item, calls) in inv.items.iter_mut().zip(inv.dependencies) {
        if !calls.is_empty() {
            item["calls"] = json!(calls);
        }
        if compiled.is_some() && item["status"]["translated"] == true {
            item["status"]["compiled"] = json!(true);
        }
    }
    let summary = json!({"counts":inv.counts,"compiled":compiled,"executed":null,"validated":null,"file_or_build_errors":inv.issues.len()});
    let package = root.canonicalize().map_err(err)?;
    let package = package.file_name().and_then(std::ffi::OsStr::to_str);
    let mut packages = Vec::new();
    if let Some(roots) = env::var_os("WARP_IMPORT_ROOTS") {
        for root in env::split_paths(&roots) {
            if let Some(name) = root.file_name() {
                packages.push(name.to_string_lossy().into_owned());
            }
        }
    }
    let data = json!({"schema":2,"package":package,"import_roots":packages,"precision_alias":alias,"allow_ordered":env::var("WARP_ORDERED").as_deref()==Ok("1"),"build":build,"summary":summary,"definitions":inv.items,"operations":inv.operations,"registrations":inv.registrations,"package_imports":inv.imports,"issues":inv.issues});
    fs::write(out, serde_json::to_vec_pretty(&data).map_err(err)?).map_err(err)?;
    println!("{summary}");
    if !inv.issues.is_empty() {
        return Err("inventory incomplete, see issues".into());
    }
    Ok(())
}
