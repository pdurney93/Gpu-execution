// SPDX-License-Identifier: AGPL-3.0-only
//! Parse NVIDIA Warp source as data. This crate never evaluates a Python
//! statement, imports a module or copies free-form source into generated code.
#![forbid(unsafe_code)]
use rustpython_parser::{
    ast::{self, Constant, Expr, Ranged, Stmt},
    Parse,
};
use std::collections::{HashMap, HashSet};
mod expression;
mod reduction;
mod symbols;
use symbols::{Aliases, Symbols};

pub type Result<T> = std::result::Result<T, String>;
type Ty = &'static str;

/// Typed binding policy shared by the standalone Rust and Python backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Layout {
    Direct,
    Shaped { rank: usize },
    Optional,
    Packed { rows: String, unique: bool },
}

#[derive(Debug, Clone)]
pub struct Argument {
    pub position: usize,
    pub field: Option<String>,
    pub name: String,
    pub layout: Layout,
    pub ty: Ty,
    pub array: bool,
    pub uniform: bool,
    pub writable: bool,
}

#[derive(Debug, Clone)]
pub struct Translation {
    pub arity: usize,
    pub name: String,
    pub rank: usize,
    pub arguments: Vec<Argument>,
    pub rust: String,
}

#[derive(Debug)]
pub struct Finding {
    pub name: String,
    pub line: usize,
    pub result: Result<Translation>,
}

fn line(source: &str, node: &impl Ranged) -> usize {
    source[..node.start().to_usize()]
        .bytes()
        .filter(|&b| b == b'\n')
        .count()
        + 1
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

/// Visit module-level @wp.kernel definitions independently, so an unsupported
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
    let alias = match wp_float {
        Some("f32") => Some("f32"),
        Some("f64") => Some("f64"),
        None => None,
        _ => return Err("WARP_FLOAT must be f32 or f64".into()),
    };
    let ast = ast::Suite::parse(source, "<warp>").map_err(|err| {
        format!(
            "line {}: {}",
            source[..err.offset.to_usize().min(source.len())]
                .lines()
                .count()
                .max(1),
            err.error
        )
    })?;
    let mut constants = globals.clone();
    let symbols = Symbols::collect(&ast, alias, &mut constants);
    Ok(ast
        .iter()
        .filter_map(|s| {
            let Stmt::FunctionDef(f) = s else { return None };
            if !f.decorator_list.iter().any(decorator) {
                return None;
            }
            let start = line(source, f);
            let mut c = Compiler {
                symbols: Some(&symbols),
                source,
                alias,
                constants: constants.clone(),
                line: start,
                ..Default::default()
            };
            let result = c.translate(f).map_err(|e| format!("line {}: {e}", c.line));
            Some(Finding {
                name: f.name.to_string(),
                line: start,
                result,
            })
        })
        .collect())
}

pub fn translate(source: &str, name: &str) -> Result<Translation> {
    let mut matches = audit(source)?.into_iter().filter(|v| v.name == name);
    let result = matches
        .next()
        .ok_or_else(|| format!("no module-level @wp.kernel named {name}"))?;
    if matches.next().is_some() {
        return Err(format!("ambiguous kernel name {name}"));
    }
    result.result
}

fn dtype(expr: &Expr, alias: Option<Ty>, aliases: &Aliases) -> Result<Ty> {
    if let Some(name) = ident(expr) {
        if let Some(&(ty, 0)) = aliases.get(name) {
            return Ok(ty);
        }
    }
    if ident(expr) == Some("WP_FLOAT") {
        return alias.ok_or_else(|| "specify WARP_FLOAT=f64 or f32 to resolve WP_FLOAT".into());
    }
    match (warp(expr), ident(expr)) {
        (Some("float64"), _) => Ok("f64"),
        (Some("float32"), _) | (_, Some("float")) => Ok("f32"),
        (Some("int32"), _) | (_, Some("int")) => Ok("i32"),
        (Some("uint32"), _) => Ok("u32"),
        _ => Err("use explicit wp.float64, wp.float32, wp.int32 or wp.uint32".into()),
    }
}

fn parameter(expr: &Expr, alias: Option<Ty>, aliases: &Aliases) -> Result<(Ty, usize)> {
    if let Some(name) = ident(expr) {
        if let Some(&item) = aliases.get(name) {
            return Ok(item);
        }
    }
    let Expr::Call(call) = expr else {
        return Ok((dtype(expr, alias, aliases)?, 0));
    };
    let mut ndim = match warp(&call.func) {
        Some("array") => None,
        Some("array1d") => Some(1),
        Some("array2d") => Some(2),
        Some("array3d") => Some(3),
        _ => return Err("unsupported array annotation".into()),
    };
    let mut ty = match call.args.as_slice() {
        [] => None,
        [e] => Some(dtype(e, alias, aliases)?),
        _ => return Err("invalid array annotation".into()),
    };
    for kw in &call.keywords {
        match kw.arg.as_ref().map(|v| v.as_str()) {
            Some("dtype") if ty.is_none() => ty = Some(dtype(&kw.value, alias, aliases)?),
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
    Ok((ty.ok_or("array dtype must be explicit")?, rank))
}

#[derive(Default)]
struct Compiler<'a> {
    symbols: Option<&'a Symbols<'a>>,
    depth: u8,
    source: &'a str,
    alias: Option<Ty>,
    line: usize,
    indices: Vec<String>,
    members: HashMap<(String, String), String>,
    arrays: HashMap<String, Ty>,
    ranks: HashMap<String, usize>,
    uniform: HashSet<String>,
    reductions: HashMap<String, &'static str>,
    indexed: HashSet<String>,
    declarations: std::collections::BTreeMap<String, Ty>,
    axes: std::collections::BTreeSet<(String, usize)>,
    locals: HashMap<String, Ty>,
    params: HashSet<String>,
    writes: HashSet<String>,
    neighbours: HashSet<String>,
    constants: HashMap<String, i32>,
    upper_bounds: HashMap<String, String>,
    iterators: HashMap<String, String>,
    spans: HashMap<String, String>,
    single: bool,
    packed: HashMap<String, String>,
    lengths: std::collections::BTreeSet<String>,
    optional: HashSet<String>,
    guarded: HashSet<String>,
    direct: HashSet<String>,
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

impl Compiler<'_> {
    fn translate(&mut self, f: &ast::StmtFunctionDef) -> Result<Translation> {
        let name = checked_name(f.name.as_str())?.to_string();
        if syn::parse_str::<syn::Ident>(&name).is_err() {
            return Err("kernel name conflicts with Rust syntax".into());
        }
        if f.decorator_list.len() != 1 {
            return Err("stacked kernel decorators are unsupported".into());
        }
        if let Expr::Call(c) = &f.decorator_list[0] {
            if !c.args.is_empty()
                || !c.keywords.iter().all(|k| {
                    k.arg
                        .as_ref()
                        .is_some_and(|n| n.as_str() == "enable_backward")
                        && matches!(&k.value,Expr::Constant(v) if v.value==Constant::Bool(false))
                })
            {
                return Err("only forward kernels are supported".into());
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
        if let Some(Stmt::Assign(tid))=stmts.first().filter(|s| matches!(s,Stmt::Assign(a) if a.targets.len()==1 && is_tid(&a.value) && !matches!(a.targets[0],Expr::Subscript(_)))) {
            self.line=line(self.source,tid);
            for e in items(&tid.targets[0]) {
                let id=checked_name(ident(e).ok_or("expected thread index name")?)?.to_string();
                if self.locals.insert(id.clone(),"i32").is_some() {return Err("repeated thread index".into());}
                self.indices.push(id);
            }
            stmts=&stmts[1..];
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
            self.line = line(self.source, &arg.def);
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
            if let Some(key) = ident(annotation) {
                if let Some(class) = self.module().structs.get(key) {
                    arguments.extend(self.flatten(position, &id, class, stmts)?);
                    continue;
                }
            }
            arguments.push(self.argument(position, None, id, annotation)?);
        }
        let mut signature = (0..rank)
            .map(|i| format!("tid_{i}: usize"))
            .collect::<Vec<_>>();
        let mut body = String::new();
        for (i, id) in self.indices.iter().enumerate() {
            signature.push(format!("#[extent({i})] len_{i}: i32"));
            body.push_str(&format!("let v_{id} = tid_{i} as i32;\n"));
        }
        let code = self.statements(stmts)?;
        for (key, t) in &self.declarations {
            let zero = if *t == "bool" {
                "false".to_string()
            } else {
                format!("0{t}")
            };
            body.push_str(&format!("let mut v_{key}={zero};\n"));
        }
        body.push_str(&code);
        for (key, axis) in &self.axes {
            let rank = self.ranks[key];
            signature.push(format!(
                "#[axis(v_{key},{rank},{axis})] size_{key}_{axis}:i32"
            ));
        }
        if self.writes.is_empty() {
            return Err("kernel has no array output".into());
        }
        for name in &self.lengths {
            signature.push(format!("#[length(v_{name})] length_{name}: i32"));
        }
        for arg in &mut arguments {
            arg.writable = self.writes.contains(&arg.name);
            let reduction = self.reductions.contains_key(&arg.name);
            arg.uniform = self.uniform.contains(&arg.name);
            if reduction && (arg.uniform || self.indexed.contains(&arg.name)) {
                return Err(
                    "a reduction target cannot be read or indexed in the same kernel".into(),
                );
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
            if arg.writable && self.neighbours.contains(&arg.name) {
                return Err("in-place neighbour reads are not race-free".into());
            }
            let ty = match (arg.array, arg.writable) {
                (true, true) => format!("&mut [{}]", arg.ty),
                (true, false) => format!("&[{}]", arg.ty),
                _ => arg.ty.into(),
            };
            let uniform = if let Some(rows) = self.packed.get(&arg.name) {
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
            } else if self.optional.contains(&arg.name)
                && !self.direct.contains(&arg.name)
                && !arg.writable
            {
                arg.layout = Layout::Optional;
                "#[optional] ".into()
            } else if arg.uniform {
                "#[uniform] ".to_owned()
            } else if let Some(count) = self.spans.get(&arg.name) {
                if arg.writable {
                    return Err("a range input cannot be written".into());
                }
                format!("#[span(v_{count})] ")
            } else if arg.array
                && !reduction
                && (self.ranks[&arg.name] > 1
                    || self.neighbours.contains(&arg.name)
                    || self.ranks[&arg.name] != rank)
            {
                let ndim = self.ranks[&arg.name];
                let policy = if self.direct.contains(&arg.name) || arg.writable {
                    "covers"
                } else {
                    "independent"
                };
                arg.layout = Layout::Shaped { rank: ndim };
                format!("#[{policy}({ndim})] ")
            } else {
                String::new()
            };
            signature.push(format!("{uniform}v_{}: {ty}", arg.name));
            arg.uniform |= reduction;
        }
        let kernel_name = if self.reductions.is_empty() {
            name.clone()
        } else {
            format!("__map_{name}")
        };
        let mode = if self.single {
            "(single)"
        } else if rank == 1 {
            ""
        } else {
            "(exact)"
        };
        let mut rust=format!("#[gpu_execution::kernel{mode}]\n#[allow(non_snake_case,unused_variables,unused_mut,unused_parens,unused_assignments)]\npub fn {kernel_name}({}) {{\n{body}}}\n",signature.join(", "));
        if !self.reductions.is_empty() {
            rust.push_str(&self.reduction_wrapper(&name, rank, &arguments));
        }
        // The host ABI is part of the registry key even when two functions
        // differ only in their field order or unused arguments.
        for arg in &arguments {
            if let Some(field) = &arg.field {
                rust.push_str(&format!(
                    "// field {}.{field} of {}\n",
                    arg.position,
                    a.args.len()
                ));
            }
        }
        syn::parse_file(&rust).map_err(|e| format!("invalid Rust translation: {e}"))?;
        Ok(Translation {
            arity: a.args.len(),
            name,
            rank,
            arguments,
            rust,
        })
    }

    fn statements(&mut self, stmts: &[Stmt]) -> Result<String> {
        let mut code = String::new();
        for s in stmts {
            self.line = line(self.source, s);
            let stmt = match s {
                Stmt::Return(r) if r.value.is_none() => "return;".into(),
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    self.assign(&a.targets[0], &a.value, None)?
                }
                Stmt::AugAssign(a) => self.assign(&a.target, &a.value, Some(a.op))?,
                Stmt::If(test) => {
                    let (cond, ty) = self.expr(&test.test)?;
                    if ty != "bool" {
                        return Err("expected a boolean condition".into());
                    }
                    let before = self.locals.clone();
                    let yes = self.statements(&test.body)?;
                    let defined = std::mem::replace(&mut self.locals, before.clone());
                    let mut statement = format!("if {cond} {{\n{yes}}}");
                    if !test.orelse.is_empty() {
                        let no = self.statements(&test.orelse)?;
                        let other = std::mem::replace(&mut self.locals, before);
                        for (id, ty) in defined {
                            if other.get(&id) == Some(&ty) {
                                self.locals.insert(id, ty);
                            }
                        }
                        statement.push_str(&format!(" else {{\n{no}}}"));
                    }
                    statement
                }
                Stmt::For(f) => self.range(f)?,
                Stmt::Expr(e) => self.atomic(&e.value)?,
                _ => return Err("unsupported statement, expected assignment, if or return".into()),
            };
            code.push_str(&stmt);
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
