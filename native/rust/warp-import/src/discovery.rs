// SPDX-License-Identifier: AGPL-3.0-only
//! One discovery pass for direct compilation, extensions, strict CLI
//! conversion and inventory. Unlowerable definitions keep a diagnostic.
use super::*;
use ast::Visitor;

/// Resolve imports and detect registered kernels without lowering any
/// numerical bodies. This keeps a cache hit independent of code generation.
pub fn inputs(
    file: &std::path::Path,
    source: &str,
    precision: Option<&str>,
    roots: Option<&str>,
) -> Result<(bool, Vec<Dependency>)> {
    let (found, dependencies, _) = resolve_inputs(file, source, precision, roots)?;
    Ok((found, dependencies))
}

pub fn resolve_inputs(
    file: &std::path::Path,
    source: &str,
    precision: Option<&str>,
    roots: Option<&str>,
) -> Result<(bool, Vec<Dependency>, Resolution)> {
    let (alias, body) = parse_module(source, precision)?;
    let mut imports = super::Imports::read(file, &body, roots)?;
    let mut constants = HashMap::new();
    let mut symbols = Symbols::collect(&body, alias, &mut constants, &HashMap::new());
    symbols.origin = Some(file.to_path_buf());
    imports.attach(&mut symbols, alias, &mut constants);
    // With no prior translations, the registration pass finds every
    // definition. Only their presence matters for a host-only build.
    let mut definitions = Vec::new();
    complete(&body, &SourceLines::new(source), &symbols, &mut definitions);
    let mut dependencies = imports.dependencies;
    let mut resolution = imports.resolution;
    for (_, _, scope) in local_kernels(&body) {
        let local = super::Imports::read(file, &scope, roots)?;
        resolution.extend(local.resolution);
        add_dependencies(&mut dependencies, local.dependencies);
    }
    Ok((!definitions.is_empty(), dependencies, resolution))
}

pub fn path(expr: &Expr) -> String {
    match expr {
        Expr::Name(n) => n.id.to_string(),
        Expr::Attribute(a) => format!("{}.{}", path(&a.value), a.attr),
        Expr::Call(c) => path(&c.func),
        _ => String::new(),
    }
}
#[derive(Default)]
pub struct Imports(HashMap<String, String>);
impl Imports {
    pub fn module(body: &[Stmt]) -> Self {
        let mut result = Self::default();
        result.0.insert("wp".into(), "warp".into());
        for stmt in body {
            match stmt {
                Stmt::Import(v) => {
                    for a in &v.names {
                        if let Some(local) = &a.asname {
                            result.0.insert(local.to_string(), a.name.to_string());
                        }
                    }
                }
                Stmt::ImportFrom(v) => {
                    for a in &v.names {
                        let local = a.asname.as_ref().unwrap_or(&a.name);
                        // A number of host backends explicitly re-export wp.
                        if local.as_str() == "wp" && a.name.as_str() == "wp" {
                            continue;
                        }
                        let module = v.module.as_deref().unwrap_or("");
                        result
                            .0
                            .insert(local.to_string(), format!("{module}.{}", a.name));
                    }
                }
                _ => {}
            }
        }
        result
    }
    pub fn resolve(&self, expr: &Expr) -> String {
        let raw = path(expr);
        let first = raw.split('.').next().unwrap_or("");
        match self.0.get(first) {
            Some(prefix) => format!("{prefix}{}", &raw[first.len()..]),
            None => raw,
        }
    }
}

struct Scan<'a> {
    names: Imports,
    lines: &'a SourceLines,
    known: HashSet<usize>,
    registrations: HashSet<String>,
    prefix: String,
    unsupported: Vec<Finding>,
}
impl Scan<'_> {
    fn definition(&mut self, name: &str, decorators: &[Expr], line: usize, asynchronous: bool) {
        if self.known.contains(&line) {
            return;
        }
        let mut kind = None;
        for dec in decorators {
            let value = self.names.resolve(dec);
            if value == "warp.kernel" || decorator(dec) {
                kind = Some("kernel");
                break;
            }
            if value.ends_with("_kernel") || self.registrations.contains(&path(dec)) {
                kind = Some("custom_kernel");
            }
        }
        let Some(kind) = kind else {
            return;
        };
        let reason = if asynchronous {
            "asynchronous kernel"
        } else if !self.prefix.is_empty() {
            "nested or class kernel"
        } else {
            "conditional, aliased or unrecognized kernel registration"
        };
        self.unsupported.push(Finding {
            name: format!("{}{name}", self.prefix),
            line,
            kind,
            result: Err(format!("line {line}: unsupported {reason}")),
        });
    }
    fn nested(&mut self, name: &str, body: Vec<Stmt>) {
        let pos = self.prefix.len();
        self.prefix.push_str(name);
        self.prefix.push('.');
        for stmt in body {
            self.visit_stmt(stmt);
        }
        self.prefix.truncate(pos);
    }
}
impl Visitor for Scan<'_> {
    fn visit_stmt_function_def(&mut self, f: ast::StmtFunctionDef) {
        self.definition(&f.name, &f.decorator_list, self.lines.line(&f), false);
        self.nested(&f.name, f.body);
    }
    fn visit_stmt_async_function_def(&mut self, f: ast::StmtAsyncFunctionDef) {
        self.definition(&f.name, &f.decorator_list, self.lines.line(&f), true);
        self.nested(&f.name, f.body);
    }
    fn visit_stmt_class_def(&mut self, c: ast::StmtClassDef) {
        self.nested(&c.name, c.body);
    }
}
pub(super) fn complete(
    body: &[Stmt],
    lines: &SourceLines,
    symbols: &Symbols<'_>,
    findings: &mut Vec<Finding>,
) {
    let mut scan = Scan {
        names: Imports::module(body),
        lines,
        known: HashSet::new(),
        registrations: symbols.registrations.keys().cloned().collect(),
        prefix: String::new(),
        unsupported: Vec::new(),
    };
    for item in &*findings {
        scan.known.insert(item.line);
    }
    for s in body {
        scan.visit_stmt(s.clone());
    }
    findings.extend(scan.unsupported);
    findings.sort_by_key(location);
}
fn location(f: &Finding) -> usize {
    f.line
}

/// Direct lexical definitions have their own import scope. Keep it separate
/// from the module so two host functions can use the same local alias.
pub(super) fn local_kernels(
    body: &[Stmt],
) -> impl Iterator<Item = (&ast::StmtFunctionDef, &ast::StmtFunctionDef, Vec<Stmt>)> {
    body.iter().flat_map(move |stmt| {
        let outer = match stmt {
            Stmt::FunctionDef(f) if !f.decorator_list.iter().any(decorator) => Some(f),
            _ => None,
        };
        outer.into_iter().flat_map(move |outer| {
            outer.body.iter().enumerate().filter_map(move |(i, stmt)| {
                let Stmt::FunctionDef(kernel) = stmt else {
                    return None;
                };
                if !kernel.decorator_list.iter().any(decorator) {
                    return None;
                }
                let mut scope = body.to_vec();
                scope.extend(
                    outer.body[..i]
                        .iter()
                        .filter(|s| matches!(s, Stmt::Import(_) | Stmt::ImportFrom(_)))
                        .cloned(),
                );
                Some((outer, kernel, scope))
            })
        })
    })
}

pub(super) fn add_dependencies(deps: &mut Vec<Dependency>, extra: Vec<Dependency>) {
    if deps.is_empty() {
        *deps = extra;
    } else {
        for dep in extra {
            if !deps.iter().any(|known| known.path == dep.path) {
                deps.push(dep);
            }
        }
    }
}
