// SPDX-License-Identifier: AGPL-3.0-only
//! Resolve static imports in the source package or explicitly named packages. Never
//! follow sys.path, import hooks, wildcard imports or symlinks out of it.
use super::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub struct Dependency {
    pub path: PathBuf,
    pub source: String,
}

#[derive(Default)]
pub struct Audit {
    pub findings: Vec<Finding>,
    /// Additional typed entry points. Do not count these as new kernel definitions.
    pub overloads: Vec<RecordOverload>,
    pub dependencies: Vec<Dependency>,
    pub resolution: Resolution,
}

type Bindings = Vec<(Option<String>, String)>;

pub struct RecordOverload {
    pub parameter: String,
    pub class: String,
    pub origin: PathBuf,
    pub finding: Finding,
}

struct File {
    origin: PathBuf,
    links: Vec<(usize, Bindings)>,
    ast: Vec<Stmt>,
}

// Only follow dependencies referenced from foreign device definitions.
// In particular, a helper module importing its host solver must not pull
// the entire host application into every kernel's invalidation set.
#[derive(Default)]
struct Uses(HashSet<String>);
impl ast::Visitor for Uses {
    // RustPython's generated visitor omits annotations from Arguments.
    fn visit_arguments(&mut self, args: ast::Arguments) {
        for a in args.args {
            if let Some(ty) = a.def.annotation {
                self.visit_expr(*ty);
            }
        }
    }
    fn visit_keyword(&mut self, k: ast::Keyword) {
        self.visit_expr(k.value);
    }
    fn visit_expr_attribute(&mut self, e: ast::ExprAttribute) {
        if let Some(prefix) = qualified(&e.value) {
            self.0.insert(format!("{prefix}.{}", e.attr));
        }
        self.visit_expr(*e.value);
    }
    fn visit_expr_name(&mut self, e: ast::ExprName) {
        self.0.insert(e.id.to_string());
    }
}
impl Uses {
    fn device_names(body: &[Stmt], root: bool, required: &HashSet<String>) -> Self {
        use ast::Visitor;
        let mut uses = Self::default();
        for stmt in body {
            match stmt {
                Stmt::FunctionDef(f)
                    if (root
                        || required.contains(f.name.as_str())
                        || required.contains(&format!("{}.func", f.name)))
                        && f.decorator_list.iter().any(decorator) => {}
                Stmt::FunctionDef(f)
                    if f.decorator_list.len() == 1
                        && warp(&f.decorator_list[0]) == Some("func") => {}
                Stmt::ClassDef(c)
                    if c.decorator_list.len() == 1
                        && warp(&c.decorator_list[0]) == Some("struct") => {}
                Stmt::Assign(_) | Stmt::AnnAssign(_) => {}
                _ => continue,
            }
            uses.visit_stmt(stmt.clone());
        }
        uses
    }
}

#[derive(Default)]
pub(super) struct Imports<'root> {
    files: Vec<File>,
    roots: Vec<(usize, Bindings)>,
    root_ast: &'root [Stmt],
    pub dependencies: Vec<Dependency>,
    pub resolution: Resolution,
}

pub(super) fn qualified(expr: &Expr) -> Option<String> {
    if let Expr::Attribute(a) = expr {
        return Some(format!("{}.{}", qualified(&a.value)?, a.attr));
    }
    Some(ident(expr)?.to_owned())
}

/// Filesystem and configuration inputs that can change a plan without
/// edits to existing sources, including higher-priority modules.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct Resolution {
    packages: BTreeMap<String, PathBuf>,
    markers: BTreeMap<PathBuf, (bool, bool)>,
    candidates: BTreeMap<PathBuf, Option<PathBuf>>,
    variables: BTreeMap<String, Option<[u8; 32]>>,
}

fn python_file(path: &Path) -> Option<PathBuf> {
    let file = path.canonicalize().ok()?;
    file.is_file().then_some(file)
}

fn fingerprint(value: &std::result::Result<String, std::env::VarError>) -> Option<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let bytes = match value {
        Ok(s) => s.as_bytes(),
        Err(std::env::VarError::NotUnicode(s)) => s.as_encoded_bytes(),
        Err(std::env::VarError::NotPresent) => return None,
    };
    Some(Sha256::digest(bytes).into())
}

impl Resolution {
    // Attribute folding can read build-time configuration. Keep only its digest
    // in the persistent discovery index and watch the same keys in Cargo.
    pub(super) fn read_variable(
        &mut self,
        key: &str,
    ) -> Option<std::result::Result<String, std::env::VarError>> {
        if key.is_empty() || key.contains(['\0', '=', '\r', '\n']) {
            return None;
        }
        let value = std::env::var(key);
        self.variables.insert(key.to_owned(), fingerprint(&value));
        Some(value)
    }

    pub fn variables(&self) -> impl Iterator<Item = &str> {
        self.variables.keys().map(String::as_str)
    }

    fn marker(&mut self, root: &Path) -> (bool, bool) {
        let path = root.join("__init__.py");
        *self
            .markers
            .entry(path)
            .or_insert_with_key(|p| (p.is_file(), p.exists()))
    }

    fn local(&mut self, root: &Path, path: PathBuf) -> Option<PathBuf> {
        let file = self
            .candidates
            .entry(path.with_extension("py"))
            .or_insert_with_key(|path| python_file(path));
        file.as_ref().filter(|p| p.starts_with(root)).cloned()
    }

    pub fn extend(&mut self, other: Self) {
        self.packages = other.packages;
        self.markers.extend(other.markers);
        self.candidates.extend(other.candidates);
        self.variables.extend(other.variables);
    }

    pub fn current(&self, roots: Option<&str>) -> bool {
        self.variables
            .iter()
            .all(|(key, digest)| fingerprint(&std::env::var(key)) == *digest)
            && package_roots(roots).is_ok_and(|roots| self.packages == roots)
            && self
                .markers
                .iter()
                .all(|(p, state)| (p.is_file(), p.exists()) == *state)
            && self
                .candidates
                .iter()
                .all(|(p, file)| python_file(p) == *file)
    }
}

fn path_from(
    resolution: &mut Resolution,
    root: &Path,
    dir: &Path,
    module: &str,
    level: usize,
) -> Option<PathBuf> {
    let mut file = dir.to_path_buf();
    if level == 0 {
        let package = root.file_name()?.to_str()?;
        if module == package {
            return Some(root.to_path_buf());
        }
        if let Some(relative) = module.strip_prefix(&format!("{package}.")) {
            return Some(root.join(relative.replace('.', "/")));
        }
        if root != dir || resolution.marker(root).1 {
            return None;
        }
    } else {
        for _ in 1..level {
            file.pop();
        }
    }
    file.push(module.replace('.', "/"));
    Some(file)
}

fn package_roots(roots: Option<&str>) -> Result<BTreeMap<String, PathBuf>> {
    let mut packages = BTreeMap::new();
    if let Some(paths) = roots {
        for supplied in std::env::split_paths(paths) {
            if !supplied.is_absolute() || !supplied.join("__init__.py").is_file() {
                return Err(
                    "WARP_IMPORT_ROOTS expects absolute package directories with __init__.py"
                        .into(),
                );
            }
            let path = supplied.canonicalize().map_err(io_error)?;
            let name = path
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .ok_or("invalid package name")?;
            if packages.insert(name.to_string(), path).is_some() {
                return Err("ambiguous package name in WARP_IMPORT_ROOTS".into());
            }
        }
    }
    Ok(packages)
}

fn package_for<'a>(
    packages: &'a BTreeMap<String, PathBuf>,
    here: &'a Path,
    module: &str,
    level: usize,
) -> Result<&'a Path> {
    if level == 0 {
        if let Some(package) = module.split('.').next() {
            if let Some(selected) = packages.get(package) {
                if here.file_name() == selected.file_name() && here != selected {
                    return Err(format!("cannot shadow the current package {package}"));
                }
                return Ok(selected);
            }
        }
    }
    Ok(here)
}

impl<'root> Imports<'root> {
    pub fn read(path: &Path, body: &'root [Stmt], roots: Option<&str>) -> Result<Self> {
        let packages = package_roots(roots)?;
        let file = path.canonicalize().map_err(io_error)?;
        let mut graph = Self::default();
        let mut visited = BTreeMap::new();
        visited.insert(file.clone(), None);
        graph.roots = graph.discover(&file, body, &packages, &mut visited, 0, HashSet::new())?;
        graph.resolution.packages = packages;
        graph.root_ast = body;
        Ok(graph)
    }

    fn discover(
        &mut self,
        file: &Path,
        body: &[Stmt],
        packages: &BTreeMap<String, PathBuf>,
        visited: &mut BTreeMap<PathBuf, Option<usize>>,
        depth: usize,
        required: HashSet<String>,
    ) -> Result<Vec<(usize, Bindings)>> {
        let dir = file.parent().ok_or("source has no directory")?;
        let mut root = dir;
        while self.resolution.marker(root).0 {
            let Some(parent) = root.parent() else {
                break;
            };
            if !self.resolution.marker(parent).0 {
                break;
            }
            root = parent;
        }
        let mut uses = Uses::device_names(body, depth == 0, &required);
        uses.0.extend(required);
        let mut pending = BTreeMap::<PathBuf, Bindings>::new();
        for stmt in body {
            match stmt {
                Stmt::ImportFrom(import) => {
                    let level = match &import.level {
                        Some(n) => n.to_usize(),
                        None => 0,
                    };
                    let module = match &import.module {
                        Some(m) => m.as_str(),
                        None => "",
                    };
                    let root = package_for(packages, root, module, level)?;
                    let Some(base) = path_from(&mut self.resolution, root, dir, module, level)
                    else {
                        continue;
                    };
                    for item in &import.names {
                        let key = item.name.as_str();
                        if key == "*" {
                            continue;
                        }
                        let alias = item.asname.as_ref().unwrap_or(&item.name).to_string();
                        if depth != 0 && !uses.0.contains(&alias) {
                            continue;
                        }
                        if let Some(p) = self.resolution.local(root, base.join(key)) {
                            pending.entry(p).or_default().push((None, alias));
                        } else if let Some(p) = self.resolution.local(root, base.clone()) {
                            pending
                                .entry(p)
                                .or_default()
                                .push((Some(key.to_owned()), alias));
                        }
                    }
                }
                Stmt::Import(import) => {
                    for item in &import.names {
                        let key = item.name.as_str();
                        if item.asname.is_none() && key.contains('.') {
                            continue;
                        }
                        let alias = item.asname.as_ref().unwrap_or(&item.name).to_string();
                        if depth != 0 && !uses.0.contains(&alias) {
                            continue;
                        }
                        let root = package_for(packages, root, key, 0)?;
                        if let Some(base) = path_from(&mut self.resolution, root, dir, key, 0) {
                            if let Some(p) = self.resolution.local(root, base) {
                                pending.entry(p).or_default().push((None, alias));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let mut links = Vec::new();
        for (path, bindings) in pending {
            // A back-edge has no completed lexical scope yet. An actual
            // reference through that edge remains explicitly unresolved.
            if let Some(known) = visited.get(&path) {
                if let Some(index) = known {
                    links.push((*index, bindings));
                }
                continue;
            }
            if depth >= 12 {
                continue;
            }
            visited.insert(path.clone(), None);
            let source = fs::read_to_string(&path).map_err(io_error)?;
            if let Ok((_, ast)) = parse_module(&source, None) {
                // An explicitly used re-export need not occur in any of the
                // intermediate module's own device functions. Forward the
                // requested spelling, including aliases, into that scope.
                let mut needed = HashSet::new();
                for (name, alias) in &bindings {
                    if let Some(name) = name {
                        if uses.0.contains(alias) {
                            needed.insert(name.clone());
                        }
                    } else {
                        let prefix = format!("{alias}.");
                        for key in &uses.0 {
                            if let Some(field) = key.strip_prefix(&prefix) {
                                needed.insert(field.to_owned());
                            }
                        }
                    }
                }
                let nested = self.discover(&path, &ast, packages, visited, depth + 1, needed)?;
                let index = self.files.len();
                self.files.push(File {
                    origin: path.clone(),
                    links: nested,
                    ast,
                });
                visited.insert(path.clone(), Some(index));
                links.push((index, bindings));
            }
            self.dependencies.push(Dependency { path, source });
        }
        Ok(links)
    }

    pub fn attach<'a>(
        &'a mut self,
        table: &mut Symbols<'a>,
        alias: Option<Ty>,
        constants: &mut HashMap<String, i32>,
    ) {
        let local_names: Vec<_> = self
            .files
            .iter()
            .map(|file| module_attr::requested_names(&file.ast))
            .collect();
        let mut wanted: Vec<BTreeSet<String>> = local_names.clone();
        for (file, names) in self.files.iter().zip(&local_names) {
            for (unit, _) in &file.links {
                wanted[*unit].extend(names.iter().cloned());
            }
        }
        let root_names = module_attr::requested_names(self.root_ast);
        for (unit, _) in &self.roots {
            wanted[*unit].extend(root_names.iter().cloned());
        }

        let mut scopes = Vec::with_capacity(self.files.len());
        for (index, file) in self.files.iter().enumerate() {
            let mut integers = HashMap::new();
            let mut foreign = Symbols::collect(&file.ast, alias, &mut integers, &HashMap::new());
            foreign.origin = Some(file.origin.clone());
            Self::bind(&file.links, &scopes, &mut foreign, &mut integers);
            Self::wrap_kernels(&file.ast, &file.links, &scopes, &mut foreign);
            module_attr::resolve(
                &file.ast,
                &wanted[index],
                &mut foreign.types,
                &mut integers,
                &mut self.resolution,
            );
            scopes.push(std::rc::Rc::new((foreign, integers)));
        }
        Self::bind(&self.roots, &scopes, table, constants);
        Self::wrap_kernels(self.root_ast, &self.roots, &scopes, table);
        module_attr::resolve(
            self.root_ast,
            &root_names,
            &mut table.types,
            constants,
            &mut self.resolution,
        );
    }

    // wp.func(imported_kernel.func) exposes the original Python function
    // with its declaring module's helpers and constants.
    fn wrap_kernels<'a>(
        body: &[Stmt],
        links: &[(usize, Bindings)],
        scopes: &[symbols::Scope<'a>],
        table: &mut Symbols<'a>,
    ) {
        for stmt in body {
            let Stmt::Assign(a) = stmt else { continue };
            let [target] = a.targets.as_slice() else {
                continue;
            };
            let Some(name) = ident(target) else { continue };
            let Expr::Call(call) = &*a.value else {
                continue;
            };
            if warp(&call.func) != Some("func") || !call.keywords.is_empty() {
                continue;
            }
            let [Expr::Attribute(attr)] = call.args.as_slice() else {
                continue;
            };
            if attr.attr.as_str() != "func" {
                continue;
            }
            let Some(path) = qualified(&attr.value) else {
                continue;
            };
            for (unit, names) in links {
                let Some(slot) = table
                    .dependencies
                    .iter()
                    .position(|dep| std::rc::Rc::ptr_eq(dep, &scopes[*unit]))
                else {
                    continue;
                };
                for (original, local) in names {
                    let key = match original {
                        Some(key) if path == *local => key.as_str(),
                        None => match path.strip_prefix(&format!("{local}.")) {
                            Some(key) => key,
                            None => continue,
                        },
                        _ => continue,
                    };
                    if let Some(&f) = table.dependencies[slot].0.kernels.get(key) {
                        table.wrapped.insert(name.into(), (slot, f));
                    }
                }
            }
        }
    }

    fn bind<'a>(
        links: &[(usize, Bindings)],
        scopes: &[symbols::Scope<'a>],
        table: &mut Symbols<'a>,
        constants: &mut HashMap<String, i32>,
    ) {
        for (unit, bindings) in links {
            let (foreign, integers) = scopes[*unit].as_ref();
            let index = table.dependencies.len();
            table.dependencies.push(scopes[*unit].clone());
            for (name, asname) in bindings {
                let mut keys = Vec::new();
                if let Some(key) = name {
                    keys.push((key.clone(), asname.clone()));
                } else {
                    for key in foreign.structs.keys().chain(foreign.helpers.keys()) {
                        keys.push((key.to_string(), format!("{asname}.{key}")));
                    }
                    for key in foreign
                        .types
                        .keys()
                        .chain(foreign.local_shapes.keys())
                        .chain(foreign.constants.keys())
                        .chain(foreign.imported.keys())
                        .chain(foreign.registrations.keys())
                        .chain(integers.keys())
                    {
                        keys.push((key.clone(), format!("{asname}.{key}")));
                    }
                }
                for (original, bound) in keys {
                    if let Some(spec) = foreign.registrations.get(&original) {
                        let mut spec = spec.clone();
                        if spec.scope.is_none() {
                            spec.scope = Some(scopes[*unit].clone());
                        }
                        table.registrations.entry(bound.clone()).or_insert(spec);
                    }
                    if let Some(v) = integers.get(&original) {
                        constants.entry(bound.clone()).or_insert(*v);
                    }
                    if let Some(v) = foreign.types.get(&original) {
                        table.types.entry(bound.clone()).or_insert(*v);
                    }
                    if let Some(v) = foreign.local_shapes.get(&original) {
                        table.local_shapes.entry(bound.clone()).or_insert(*v);
                    }
                    if let Some(v) = foreign.constants.get(&original) {
                        table.constants.entry(bound.clone()).or_insert(*v);
                    }
                    if foreign.structs.contains_key(original.as_str())
                        || foreign.helpers.contains_key(original.as_str())
                    {
                        table.imported.insert(bound, (index, original));
                    } else if let Some((dep, source)) = foreign.imported.get(&original) {
                        // A re-export keeps the declaring module's globals.
                        // The source graph is acyclic and assembled bottom-up.
                        let scope = &foreign.dependencies[*dep];
                        let mut child = table.dependencies.len();
                        for (slot, existing) in table.dependencies.iter().enumerate() {
                            if std::rc::Rc::ptr_eq(existing, scope) {
                                child = slot;
                                break;
                            }
                        }
                        if child == table.dependencies.len() {
                            table.dependencies.push(scope.clone());
                        }
                        table.imported.insert(bound, (child, source.clone()));
                    }
                }
            }
        }
    }
}
fn io_error(err: std::io::Error) -> String {
    err.to_string()
}

impl<'a> Symbols<'a> {
    pub fn has_helper(&self, name: &str) -> bool {
        if let Some((unit, key)) = self.imported.get(name) {
            self.dependencies[*unit]
                .0
                .helpers
                .contains_key(key.as_str())
        } else {
            self.helpers.contains_key(name)
        }
    }
    pub fn structure(&self, name: &str) -> Option<(&'a ast::StmtClassDef, &Self)> {
        if let Some((unit, key)) = self.imported.get(name) {
            let external = &self.dependencies[*unit].0;
            Some((*external.structs.get(key.as_str())?, external))
        } else {
            Some((*self.structs.get(name)?, self))
        }
    }
}
