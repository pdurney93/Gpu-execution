// SPDX-License-Identifier: AGPL-3.0-only
//! Statically fold pure module-level constant declarations and a narrow,
//! side-effect-free `__getattr__` attribute lookup. This is abstract constant
//! folding over a small AST fragment, not Python execution: unknown branches,
//! unknown values, loops and arbitrary calls never fold and never fall back to
//! guessing. Only names explicitly requested by annotations or imports and not
//! already bound statically are filled in.
use super::*;
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Debug, PartialEq)]
enum Value {
    Str(String),
    Int(i32),
    Bool(bool),
    None,
    Module(&'static str),
    Dtype(Ty),
    Tuple(Vec<Value>),
}

fn scalar_dtype_name(name: &str) -> Option<Ty> {
    Some(match name {
        "float64" => "f64",
        "float32" => "f32",
        "int32" => "i32",
        "int64" => "i64",
        "uint32" => "u32",
        "uint64" => "u64",
        "uint16" => "u16",
        "int16" => "i16",
        "uint8" => "u8",
        "bool" => "bool",
        _ => return None,
    })
}

fn bool_of(value: Value) -> Option<bool> {
    match value {
        Value::Bool(b) => Some(b),
        _ => None,
    }
}

fn is_module(value: &Expr, env: &HashMap<String, Value>, module: &str) -> bool {
    match value {
        Expr::Name(n) => {
            matches!(
                env.get(n.id.as_str()),
                Some(Value::Module(m)) if *m == module
            ) || (module == "warp" && matches!(n.id.as_str(), "wp" | "warp")
                || module == "numpy" && matches!(n.id.as_str(), "np" | "numpy")
                || module == "os" && n.id.as_str() == "os")
        }
        _ => false,
    }
}

fn bind_import(stmt: &Stmt, env: &mut HashMap<String, Value>) {
    match stmt {
        Stmt::Import(i) => {
            for item in &i.names {
                let module = item.name.as_str();
                let local = item.asname.as_ref().map_or_else(
                    || module.split('.').next().unwrap_or("").to_owned(),
                    ToString::to_string,
                );
                match module {
                    "warp" => {
                        env.insert(local, Value::Module("warp"));
                    }
                    "numpy" => {
                        env.insert(local, Value::Module("numpy"));
                    }
                    "os" => {
                        env.insert(local, Value::Module("os"));
                    }
                    _ => {
                        env.remove(&local);
                    }
                }
            }
        }
        Stmt::ImportFrom(i) => {
            let module = i.module.as_ref().map_or("", |m| m.as_str());
            for item in &i.names {
                let local = item.asname.as_ref().unwrap_or(&item.name).to_string();
                if module == "warp" {
                    if let Some(ty) = scalar_dtype_name(item.name.as_str()) {
                        env.insert(local, Value::Dtype(ty));
                    } else {
                        env.remove(&local);
                    }
                } else {
                    env.remove(&local);
                }
            }
        }
        _ => {}
    }
}

fn eval(expr: &Expr, env: &HashMap<String, Value>, inputs: &mut Resolution) -> Option<Value> {
    use ast::CmpOp;
    match expr {
        Expr::Constant(c) => match &c.value {
            Constant::Str(s) => Some(Value::Str(s.clone())),
            Constant::Int(i) => i.to_string().parse::<i32>().ok().map(Value::Int),
            Constant::Bool(b) => Some(Value::Bool(*b)),
            Constant::None => Some(Value::None),
            _ => None,
        },
        Expr::Name(n) => env.get(n.id.as_str()).cloned(),
        Expr::Tuple(t) => t
            .elts
            .iter()
            .map(|e| eval(e, env, inputs))
            .collect::<Option<Vec<_>>>()
            .map(Value::Tuple),
        Expr::IfExp(i) => match eval(&i.test, env, inputs) {
            Some(Value::Bool(true)) => eval(&i.body, env, inputs),
            Some(Value::Bool(false)) => eval(&i.orelse, env, inputs),
            _ => None,
        },
        Expr::BoolOp(b) => {
            let mut result = true;
            for value in &b.values {
                let current = bool_of(eval(value, env, inputs)?)?;
                match b.op {
                    ast::BoolOp::And => {
                        result = result && current;
                        if !result {
                            return Some(Value::Bool(false));
                        }
                    }
                    ast::BoolOp::Or => {
                        result = result || current;
                        if result {
                            return Some(Value::Bool(true));
                        }
                    }
                }
            }
            Some(Value::Bool(result))
        }
        Expr::UnaryOp(u) => match u.op {
            ast::UnaryOp::Not => bool_of(eval(&u.operand, env, inputs)?).map(|b| Value::Bool(!b)),
            ast::UnaryOp::USub => match eval(&u.operand, env, inputs)? {
                Value::Int(i) => i.checked_neg().map(Value::Int),
                _ => None,
            },
            ast::UnaryOp::UAdd => match eval(&u.operand, env, inputs)? {
                v @ Value::Int(_) => Some(v),
                _ => None,
            },
            _ => None,
        },
        Expr::Compare(c) => {
            if c.ops.len() != c.comparators.len() || c.ops.is_empty() {
                return None;
            }
            let mut left = eval(&c.left, env, inputs)?;
            for (op, right_expr) in c.ops.iter().zip(&c.comparators) {
                let right = eval(right_expr, env, inputs)?;
                let ok = match op {
                    CmpOp::Eq => left == right,
                    CmpOp::NotEq => left != right,
                    CmpOp::Is | CmpOp::IsNot => {
                        if !matches!(left, Value::None) && !matches!(right, Value::None) {
                            return None;
                        }
                        left == right
                    }
                    CmpOp::In | CmpOp::NotIn => match &right {
                        Value::Tuple(items) => items.contains(&left),
                        _ => return None,
                    },
                    _ => return None,
                };
                let truth = if matches!(op, CmpOp::NotEq | CmpOp::IsNot | CmpOp::NotIn) {
                    !ok
                } else {
                    ok
                };
                if !truth {
                    return Some(Value::Bool(false));
                }
                left = right;
            }
            Some(Value::Bool(true))
        }
        Expr::Attribute(a) => {
            if is_module(&a.value, env, "os") && a.attr.as_str() == "environ" {
                return Some(Value::Module("os.environ"));
            }
            let module = match eval(&a.value, env, inputs)? {
                Value::Module(m) => m,
                _ => return None,
            };
            match module {
                "warp" | "numpy" => scalar_dtype_name(a.attr.as_str()).map(Value::Dtype),
                _ => None,
            }
        }
        Expr::Call(c) if c.keywords.is_empty() => {
            if ident(&c.func) == Some("int") && !env.contains_key("int") {
                if let [expr] = c.args.as_slice() {
                    return bool_of(eval(expr, env, inputs)?).map(|v| Value::Int(i32::from(v)));
                }
            }
            let Expr::Attribute(a) = c.func.as_ref() else {
                return None;
            };
            if a.attr.as_str() == "get"
                && matches!(eval(&a.value, env, inputs)?, Value::Module("os.environ"))
            {
                let [key_expr, rest @ ..] = c.args.as_slice() else {
                    return None;
                };
                if rest.len() > 1 {
                    return None;
                }
                let Value::Str(key) = eval(key_expr, env, inputs)? else {
                    return None;
                };
                return match inputs.read_variable(&key)? {
                    Ok(v) => Some(Value::Str(v)),
                    Err(std::env::VarError::NotPresent) => match rest.first() {
                        Some(default) => eval(default, env, inputs),
                        None => Some(Value::None),
                    },
                    Err(std::env::VarError::NotUnicode(_)) => None,
                };
            }
            if a.attr.as_str() == "lower" && c.args.is_empty() {
                if let Value::Str(s) = eval(&a.value, env, inputs)? {
                    return Some(Value::Str(s.to_lowercase()));
                }
            }
            None
        }
        _ => None,
    }
}

// Restrict tables to an adjacent declaration and lookup so intervening
// mutation, aliasing or an exception path cannot change a folded dtype.
fn table_value(
    previous: Option<&Stmt>,
    expr: &Expr,
    env: &HashMap<String, Value>,
    inputs: &mut Resolution,
) -> Option<Value> {
    let Expr::Subscript(index) = expr else {
        return None;
    };
    let Stmt::Assign(decl) = previous? else {
        return None;
    };
    let [target] = decl.targets.as_slice() else {
        return None;
    };
    if ident(target)? != ident(&index.value)? {
        return None;
    }
    let Expr::Dict(table) = decl.value.as_ref() else {
        return None;
    };
    let Value::Str(key) = eval(&index.slice, env, inputs)? else {
        return None;
    };
    let mut result = None;
    for (k, v) in table.keys.iter().zip(&table.values) {
        let Expr::Constant(k) = k.as_ref()? else {
            return None;
        };
        let Expr::Constant(v) = v else { return None };
        let (Constant::Str(name), Constant::Str(value)) = (&k.value, &v.value) else {
            return None;
        };
        if *name == key {
            result = Some(Value::Str(value.clone()));
        }
    }
    result
}

fn assigned_names(body: &[Stmt], names: &mut Vec<String>) {
    for stmt in body {
        match stmt {
            Stmt::Assign(a) => {
                for target in &a.targets {
                    if let Some(id) = ident(target) {
                        names.push(id.to_string());
                    }
                }
            }
            Stmt::AnnAssign(a) => {
                if let Some(id) = ident(&a.target) {
                    names.push(id.to_string());
                }
            }
            Stmt::Try(s) => {
                assigned_names(&s.body, names);
                assigned_names(&s.orelse, names);
                assigned_names(&s.finalbody, names);
                for ast::ExceptHandler::ExceptHandler(h) in &s.handlers {
                    assigned_names(&h.body, names);
                    if let Some(alias) = &h.name {
                        names.push(alias.to_string());
                    }
                }
            }
            Stmt::If(s) => {
                assigned_names(&s.body, names);
                assigned_names(&s.orelse, names);
            }
            _ => {}
        }
    }
}

fn fold_module_block(body: &[Stmt], env: &mut HashMap<String, Value>, inputs: &mut Resolution) {
    for (pos, stmt) in body.iter().enumerate() {
        let previous = pos.checked_sub(1).map(|i| &body[i]);
        match stmt {
            Stmt::Assign(a) if a.targets.len() == 1 => {
                if let Some(id) = ident(&a.targets[0]) {
                    let value = eval(&a.value, env, inputs)
                        .or_else(|| table_value(previous, &a.value, env, inputs));
                    env.remove(id);
                    if let Some(value) = value {
                        env.insert(id.to_owned(), value);
                    }
                }
            }
            Stmt::Try(s) => {
                let mut names = Vec::new();
                assigned_names(std::slice::from_ref(stmt), &mut names);
                let lookup = (|| {
                    let [Stmt::Assign(a)] = s.body.as_slice() else {
                        return None;
                    };
                    let [target] = a.targets.as_slice() else {
                        return None;
                    };
                    if !s.orelse.is_empty() || !s.finalbody.is_empty() {
                        return None;
                    }
                    Some((
                        ident(target)?,
                        table_value(previous, &a.value, env, inputs)?,
                    ))
                })();
                for name in names {
                    env.remove(&name);
                }
                if let Some((name, value)) = lookup {
                    env.insert(name.to_owned(), value);
                }
            }
            Stmt::AnnAssign(a) if a.simple => {
                if let Some(id) = ident(&a.target) {
                    env.remove(id);
                    if let Some(value) = a.value.as_deref().and_then(|e| eval(e, env, inputs)) {
                        env.insert(id.to_owned(), value);
                    }
                }
            }
            Stmt::If(s) => match eval(&s.test, env, inputs) {
                Some(Value::Bool(true)) => fold_module_block(&s.body, env, inputs),
                Some(Value::Bool(false)) => fold_module_block(&s.orelse, env, inputs),
                _ => {
                    let mut names = Vec::new();
                    assigned_names(&s.body, &mut names);
                    assigned_names(&s.orelse, &mut names);
                    for name in names {
                        env.remove(&name);
                    }
                }
            },
            Stmt::Import(_) | Stmt::ImportFrom(_) => bind_import(stmt, env),
            _ => {}
        }
    }
}

enum Flow {
    Continue,
    Return(Value),
    Abort,
}

fn exec_lookup(body: &[Stmt], env: &mut HashMap<String, Value>, inputs: &mut Resolution) -> Flow {
    for stmt in body {
        match stmt {
            Stmt::If(s) => {
                let branch = match eval(&s.test, env, inputs) {
                    Some(Value::Bool(true)) => &s.body,
                    Some(Value::Bool(false)) => &s.orelse,
                    _ => return Flow::Abort,
                };
                match exec_lookup(branch, env, inputs) {
                    Flow::Continue => {}
                    other => return other,
                }
            }
            Stmt::Return(r) => {
                return match r.value.as_deref().and_then(|e| eval(e, env, inputs)) {
                    Some(value) => Flow::Return(value),
                    None => Flow::Abort,
                };
            }
            Stmt::Raise(_) => return Flow::Abort,
            Stmt::Import(_) | Stmt::ImportFrom(_) => bind_import(stmt, env),
            Stmt::Assign(a) if a.targets.len() == 1 => {
                if let Some(id) = ident(&a.targets[0]) {
                    env.remove(id);
                    if let Some(value) = eval(&a.value, env, inputs) {
                        env.insert(id.to_owned(), value);
                    }
                } else {
                    return Flow::Abort;
                }
            }
            Stmt::Pass(_) => {}
            Stmt::Expr(e) => {
                if !matches!(e.value.as_ref(), Expr::Constant(c) if matches!(c.value, Constant::Str(_)))
                {
                    return Flow::Abort;
                }
            }
            _ => return Flow::Abort,
        }
    }
    Flow::Continue
}

pub(super) fn requested_names(body: &[Stmt]) -> BTreeSet<String> {
    use ast::Visitor;
    struct Collect(BTreeSet<String>);
    impl ast::Visitor for Collect {
        fn visit_expr_name(&mut self, e: ast::ExprName) {
            self.0.insert(e.id.to_string());
        }
        fn visit_expr_attribute(&mut self, e: ast::ExprAttribute) {
            self.0.insert(e.attr.to_string());
            self.visit_expr(*e.value);
        }
        fn visit_keyword(&mut self, k: ast::Keyword) {
            self.visit_expr(k.value);
        }
    }
    let mut collector = Collect(BTreeSet::new());
    for stmt in body {
        if !matches!(
            stmt,
            Stmt::Import(_) | Stmt::ImportFrom(_) | Stmt::FunctionDef(_) | Stmt::ClassDef(_)
        ) {
            collector.visit_stmt(stmt.clone());
        } else if let Stmt::FunctionDef(f) = stmt {
            for arg in &f.args.args {
                if let Some(annotation) = &arg.def.annotation {
                    collector.visit_expr((**annotation).clone());
                }
            }
        }
    }
    for stmt in body {
        if let Stmt::Assign(a) = stmt {
            if a.targets.len() == 1 && ident(&a.targets[0]) == Some("__all__") {
                let items: Option<&[Expr]> = match a.value.as_ref() {
                    Expr::List(l) => Some(&l.elts),
                    Expr::Tuple(t) => Some(&t.elts),
                    _ => None,
                };
                for item in items.into_iter().flatten() {
                    if let Expr::Constant(c) = item {
                        if let Constant::Str(name) = &c.value {
                            collector.0.insert(name.clone());
                        }
                    }
                }
            }
        }
    }
    collector.0
}

/// Fill scalar dtype and integer aliases produced by module `__getattr__` for
/// names requested by imports/annotations. Existing static bindings win.
pub(super) fn resolve(
    body: &[Stmt],
    requested: &BTreeSet<String>,
    types: &mut Aliases,
    integers: &mut HashMap<String, i32>,
    inputs: &mut Resolution,
) {
    let Some(Stmt::FunctionDef(f)) = body.iter().find(|s| {
        matches!(s, Stmt::FunctionDef(f)
            if f.name.as_str() == "__getattr__"
                && f.decorator_list.is_empty()
                && f.args.args.len() == 1
                && f.args.defaults().next().is_none()
                && f.args.kwonlyargs.is_empty())
    }) else {
        return;
    };
    let mut base = HashMap::new();
    fold_module_block(body, &mut base, inputs);
    let parameter = f.args.args[0].def.arg.as_str();
    for name in requested {
        if types.contains_key(name) || integers.contains_key(name) {
            continue;
        }
        if !name.chars().any(char::is_lowercase) {
            if let Some(Value::Int(value)) = base.get(name) {
                integers.insert(name.clone(), *value);
                continue;
            }
        }
        let mut local = base.clone();
        local.insert(parameter.to_owned(), Value::Str(name.clone()));
        match exec_lookup(&f.body, &mut local, inputs) {
            Flow::Return(Value::Dtype(ty)) => {
                types.insert(name.clone(), (ty, 0));
            }
            Flow::Return(Value::Int(value)) => {
                integers.insert(name.clone(), value);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(source: &str) -> ast::Suite {
        ast::Suite::parse(source, "<test>").unwrap()
    }

    #[test]
    fn folds_precision_getattr_without_guessing_unknown_branches() {
        let source = "import os\nMODE = os.environ.get(\"WP_TEST_PRECISION_UNUSED\", \"fp64\")\ndef __getattr__(name: str):\n    if name == 'WP_FLOAT':\n        import warp as wp\n        return wp.float64 if MODE == 'fp64' else wp.float32\n    if name in ('BED_FLOAT', 'STAGE_FLOAT'):\n        import warp as wp\n        return wp.float64 if MODE in ('fp64', 'mixed') else wp.float32\n    raise AttributeError(name)\n";
        let ast = parse(source);
        let mut types = Aliases::new();
        let mut integers = HashMap::new();
        let mut wanted = BTreeSet::new();
        wanted.insert("BED_FLOAT".to_owned());
        wanted.insert("STAGE_FLOAT".to_owned());
        wanted.insert("UNKNOWN".to_owned());
        let mut inputs = Resolution::default();
        resolve(&ast, &wanted, &mut types, &mut integers, &mut inputs);
        assert_eq!(
            inputs.variables().collect::<Vec<_>>(),
            ["WP_TEST_PRECISION_UNUSED"]
        );
        assert_eq!(types.get("BED_FLOAT"), Some(&("f64", 0)));
        assert_eq!(types.get("STAGE_FLOAT"), Some(&("f64", 0)));
        assert!(!types.contains_key("UNKNOWN"));

        let mut shadowed = Aliases::new();
        shadowed.insert("BED_FLOAT".to_owned(), ("f32", 0));
        resolve(
            &ast,
            &wanted,
            &mut shadowed,
            &mut integers,
            &mut Resolution::default(),
        );
        assert_eq!(shadowed.get("BED_FLOAT"), Some(&("f32", 0)));
    }

    #[test]
    fn folds_only_proven_string_table_lookups() {
        let source = r#"
import warp as wp
request = 'Mixed'
mode = 'default'
aliases = {'mixed': 'hybrid', 'single': 'single'}
try:
    mode = aliases[request.lower()]
except KeyError as error:
    raise ValueError() from error
def __getattr__(name):
    if name == 'State':
        return wp.float32 if mode == 'hybrid' else wp.float64
    if name == 'Surface':
        return wp.float64 if mode in ('double', 'hybrid') else wp.float32
"#;
        let types = |source: &str| {
            let wanted = BTreeSet::from(["State".to_owned(), "Surface".to_owned()]);
            let mut types = Aliases::new();
            resolve(
                &parse(source),
                &wanted,
                &mut types,
                &mut HashMap::new(),
                &mut Resolution::default(),
            );
            types
        };
        let mixed = types(source);
        assert_eq!(mixed["State"], ("f32", 0));
        assert_eq!(mixed["Surface"], ("f64", 0));
        for invalid in [
            source.replace("Mixed", "other"),
            source.replace("try:", "aliases.clear()\ntry:"),
            source.replace(
                "def __getattr__",
                "finally:\n    mode = unknown()\ndef __getattr__",
            ),
            source.replace("'single': 'single'", "**other"),
        ] {
            assert!(types(&invalid).is_empty());
        }
    }

    #[test]
    fn unknown_condition_invalidates_assignments() {
        let source = "MODE = 'fp64'\nif flag:\n    MODE = 'fp32'\ndef __getattr__(name):\n    if name == 'T':\n        return wp.float64 if MODE == 'fp64' else wp.float32\n";
        let ast = parse(source);
        let mut types = Aliases::new();
        let mut integers = HashMap::new();
        let mut wanted = BTreeSet::new();
        wanted.insert("T".to_owned());
        resolve(
            &ast,
            &wanted,
            &mut types,
            &mut integers,
            &mut Resolution::default(),
        );
        assert!(types.is_empty());
    }
}
