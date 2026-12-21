// SPDX-License-Identifier: AGPL-3.0-only
//! Trace static custom decorators through a kernel constructor and an
//! optional named array overload. Never evaluate a decorator in Python.
use super::*;

#[derive(Clone, Default)]
pub(super) struct Registration<'a> {
    overload: Option<&'a ast::ExprDict>,
    pub(super) scope: Option<symbols::Scope<'a>>,
    kernel: Option<&'a str>,
    attributes: &'a [Stmt],
    flags: HashMap<String, bool>,
}

fn binds_attribute(stmt: &Stmt, object: &str) -> bool {
    match stmt {
        Stmt::Assign(a) => {
            matches!(a.targets.as_slice(),[Expr::Attribute(field)] if ident(&field.value)==Some(object))
        }
        Stmt::If(branch) => {
            for nested in branch.body.iter().chain(&branch.orelse) {
                if !binds_attribute(nested, object) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

pub(super) fn inspect<'a>(
    f: &'a ast::StmtFunctionDef,
    registrations: &HashMap<String, Registration<'a>>,
) -> Option<Registration<'a>> {
    let [first] = f.args.args.as_slice() else {
        return None;
    };
    let arg = first.def.arg.as_str();
    let (Stmt::Return(ret), body) = symbols::without_doc(&f.body).split_last()? else {
        return None;
    };
    let result = ret.value.as_deref()?;
    if body.is_empty() {
        let Expr::Call(call) = result else {
            return None;
        };
        if !matches!(call.args.as_slice(),[one] if ident(one)==Some(arg)) {
            return None;
        }
        if warp(&call.func) == Some("kernel") && forward(call) {
            return Some(Registration::default());
        }
        let mut spec = registrations.get(ident(&call.func)?)?.clone();
        for keyword in &call.keywords {
            let key = keyword.arg.as_ref()?.to_string();
            if let Some(value) = flag(&keyword.value) {
                spec.flags.insert(key, value);
            } else {
                spec.flags.remove(&key);
            }
        }
        return Some(spec);
    }
    let (Stmt::Assign(a), rest) = body.split_first()? else {
        return None;
    };
    let [target] = a.targets.as_slice() else {
        return None;
    };
    let kernel = ident(target)?;
    let Expr::Call(call) = a.value.as_ref() else {
        return None;
    };
    if warp(&call.func) != Some("kernel")
        || !matches!(call.args.as_slice(),[one] if ident(one)==Some(arg))
        || !forward(call)
    {
        return None;
    }
    let object = ident(result)?;
    let (overload, attributes) = if object == kernel {
        (None, rest)
    } else {
        let (Stmt::Assign(assign), rest) = rest.split_first()? else {
            return None;
        };
        let Expr::Call(call) = assign.value.as_ref() else {
            return None;
        };
        if !matches!(assign.targets.as_slice(),[id] if ident(id)==Some(object))
            || warp(&call.func) != Some("overload")
            || !call.keywords.is_empty()
        {
            return None;
        }
        let [original, Expr::Dict(signature)] = call.args.as_slice() else {
            return None;
        };
        if ident(original) != Some(kernel) {
            return None;
        }
        (Some(signature), rest)
    };
    for stmt in attributes {
        if !binds_attribute(stmt, object) {
            return None;
        }
    }
    let mut flags = HashMap::new();
    for param in &f.args.kwonlyargs {
        if let Some(value) = param.default.as_deref().and_then(flag) {
            flags.insert(param.def.arg.to_string(), value);
        }
    }
    Some(Registration {
        overload,
        scope: None,
        kernel: Some(kernel),
        attributes,
        flags,
    })
}

fn flag(expr: &Expr) -> Option<bool> {
    if let Expr::Constant(c) = expr {
        if let Constant::Bool(value) = c.value {
            return Some(value);
        }
    }
    None
}

fn forward(call: &ast::ExprCall) -> bool {
    for k in &call.keywords {
        if k.arg.as_deref() != Some("grid_stride")
            && !(k.arg.as_deref() == Some("enable_backward")
                && matches!(&k.value,Expr::Constant(v) if v.value==Constant::Bool(false)))
        {
            return false;
        }
    }
    true
}

impl<'a> Registration<'a> {
    // Only specialize a statically named record on the very same constructor.
    // Conditions must be known literal flags on the decorator or its wrapper.
    pub(super) fn records(&self, body: &'a [Stmt], out: &mut Vec<(&'a str, &'a ast::ExprName)>) {
        for stmt in body {
            if let Stmt::If(branch) = stmt {
                if let Some(&value) = ident(&branch.test).and_then(|k| self.flags.get(k)) {
                    self.records(if value { &branch.body } else { &branch.orelse }, out);
                }
                continue;
            }
            let Stmt::Assign(a) = stmt else {
                continue;
            };
            let Expr::Call(call) = a.value.as_ref() else {
                continue;
            };
            if warp(&call.func) != Some("overload") || !call.keywords.is_empty() {
                continue;
            }
            let [original, Expr::Dict(signature)] = call.args.as_slice() else {
                continue;
            };
            if ident(original) != self.kernel {
                continue;
            }
            let ([Some(Expr::Constant(key))], [Expr::Name(class)]) =
                (signature.keys.as_slice(), signature.values.as_slice())
            else {
                continue;
            };
            if let Constant::Str(parameter) = &key.value {
                out.push((parameter.as_str(), class));
            }
        }
    }

    pub(super) fn alternatives(&self) -> Vec<(&'a str, &'a ast::ExprName)> {
        let mut records = Vec::new();
        self.records(self.attributes, &mut records);
        records
    }

    pub(super) fn typed(&self, f: &ast::StmtFunctionDef) -> Result<ast::StmtFunctionDef> {
        let mut result = f.clone();
        if let Some(signature) = self.overload {
            if signature.keys.is_empty() {
                return Err("empty overload".into());
            }
            for (key, value) in signature.keys.iter().zip(&signature.values) {
                let Some(Expr::Constant(ref k)) = key else {
                    return Err("expected a literal overload name".into());
                };
                let Constant::Str(name) = &k.value else {
                    return Err("expected a named overload".into());
                };
                let (t, n) = parameter(value, None, &Aliases::new())?;
                if n == 0 || t == "generic" {
                    return Err("expected a typed array overload".into());
                }
                let mut bound = false;
                for a in &mut result.args.args {
                    if a.def.arg.as_str() == name
                        && matches!(a.def.annotation.as_deref().and_then(ident), Some("Any"))
                    {
                        a.def.annotation = Some(Box::new(value.clone()));
                        bound = true;
                    }
                }
                if !bound {
                    return Err(format!("expected a generic overload parameter {name}"));
                }
            }
        }
        Ok(result)
    }
}
