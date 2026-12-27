// SPDX-License-Identifier: AGPL-3.0-only
//! Static adapters for Python values which cannot be exposed to a shader.
use super::*;
use ast::Visitor;

struct References<'a>(&'a str, usize);
impl Visitor for References<'_> {
    fn visit_expr_name(&mut self, e: ast::ExprName) {
        if e.id.as_str() == self.0 {
            self.1 += 1;
        }
    }
}
pub(super) fn references(stmts: &[Stmt], name: &str) -> usize {
    let mut scan = References(name, 0);
    for stmt in stmts {
        scan.visit_stmt(stmt.clone());
    }
    scan.1
}

pub(super) fn tid(stmt: &Stmt) -> Option<&str> {
    let Stmt::Assign(a) = stmt else { return None };
    let [target] = a.targets.as_slice() else {
        return None;
    };
    if is_tid(&a.value) {
        ident(target)
    } else {
        None
    }
}

// A handle can only be written once, unconditionally by lane zero,
// or read once at entry. Every access to its members is still lowered
// through the regular typed, checked argument machinery.
type Transfer = (usize, Option<usize>, String);
pub(super) fn singleton(
    f: &ast::StmtFunctionDef,
    symbols: &Symbols<'_>,
) -> Option<(ast::StmtFunctionDef, Transfer)> {
    let body = symbols::without_doc(&f.body);
    let lane = tid(body.first()?)?;
    let (sub, local, write) = match body.get(1)? {
        Stmt::If(g) if g.orelse.is_empty() => {
            let Expr::Compare(c) = &*g.test else {
                return None;
            };
            if c.ops != [ast::CmpOp::Eq]
                || ident(&c.left) != Some(lane)
                || symbols::integer(c.comparators.first()?) != Some(0)
            {
                return None;
            }
            let [Stmt::Assign(a)] = g.body.as_slice() else {
                return None;
            };
            let [Expr::Subscript(sub)] = a.targets.as_slice() else {
                return None;
            };
            (sub, ident(&a.value)?, true)
        }
        Stmt::Assign(a) => {
            let Expr::Subscript(sub) = &*a.value else {
                return None;
            };
            let [target] = a.targets.as_slice() else {
                return None;
            };
            (sub, ident(target)?, false)
        }
        _ => return None,
    };
    if symbols::integer(&sub.slice) != Some(0) {
        return None;
    }
    let handle = ident(&sub.value)?;
    let args = &f.args.args;
    let slot = args.iter().position(|a| a.def.arg.as_str() == handle)?;
    let Expr::Call(annotation) = args[slot].def.annotation.as_deref()? else {
        return None;
    };
    let [kw] = annotation.keywords.as_slice() else {
        return None;
    };
    if warp(&annotation.func) != Some("array")
        || !annotation.args.is_empty()
        || kw.arg.as_deref() != Some("dtype")
    {
        return None;
    }
    let class = ident(&kw.value)?;
    let (def, _) = symbols.structure(class)?;
    if !def.body.iter().any(|s|matches!(s,Stmt::AnnAssign(a) if matches!(&*a.annotation,Expr::Call(c) if warp(&c.func).is_some_and(|key| key.starts_with("array"))))){return None}
    if references(body, handle) != 1
        || local == lane
        || flow::Effects::of(&body[2..]).rebinds(local)
    {
        return None;
    }
    let mut typed = f.clone();
    typed.body = body.to_vec();
    typed.body.remove(1);
    let source = args.iter().position(|a| a.def.arg.as_str() == local);
    if write {
        if slot + 1 != args.len()
            || args[source?].def.annotation.as_deref().and_then(ident) != Some(class)
        {
            return None;
        }
        typed.args.args.pop();
    } else {
        if source.is_some() {
            return None;
        }
        let formal = &mut typed.args.args[slot].def;
        formal.arg = local.into();
        formal.annotation = Some(Box::new(kw.value.clone()));
    }
    Some((typed, (slot, source, class.into())))
}

fn literal(e: &Expr) -> Option<i32> {
    if let Expr::Constant(a) = e {
        if let Constant::Bool(x) = a.value {
            return Some(i32::from(x));
        }
    }
    symbols::integer(e)
}
fn cases(ast: &[Stmt], name: &str) -> std::collections::BTreeSet<i32> {
    let mut result = std::collections::BTreeSet::new();
    for stmt in ast {
        let Stmt::Assign(a) = stmt else { continue };
        match &*a.value {
            Expr::Call(c) if ident(&c.func) == Some(name) && c.args.len() == 1 => {
                result.extend(literal(&c.args[0]))
            }
            Expr::DictComp(d) => {
                let [g] = d.generators.as_slice() else {
                    continue;
                };
                let Expr::Call(c) = &*d.value else { continue };
                let Expr::Tuple(t) = &g.iter else { continue };
                if ident(&c.func) == Some(name)
                    && c.args.len() == 1
                    && ident(&c.args[0]).is_some()
                    && ident(&c.args[0]) == ident(&g.target)
                {
                    result.extend(t.elts.iter().filter_map(literal));
                }
            }
            _ => {}
        }
    }
    result
}
pub(super) fn factories(
    ast: &[Stmt],
    symbols: &Symbols<'_>,
    lines: &SourceLines,
    alias: Option<Ty>,
    constants: &HashMap<String, i32>,
    portable: bool,
    out: &mut Vec<Finding>,
) {
    for stmt in ast {
        let Stmt::FunctionDef(outer) = stmt else {
            continue;
        };
        let [param] = outer.args.args.as_slice() else {
            continue;
        };
        let [prefix @ .., Stmt::FunctionDef(f), Stmt::Return(ret)] =
            symbols::without_doc(&outer.body)
        else {
            continue;
        };
        if !outer.args.kwonlyargs.is_empty()
            || !outer.args.posonlyargs.is_empty()
            || outer.args.vararg.is_some()
            || outer.args.kwarg.is_some()
        {
            continue;
        }
        if !outer.decorator_list.is_empty()
            || !f.decorator_list.iter().any(decorator)
            || ret.value.as_deref().and_then(ident) != Some(f.name.as_str())
        {
            continue;
        }
        let key = param.def.arg.as_str();
        if f.args.args.iter().any(|a| a.def.arg.as_str() == key)
            || flow::Effects::of(&f.body).rebinds(key)
        {
            continue;
        }
        let variants = cases(ast, outer.name.as_str());
        if variants.is_empty() || variants.len() > 32 || references(&f.body, key) == 0 {
            continue;
        }
        let line = lines.line(f);
        let result = (|| -> Result<Translation> {
            let mut programs = vec![];
            for value in variants {
                let mut local = symbols.clone();
                let mut integers = constants.clone();
                integers.insert(key.to_string(), value);
                for assignment in prefix {
                    let Stmt::Assign(a) = assignment else {
                        return Err("unsupported factory prelude".into());
                    };
                    let [target] = a.targets.as_slice() else {
                        return Err("expected a vector constructor".into());
                    };
                    let (size, ty, Some(dim)) =
                        symbols::vector_type(&a.value, &integers, alias, &local.types)
                            .ok_or("expected a bounded vector constructor")?
                    else {
                        return Err("missing static length".into());
                    };
                    if dim != key {
                        return Err("expected captured vector length".into());
                    }
                    local.constructors.insert(
                        ident(target).ok_or("invalid constructor name")?.into(),
                        (size, ty),
                    );
                }
                let mut compiler = Compiler {
                    symbols: Some(&local),
                    lines: Some(lines),
                    line,
                    alias,
                    constants: integers,
                    allow_checked: true,
                    portable,
                    ..Default::default()
                };
                programs.push((value, compiler.specialize(f)?));
            }
            let (value, mut first) = programs.remove(0);
            first.factory = Some((key.into(), value, programs));
            Ok(first)
        })();
        out.push(Finding {
            kind: "kernel",
            name: format!("{}.{}", outer.name, f.name),
            line,
            result,
        });
    }
}
