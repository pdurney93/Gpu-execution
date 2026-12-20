// SPDX-License-Identifier: AGPL-3.0-only
//! Resolve module-local declarations statically. A helper body is lowered
//! into the same typed expression language as its caller. No Python eval.
use super::*;
pub(super) type Aliases = HashMap<String, (Ty, usize)>;
#[derive(Default)]
pub(super) struct Symbols<'a> {
    pub types: Aliases,
    pub imported: HashMap<String, (usize, String)>,
    pub dependencies: Vec<(Symbols<'a>, HashMap<String, i32>)>,
    pub helpers: HashMap<&'a str, Vec<&'a ast::StmtFunctionDef>>,
    pub structs: HashMap<&'a str, &'a ast::StmtClassDef>,
    pub constants: HashMap<String, (String, Ty)>,
}

fn value(e: &Expr) -> &Expr {
    if let Expr::Call(c) = e {
        if warp(&c.func) == Some("constant") && c.args.len() == 1 && c.keywords.is_empty() {
            return &c.args[0];
        }
    }
    e
}
fn integer(e: &Expr) -> Option<i32> {
    match e {
        Expr::Constant(a) => {
            if let Constant::Int(i) = &a.value {
                i.to_string().parse().ok()
            } else {
                None
            }
        }
        Expr::UnaryOp(a) if a.op == ast::UnaryOp::USub => integer(&a.operand)?.checked_neg(),
        _ => None,
    }
}
pub(super) fn decimal(e: &Expr) -> Option<f64> {
    match e {
        Expr::Constant(a) => {
            if let Constant::Float(s) = a.value {
                Some(s)
            } else {
                None
            }
        }
        Expr::UnaryOp(a) if a.op == ast::UnaryOp::USub => Some(-decimal(&a.operand)?),
        _ => None,
    }
}
impl<'a> Symbols<'a> {
    pub fn collect(
        body: &'a [Stmt],
        alias: Option<Ty>,
        integers: &mut HashMap<String, i32>,
    ) -> Self {
        let mut table = Self::default();
        for stmt in body {
            match stmt {
                Stmt::FunctionDef(f)
                    if f.decorator_list.len() == 1
                        && warp(&f.decorator_list[0]) == Some("func") =>
                {
                    table.helpers.entry(f.name.as_str()).or_default().push(f);
                }
                Stmt::ClassDef(c)
                    if c.decorator_list.len() == 1
                        && warp(&c.decorator_list[0]) == Some("struct") =>
                {
                    table.structs.insert(c.name.as_str(), c);
                }
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    let Some(id) = ident(&a.targets[0]) else {
                        continue;
                    };
                    table.types.remove(id);
                    table.constants.remove(id);
                    integers.remove(id);
                    let expr = value(&a.value);
                    if let Ok(annotation) = parameter(expr, alias, &table.types) {
                        table.types.insert(id.into(), annotation);
                        continue;
                    }
                    // Avoid freezing ordinary host variables that may change at runtime.
                    if id.chars().any(char::is_lowercase) && std::ptr::eq(expr, a.value.as_ref()) {
                        continue;
                    }
                    if let Some(k) = integer(expr) {
                        integers.insert(id.into(), k);
                        continue;
                    }
                    if let Expr::Call(c) = expr {
                        if c.args.len() != 1 || !c.keywords.is_empty() {
                            continue;
                        }
                        if let Ok(t) = dtype(&c.func, alias, &table.types) {
                            if let Some(x) = decimal(&c.args[0]) {
                                if x.is_finite()
                                    && (t == "f64" || t == "f32" && (x as f32).is_finite())
                                {
                                    table
                                        .constants
                                        .insert(id.into(), (format!("({x:?}{t})"), t));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        table
    }
}

pub(super) fn without_doc(stmts: &[Stmt]) -> &[Stmt] {
    if matches!(stmts.first(),Some(Stmt::Expr(doc)) if matches!(doc.value.as_ref(),Expr::Constant(c) if matches!(c.value,Constant::Str(_))))
    {
        &stmts[1..]
    } else {
        stmts
    }
}

impl<'a> Compiler<'a> {
    pub fn module(&self) -> &'a Symbols<'a> {
        self.symbols.expect("compiler has module symbols")
    }
    pub(super) fn inline(&mut self, name: &str, call: &ast::ExprCall) -> Result<(String, Ty)> {
        self.inline_part(name, call, None)
    }
    pub(super) fn inline_part(
        &mut self,
        name: &str,
        call: &ast::ExprCall,
        projection: Option<(usize, usize)>,
    ) -> Result<(String, Ty)> {
        let module = self.module();
        let (scope, integers, original) = if let Some((unit, key)) = module.imported.get(name) {
            let (scope, constants) = &module.dependencies[*unit];
            (scope, constants.clone(), key.as_str())
        } else {
            (module, self.constants.clone(), name)
        };
        let candidates = scope.helpers.get(original).ok_or("unknown helper")?;
        if self.depth >= 12 {
            return Err("recursive or excessively nested helper call".into());
        }
        let mut inputs = Vec::new();
        for arg in &call.args {
            inputs.push(self.expr(arg)?);
        }
        let mut selected = None;
        'overloads: for f in candidates {
            if f.args.args.len() != inputs.len()
                || !f.args.posonlyargs.is_empty()
                || !f.args.kwonlyargs.is_empty()
                || f.args.kwarg.is_some()
                || f.args.vararg.is_some()
            {
                continue;
            }
            for (arg, (_, ty)) in f.args.args.iter().zip(&inputs) {
                let Some(a) = &arg.def.annotation else {
                    continue 'overloads;
                };
                if dtype(a, self.alias, &scope.types).ok() != Some(*ty) {
                    continue 'overloads;
                }
            }
            if selected.is_some() {
                return Err(format!("ambiguous overload of {name}"));
            }
            selected = Some(*f);
        }
        let Some(f) = selected else {
            return Err(format!("no matching typed scalar overload of {name}"));
        };
        let mut inner = Compiler {
            depth: self.depth + 1,
            projection,
            symbols: Some(scope),
            alias: self.alias,
            lines: self.lines,
            constants: integers,
            ..Default::default()
        };
        // Evaluate arguments exactly once, before binding any formal names.
        let mut block = String::new();
        for (i, (code, _)) in inputs.iter().enumerate() {
            block.push_str(&format!("let argument_{i}={code};\n"));
        }
        for (i, (arg, (_, ty))) in f.args.args.iter().zip(&inputs).enumerate() {
            let key = checked_name(&arg.def.arg)?;
            inner.locals.insert(key.into(), *ty);
            inner.params.insert(key.into());
            block.push_str(&format!("let v_{key}=argument_{i};\n"));
        }
        let (body, ty) = inner.return_body(without_doc(&f.body))?;
        block.push_str(&inner.local_declarations());
        if let Some(r) = &f.returns {
            if dtype(r, self.alias, &scope.types)? != ty {
                return Err(format!("incorrect return type for helper {name}"));
            }
        }
        if block.len() + body.len() > 256 * 1024 {
            return Err("inlined expression too large".into());
        }
        Ok((format!("{{{block}{body}}}"), ty))
    }

    fn return_body(&mut self, stmts: &[Stmt]) -> Result<(String, Ty)> {
        let mut code = String::new();
        for (pos, stmt) in stmts.iter().enumerate() {
            match stmt {
                Stmt::Return(ret) if pos + 1 == stmts.len() => {
                    let value = ret.value.as_deref().ok_or("expected helper result")?;
                    let (result, ty) = if let Some((part, count)) = self.projection {
                        self.project(value, part, count)?
                    } else {
                        self.expr(value)?
                    };
                    return Ok((format!("{code}{result}"), ty));
                }
                Stmt::Assign(a) if a.targets.len() == 1 && ident(&a.targets[0]).is_some() => {
                    code.push_str(&self.assign(&a.targets[0], &a.value, None)?);
                }
                Stmt::AugAssign(a) if ident(&a.target).is_some() => {
                    code.push_str(&self.assign(&a.target, &a.value, Some(a.op))?);
                }
                Stmt::If(branch)
                    if !values::returns(&branch.body) && !values::returns(&branch.orelse) =>
                {
                    code.push_str(&self.statements(std::slice::from_ref(stmt))?);
                }
                Stmt::If(branch) => {
                    let (test, t) = self.expr(&branch.test)?;
                    if t != "bool" {
                        return Err("non-boolean helper condition".into());
                    }
                    let other = if branch.orelse.is_empty() {
                        &stmts[pos + 1..]
                    } else if pos + 1 == stmts.len() {
                        &branch.orelse[..]
                    } else {
                        return Err("helper conditional with trailing statements".into());
                    };
                    let saved = self.locals.clone();
                    let (yes, left) = self.return_body(&branch.body)?;
                    self.locals = saved;
                    let (no, right) = self.return_body(other)?;
                    if left != right {
                        return Err("helper return branches disagree".into());
                    }
                    return Ok((format!("{code}if {test} {{{yes}}} else {{{no}}}"), left));
                }
                _ => {
                    return Err(
                        "helper must be a pure scalar expression or a returning conditional".into(),
                    )
                }
            }
        }
        Err("helper is missing a return value".into())
    }
}

struct Fields<'a> {
    owner: &'a str,
    used: HashSet<String>,
}
impl ast::Visitor for Fields<'_> {
    fn visit_expr_attribute(&mut self, a: ast::ExprAttribute) {
        if ident(&a.value) == Some(self.owner) {
            self.used.insert(a.attr.to_string());
        }
        self.generic_visit_expr_attribute(a);
    }
}

impl Compiler<'_> {
    pub(super) fn reference(&self, expr: &Expr) -> Option<String> {
        if let Expr::Attribute(a) = expr {
            let key = (ident(&a.value)?.to_owned(), a.attr.to_string());
            return self.members.get(&key).cloned();
        }
        Some(ident(expr)?.to_owned())
    }

    pub(super) fn argument(
        &mut self,
        position: usize,
        field: Option<String>,
        id: String,
        annotation: &Expr,
        types: &Aliases,
    ) -> Result<Argument> {
        let (mut ty, ndim) = parameter(annotation, self.alias, types)?;
        if ty == "generic" {
            if field.is_some() {
                return Err("struct array fields require explicit dtypes".into());
            }
            if self.generic.is_none() {
                self.generic = Some(position);
            }
            ty = if self.single_precision { "f32" } else { "f64" };
        }
        let mut width = 1;
        if let Some((n, element)) = vector(ty) {
            if ndim != 1 {
                return Err("vectors require a one-dimensional vector array".into());
            }
            width = n;
            ty = element;
            self.vectors.insert(id.clone(), width);
        }
        let array = ndim > 0;
        if array {
            self.arrays.insert(id.clone(), ty);
            self.ranks.insert(id.clone(), ndim);
        } else {
            self.locals.insert(id.clone(), ty);
        }
        Ok(Argument {
            width,
            position,
            field,
            name: id,
            layout: Layout::Direct,
            ty,
            array,
            writable: false,
            uniform: false,
        })
    }

    /// Lower only accessed fields, in declaration order. Keep scalar arguments
    /// by value and array bindings by reference, including writable arrays.
    pub(super) fn flatten(
        &mut self,
        position: usize,
        owner: &str,
        class: &ast::StmtClassDef,
        types: &Aliases,
        stmts: &[Stmt],
    ) -> Result<Vec<Argument>> {
        use ast::Visitor;
        let mut fields = Fields {
            owner,
            used: HashSet::new(),
        };
        for s in stmts {
            fields.visit_stmt(s.clone());
        }
        if fields.used.is_empty() {
            return Err(format!("no directly accessed fields of {owner}"));
        }
        let mut args = Vec::new();
        for stmt in without_doc(&class.body) {
            if let Stmt::AnnAssign(field) = stmt {
                let key = checked_name(ident(&field.target).ok_or("expected named field")?)?;
                if fields.used.remove(key) {
                    let id = format!("__gpu_field_{position}_{key}");
                    self.members.insert((owner.into(), key.into()), id.clone());
                    self.params.insert(id.clone());
                    args.push(self.argument(
                        position,
                        Some(key.into()),
                        id,
                        &field.annotation,
                        types,
                    )?);
                }
            }
        }
        if !fields.used.is_empty() {
            return Err(format!("unknown member of {owner}"));
        }
        Ok(args)
    }
}
