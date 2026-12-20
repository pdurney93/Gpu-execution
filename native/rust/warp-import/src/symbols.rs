// SPDX-License-Identifier: AGPL-3.0-only
//! Resolve module-local declarations statically. A helper body is lowered
//! into the same typed expression language as its caller. No Python eval.
use super::*;
pub(super) type Aliases = HashMap<String, (Ty, usize)>;
pub(super) type Scope<'a> = std::rc::Rc<(Symbols<'a>, HashMap<String, i32>)>;
#[derive(Default)]
pub(super) struct Symbols<'a> {
    pub registrations: HashMap<String, registrations::Registration<'a>>,
    pub types: Aliases,
    pub imported: HashMap<String, (usize, String)>,
    pub dependencies: Vec<Scope<'a>>,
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
pub(super) fn integer(e: &Expr) -> Option<i32> {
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
        // A binary scaling threshold is exact when the exponent and
        // both the power and its reciprocal are representable.
        Expr::BinOp(b) if b.op == ast::Operator::Pow && decimal(&b.left) == Some(2.0) => {
            let p = integer(&b.right)?;
            if (-1022..=1022).contains(&p) {
                Some(2f64.powi(p))
            } else {
                None
            }
        }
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
                        && (warp(&f.decorator_list[0]) == Some("func")
                            || intrinsics::declaration(f).is_some()) =>
                {
                    table.helpers.entry(f.name.as_str()).or_default().push(f);
                }
                Stmt::FunctionDef(f) if f.decorator_list.is_empty() => {
                    if let Some(spec) = registrations::inspect(f, &table.registrations) {
                        table.registrations.insert(f.name.to_string(), spec);
                    }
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

enum Operand<'a> {
    Scalar(String, Ty, Option<usize>),
    Vector(Vec<String>, Ty),
    Array(String, Ty, usize, usize),
    Structure(String, &'a ast::StmtClassDef),
}

impl Operand<'_> {
    fn matches(&self, annotation: &Expr, alias: Option<Ty>, scope: &Symbols<'_>) -> bool {
        match self {
            Self::Scalar(_, t, _) => dtype(annotation, alias, &scope.types).ok() == Some(*t),
            Self::Vector(lanes, t) => match dtype(annotation, alias, &scope.types) {
                Ok(name) => vector(name) == Some((lanes.len(), *t)),
                _ => false,
            },
            Self::Array(_, t, n, width) => match parameter(annotation, alias, &scope.types) {
                Ok((ty, ndim)) => {
                    ndim == *n
                        && (if *width > 1 {
                            vector(ty) == Some((*width, *t))
                        } else {
                            ty == *t || ty == "generic"
                        })
                }
                _ => false,
            },
            Self::Structure(_, class) => {
                if let Some(key) = qualified(annotation) {
                    if let Some((expected, _)) = scope.structure(&key) {
                        return std::ptr::eq(*class, expected);
                    }
                }
                false
            }
        }
    }
}

impl<'a> Compiler<'a> {
    // Access policies belong to the original storage binding. Keep one
    // accumulated set across nested calls, but use fresh lexical scopes.
    fn swap_access(&mut self, other: &mut Self) {
        macro_rules! exchange {($($field:ident),+)=>{$(std::mem::swap(&mut self.$field,&mut other.$field);)+};}
        exchange!(
            arrays,
            ranks,
            vectors,
            uniform,
            slots,
            constant_writes,
            unstable,
            nonnegative,
            bypass,
            reductions,
            indexed,
            tables,
            full_grid,
            linear,
            axes,
            writes,
            neighbours,
            spans,
            single,
            packed,
            segmented,
            lengths,
            optional,
            conditional_reads,
            direct
        );
    }

    pub fn procedure(&mut self, e: &Expr) -> Result<String> {
        if self.pure {
            return Err("returning helpers cannot have side effects".into());
        }
        if let Expr::Call(call) = e {
            if let Some(key) = qualified(&call.func) {
                if self.module().has_helper(&key) {
                    return Ok(self.invoke(&key, call, None, true, &mut [])?.0);
                }
            }
        }
        self.atomic(e)
    }

    fn operand(&mut self, arg: &Expr) -> Result<Operand<'a>> {
        if let Some(name) = ident(arg) {
            if let Some(class) = self.structures.get(name) {
                return Ok(Operand::Structure(name.into(), class));
            }
        }
        if let Some(key) = self.reference(arg) {
            if let Some(ty) = self.arrays.get(&key) {
                let width = self.vectors.get(&key).copied().unwrap_or(1);
                let rank = self.ranks[&key];
                return Ok(Operand::Array(key, ty, rank, width));
            }
        }
        if let Some(n) = self.width(arg) {
            let mut lanes = Vec::new();
            let mut scalar = None;
            for k in 0..n {
                let (code, t) = self.project(arg, k, n)?;
                if let Some(prev) = scalar.replace(t) {
                    if prev != t {
                        return Err("helper vectors require matching component types".into());
                    }
                }
                lanes.push(code);
            }
            return Ok(Operand::Vector(lanes, scalar.ok_or("empty vector")?));
        }
        let (value, ty) = self.expr(arg)?;
        let mut axis = None;
        for (n, id) in self.indices.iter().enumerate() {
            if ident(arg) == Some(id.as_str()) || self.indices.len() == 1 && is_tid(arg) {
                axis = Some(n);
            }
        }
        Ok(Operand::Scalar(value, ty, axis))
    }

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
        self.invoke(name, call, projection, false, &mut [])
    }
    pub(super) fn invoke(
        &mut self,
        name: &str,
        call: &ast::ExprCall,
        projection: Option<(usize, usize)>,
        procedure: bool,
        outputs: &mut [Ty],
    ) -> Result<(String, Ty)> {
        let module = self.module();
        let (scope, integers, original) = if let Some((unit, key)) = module.imported.get(name) {
            let (scope, constants) = module.dependencies[*unit].as_ref();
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
            inputs.push(self.operand(arg)?);
        }
        for kw in &call.keywords {
            if kw.arg.is_none() {
                return Err("keyword expansion is unsupported".into());
            }
            inputs.push(self.operand(&kw.value)?);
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
            // Bind each formal to one source position without reordering
            // argument evaluation. Repeated and unknown names fail the match.
            let mut positions = Vec::new();
            for (index, arg) in f.args.args.iter().enumerate() {
                let mut pos = index;
                if index >= call.args.len() {
                    let mut found = None;
                    for (i, kw) in call.keywords.iter().enumerate() {
                        if kw.arg.as_ref() == Some(&arg.def.arg) {
                            found = Some(call.args.len() + i);
                        }
                    }
                    let Some(i) = found else { continue 'overloads };
                    pos = i;
                }
                positions.push(pos);
                let operand = &inputs[pos];
                let Some(a) = &arg.def.annotation else {
                    continue 'overloads;
                };
                if !operand.matches(a, self.alias, scope) {
                    continue 'overloads;
                }
            }
            if selected.is_some() {
                return Err(format!("ambiguous overload of {name}"));
            }
            selected = Some((*f, positions));
        }
        let Some((f, positions)) = selected else {
            return Err(format!("no matching typed overload of {name}"));
        };
        if let Some(d) = intrinsics::declaration(f) {
            if projection.is_some() || procedure || !outputs.is_empty() {
                return Err("native intrinsics require scalar results".into());
            }
            let mut scalars = Vec::new();
            for &position in &positions {
                let Operand::Scalar(arg, ty, _) = &inputs[position] else {
                    return Err("expected scalar intrinsic arguments".into());
                };
                scalars.push((arg.clone(), *ty));
            }
            return intrinsics::lower(f, d, &scalars, self.alias, &scope.types);
        }
        let mut inner = Compiler {
            depth: self.depth + 1,
            pure: self.pure || (!procedure && outputs.is_empty()),
            local_return: procedure && !self.tail_call,
            exclude: self.exclude.clone(),
            results: vec![""; outputs.len()],
            projection,
            symbols: Some(scope),
            alias: self.alias,
            lines: self.lines,
            constants: integers,
            ..Default::default()
        };
        // Evaluate arguments exactly once, before binding any formal names.
        let mut block = String::new();
        for (i, operand) in inputs.iter().enumerate() {
            if let Operand::Vector(lanes, _) = operand {
                for (j, code) in lanes.iter().enumerate() {
                    block.push_str(&format!("let argument_{i}_{j}={code};\n"));
                }
            }
            if let Operand::Scalar(code, _, _) = operand {
                block.push_str(&format!("let argument_{i}={code};\n"));
            }
        }
        for axis in 0..self.indices.len() {
            inner.indices.push(format!("__gpu_axis_{axis}"));
        }
        for (arg, &i) in f.args.args.iter().zip(&positions) {
            let input = &inputs[i];
            let key = checked_name(&arg.def.arg)?;
            inner.params.insert(key.into());
            match input {
                Operand::Scalar(_, ty, axis) => {
                    inner.locals.insert(key.into(), *ty);
                    let actual = if i < call.args.len() {
                        &call.args[i]
                    } else {
                        &call.keywords[i - call.args.len()].value
                    };
                    if let Some(rows) = self.row_source(actual) {
                        inner.row_aliases.insert(key.into(), rows);
                    }
                    if let Some(id) = ident(actual) {
                        if let Some(bound) = self.fixed.get(id) {
                            inner.fixed.insert(key.into(), *bound);
                        }
                        if let Some(origin) = self.scalar_names.get(id) {
                            inner.scalar_names.insert(key.into(), origin.clone());
                        }
                    }
                    if let Some(n) = axis {
                        inner.indices[*n] = key.into();
                    }
                    block.push_str(&format!("let v_{key}=argument_{i};\n"));
                }
                Operand::Vector(lanes, t) => {
                    inner.products.insert(key.into(), lanes.len());
                    for j in 0..lanes.len() {
                        let lane = values::lane_name(key, j);
                        block.push_str(&format!("let v_{lane}=argument_{i}_{j};\n"));
                        inner.locals.insert(lane, *t);
                    }
                }
                Operand::Array(id, ..) => {
                    inner.handles.insert(key.into(), id.clone());
                }
                Operand::Structure(owner, class) => {
                    inner.structures.insert(key.into(), class);
                    for ((base, field), id) in &self.members {
                        if base == owner {
                            inner
                                .members
                                .insert((key.into(), field.clone()), id.clone());
                            if let Some(t) = self.locals.get(id) {
                                inner.locals.insert(id.clone(), *t);
                            }
                        }
                    }
                }
            }
        }
        self.swap_access(&mut inner);
        let statements = without_doc(&f.body);
        let (body, ty) = if procedure {
            let mut code = if let Some((Stmt::Return(last), prefix)) = statements.split_last() {
                let mut code = inner.statements(prefix)?;
                if let Some(value) = &last.value {
                    if let Some(n) = inner.width(value) {
                        for i in 0..n {
                            let (value, _) = inner.project(value, i, n)?;
                            code.push_str(&format!("let unused_{i}={value};"));
                        }
                    } else {
                        let (value, _) = inner.expr(value)?;
                        code.push_str(&format!("let unused_value={value};"));
                    }
                }
                code
            } else {
                inner.statements(statements)?
            };
            code.push('\n');
            if f.returns.is_some() {
                return Err("cannot discard an annotated helper result".into());
            }
            // Inlined procedures must not return from the calling kernel.
            // A return in a tail call can still use a direct kernel exit.
            let flag = format!("__gpu_done{}", inner.depth);
            if inner.local_return && code.contains(&format!("{flag} = true;")) {
                code.insert_str(0, &format!("let mut {flag}=false;\n"));
            }
            (code, "void")
        } else {
            match inner.return_body(statements) {
                Ok(result) => result,
                Err(reason) => return Err(format!("helper {name}: {reason}")),
            }
        };
        if !inner.positive.is_empty() {
            return Err("cannot validate a helper loop stride".into());
        }
        for id in inner.locals.keys().chain(inner.declarations.keys()) {
            for name in inner.handles.values() {
                if name == id {
                    return Err(format!("helper scalar shadows array {id}"));
                }
            }
        }
        self.swap_access(&mut inner);
        block.push_str(&inner.local_declarations());
        outputs.copy_from_slice(&inner.results);
        if let Some(r) = &f.returns {
            for index in 0..outputs.len().max(1) {
                let (actual, piece) = if outputs.is_empty() {
                    (ty, projection)
                } else {
                    (outputs[index], Some((index, outputs.len())))
                };
                let declared = if let Some((part, count)) = piece {
                    if let Expr::Subscript(args) = r.as_ref() {
                        let members = items(&args.slice);
                        if !matches!(ident(&args.value), Some("tuple" | "Tuple"))
                            || members.len() != count
                        {
                            return Err("invalid tuple return annotation".into());
                        }
                        dtype(&members[part], self.alias, &scope.types)?
                    } else {
                        let (width, element) = vector(dtype(r, self.alias, &scope.types)?)
                            .ok_or("expected result vector type")?;
                        if width != count {
                            return Err("incorrect vector return width".into());
                        }
                        element
                    }
                } else {
                    dtype(r, self.alias, &scope.types)?
                };
                if declared != actual {
                    return Err(format!("incorrect return type for helper {name}"));
                }
            }
        }
        if block.len() + body.len() > 256 * 1024 {
            return Err("inlined expression too large".into());
        }
        Ok((format!("{{{block}{body}}}"), ty))
    }

    fn return_body(&mut self, stmts: &[Stmt]) -> Result<(String, Ty)> {
        self.return_path(stmts, &[], &mut 4096)
    }

    // An inner branch can fall through to a return in an enclosing block.
    // Carry those continuations in source order. Expand only reachable paths
    // and cap work for pathological trees of partially returning branches.
    fn return_path<'s>(
        &mut self,
        stmts: &'s [Stmt],
        following: &[&'s [Stmt]],
        budget: &mut usize,
    ) -> Result<(String, Ty)> {
        let mut code = String::new();
        for (pos, stmt) in stmts.iter().enumerate() {
            *budget = budget
                .checked_sub(1)
                .ok_or("helper return tree too large")?;
            match stmt {
                Stmt::Return(ret) if pos + 1 == stmts.len() => {
                    let value = ret.value.as_deref().ok_or("expected helper result")?;
                    if !self.results.is_empty() {
                        let (bindings, components) =
                            self.bind_product(value, self.results.len())?;
                        code.push_str(&bindings);
                        for (i, ty) in components.into_iter().enumerate() {
                            if !self.results[i].is_empty() && self.results[i] != ty {
                                return Err("inconsistent return component type".into());
                            }
                            self.results[i] = ty;
                            code.push_str(&format!(
                                "__gpu_result_{}_{i}=__gpu_tuple_{i};\n",
                                self.depth
                            ));
                        }
                        return Ok((code, "void"));
                    }
                    let (result, ty) = if let Some((part, count)) = self.projection {
                        self.project(value, part, count)?
                    } else {
                        self.expr(value)?
                    };
                    return Ok((format!("{code}{result}"), ty));
                }
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    code.push_str(&self.assign(&a.targets[0], &a.value, None)?);
                }
                Stmt::AugAssign(a) => {
                    code.push_str(&self.assign(&a.target, &a.value, Some(a.op))?);
                }
                Stmt::For(f) if !values::returns(&f.body) => {
                    code.push_str(&self.range(f)?);
                }
                Stmt::While(w) if !values::returns(&w.body) => {
                    code.push_str(&self.statements(std::slice::from_ref(stmt))?);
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
                    let mut next = following.to_vec();
                    if pos + 1 < stmts.len() {
                        next.push(&stmts[pos + 1..]);
                    }
                    let saved = self.locals.clone();
                    let (yes, left) = self.return_path(&branch.body, &next, budget)?;
                    self.locals = saved;
                    let (no, right) = self.return_path(&branch.orelse, &next, budget)?;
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
        if let Some((tail, rest)) = following.split_last() {
            let (suffix, ty) = self.return_path(tail, rest, budget)?;
            return Ok((format!("{code}{suffix}"), ty));
        }
        Err("helper is missing a return value".into())
    }
}

struct Fields<'a> {
    owner: &'a str,
    used: HashSet<String>,
    calls: HashSet<(String, usize)>,
}
impl ast::Visitor for Fields<'_> {
    fn visit_expr_call(&mut self, c: ast::ExprCall) {
        if let Some(key) = qualified(&c.func) {
            for (position, e) in c.args.iter().enumerate() {
                if ident(e) == Some(self.owner) {
                    self.calls.insert((key.clone(), position));
                }
            }
        }
        self.generic_visit_expr_call(c);
    }
    fn visit_expr_attribute(&mut self, a: ast::ExprAttribute) {
        if ident(&a.value) == Some(self.owner) {
            self.used.insert(a.attr.to_string());
        }
        self.generic_visit_expr_attribute(a);
    }
}

// Trace only fields reachable from the specific argument. Avoid counting
// unused fields and avoid exponential recursion through shared helpers.
fn used_fields<'a>(
    scope: &'a Symbols<'a>,
    owner: &str,
    stmts: &[Stmt],
    class: &ast::StmtClassDef,
    seen: &mut HashSet<(*const ast::StmtFunctionDef, usize)>,
    depth: usize,
) -> Result<HashSet<String>> {
    use ast::Visitor;
    if depth >= 12 {
        return Err("excessive struct forwarding depth".into());
    }
    let mut fields = Fields {
        owner,
        used: HashSet::new(),
        calls: HashSet::new(),
    };
    for stmt in stmts {
        fields.visit_stmt(stmt.clone());
    }
    for (callee, position) in fields.calls {
        let (unit, key) = if let Some((index, original)) = scope.imported.get(&callee) {
            (&scope.dependencies[*index].0, original.as_str())
        } else {
            (scope, callee.as_str())
        };
        let Some(candidates) = unit.helpers.get(key) else {
            continue;
        };
        for &f in candidates {
            if !seen.insert((std::ptr::from_ref(f), position)) {
                continue;
            }
            let Some(arg) = f.args.args.get(position) else {
                continue;
            };
            let Some(ty) = arg.def.annotation.as_deref().and_then(qualified) else {
                continue;
            };
            let Some((expected, _)) = unit.structure(&ty) else {
                continue;
            };
            if std::ptr::eq(class, expected) {
                fields.used.extend(used_fields(
                    unit,
                    &arg.def.arg,
                    &f.body,
                    class,
                    seen,
                    depth + 1,
                )?);
            }
        }
    }
    Ok(fields.used)
}

impl Compiler<'_> {
    pub(super) fn reference(&self, expr: &Expr) -> Option<String> {
        if let Expr::Attribute(a) = expr {
            let key = (ident(&a.value)?.to_owned(), a.attr.to_string());
            return self.members.get(&key).cloned();
        }
        let name = ident(expr)?;
        if self.depth != 0 {
            return self.handles.get(name).cloned();
        }
        Some(name.to_owned())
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
        let mut used = used_fields(self.module(), owner, stmts, class, &mut HashSet::new(), 0)?;
        if used.is_empty() {
            return Err(format!("no reachable fields of {owner}"));
        }
        let mut args = Vec::new();
        for stmt in without_doc(&class.body) {
            if let Stmt::AnnAssign(field) = stmt {
                let key = checked_name(ident(&field.target).ok_or("expected named field")?)?;
                if used.remove(key) {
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
        if !used.is_empty() {
            return Err(format!("unknown member of {owner}"));
        }
        Ok(args)
    }
}
