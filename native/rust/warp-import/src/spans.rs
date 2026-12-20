// SPDX-License-Identifier: AGPL-3.0-only
//! Prove a complete disjoint partition from a schedule helper. Expand
//! CPU batches back into logical items before host checks and dispatch.
//! No scheduler names, batch sizes or model-specific operations are assumed.
use super::*;
use ast::Operator;

pub(super) struct Span<'b> {
    pub prefix: &'b [Stmt],
    pub body: &'b [Stmt],
    pub thread: &'b str,
    array: &'b str,
    rows: &'b str,
    lanes: usize,
    batch: usize,
}

fn identifier(e: &Expr, name: &str) -> bool {
    ident(e) == Some(name)
}
fn call<'b>(expr: &'b Expr, name: &str) -> Option<&'b [Expr]> {
    let Expr::Call(c) = expr else {
        return None;
    };
    if warp(&c.func) != Some(name) || !c.keywords.is_empty() {
        return None;
    }
    Some(&c.args)
}
pub(super) fn dim(e: &Expr) -> Option<&str> {
    let Expr::Subscript(s) = e else {
        return None;
    };
    let Expr::Attribute(a) = s.value.as_ref() else {
        return None;
    };
    if a.attr.as_str() != "shape" || symbols::integer(&s.slice) != Some(0) {
        return None;
    }
    ident(&a.value)
}
fn op(e: &Expr, token: Operator) -> Option<(&Expr, &Expr)> {
    let Expr::BinOp(b) = e else {
        return None;
    };
    if b.op != token {
        return None;
    }
    Some((&b.left, &b.right))
}
fn increment(e: &Expr, key: &str) -> bool {
    matches!(op(e,Operator::Add),Some((id,one)) if identifier(id,key)&&symbols::integer(one)==Some(1))
}
fn triple(r: &ast::StmtReturn) -> Option<(&Expr, &Expr)> {
    let [lo, hi, one] = call(r.value.as_deref()?, "vec3i")? else {
        return None;
    };
    if symbols::integer(one) != Some(1) {
        return None;
    }
    Some((lo, hi))
}

// Accept only a literal two-way host/device dispatch choice.
fn serial(test: &Expr, scope: &Symbols<'_>) -> Option<()> {
    let Expr::Call(c) = test else {
        return None;
    };
    let [f] = scope.helpers.get(ident(&c.func)?)?.as_slice() else {
        return None;
    };
    if !c.args.is_empty() || !c.keywords.is_empty() || !f.args.args.is_empty() {
        return None;
    }
    let d = intrinsics::declaration(f)?;
    if intrinsics::lower(f, d, &[], None, &scope.types).ok()? != ("true".into(), "bool") {
        return None;
    }
    let [Expr::Constant(s)] = d.args.as_slice() else {
        return None;
    };
    let Constant::Str(text) = &s.value else {
        return None;
    };
    let mut lines = text.lines().map(str::trim).filter(nonempty);
    if !matches!(
        lines.next(),
        Some("#ifdef __CUDA_ARCH__" | "#if defined(__CUDA_ARCH__)")
    ) || !lines.eq(["return false;", "#else", "return true;", "#endif"])
    {
        return None;
    }
    Some(())
}
fn nonempty(line: &&str) -> bool {
    !line.is_empty()
}

fn chunk(e: &Expr, constants: &HashMap<String, i32>) -> Option<usize> {
    let n = if let Some(key) = ident(e) {
        *constants.get(key)?
    } else {
        symbols::integer(e)?
    };
    if n <= 0 {
        return None;
    }
    Some(n as usize)
}
fn prove(
    f: &ast::StmtFunctionDef,
    scope: &Symbols<'_>,
    constants: &HashMap<String, i32>,
) -> Option<usize> {
    let [i, n, map] = f.args.args.as_slice() else {
        return None;
    };
    let t = i.def.arg.as_str();
    let m = map.def.arg.as_str();
    let [Stmt::If(guard), Stmt::Return(parallel)] = symbols::without_doc(&f.body) else {
        return None;
    };
    if !guard.orelse.is_empty() {
        return None;
    }
    serial(&guard.test, scope)?;
    let (first, end) = triple(parallel)?;
    if !identifier(first, t) || !increment(end, t) {
        return None;
    }
    let [Stmt::Assign(count), Stmt::Return(batched)] = guard.body.as_slice() else {
        return None;
    };
    let [target] = count.targets.as_slice() else {
        return None;
    };
    let [test, major, minor] = call(&count.value, "where")? else {
        return None;
    };
    if rows::condition(test) != Some(m) || dim(major) != Some(m) || !identifier(minor, &n.def.arg) {
        return None;
    }
    let (lo, hi) = triple(batched)?;
    let (start, width) = op(lo, Operator::Mult)?;
    let [last, size] = call(hi, "min")? else {
        return None;
    };
    let (stop, step) = op(last, Operator::Mult)?;
    if !identifier(start, t)
        || !increment(stop, t)
        || !identifier(size, ident(target)?)
        || chunk(width, constants)? != chunk(step, constants)?
    {
        return None;
    }
    chunk(width, constants)
}

impl Compiler<'_> {
    pub(super) fn span<'b>(&self, stmts: &'b [Stmt]) -> Option<Span<'b>> {
        let [prefix @ .., Stmt::Assign(span), Stmt::For(loop_)] = stmts else {
            return None;
        };
        if self.indices.as_slice() != ["__gpu_inline"]
            || !loop_.orelse.is_empty()
            || values::returns(&loop_.body)
        {
            return None;
        }
        let [key] = span.targets.as_slice() else {
            return None;
        };
        let binding = ident(key)?;
        let thread = checked_name(ident(&loop_.target)?).ok()?;
        if self.params.contains(binding) || self.params.contains(thread) || thread == binding {
            return None;
        }
        let Expr::Call(range) = loop_.iter.as_ref() else {
            return None;
        };
        if !identifier(&range.func, "range") || range.args.len() != 3 || !range.keywords.is_empty()
        {
            return None;
        }
        for (j, index) in range.args.iter().enumerate() {
            let Expr::Subscript(part) = index else {
                return None;
            };
            if !identifier(&part.value, binding) || symbols::integer(&part.slice) != Some(j as i32)
            {
                return None;
            }
        }
        let Expr::Call(s) = span.value.as_ref() else {
            return None;
        };
        let [tid, count, table] = s.args.as_slice() else {
            return None;
        };
        let array = dim(count)?;
        let rows = ident(table)?;
        if !is_tid(tid)
            || !s.keywords.is_empty()
            || self.ranks.get(array) != Some(&1)
            || self.arrays.get(rows) != Some(&"i32")
            || self.ranks.get(rows) != Some(&1)
            || self.vectors.contains_key(rows)
        {
            return None;
        }
        let owner = self.module();
        let name = qualified(&s.func)?;
        let (scope, constants, original) = if let Some((unit, key)) = owner.imported.get(&name) {
            let (scope, ints) = owner.dependencies[*unit].as_ref();
            (scope, ints, key.as_str())
        } else {
            (owner, &self.constants, name.as_str())
        };
        let mut found = None;
        for &candidate in scope.helpers.get(original)? {
            let args = &candidate.args;
            let [a, b, c] = args.args.as_slice() else {
                continue;
            };
            if parameter(a.def.annotation.as_deref()?, self.alias, &scope.types).ok()
                != Some(("i32", 0))
                || parameter(b.def.annotation.as_deref()?, self.alias, &scope.types).ok()
                    != Some(("i32", 0))
                || parameter(c.def.annotation.as_deref()?, self.alias, &scope.types).ok()
                    != Some(("i32", 1))
            {
                continue;
            }
            if found.is_some()
                || args.vararg.is_some()
                || args.kwarg.is_some()
                || !args.kwonlyargs.is_empty()
                || !args.posonlyargs.is_empty()
            {
                return None;
            }
            found = Some(prove(candidate, scope, constants)?);
        }
        Some(Span {
            prefix,
            body: &loop_.body,
            thread,
            array,
            rows,
            lanes: self.vectors.get(array).copied().unwrap_or(1),
            batch: found?,
        })
    }
}

impl Span<'_> {
    pub fn validate(&self) -> Result<()> {
        // Restrict the prefix to pure scalar setup and early exits.
        // It must be safe to repeat for each logical item.
        for stmt in self.prefix {
            match stmt {
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    let name = ident(&a.targets[0]).ok_or("expected a local batch prelude")?;
                    if symbols::assigns_integer(self.body, name) {
                        return Err("mutating a variable shared across a batch".into());
                    }
                }
                Stmt::If(b)
                    if b.orelse.is_empty() && matches!(b.body.as_slice(), [Stmt::Return(_)]) => {}
                _ => return Err("unsupported batch prelude".into()),
            }
        }
        Ok(())
    }
    pub fn matches(&self, rows: &str) -> bool {
        rows == self.rows
    }
    pub fn launcher(&self, name: &str, inner: &str, args: &[Argument]) -> String {
        let mut parameters = String::new();
        let mut inputs = String::new();
        for a in args {
            let id = &a.name;
            let typ = if a.array {
                let access = if a.writable { "mut " } else { "" };
                format!("&{access}gpu_execution::Buffer<{}>", a.ty)
            } else {
                a.ty.into()
            };
            parameters.push_str(&format!(",v_{id}:{typ}"));
            inputs.push_str(&format!(",v_{id}"));
        }
        let (rows, array, lanes, batch) = (self.rows, self.array, self.lanes, self.batch);
        format!(
            "#[allow(non_snake_case,clippy::too_many_arguments)]
pub fn {name}(device:&gpu_execution::Device,dim:usize{parameters})->gpu_execution::Result<()> {{
    let n=if v_{rows}.is_empty(){{v_{array}.len()/{lanes}}}else{{v_{rows}.len()}};
    let expected=if device.target()==gpu_execution::Target::Cpu{{n.div_ceil({batch})}}else{{n}};
    if dim!=expected{{return Err(\"incomplete or excessive batched launch\".into());}}
    {inner}(device,n{inputs})
}}
"
        )
    }
}
