// SPDX-License-Identifier: AGPL-3.0-only
//! Fixed-size products are kept in scalar registers. A projection of a
//! pure helper can be recomputed without side effects. Destructuring first
//! evaluates every RHS into temporaries, including for a swap.
use super::*;

pub(super) const LOCAL_LIMIT: usize = execution_ir::MAX_RECORD_WIDTH;

// Preserve Warp's operation order, including at t=0 and t=1. Bind
// each operand before arithmetic so a scalar expression runs only once.
pub(super) fn lerp(
    (a, ty): (String, Ty),
    (b, other): (String, Ty),
    (weight, w): (String, Ty),
) -> Result<(String, Ty)> {
    if ty != other || ty != w || !matches!(ty, "f32" | "f64") {
        return Err("lerp requires matching float components and weight".into());
    }
    Ok((format!("{{let lerp_a={a};let lerp_b={b};let lerp_t={weight};lerp_a*(1{ty}-lerp_t)+lerp_b*lerp_t}}"), ty))
}

/// Warp v1.17.0 codegen.py, Adjoint.vector_component_index:
/// one character, valid only within the declared vector width.
pub(super) fn named_lane(name: &str, width: usize) -> Result<usize> {
    let index = match name {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        "w" => 3,
        _ => return Err(format!("unsupported vector component .{name}")),
    };
    if index >= width {
        return Err(format!("vector component .{name} exceeds width {width}"));
    }
    Ok(index)
}

pub fn vector(name: &str) -> Option<(usize, Ty)> {
    match name {
        "transform" => return Some((7, "f32")),
        "transformd" => return Some((7, "f64")),
        _ => {}
    }
    if matches!(name, "vec2" | "vec3" | "vec4") {
        return Some((name[3..].parse().ok()?, "f32"));
    }
    let suffix = name.strip_prefix("vec")?;
    let ty = match suffix.as_bytes().last()? {
        b'd' => "f64",
        b'f' => "f32",
        b'i' => "i32",
        b's' => "i16",
        _ => return None,
    };
    let digits = suffix.get(..suffix.len() - 1)?;
    if digits.starts_with('0') || !digits.as_bytes().iter().all(u8::is_ascii_digit) {
        return None;
    }
    let width = digits.parse().ok()?;
    if !(2..=LOCAL_LIMIT).contains(&width) {
        return None;
    }
    Some((width, ty))
}
/// Scalar representation of one tuple member. A vector member owns one
/// register per lane. Reconcile the complete type at every return.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Field {
    pub scalar: Ty,
    pub width: usize,
}
impl Field {
    pub fn scalar(ty: Ty) -> Self {
        Self {
            scalar: ty,
            width: 1,
        }
    }
    pub fn declared(ty: Ty) -> Self {
        if let Some((width, scalar)) = vector(ty) {
            Self { scalar, width }
        } else {
            Self::scalar(ty)
        }
    }
    pub fn suffix(&self, index: usize, lane: usize) -> String {
        if self.width == 1 {
            index.to_string()
        } else {
            format!("{index}_{lane}")
        }
    }
}
fn arity(e: &Expr) -> Option<usize> {
    match e {
        Expr::Call(c) if warp(&c.func) == Some("quat_rpy") => Some(4),
        Expr::Call(c)
            if matches!(
                warp(&c.func),
                Some("cross" | "quat_rotate" | "quat_rotate_inv")
            ) =>
        {
            Some(3)
        }
        Expr::Call(c) => Some(vector(warp(&c.func)?)?.0),
        Expr::Tuple(t) => Some(t.elts.len()),
        _ => None,
    }
}

pub(super) fn lane_name(base: &str, i: usize) -> String {
    format!("__gpu_lane_{i}_{base}")
}

// A helper return inside nested loops exits the entire helper and
// leaves the caller active. Use one typed accumulator and an explicit
// exit flag. No duplication of the loop body or fallthrough path.
pub(super) fn returns_in_loop(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::For(f) if returns(&f.body) => return true,
            Stmt::While(w) if returns(&w.body) => return true,
            Stmt::If(b) if returns_in_loop(&b.body) || returns_in_loop(&b.orelse) => return true,
            _ => {}
        }
    }
    false
}
pub fn returns(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::Return(_) => return true,
            Stmt::While(w) if returns(&w.body) => return true,
            Stmt::For(f) if returns(&f.body) => return true,
            Stmt::If(b) if returns(&b.body) || returns(&b.orelse) => return true,
            _ => {}
        }
    }
    false
}

// Infer shape from the returned expression without applying scalar or
// precision coercions. Every lane is checked again when it is emitted.
fn returned_width(
    scope: &Symbols<'_>,
    f: &ast::StmtFunctionDef,
    value: &Expr,
    depth: u8,
) -> Option<usize> {
    if depth >= 12 {
        return None;
    }
    if let Some(id) = ident(value) {
        for a in &f.args.args {
            if a.def.arg.as_str() == id {
                return Some(
                    vector(dtype(a.def.annotation.as_deref()?, None, &scope.types).ok()?)?.0,
                );
            }
        }
        for item in f.body.iter().rev() {
            if let Stmt::Assign(set) = item {
                if set.targets.len() == 1 && ident(&set.targets[0]) == Some(id) {
                    return returned_width(scope, f, &set.value, depth + 1);
                }
            }
        }
        return None;
    }
    match value {
        Expr::Subscript(s) => {
            let array = ident(&s.value)?;
            let arg = f.args.args.iter().find(|a| a.def.arg.as_str() == array)?;
            let (ty, rank) = parameter(arg.def.annotation.as_deref()?, None, &scope.types).ok()?;
            if rank == 0 {
                return None;
            }
            Some(vector(ty)?.0)
        }
        Expr::UnaryOp(op) => returned_width(scope, f, &op.operand, depth + 1),
        Expr::BinOp(op) => {
            if let Some(width) = returned_width(scope, f, &op.left, depth + 1) {
                return Some(width);
            }
            returned_width(scope, f, &op.right, depth + 1)
        }
        Expr::Call(c)
            if matches!(
                warp(&c.func),
                Some("cw_mul" | "cw_div" | "lerp" | "normalize")
            ) =>
        {
            returned_width(scope, f, c.args.first()?, depth + 1)
        }
        _ => result_width(scope, value, depth),
    }
}

fn result_width(scope: &Symbols<'_>, expr: &Expr, depth: u8) -> Option<usize> {
    if let Some(n) = arity(expr) {
        return Some(n);
    }
    if depth >= 12 {
        return None;
    }
    let Expr::Call(c) = expr else { return None };
    let key = qualified(&c.func)?;
    let (unit, original) = if let Some((idx, name)) = scope.imported.get(&key) {
        (&scope.dependencies[*idx].0, name.as_str())
    } else {
        (scope, key.as_str())
    };
    if let Some(&(n, _)) = unit.constructors.get(original) {
        return Some(n);
    }
    let mut count = None;
    for f in unit.helpers.get(original)? {
        if let Some(r) = &f.returns {
            if let Ok(ty) = dtype(r, None, &unit.types) {
                if let Some((width, _)) = vector(ty) {
                    if let Some(old) = count.replace(width) {
                        if width != old {
                            return None;
                        }
                    }
                    continue;
                }
            }
        }
        let Some(Stmt::Return(ret)) = f.body.last() else {
            return None;
        };
        let n = returned_width(unit, f, ret.value.as_deref()?, depth + 1)?;
        if let Some(old) = count.replace(n) {
            if n != old {
                return None;
            }
        }
    }
    count
}

impl Compiler<'_> {
    pub(super) fn inner_product(
        &mut self,
        x: &Expr,
        y: Option<&Expr>,
        root: bool,
    ) -> Result<(String, Ty)> {
        let n = self.width(x).ok_or("expected a vector")?;
        let rhs = match y {
            Some(v) => self.width(v),
            None => Some(n),
        };
        if !(2..=4).contains(&n) || rhs != Some(n) {
            return Err("incompatible dot product widths".into());
        }
        let mut code = String::new();
        let mut ty = None;
        let mut terms = Vec::new();
        for k in 0..n {
            let (a, t) = self.project(x, k, n)?;
            if !matches!(t, "f64" | "f32") || ty.is_some() && ty != Some(t) {
                return Err("expected matching floating point vectors".into());
            }
            ty = Some(t);
            code.push_str(&format!("let dot_a_{k}={a};"));
            let other = if let Some(b) = y {
                let (b, u) = self.project(b, k, n)?;
                if t != u {
                    return Err("incompatible dot product element types".into());
                }
                code.push_str(&format!("let dot_b_{k}={b};"));
                format!("dot_b_{k}")
            } else {
                format!("dot_a_{k}")
            };
            terms.push(format!("dot_a_{k}*{other}"));
        }
        let t = ty.ok_or("empty vector")?;
        if n == 4 {
            terms.insert(0, format!("0{t}"));
        }
        let sum = terms.join("+");
        let op = if root { ".sqrt()" } else { "" };
        Ok((format!("{{{code}({sum}){op}}}"), t))
    }
    pub(super) fn width(&self, e: &Expr) -> Option<usize> {
        if let Expr::BinOp(b) = e {
            if let Some(n) = self.width(&b.left) {
                return Some(n);
            }
            return self.width(&b.right);
        }
        if let Expr::UnaryOp(u) = e {
            return self.width(&u.operand);
        }
        if let Expr::Subscript(s) = e {
            return self.vectors.get(&self.reference(&s.value)?).copied();
        }
        if let Some(n) = arity(e) {
            return Some(n);
        }
        if let Some(id) = ident(e) {
            return self.products.get(id).copied();
        }
        if let Expr::Call(c) = e {
            if matches!(
                warp(&c.func),
                Some("cw_mul" | "cw_div" | "lerp" | "normalize")
            ) {
                return self.width(c.args.first()?);
            }
        }
        result_width(self.module(), e, 0)
    }

    // Tuple results also use scalar registers. Width alone does not
    // prove a named lane exists. Defer ambiguous helper results to the
    // checked frontend, which retains the return type.
    fn may_be_tuple(&self, e: &Expr) -> bool {
        match e {
            Expr::Tuple(_) => true,
            Expr::Name(n) => self.tuple_products.contains(n.id.as_str()),
            Expr::Call(call) => match qualified(&call.func) {
                Some(key) => self.module().has_helper(&key),
                None => true,
            },
            Expr::BinOp(op) => self.may_be_tuple(&op.left) || self.may_be_tuple(&op.right),
            Expr::UnaryOp(op) => self.may_be_tuple(&op.operand),
            _ => false,
        }
    }

    pub(super) fn read_lane(
        &mut self,
        e: &Expr,
        field: &str,
        width: usize,
    ) -> Result<(String, Ty)> {
        if self.may_be_tuple(e) {
            return Err("named components require a known vector, not a tuple".into());
        }
        let index = named_lane(field, width)?;
        if matches!(e, Expr::Name(_) | Expr::Subscript(_)) {
            return self.project(e, index, width);
        }
        // A constructor can contain effects or type errors in any lane.
        // Materialize its operands before extracting one component.
        let prior = self.pure;
        self.pure = true;
        let result = self.bind_product(e, width);
        self.pure = prior;
        let (bindings, types) = result?;
        Ok((format!("{{{bindings} __gpu_tuple_{index}}}"), types[index]))
    }

    pub fn project(&mut self, e: &Expr, part: usize, count: usize) -> Result<(String, Ty)> {
        if part >= count || !(2..=LOCAL_LIMIT).contains(&count) {
            return Err("invalid component".into());
        }
        if let Some(name) = ident(e) {
            if self.products.get(name) != Some(&count) {
                return Err("incompatible product type".into());
            }
            let id = lane_name(name, part);
            let ty = *self.locals.get(&id).ok_or("uninitialised component")?;
            return Ok((format!("v_{id}"), ty));
        }
        match e {
            Expr::UnaryOp(u) if u.op == ast::UnaryOp::USub => {
                let (part, t) = self.project(&u.operand, part, count)?;
                if !matches!(t, "i32" | "f32" | "f64") {
                    return Err("invalid vector negation".into());
                }
                Ok((format!("(-{part})"), t))
            }
            Expr::BinOp(b) => {
                let a = self.width(&b.left);
                let z = self.width(&b.right);
                if a.is_some() && a != Some(count) || z.is_some() && z != Some(count) {
                    return Err("incompatible vector widths".into());
                }
                let op = match b.op {
                    ast::Operator::Add if a == z => "+",
                    ast::Operator::Sub if a == z => "-",
                    ast::Operator::Mult if a.is_some() != z.is_some() => "*",
                    ast::Operator::Div if a.is_some() && z.is_none() => "/",
                    _ => return Err("unsupported vector arithmetic".into()),
                };
                let (left, t) = if a.is_some() {
                    self.project(&b.left, part, count)?
                } else {
                    self.expr(&b.left)?
                };
                let (right, u) = if z.is_some() {
                    self.project(&b.right, part, count)?
                } else {
                    self.expr(&b.right)?
                };
                if t != u {
                    return Err("incompatible vector element types".into());
                }
                let left = self.effects.sums.observe(&b.left, b.op, &b.right, t, left);
                let right = self.effects.sums.observe(&b.right, b.op, &b.left, t, right);
                Ok((format!("({left} {op} {right})"), t))
            }
            Expr::Subscript(s) => {
                let name = self.reference(&s.value).ok_or("expected a vector array")?;
                if self.vectors.get(&name) != Some(&count) {
                    return Err("vector load width mismatch".into());
                }
                let index = self.vector_index(&name, &s.slice, false)?;
                Ok((
                    format!("v_{name}[(({index}) * {count}i32 + {part}i32) as usize]"),
                    self.arrays[&name],
                ))
            }
            Expr::Tuple(t) if t.elts.len() == count => self.expr(&t.elts[part]),
            Expr::Call(c) => {
                if matches!(
                    warp(&c.func),
                    Some("normalize" | "cross" | "quat_rpy" | "quat_rotate" | "quat_rotate_inv")
                ) {
                    let prior = self.pure;
                    self.pure = true;
                    let result = self.vector_builtin(c, count);
                    self.pure = prior;
                    let (bindings, ty) = result?;
                    return Ok((format!("{{{bindings} __gpu_tuple_{part}}}"), ty));
                }
                if warp(&c.func) == Some("lerp") {
                    let [a, b, weight] = c.args.as_slice() else {
                        return Err("lerp requires two vectors and a scalar weight".into());
                    };
                    if !c.keywords.is_empty() {
                        return Err("unexpected lerp keyword".into());
                    }
                    // Projection may repeat a helper for each component.
                    // Permit only pure inputs in this path.
                    let prior = self.pure;
                    self.pure = true;
                    let left = self.project(a, part, count)?;
                    let right = self.project(b, part, count)?;
                    let t = self.expr(weight)?;
                    self.pure = prior;
                    return lerp(left, right, t);
                }
                if let Some(op @ ("cw_mul" | "cw_div")) = warp(&c.func) {
                    let [left, right] = c.args.as_slice() else {
                        return Err("expected two vectors".into());
                    };
                    if !c.keywords.is_empty() {
                        return Err("unexpected component-wise keyword".into());
                    }
                    let (x, ty) = self.project(left, part, count)?;
                    let (y, other) = self.project(right, part, count)?;
                    if ty != other || !matches!(ty, "f32" | "f64") {
                        return Err("expected matching floating-point vectors".into());
                    }
                    let symbol = if op == "cw_mul" { "*" } else { "/" };
                    return Ok((format!("({x} {symbol} {y})"), ty));
                }
                let registered = match qualified(&c.func) {
                    Some(k) => self.module().constructors.get(&k).copied(),
                    None => None,
                };
                if let Some((width, ty)) = warp(&c.func).and_then(vector).or(registered) {
                    if !c.keywords.is_empty() {
                        return Err("unexpected vector keyword".into());
                    }
                    if width != count
                        || c.args.len() != width && c.args.len() != 1 && !c.args.is_empty()
                    {
                        return Err("vector arity mismatch".into());
                    }
                    if c.args.is_empty() {
                        return Ok((format!("0{ty}"), ty));
                    }
                    let pos = if c.args.len() == 1 { 0 } else { part };
                    // Vector constructor literals use the component
                    // precision. Ordinary arithmetic still has its own type.
                    if ty == "f64" {
                        if let Some(value) = symbols::decimal(&c.args[pos]) {
                            if value.is_finite() {
                                return Ok((format!("({value:?}f64)"), ty));
                            }
                        }
                    }
                    let (code, actual) = self.expr(&c.args[pos])?;
                    if actual != ty {
                        return Err("vector component type mismatch".into());
                    }
                    return Ok((code, ty));
                }
                let name = qualified(&c.func).ok_or("expected tuple helper")?;
                self.inline_part(&name, c, Some((part, count)))
            }
            _ => Err("expected tuple or vector value".into()),
        }
    }

    // Only take selector facts from storage whose loads have a checked
    // index policy. The wrapper validates the entire immutable byte map.
    pub(super) fn lane_source(&self, value: &Expr) -> Option<String> {
        let Expr::Call(c) = value else { return None };
        if !c.keywords.is_empty()
            || !matches!(
                qualified(&c.func).as_deref(),
                Some("int" | "wp.int32" | "warp.int32")
            )
        {
            return None;
        }
        let [Expr::Subscript(s)] = c.args.as_slice() else {
            return None;
        };
        let [tid] = self.indices.as_slice() else {
            return None;
        };
        let id = self.reference(&s.value)?;
        let index = ident(&s.slice)?;
        if self.arrays.get(&id) != Some(&"u8")
            || self.ranks.get(&id) != Some(&1)
            || (index != tid && !self.segment_locals.contains_key(index))
        {
            return None;
        }
        Some(id)
    }

    // Projecting a local vector needs a small register select. The
    // selector is a loop index (possibly plus a nonnegative literal)
    // proven to stay in the vector, also across typed helper calls.
    fn selector(&mut self, index: &Expr, count: usize) -> Result<(String, std::ops::Range<usize>)> {
        let (variable, offset) = match index {
            Expr::BinOp(add) if add.op == ast::Operator::Add => {
                let offset = symbols::integer(&add.right).ok_or("expected constant lane offset")?;
                (
                    add.left.as_ref(),
                    usize::try_from(offset).map_err(|_| "negative lane offset")?,
                )
            }
            other => (other, 0),
        };
        let key = ident(variable).ok_or("expected bounded component")?;
        // Constants propagate through immutable helper parameters. A
        // launch scalar can instead be checked once in the host wrapper.
        if let Some(range) = self.intervals.lanes(key, offset) {
            if range.end > count {
                return Err("loop-carried component may exceed vector width".into());
            }
            let (index, t) = self.expr(index)?;
            if t != "i32" {
                return Err("expected integer selector".into());
            }
            return Ok((index, range));
        }
        let n = if let Some(&bound) = self.fixed.get(key) {
            bound
        } else if let Some(literal) = self.constant_index(variable) {
            let lane = literal.checked_add(offset).ok_or("lane overflow")?;
            if lane >= count {
                return Err("constant lane exceeds vector width".into());
            }
            let (code, t) = self.expr(index)?;
            if t != "i32" {
                return Err("expected integer selector".into());
            }
            return Ok((code, lane..lane + 1));
        } else if let Some(source) = self.lane_sources.get(key) {
            let bound = count
                .checked_sub(offset)
                .ok_or("lane offset exceeds vector width")?;
            let allowed = self.lane_limits.entry(source.clone()).or_insert(bound);
            *allowed = (*allowed).min(bound);
            bound
        } else if let Some(source) = self.scalar_names.get(key) {
            let bound = count
                .checked_sub(offset)
                .ok_or("lane offset exceeds vector width")?;
            let allowed = self.index_limits.entry(source.clone()).or_insert(bound);
            *allowed = (*allowed).min(bound);
            bound
        } else {
            return Err("expected constant component, launch scalar or bounded loop index".into());
        };
        let end = offset.checked_add(n).ok_or("invalid component bound")?;
        if end > count || n == 0 {
            return Err("lane range exceeds vector width".into());
        }
        let (code, ty) = self.expr(index)?;
        if ty != "i32" {
            return Err("expected integer selector".into());
        }
        Ok((code, offset..end))
    }

    pub(super) fn write_lane(
        &mut self,
        s: &ast::ExprSubscript,
        op: &str,
        rhs: &str,
        ty: Ty,
    ) -> Result<String> {
        let key = ident(&s.value).ok_or("expected vector local")?;
        let count = self.products[key];
        let (index, range) = self.selector(&s.slice, count)?;
        let mut code = format!("{{let __gpu_index={index};let __gpu_val={rhs};\n");
        for i in range {
            let (target, t) = self.project(&s.value, i, count)?;
            if t != ty {
                return Err("inconsistent lane types".into());
            }
            code.push_str(&format!(
                "if __gpu_index=={i}i32 {{{target}{op}__gpu_val;}}\n"
            ));
        }
        code.push('}');
        Ok(code)
    }

    pub fn component(
        &mut self,
        s: &ast::ExprSubscript,
        write: bool,
    ) -> Result<Option<(String, Ty)>> {
        let Some(count) = self.width(&s.value) else {
            return Ok(None);
        };
        let Expr::Constant(v) = s.slice.as_ref() else {
            if write {
                return Err("expected local vector assignment".into());
            }
            let (index, mut range) = self.selector(&s.slice, count)?;
            let (initial, t) = self.project(&s.value, range.next().ok_or("empty range")?, count)?;
            let mut code = format!("{{let __gpu_index={index};let mut __gpu_lane={initial};\n");
            for i in range {
                let (value, ty) = self.project(&s.value, i, count)?;
                if ty != t {
                    return Err("inconsistent lane types".into());
                }
                code.push_str(&format!("if __gpu_index=={i}i32 {{__gpu_lane={value};}}\n"));
            }
            code.push_str("__gpu_lane}");
            return Ok(Some((code, t)));
        };
        let Constant::Int(i) = &v.value else {
            return Err("expected integer component".into());
        };
        if write && ident(&s.value).is_none() {
            return Err("component target must be a local".into());
        }
        let lane = i.to_string().parse().map_err(|_| "invalid component")?;
        Ok(Some(self.project(&s.value, lane, count)?))
    }

    // Bind all components of a helper call in one block. They are kept
    // in separate scalar registers because CubeCL branch result types do
    // not include arbitrary tuples. No source-level body is duplicated.
    pub(super) fn bind_product(&mut self, value: &Expr, count: usize) -> Result<(String, Vec<Ty>)> {
        let (code, fields) = self.bind_fields(value, count)?;
        let mut types = Vec::with_capacity(count);
        for field in fields {
            if field.width != 1 {
                return Err("nested products require tuple unpacking".into());
            }
            types.push(field.scalar);
        }
        Ok((code, types))
    }
    pub(super) fn bind_fields(
        &mut self,
        value: &Expr,
        count: usize,
    ) -> Result<(String, Vec<Field>)> {
        if !(2..=LOCAL_LIMIT).contains(&count) {
            return Err("unsupported product size".into());
        }
        let mut code = String::new();
        if let Expr::Call(call) = value {
            if matches!(
                warp(&call.func),
                Some("normalize" | "cross" | "quat_rpy" | "quat_rotate" | "quat_rotate_inv")
            ) {
                let (code, ty) = self.vector_builtin(call, count)?;
                return Ok((code, vec![Field::scalar(ty); count]));
            }
            if let Some(key) = qualified(&call.func) {
                if self.module().has_helper(&key) {
                    let mut fields = vec![Field::default(); count];
                    let (body, _) = self.invoke(&key, call, None, false, &mut fields)?;
                    let level = self.depth + 1;
                    let mut bindings = String::new();
                    for (i, field) in fields.iter().enumerate() {
                        if field.width == 0 {
                            return Err("missing helper result".into());
                        }
                        let init = if field.scalar == "bool" {
                            "false".to_owned()
                        } else {
                            format!("0{}", field.scalar)
                        };
                        for lane in 0..field.width {
                            let slot = field.suffix(i, lane);
                            code.push_str(&format!(
                                "let mut __gpu_result_{level}_{slot}={init};\n"
                            ));
                            bindings.push_str(&format!(
                                "let __gpu_tuple_{slot}=__gpu_result_{level}_{slot};\n"
                            ));
                        }
                    }
                    code.push_str(&body);
                    code.push_str(&bindings);
                    return Ok((code, fields));
                }
            }
        }
        let mut fields = Vec::with_capacity(count);
        for i in 0..count {
            if let Expr::Tuple(t) = value {
                if t.elts.len() != count {
                    return Err("tuple arity mismatch".into());
                }
                let member = &t.elts[i];
                if let Some(width) = self.width(member) {
                    if !(2..=LOCAL_LIMIT).contains(&width) || matches!(member, Expr::Tuple(_)) {
                        return Err("expected a vector tuple member".into());
                    }
                    let mut field = Field { scalar: "", width };
                    for lane in 0..width {
                        let (expr, ty) = self.project(member, lane, width)?;
                        if lane != 0 && field.scalar != ty {
                            return Err("vector return needs a common lane type".into());
                        }
                        field.scalar = ty;
                        code.push_str(&format!("let __gpu_tuple_{i}_{lane}={expr};\n"));
                    }
                    fields.push(field);
                    continue;
                }
            }
            let (expr, t) = self.project(value, i, count)?;
            code.push_str(&format!("let __gpu_tuple_{i}={expr};\n"));
            fields.push(Field::scalar(t));
        }
        Ok((code, fields))
    }

    // Quaternion components use Warp's (x, y, z, w) convention.
    fn vector_builtin(&mut self, call: &ast::ExprCall, count: usize) -> Result<(String, Ty)> {
        if !call.keywords.is_empty() {
            return Err("expected positional vector operands".into());
        }
        match (warp(&call.func), call.args.as_slice(), count) {
            (Some("normalize"), [v], 2..=4) if self.width(v) == Some(count) => {
                let (mut code, types) = self.bind_product(v, count)?;
                let ty = types[0];
                if !matches!(ty, "f32" | "f64") || types.iter().any(|&t| t != ty) {
                    return Err("normalize requires a floating point vector".into());
                }
                let squares = (0..count)
                    .map(|i| format!("__gpu_tuple_{i}*__gpu_tuple_{i}"))
                    .collect::<Vec<_>>()
                    .join("+");
                code.push_str(&format!("let norm=({squares}).sqrt();"));
                for i in 0..count {
                    code.push_str(&format!("let mut unit_{i}=0{ty};if norm>0{ty}{{unit_{i}=__gpu_tuple_{i}/norm;}}let __gpu_tuple_{i}=unit_{i};"));
                }
                Ok((code, ty))
            }
            (Some("cross"), _, 3) => self.cross_product(call, count),
            (Some("quat_rpy"), [roll, pitch, yaw], 4) => {
                let mut code = String::new();
                for (angle, axis) in [(roll, "r"), (pitch, "p"), (yaw, "y")] {
                    let (value, ty) = self.expr(angle)?;
                    if ty != "f32" {
                        return Err("quat_rpy requires float32 angles".into());
                    }
                    code.push_str(&format!(
                        "let mut half_{axis}=0f32;half_{axis}=({value})*0.5f32;
                        let c{axis}=half_{axis}.cos();let s{axis}=half_{axis}.sin();"
                    ));
                }
                code.push_str(
                    "let __gpu_tuple_0=cy*sr*cp-sy*cr*sp;
                    let __gpu_tuple_1=cy*cr*sp+sy*sr*cp;
                    let __gpu_tuple_2=sy*cr*cp-cy*sr*sp;
                    let __gpu_tuple_3=cy*cr*cp+sy*sr*sp;",
                );
                Ok((code, "f32"))
            }
            (Some(op @ ("quat_rotate" | "quat_rotate_inv")), [q, v], 3) => {
                if self.width(q) != Some(4) || self.width(v) != Some(3) {
                    return Err("rotation expects a quaternion and vec3".into());
                }
                let (quat, qt) = self.bind_product(q, 4)?;
                let (vec, vt) = self.bind_product(v, 3)?;
                if qt != ["f32"; 4] || vt != ["f32"; 3] {
                    return Err("rotation requires float32 components".into());
                }
                let sign = if op == "quat_rotate" { "+" } else { "-" };
                let mut code = format!(
                    "let (qx,qy,qz,qw)={{{quat}(__gpu_tuple_0,__gpu_tuple_1,__gpu_tuple_2,__gpu_tuple_3)}};
                     let (vx,vy,vz)={{{vec}(__gpu_tuple_0,__gpu_tuple_1,__gpu_tuple_2)}};
                     let scale=2f32*qw*qw-1f32;
                     let along=2f32*(qx*vx+qy*vy+qz*vz);"
                );
                for (i, (a, b, c)) in [("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")]
                    .into_iter()
                    .enumerate()
                {
                    code.push_str(&format!("let __gpu_tuple_{i}=v{a}*scale+q{a}*along {sign} (q{b}*v{c}-q{c}*v{b})*qw*2f32;"));
                }
                Ok((code, "f32"))
            }
            _ => Err("invalid vector builtin arguments".into()),
        }
    }

    fn cross_product(&mut self, call: &ast::ExprCall, count: usize) -> Result<(String, Ty)> {
        let [left, right] = call.args.as_slice() else {
            return Err("cross requires two vec3 operands".into());
        };
        if count != 3
            || !call.keywords.is_empty()
            || self.width(left) != Some(3)
            || self.width(right) != Some(3)
        {
            return Err("cross requires two vec3 operands".into());
        }
        let (left, left_types) = self.bind_product(left, 3)?;
        let (right, right_types) = self.bind_product(right, 3)?;
        let ty = left_types[0];
        if !matches!(ty, "f32" | "f64") || left_types != [ty; 3] || right_types != [ty; 3] {
            return Err("cross requires matching floating-point vectors".into());
        }
        // Bind the complete operands before computing the result. The
        // tuple scopes isolate temporary names in a nested cross product.
        let code = format!(
            "let (cross_a0,cross_a1,cross_a2)={{{left}(__gpu_tuple_0,__gpu_tuple_1,__gpu_tuple_2)}};\n\
             let (cross_b0,cross_b1,cross_b2)={{{right}(__gpu_tuple_0,__gpu_tuple_1,__gpu_tuple_2)}};\n\
             let __gpu_tuple_0=cross_a1*cross_b2-cross_a2*cross_b1;\n\
             let __gpu_tuple_1=cross_a2*cross_b0-cross_a0*cross_b2;\n\
             let __gpu_tuple_2=cross_a0*cross_b1-cross_a1*cross_b0;\n"
        );
        Ok((code, ty))
    }

    pub fn product(
        &mut self,
        target: &Expr,
        value: &Expr,
        op: Option<ast::Operator>,
    ) -> Result<Option<String>> {
        let width = self.width(value);
        if width.is_none() && matches!(op, Some(ast::Operator::Mult | ast::Operator::Div)) {
            let update = if op == Some(ast::Operator::Mult) {
                "*="
            } else {
                "/="
            };
            if let Some(name) = ident(target) {
                if let Some(&n) = self.products.get(name) {
                    // The scale may itself read a lane of the old value.
                    // Evaluate once before writing any component.
                    let (scale, ty) = self.expr(value)?;
                    let mut code = format!("{{let __gpu_scale={scale};\n");
                    for lane in 0..n {
                        let key = lane_name(name, lane);
                        if !matches!(ty, "f32" | "f64") || self.locals.get(&key) != Some(&ty) {
                            return Err("expected matching local vector scale".into());
                        }
                        code.push_str(&format!("v_{key}{update}__gpu_scale;\n"));
                    }
                    code.push('}');
                    return Ok(Some(code));
                }
            }
            if let Expr::Subscript(s) = target {
                if let Some(name) = self.reference(&s.value) {
                    if let Some(&n) = self.vectors.get(&name) {
                        let index = self.vector_index(&name, &s.slice, true)?;
                        let (scale, t) = self.expr(value)?;
                        if !matches!(t, "f32" | "f64") || self.arrays[&name] != t {
                            return Err("expected matching vector scale".into());
                        }
                        let mut code =
                            format!("{{let __gpu_scale={scale};let __gpu_at=({index})*{n}i32;\n");
                        for j in 0..n {
                            code.push_str(&format!(
                                "v_{name}[(__gpu_at+{j}i32) as usize]{update}__gpu_scale;\n"
                            ));
                        }
                        code.push('}');
                        return Ok(Some(code));
                    }
                }
            }
        }
        let assign = match op {
            None => "=",
            Some(_) if width.is_none() => return Ok(None),
            Some(ast::Operator::Add) => "+=",
            Some(ast::Operator::Sub) => "-=",
            _ => return Err("unsupported vector update".into()),
        };
        if let (Expr::Subscript(s), Some(width)) = (target, width) {
            let name = self.reference(&s.value).ok_or("expected a vector target")?;
            if self.vectors.get(&name) != Some(&width) {
                return Err("vector store width mismatch".into());
            }
            let index = self.vector_index(&name, &s.slice, true)?;
            let mut code = String::from("{\n");
            let mut stores = String::new();
            let (bindings, types) = self.bind_product(value, width)?;
            code.push_str(&bindings);
            for (i, t) in types.into_iter().enumerate() {
                if self.arrays[&name] != t {
                    return Err("vector store type mismatch".into());
                }

                stores.push_str(&format!(
                    "v_{name}[(({index})*{width}i32+{i}i32) as usize]{assign}__gpu_tuple_{i};\n"
                ));
            }
            code.push_str(&stores);
            code.push('}');
            return Ok(Some(code));
        }
        let mut keys = Vec::new();
        if let Expr::Tuple(tuple) = target {
            if op.is_some() {
                return Err("augmented tuple assignment".into());
            }
            if width != Some(tuple.elts.len()) {
                return Err("assignment arity mismatch".into());
            }
            for t in &tuple.elts {
                let name = checked_name(ident(t).ok_or("destructure into local names")?)?;
                if self.params.contains(name)
                    || self.indices.contains(&name.to_owned())
                    || self.iterators.contains_key(name)
                    || self.fixed.contains_key(name)
                {
                    return Err("cannot destructure into kernel parameters or indices".into());
                }
                keys.push(name.to_owned());
            }
        } else if let (Some(name), Some(count)) = (ident(target), width) {
            checked_name(name)?;
            if self.params.contains(name)
                || self.locals.contains_key(name)
                || self.iterators.contains_key(name)
                || self.fixed.contains_key(name)
            {
                return Err("cannot replace a scalar with a product".into());
            }
            if op.is_some() && !self.products.contains_key(name) {
                return Err("unknown product".into());
            }
            if let Some(previous) = self.products.get(name) {
                if *previous != count {
                    return Err("cannot change component count".into());
                }
            }
            for i in 0..count {
                keys.push(lane_name(name, i));
            }
        } else {
            return Ok(None);
        }
        if !(2..=LOCAL_LIMIT).contains(&keys.len()) {
            return Err("unsupported product size".into());
        }
        self.split_worker(target, value);
        let (bindings, fields) = self.bind_fields(value, keys.len())?;
        let mut code = String::from("{\n");
        code.push_str(&bindings);
        if let Some(name) = ident(target) {
            if self.effects.stable(name)
                && !self.products.contains_key(name)
                && self.loop_depth == 0
            {
                if let Expr::Call(call) = value {
                    if let Some(source) = ident(&call.func) {
                        self.products_from.insert(name.into(), source.into());
                    }
                }
            }
            if self.may_be_tuple(value) {
                self.tuple_products.insert(name.into());
            }
            self.products.insert(name.into(), keys.len());
        }
        for (i, (base, field)) in keys.into_iter().zip(fields).enumerate() {
            if field.width > 1 {
                if !matches!(target, Expr::Tuple(_))
                    || self.locals.contains_key(&base)
                    || self.declarations.contains_key(&base)
                {
                    return Err("a vector return member requires an unpacked vector local".into());
                }
                if let Some(previous) = self.products.insert(base.clone(), field.width) {
                    if previous != field.width {
                        return Err("destructuring changes a vector width".into());
                    }
                }
            } else if self.products.contains_key(&base) {
                return Err("cannot replace a vector with a scalar tuple member".into());
            }
            for lane in 0..field.width {
                let key = if field.width == 1 {
                    base.clone()
                } else {
                    lane_name(&base, lane)
                };
                let ty = field.scalar;
                for previous in [
                    self.locals.insert(key.clone(), ty),
                    self.declarations.insert(key.clone(), ty),
                ]
                .into_iter()
                .flatten()
                {
                    if previous != ty {
                        return Err("destructuring changes a local type".into());
                    }
                }
                let slot = field.suffix(i, lane);
                code.push_str(&format!("v_{key}{assign}__gpu_tuple_{slot};\n"));
            }
        }
        code.push('}');
        Ok(Some(code))
    }
}

impl Compiler<'_> {
    fn column_key(&self, value: &Expr) -> Option<String> {
        if let Some(name) = ident(value) {
            return self.columns.get(name).cloned();
        }
        let Expr::Subscript(s) = value else {
            return None;
        };
        let Expr::Attribute(a) = s.value.as_ref() else {
            return None;
        };
        if a.attr.as_str() != "shape"
            || !matches!(s.slice.as_ref(),Expr::Constant(c) if matches!(&c.value,Constant::Int(i) if i.to_string()=="1"))
        {
            return None;
        }
        let buffer = self.reference(&a.value)?;
        if self.ranks.get(&buffer) == Some(&2) {
            return Some(buffer);
        }
        None
    }
    pub fn linear_key(&self, value: &Expr) -> Option<String> {
        if let Some(name) = ident(value) {
            return self.flat.get(name).cloned();
        }
        let [row, col] = self.indices.as_slice() else {
            return None;
        };
        let Expr::BinOp(sum) = value else {
            return None;
        };
        if sum.op != ast::Operator::Add || ident(&sum.right) != Some(col) {
            return None;
        }
        let Expr::BinOp(prod) = sum.left.as_ref() else {
            return None;
        };
        if prod.op != ast::Operator::Mult || ident(&prod.left) != Some(row) {
            return None;
        }
        self.column_key(&prod.right)
    }
    pub fn track_linear_index(&mut self, key: &str, value: &Expr) -> Result<()> {
        if self.columns.contains_key(key) || self.flat.contains_key(key) {
            return Err("cannot reassign a flattened grid index".into());
        }
        if self.indices.len() == 2 && !self.locals.contains_key(key) {
            if let Some(grid) = self.column_key(value) {
                self.columns.insert(key.into(), grid);
            }
            if let Some(grid) = self.linear_key(value) {
                self.flat.insert(key.into(), grid);
            }
        }
        Ok(())
    }
    fn optional_vector_rows(&self, slice: &Expr) -> Option<String> {
        let (local, map) = self.row.as_ref()?;
        if ident(slice) == Some(local) {
            Some(map.clone())
        } else {
            None
        }
    }
    pub(super) fn assume_second_block(&mut self, test: &Expr) {
        let Expr::Compare(c) = test else {
            return;
        };
        if !matches!(c.ops.as_slice(), [ast::CmpOp::Gt]) {
            return;
        }
        if let (Some(target), Some(source)) = (spans::dim(&c.left), spans::dim(&c.comparators[0])) {
            if self.ranks.get(target) == Some(&1) && self.ranks.get(source) == Some(&1) {
                self.extra_rows.insert(target.into(), source.into());
            }
        }
    }

    fn vector_index(&mut self, name: &str, slice: &Expr, write: bool) -> Result<String> {
        if !write {
            self.observe_read(name);
        }
        if self.checked_single {
            return self.serial_offset(name, slice, write);
        }
        if self.ranks[name] > 1 {
            return self.grid_offset(name, slice, write);
        }
        let (index, t) = self.expr(slice)?;
        if t != "i32" {
            return Err("expected integer vector index".into());
        }
        if !write {
            self.note_orientation(name, slice);
        }
        if self.line_access(name, slice, write)? {
            return Ok(index);
        }
        if !write && self.lookup_reads.contains(&slice.start().to_usize()) {
            self.indexed.insert(name.into());
            return Ok(index);
        }
        // An optional second block is safe only at a full extent offset
        // with the very same row mapping as the first block.
        let mut row = slice;
        if let (Expr::BinOp(add), Some(reference)) = (slice, self.extra_rows.get(name)) {
            if add.op == ast::Operator::Add
                && spans::dim(&add.right) == Some(reference.as_str())
                && self.optional_vector_rows(&add.left).is_some()
            {
                if let Some(previous) = self.extended.insert(name.into(), reference.clone()) {
                    if previous != *reference {
                        return Err("incompatible second block extents".into());
                    }
                }
                row = &add.left;
            }
        }
        if let Some(grid) = self.linear_key(slice) {
            self.full_grid.insert(grid);
            self.direct.insert(name.into());
        } else if self.indices.len() == 1
            && (ident(slice) == Some(&self.indices[0]) || is_tid(slice))
        {
            self.direct.insert(name.into());
        } else if let Some(rows) = self.optional_vector_rows(row) {
            if let Some(other) = self.packed.insert(name.into(), rows.clone()) {
                if other != rows {
                    return Err("multiple vector row maps".into());
                }
            }
            self.indexed.insert(name.into());
        } else if (write || self.packed.contains_key(name)) && self.use_rows(name, slice)? {
            self.indexed.insert(name.into());
        } else if write && expression::zero(slice) {
            self.single = true;
            self.direct.insert(name.into());
        } else if write {
            return Err("vector scatter requires an injective index".into());
        } else {
            self.flat_record_read(name, slice)?;
            self.note_record(name, slice, self.vectors[name]);
            self.neighbours.insert(name.into());
        }
        if write {
            self.writes.insert(name.into());
        }
        Ok(index)
    }
}
