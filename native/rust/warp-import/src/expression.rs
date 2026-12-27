// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use ast::{BoolOp, CmpOp, Operator as Op, UnaryOp};

// A compile-time selector can mix an immediate with an expanded device
// value. Assign through one typed register so CubeCL need not unify them.
fn conditional(cond: &str, yes: &str, no: &str, ty: Ty) -> String {
    let initial = if ty == "bool" {
        "false".to_string()
    } else {
        format!("0{ty}")
    };
    format!("{{let mut selected={initial};if {cond} {{selected={yes};}} else {{selected={no};}} selected}}")
}

// Warp unsigned math is modulo 2^64 in every build profile.
fn unsigned_math(ty: Ty, op: Option<Op>, left: &str, right: &str) -> Option<String> {
    if ty != "u64" { return None; }
    let name = match op? {
        Op::Add => "add",
        Op::Sub => "sub",
        Op::Mult => "mul",
        _ => return None,
    };
    Some(format!("::gpu_execution::math::{name}_u64({left},{right})"))
}

fn operator(op: Op, ty: Ty) -> Result<&'static str> {
    if ty == "bool" {
        return Err("boolean arithmetic is unsupported".into());
    }
    match op {
        Op::Add => Ok("+"),
        Op::Sub => Ok("-"),
        Op::Mult => Ok("*"),
        Op::Div => Ok("/"),
        // Warp native integer floordiv uses C truncation, including for negatives.
        Op::FloorDiv if matches!(ty, "i32" | "i64" | "u64" | "u32" | "u16" | "i16" | "u8") => Ok("/"),
        Op::Mod if matches!(ty, "i32" | "i64" | "u64" | "u32" | "u16" | "i16" | "u8") => Ok("%"),
        Op::BitAnd if matches!(ty, "i32" | "i64" | "u64" | "u32" | "u16" | "i16" | "u8") => Ok("&"),
        Op::BitOr if matches!(ty, "i32" | "i64" | "u64" | "u32" | "u16" | "i16" | "u8") => Ok("|"),
        Op::BitXor if matches!(ty, "i32" | "i64" | "u64" | "u32" | "u16" | "i16" | "u8") => Ok("^"),
        Op::LShift if matches!(ty, "i32" | "u32" | "i64" | "u64") => Ok("<<"),
        Op::RShift if matches!(ty, "i32" | "u32" | "i64" | "u64") => Ok(">>"),
        _ => Err("unsupported arithmetic operator".into()),
    }
}

fn power(base: &str, exponent: &str, ty: Ty, widening: bool) -> Result<(String, Ty)> {
    let code = match ty {
        "f64" => format!("::gpu_execution::math::pow64({base},{exponent})"),
        "f32" if widening => {
            format!("::gpu_execution::math::pow32_rounded({base},{exponent})")
        }
        "f32" => format!("::gpu_execution::math::pow32({base},{exponent})"),
        _ => return Err("expected floating point power".into()),
    };
    Ok((code, ty))
}

impl Compiler<'_> {
    // Warp uses the scalar's truth value in control flow. Keep explicit
    // boolean argument types (for example wp.where) separate from this rule.
    pub(super) fn condition(&mut self, test: &Expr) -> Result<String> {
        let (v, ty) = self.expr(test)?;
        match ty {
            "bool" => Ok(v),
            "i32" => Ok(format!("(({v}) != 0i32)")),
            _ => Err(format!("expected a boolean or i32 condition, found {ty}")),
        }
    }
    // A single syntactic store in the thread-zero branch owns a checked
    // control slot. Other invocations may not access this storage at all.
    pub(super) fn leader(&mut self, test: &ast::StmtIf) -> Result<Option<String>> {
        if self.depth != 0
            || self.expanded
            || self.indices.len() != 1
            || !test.orelse.is_empty()
            || self.ordered
            || self.checked_single
        {
            return Ok(None);
        }
        let Expr::Compare(cond) = test.test.as_ref() else {
            return Ok(None);
        };
        if cond.ops.as_slice() != [CmpOp::Eq]
            || !zero(&cond.comparators[0])
            || (ident(&cond.left) != Some(&self.indices[0]) && !is_tid(&cond.left))
        {
            return Ok(None);
        }
        let (dst, src, op) = match test.body.as_slice() {
            [Stmt::Assign(a)] if a.targets.len() == 1 => (&a.targets[0], &*a.value, None),
            [Stmt::AugAssign(a)] => (&*a.target, &*a.value, Some(a.op)),
            _ => return Ok(None),
        };
        let Expr::Subscript(target) = dst else {
            return Ok(None);
        };
        let Some(name) = self.reference(&target.value) else {
            return Ok(None);
        };
        if self.ranks.get(&name) != Some(&1) || self.vectors.contains_key(&name) {
            return Ok(None);
        }
        let selector = if let Some(slot) = self.constant_index(&target.slice) {
            format!("{slot}i32")
        } else if let Some(id) = ident(&target.slice) {
            if !self.params.contains(id) || self.locals.get(id) != Some(&"i32") {
                return Ok(None);
            }
            format!("v_{id}")
        } else {
            return Ok(None);
        };
        let (expression, ty) = self.expr(src)?;
        if ty != self.arrays[&name] || self.writes.contains(&name) {
            return Err("expected a unique thread-zero store with matching type".into());
        }
        let op = match op {
            Some(action) => operator(action, ty)?,
            None => "",
        };
        self.leaders.insert(name.clone(), selector.clone());
        self.writes.insert(name.clone());
        Ok(Some(format!(
            "if v_{}==0i32 {{v_{name}[{selector} as usize] {op}= {expression};}}",
            self.indices[0]
        )))
    }

    pub(super) fn assign(&mut self, target: &Expr, value: &Expr, op: Option<Op>) -> Result<String> {
        if op.is_none() {
            self.observe_extent(target, value);
        }
        if let Expr::Subscript(s) = target {
            if let Some(key) = ident(&s.value) {
                self.products_from.remove(key);
            }
        } else if let Some(key) = ident(target) {
            self.products_from.remove(key);
        }
        for item in items(target) {
            if let Some(name) = ident(item) {
                self.row_aliases.remove(name);
                self.lane_sources.remove(name);
                if let Some((position, _)) = self.segment_locals.get(name) {
                    if item.start().to_usize() != *position {
                        return Err("cannot modify a segment row".into());
                    }
                }
            }
        }
        let component = matches!(target,Expr::Subscript(s) if matches!(ident(&s.value),Some(id) if self.products.contains_key(id)));
        if self.pure && !component && !matches!(target, Expr::Name(_) | Expr::Tuple(_)) {
            return Err("returning helpers cannot write arrays".into());
        }
        if let Some(product) = self.product(target, value, op)? {
            return Ok(product);
        }
        let (rhs, ty) = self.expr(value)?;
        let assignment = if let Some(op) = op {
            format!("{}=", operator(op, ty)?)
        } else {
            "=".into()
        };
        if let Expr::Subscript(s) = target {
            if component && !matches!(s.slice.as_ref(), Expr::Constant(_)) {
                return self.write_lane(s, &assignment, &rhs, ty);
            }
            let (lhs, dtype) = self.subscript(s, true)?;
            if dtype != ty {
                return Err(format!(
                    "cannot store {ty} in {dtype} array, use an explicit cast"
                ));
            }
            if let Some(expr) = unsigned_math(ty, op, &lhs, &rhs) {
                return Ok(format!("{lhs} = {expr};"));
            }
            return Ok(format!("{lhs} {assignment} {rhs};"));
        }
        let key = checked_name(ident(target).ok_or("expected local variable or array element")?)?;
        if self.ones.contains(key) {
            return Err("cannot modify a specialized unit stride".into());
        }
        if op.is_none() && ty == "i32" {
            self.bind_orientation(key, value);
        }
        let stable = op.is_none() && self.effects.stable(key);
        if stable
            && rhs == "1i32"
            && matches!(value, Expr::Call(c) if c.args.is_empty())
            && !self.declarations.contains_key(key)
        {
            self.ones.insert(key.to_owned());
        }
        if ty == "i32"
            && stable
            && self.loop_depth == 0
            && !self.declarations.contains_key(key)
            && !self.locals.contains_key(key)
        {
            if let Some(rows) = self.row_source(value) {
                self.row_aliases.insert(key.into(), rows);
            }
        }
        self.clamped.remove(key);
        if stable && ty == "i32" && !self.locals.contains_key(key) {
            if let Some(origin) = self.lane_source(value) {
                self.lane_sources.insert(key.into(), origin);
            }
            if let Expr::Call(clamp) = value {
                if warp(&clamp.func) == Some("clamp") {
                    if let [_, low, high] = clamp.args.as_slice() {
                        if let (Some(0), Some(max)) =
                            (self.constant_index(low), self.constant_index(high))
                        {
                            self.clamped.insert(key.into(), max);
                        }
                    }
                }
            }
        }
        if stable {
            if self.depth == 0 && !self.locals.contains_key(key) {
                self.finite.define(key, value, ty);
            }
            self.track_half(key, value);
            self.track_linear_index(key, value)?;
        }
        self.upper_bounds.remove(key);
        if stable && ty == "i32" {
            if let Expr::BinOp(b) = value {
                if b.op == Op::Mult
                    && ident(&b.left).is_some_and(|n| self.indices.iter().any(|i| i == n))
                    && ident(&b.right)
                        .and_then(|n| self.constants.get(n))
                        .is_some_and(|&k| k > 0)
                {
                    self.upper_bounds.insert(key.to_owned(), String::new());
                }
            }
            if let Expr::Call(c) = value {
                if warp(&c.func) == Some("min") {
                    if let Some(n) = c
                        .args
                        .iter()
                        .filter_map(ident)
                        .find(|&n| self.params.contains(n))
                    {
                        self.upper_bounds.insert(key.to_owned(), n.to_owned());
                    }
                }
            }
        }
        if self.params.contains(key) {
            // Keep integer and boolean parameters immutable. Their values
            // can be used in launch-time range, stride and switch proofs.
            if !matches!(self.locals.get(key).copied(), Some("f32" | "f64"))
                && !self.mutable_inputs.contains(key)
            {
                return Err("cannot reassign a parameter or thread index".into());
            }
            self.mutable_inputs.insert(key.into());
        }
        if self.iterators.contains_key(key)
            || self.fixed.contains_key(key)
            || self.indices.iter().any(|i| i == key)
        {
            return Err("cannot reassign a parameter or thread index".into());
        }
        if let Some(prev) = self.locals.insert(key.into(), ty) {
            if prev != ty {
                return Err(format!("assignment changes type of {key}"));
            }
            if let Some(op) = op {
                if matches!(ty, "f32" | "f64") && matches!(op, Op::Add | Op::Sub) {
                    let lhs = self
                        .effects
                        .sums
                        .observe(target, op, value, ty, format!("v_{key}"));
                    let rhs = self.effects.sums.observe(value, op, target, ty, rhs);
                    return Ok(format!("v_{key} = {lhs} {} {rhs};", operator(op, ty)?));
                }
            }
            if let Some(expr) = unsigned_math(ty, op, &format!("v_{key}"), &rhs) {
                return Ok(format!("v_{key} = {expr};"));
            }
            Ok(format!("v_{key} {assignment} {rhs};"))
        } else if op.is_some() {
            Err(format!("undefined local {key}"))
        } else {
            if let Some(old) = self.declarations.insert(key.into(), ty) {
                if old != ty {
                    return Err(format!("inconsistent types of {key} across scopes"));
                }
            }
            Ok(format!("v_{key} = {rhs};"))
        }
    }

    pub(super) fn constant_index(&self, e: &Expr) -> Option<usize> {
        let k = match e {
            Expr::Constant(lit) => {
                let Constant::Int(i) = &lit.value else {
                    return None;
                };
                i.to_string().parse::<i32>().ok()?
            }
            Expr::Name(n) if self.literal_args.contains_key(n.id.as_str()) => {
                return self.literal_args.get(n.id.as_str()).copied()
            }
            Expr::Name(n) if !self.locals.contains_key(n.id.as_str()) => {
                *self.constants.get(n.id.as_str())?
            }
            _ => return None,
        };
        usize::try_from(k).ok()
    }

    fn subscript(&mut self, s: &ast::ExprSubscript, write: bool) -> Result<(String, Ty)> {
        let outer_flag = self.access_standard;
        self.access_standard = false;
        let result = self.subscript_impl(s, write);
        let used_standard = self.access_standard;
        self.access_standard = outer_flag;
        if result.is_ok() && !used_standard {
            if let Some(key) = self.reference(&s.value) {
                if self.ranks.get(&key).is_some_and(|&r| r >= 2) {
                    self.nonstandard_access.insert(key);
                }
            }
        }
        result
    }

    fn subscript_impl(&mut self, s: &ast::ExprSubscript, write: bool) -> Result<(String, Ty)> {
        if let Some(component) = self.component(s, write)? {
            return Ok(component);
        }
        if let Expr::Attribute(a) = s.value.as_ref() {
            if !write && a.attr.as_str() == "shape" {
                let name = self.reference(&a.value).ok_or("expected an array name")?;
                if let Expr::Constant(v) = s.slice.as_ref() {
                    if let Constant::Int(i) = &v.value {
                        let axis = i
                            .to_string()
                            .parse::<usize>()
                            .map_err(|_| "invalid shape axis")?;
                        let rank = *self.ranks.get(&name).ok_or("unknown array")?;
                        if axis < rank {
                            if rank == 1 {
                                self.lengths.insert(name.clone());
                                if let Some(width) = self.vectors.get(&name) {
                                    return Ok((format!("(length_{name}/{width}i32)"), "i32"));
                                }
                                return Ok((format!("length_{name}"), "i32"));
                            }
                            self.indexed.insert(name.clone());
                            self.explicit_axes.insert((name.clone(), axis));
                            self.axes.insert((name.clone(), axis));
                            return Ok((format!("size_{name}_{axis}"), "i32"));
                        }
                    }
                }
                return Err("unsupported shape axis".into());
            }
        }
        let key = self.reference(&s.value).ok_or("expected an array name")?;
        let name = key.as_str();
        let ty = *self.arrays.get(name).ok_or("unknown array")?;
        if self.vectors.contains_key(name) {
            return Err("expected a vector component".into());
        }
        if !write {
            self.observe_read(name);
        }
        if let Some(plan) = &self.segments {
            if write {
                return Err("ordinary writes in a partial reduction are unsupported".into());
            }
            plan.load(s, self.ranks[name])?;
            self.indexed.insert(name.to_owned());
            self.direct.insert(name.to_owned());
            return Ok((format!("v_{name}[tid_0]"), ty));
        }
        if self.layer_map.is_some() {
            let offset = self.layer_offset(name, s, write)?;
            return Ok((format!("v_{name}[({offset}) as usize]"), ty));
        }
        if let Some(plan) = &mut self.column_grid {
            plan.check(name, s, write)?;
            self.indexed.insert(name.to_owned());
            if write {
                self.writes.insert(name.into());
            }
            let mut offset = String::new();
            for (axis, item) in items(&s.slice).iter().enumerate() {
                let (value, kind) = self.expr(item)?;
                if kind != "i32" {
                    return Err("column coordinate requires int32".into());
                }
                if axis == 0 {
                    offset = value;
                } else {
                    self.axes.insert((name.to_owned(), axis));
                    offset = format!("(({offset}) * size_{name}_{axis} + ({value}))");
                }
            }
            return Ok((format!("v_{name}[({offset}) as usize]"), ty));
        }
        if self.ranks[name] == 1 {
            self.observe_loop_read(name, &s.slice);
            self.row_input(name, &s.slice);
        }
        if self.checked_single && (self.ranks[name] != 1 || self.constant_index(&s.slice).is_none())
        {
            let index = self.serial_offset(name, &s.slice, write)?;
            return Ok((format!("v_{name}[({index}) as usize]"), ty));
        }
        if !write && self.lookup_reads.contains(&s.start().to_usize()) {
            self.indexed.insert(name.into());
            self.neighbours.insert(name.into());
            let (offset, t) = self.expr(&s.slice)?;
            if t != "i32" {
                return Err("expected an integer mapping".into());
            }
            return Ok((format!("v_{name}[{offset} as usize]"), ty));
        }
        if !write && self.ranks[name] == 1 && self.peer_access(name, &s.slice)? {
            let (value, ty_index) = self.expr(&s.slice)?;
            if ty_index != "i32" {
                return Err("expected 32-bit peer index".into());
            }
            return Ok((format!("v_{name}[({value}) as usize]"), ty));
        }
        if self.sweeps.active.is_some() && self.line_access(name, &s.slice, write)? {
            let mut offset = String::new();
            for (axis, item) in items(&s.slice).iter().enumerate() {
                let (value, ty) = self.expr(item)?;
                if ty != "i32" {
                    return Err("expected integer line index".into());
                }
                if axis == 0 {
                    offset = value;
                } else {
                    self.axes.insert((name.to_owned(), axis));
                    offset = format!("(({offset})*size_{name}_{axis}+({value}))");
                }
            }
            return Ok((format!("v_{name}[({offset}) as usize]"), ty));
        }
        if !write {
            self.note_orientation(name, &s.slice);
        }
        let linked = !write && self.note_gather(name, s);
        if self.ranks[name] == 1 && self.indices.len() == 2 {
            if let Some(grid) = self.linear_key(&s.slice) {
                let (index, t) = self.expr(&s.slice)?;
                if t != "i32" {
                    return Err("expected integer index".into());
                }
                self.full_grid.insert(grid);
                self.linear.insert(name.into());
                self.direct.insert(name.into());
                self.indexed.insert(name.into());
                if write {
                    self.writes.insert(name.into());
                }
                return Ok((format!("v_{name}[({index}) as usize]"), ty));
            }
        }
        if self.ranks[name] == 1 && self.indices.len() == 1 {
            if write && self.auxiliary_write(name, &s.slice)? {
                let (address, index_type) = self.expr(&s.slice)?;
                if index_type != "i32" {
                    return Err("expected 32-bit output offset".into());
                }
                self.indexed.insert(name.into());
                self.writes.insert(name.into());
                return Ok((format!("v_{name}[({address}) as usize]"), ty));
            }
            if let Some(access) = self.partition_access(name, &s.slice, write)? {
                return Ok((access, ty));
            }
            if let Some(code) = self.segment_access(name, &s.slice, write)? {
                return Ok((code, ty));
            }
            if !write {
                self.mapped_input(name, &s.slice)?;
            }
            if (write || self.packed.contains_key(name))
                && ident(&s.slice).is_some()
                && self.use_rows(name, &s.slice)?
            {
                let (index, _) = self.expr(&s.slice)?;
                self.indexed.insert(name.into());
                if write {
                    self.writes.insert(name.into());
                }
                return Ok((format!("v_{name}[({index}) as usize]"), ty));
            }
            if let Expr::Subscript(map) = s.slice.as_ref() {
                let row_key = self.reference(&map.value).unwrap_or_default();
                let rows = row_key.as_str();
                if self.ranks.get(rows) == Some(&1)
                    && self.arrays.get(rows) == Some(&"i32")
                    && (ident(&map.slice) == Some(self.indices[0].as_str()) || is_tid(&map.slice))
                {
                    if let Some(prev) = self.packed.insert(name.into(), rows.into()) {
                        if prev != rows {
                            return Err("multiple packed maps for one array".into());
                        }
                    }
                    let (index, _) = self.subscript(map, false)?;
                    self.indexed.insert(name.into());
                    if write {
                        self.writes.insert(name.into());
                    }
                    return Ok((format!("v_{name}[({index}) as usize]"), ty));
                }
                // General nested reads use the ordinary checked neighbour
                // path. A writer always needs a verified injective map.
                if write {
                    return Err("packed writes require an int32 row map indexed by thread".into());
                }
            }
            if !write {
                if let Some((count, bounded)) = ident(&s.slice).and_then(|v| self.iterators.get(v))
                {
                    let index = ident(&s.slice).unwrap();
                    let span = self
                        .spans
                        .entry(name.to_owned())
                        .or_insert((count.clone(), *bounded));
                    if span.0 != *count {
                        return Err("multiple range bounds for one buffer".into());
                    }
                    span.1 &= *bounded;
                    self.ranges.prefix_read(name)?;
                    self.indexed.insert(name.to_owned());
                    return Ok((format!("v_{name}[v_{index} as usize]"), ty));
                }
            }
        }
        if self.ranks[name] == 1 {
            if let Some(slot) = self.constant_index(&s.slice) {
                self.require_slot(name, slot);
                self.slots.entry(name.into()).or_default().insert(slot);
                if self.guard_read != Some(s.start().to_usize()) {
                    self.unstable.insert((name.into(), slot));
                }
                if write {
                    self.single = true;
                    self.constant_writes.insert(name.into());
                    self.writes.insert(name.into());
                } else if slot == 0 {
                    self.uniform.insert(name.into());
                }
                return Ok((format!("v_{name}[{slot}usize]"), ty));
            }
            if write && self.single {
                if let Some(var) = ident(&s.slice) {
                    if let Some(&max) = self.clamped.get(var) {
                        self.require_slot(name, max);
                        self.slots.entry(name.into()).or_default().insert(max);
                        self.constant_writes.insert(name.into());
                        self.writes.insert(name.into());
                        return Ok((format!("v_{name}[v_{var} as usize]"), ty));
                    }
                }
            }
        }
        self.indexed.insert(name.to_owned());
        let axes = items(&s.slice);
        if axes.len() != self.ranks[name] {
            return Err("wrong number of indices".into());
        }
        let summary = matches!(axes,[row,column] if !write && matches!(ident(row),Some(name) if matches!(self.grid_ranges.get(name),Some(grid::Axis::Input(_)))) && self.summary_column(column).is_some());
        if summary || axes.len() > 1 && self.uses_record_coordinates(axes) {
            let offset = self.grid_offset(name, &s.slice, write)?;
            return Ok((format!("v_{name}[({offset}) as usize]"), ty));
        }
        if let Some(offset) = self.band_access(name, axes, write)? {
            return Ok((offset, ty));
        }
        if let Some(offset) = self.column_access(name, axes, write)? {
            return Ok((offset, ty));
        }
        if let Some(offset) = self.table_access(name, axes, write)? {
            return Ok((offset, ty));
        }
        let mut direct = axes.len() == self.indices.len();
        if write && !direct {
            return Err("a write must cover every launch axis".into());
        }
        if axes.len() == self.ranks.get(name).copied().unwrap_or(usize::MAX) {
            self.access_standard = true;
            let rank = self.ranks[name];
            let slot = self
                .access_bounds
                .entry(name.to_owned())
                .or_insert_with(|| vec![std::collections::BTreeSet::new(); rank]);
            for (axis, expr) in axes.iter().enumerate() {
                let aligned_axis = ident(expr).is_some()
                    && self.indices.get(axis).map(String::as_str) == ident(expr);
                let active: Vec<String> = self
                    .active_shape_bounds
                    .iter()
                    .filter(|(a, _)| *a == axis)
                    .map(|(_, b)| b.clone())
                    .collect();
                if aligned_axis && !active.is_empty() {
                    for bound in active {
                        slot[axis].insert(Some(bound));
                    }
                } else {
                    slot[axis].insert(None);
                }
            }
        }
        let mut offset = String::new();
        for (axis, expr) in axes.iter().enumerate() {
            let mut aligned =
                ident(expr).is_some() && self.indices.get(axis).map(String::as_str) == ident(expr);
            if let Expr::BinOp(div) = expr {
                if div.op == Op::Div
                    && ident(&div.left) == self.indices.get(axis).map(String::as_str)
                    && self.indices.get(axis).is_some()
                    && self.expr(&div.right)? == ("1i32".into(), "i32")
                {
                    aligned = true;
                }
            }
            if !(aligned || is_tid(expr) && self.indices.len() == 1) {
                if write {
                    return Err("scatter writes require a dedicated kernel".into());
                }
                direct = false;
                if !linked {
                    self.neighbours.insert(name.to_owned());
                }
            }
            let (index, t) = self.expr(expr)?;
            if t != "i32" {
                return Err("expected integer index".into());
            }
            offset = if axis == 0 {
                index
            } else {
                self.axes.insert((name.to_owned(), axis));
                format!("(({offset}) * size_{name}_{axis} + ({index}))")
            };
        }
        if self.guarded.contains(name) {
            self.optional.insert(name.into());
        } else if direct {
            *self.branch_only.entry(name.into()).or_insert(true) &= self.in_branch;
            // Only a uniform launch scalar can remove a required binding.
            // Any unconditional access or different guard restores the usual
            // size requirement. Track through helper storage aliases.
            let seen = self
                .conditional_access
                .entry(name.into())
                .or_insert(self.branch.clone());
            if self.branch != *seen {
                *seen = None;
            }
            self.direct.insert(name.into());
        }
        if write {
            self.writes.insert(name.to_owned());
        }
        Ok((format!("v_{name}[({offset}) as usize]"), ty))
    }

    pub(super) fn expr(&mut self, e: &Expr) -> Result<(String, Ty)> {
        self.scalar_expression(e, false)
    }

    fn scalar_expression(&mut self, e: &Expr, widening: bool) -> Result<(String, Ty)> {
        match e {
            _ if is_tid(e) && self.expanded => {
                Err("cannot use the original worker ID inside an expanded batch".into())
            }
            _ if is_tid(e) && self.depth != 0 => {
                Err("pass the thread index into a helper explicitly".into())
            }
            _ if is_tid(e) && self.expanded => {
                Err("cannot expose the original worker within an expanded batch".into())
            }
            _ if is_tid(e) && self.indices.len() == 1 => {
                Ok((format!("v_{}", self.indices[0]), "i32"))
            }
            Expr::Attribute(attribute) => {
                match warp(e) {
                    Some("inf") => return Ok(("f32::INFINITY".into(), "f32")),
                    Some("nan") => return Ok(("f32::NAN".into(), "f32")),
                    _ => {}
                }
                if let Some(name) = qualified(e) {
                    if let Some(k) = self.constants.get(&name) {
                        return Ok((format!("{k}i32"), "i32"));
                    }
                    if let Some(k) = self.module().constants.get(&name) {
                        return Ok(k.render());
                    }
                }
                if let Some(width) = self.width(&attribute.value) {
                    return self.read_lane(&attribute.value, &attribute.attr, width);
                }
                let key = self.reference(e).ok_or("unresolved attribute")?;
                let ty = *self.locals.get(&key).ok_or("expected a scalar field")?;
                Ok((format!("v_{key}"), ty))
            }
            Expr::Name(n) => {
                if !self.locals.contains_key(n.id.as_str()) {
                    if let Some(k) = self.module().constants.get(n.id.as_str()) {
                        return Ok(k.render());
                    }
                    if let Some(k) = self.constants.get(n.id.as_str()) {
                        return Ok((format!("{k}i32"), "i32"));
                    }
                }
                let ty = self
                    .locals
                    .get(n.id.as_str())
                    .ok_or_else(|| format!("unresolved local or external constant {}", n.id))?;
                Ok((format!("v_{}", n.id), *ty))
            }
            Expr::Constant(c) => match &c.value {
                Constant::Float(v) if v.is_finite() => {
                    if !(*v as f32).is_finite() {
                        return Err("untyped literal exceeds float32".into());
                    }
                    Ok((format!("{v:?}f32"), "f32"))
                }
                Constant::Int(v) => {
                    let n = v
                        .to_string()
                        .parse::<i32>()
                        .map_err(|_| "integer literal exceeds int32")?;
                    Ok((format!("{n}i32"), "i32"))
                }
                Constant::Bool(v) => Ok((v.to_string(), "bool")),
                _ => Err("unsupported literal".into()),
            },
            Expr::Subscript(s) => self.subscript(s, false),
            Expr::BinOp(b) => {
                let (left, t) = self.expr(&b.left)?;
                let (right, u) = self.expr(&b.right)?;
                if t != u {
                    return Err(format!(
                        "mixed {t} and {u} arithmetic requires an explicit cast"
                    ));
                }
                if let Some(expr) = unsigned_math(t, Some(b.op), &left, &right) {
                    return Ok((expr, t));
                }
                if b.op == Op::Pow {
                    return power(&left, &right, t, widening);
                }
                let left = self.effects.sums.observe(&b.left, b.op, &b.right, t, left);
                let right = self.effects.sums.observe(&b.right, b.op, &b.left, t, right);
                Ok((format!("({left} {} {right})", operator(b.op, t)?), t))
            }
            Expr::UnaryOp(u) => {
                let (arg, t) = self.expr(&u.operand)?;
                match u.op {
                    UnaryOp::USub if matches!(t, "f32" | "f64" | "i32" | "i64") => {
                        Ok((format!("(-{arg})"), t))
                    }
                    UnaryOp::Not if t == "i32" => Ok((format!("(({arg}) == 0i32)"), "bool")),
                    UnaryOp::Not if t == "bool" => Ok((format!("(!{arg})"), t)),
                    _ => Err("unsupported unary operator".into()),
                }
            }
            Expr::Compare(c) if c.ops.len() == 1 => {
                if let Some(width) = self.width(&c.left) {
                    if !matches!(c.ops[0], CmpOp::Eq | CmpOp::NotEq)
                        || !(2..=4).contains(&width)
                        || self.width(&c.comparators[0]) != Some(width)
                    {
                        return Err("vector comparison requires equal widths and == or !=".into());
                    }
                    let mut tests = Vec::new();
                    for k in 0..width {
                        let (left, t) = self.project(&c.left, k, width)?;
                        let (right, u) = self.project(&c.comparators[0], k, width)?;
                        if t != u || !matches!(t, "f32" | "f64" | "i32") {
                            return Err("incompatible vector component types".into());
                        }
                        tests.push(format!("({left}=={right})"));
                    }
                    let negate = if c.ops[0] == CmpOp::NotEq { "!" } else { "" };
                    return Ok((format!("{negate}({})", tests.join(" && ")), "bool"));
                }
                let (mut left, t) = self.expr(&c.left)?;
                let (mut right, u) = self.expr(&c.comparators[0])?;
                // Warp comparisons accept an untyped floating point literal.
                // Extend the narrower operand for the comparison only.
                if t == "f64" && u == "f32" {
                    right = format!("({right} as f64)");
                } else if u == "f64" && t == "f32" {
                    left = format!("({left} as f64)");
                } else if matches!(t, "f32" | "f64") && u == "i32" {
                    right = format!("({right} as {t})");
                } else if matches!(u, "f32" | "f64") && t == "i32" {
                    left = format!("({left} as {u})");
                } else if matches!(t, "u8" | "u16" | "i16")
                    && u == "i32"
                    && symbols::integer(&c.comparators[0]).is_some()
                {
                    left = format!("({left} as i32)");
                } else if t == "i32"
                    && matches!(u, "u8" | "u16" | "i16")
                    && symbols::integer(&c.left).is_some()
                {
                    right = format!("({right} as i32)");
                } else if t != u {
                    return Err("comparison requires matching types".into());
                }
                if t == "bool" {
                    let test = match c.ops[0] {
                        CmpOp::Eq => "if first {second} else {!second}",
                        CmpOp::NotEq => "if first {!second} else {second}",
                        _ => return Err("boolean ordering is unsupported".into()),
                    };
                    return Ok((
                        format!("{{let first={left};let second={right};{test}}}"),
                        "bool",
                    ));
                }
                let op = match c.ops[0] {
                    CmpOp::Lt => "<",
                    CmpOp::LtE => "<=",
                    CmpOp::Gt => ">",
                    CmpOp::GtE => ">=",
                    CmpOp::Eq => "==",
                    CmpOp::NotEq => "!=",
                    _ => return Err("unsupported comparison".into()),
                };
                Ok((format!("({left} {op} {right})"), "bool"))
            }
            Expr::BoolOp(b) => {
                let conjunction = b.op == BoolOp::And;
                let mut parts = vec![];
                let previous = self.guarded.clone();
                let valid = self.bands.nonnegative.clone();
                for v in &b.values {
                    let (value, ty) = self.expr(v)?;
                    if conjunction {
                        self.bands.assume(v);
                    }
                    if let Some(name) = mask_guard(v, b.op) {
                        self.guarded.insert(name.into());
                    }
                    if ty != "bool" {
                        return Err("boolean operands required".into());
                    }
                    parts.push(value);
                }
                self.guarded = previous;
                self.bands.nonnegative = valid;
                // A CubeCL logical operator can eagerly evaluate both operands.
                // Use real control flow for a bounds guard or an empty mask.
                // Assign through an expanded register so helper arguments
                // known at compile time can short-circuit a device value.
                let mut iter = parts.into_iter();
                let first = iter.next().ok_or("empty boolean expression")?;
                let mut code = format!("{{let mut __gpu_test=false;__gpu_test={first};");
                let predicate = if conjunction {
                    "__gpu_test"
                } else {
                    "!__gpu_test"
                };
                for item in iter {
                    code.push_str(&format!("if {predicate} {{__gpu_test={item};}}"));
                }
                Ok((format!("{code}__gpu_test}}"), "bool"))
            }
            Expr::IfExp(test) => {
                let cond = self.condition(&test.test)?;
                let (left, a) = self.expr(&test.body)?;
                let (right, b) = self.expr(&test.orelse)?;
                if a != b {
                    return Err("conditional expression has incompatible types".into());
                }
                Ok((conditional(&cond, &left, &right, a), a))
            }
            Expr::Call(c) if !c.keywords.is_empty() => {
                let key = qualified(&c.func).ok_or("expected named helper")?;
                self.inline(&key, c)
            }
            Expr::Call(c) => {
                if (self.ordered || self.scatter.is_some())
                    && matches!(
                        warp(&c.func),
                        Some(
                            "atomic_add" | "atomic_sub" | "atomic_min" | "atomic_max" | "atomic_or"
                        )
                    )
                {
                    return self.ordered_atomic(c);
                }
                if let Some(sample) = type_sample(c) {
                    if self.effects.rebinds("type")
                        || self.locals.contains_key("type")
                        || self.module().has_helper("type")
                    {
                        return Err("shadowed type query".into());
                    }
                    let key = self.reference(&sample.value).ok_or("unknown typed array")?;
                    let t = *self.arrays.get(&key).ok_or("unknown typed array")?;
                    if self.vectors.contains_key(&key)
                        || self.ranks.get(&key) != Some(&items(&sample.slice).len())
                    {
                        return Err("type query must select one scalar array element".into());
                    }
                    let arg = &c.args[0];
                    if let Some(x) = self.module().double_literal(arg, |root| {
                        self.effects.rebinds(root) || self.locals.contains_key(root)
                    }) {
                        if t.starts_with('f') && x.is_finite() {
                            return Ok((format!("({x:?}{t})"), t));
                        }
                    }
                    let (x, src) = self.expr(arg)?;
                    if src != "bool" {
                        return Ok((format!("(({x}) as {t})"), t));
                    }
                    return Err("unsupported boolean type query cast".into());
                }
                if warp(&c.func) == Some("cast") {
                    if self.effects.rebinds("cast")
                        || self.locals.contains_key("cast")
                        || self.module().has_helper("cast")
                    {
                        return Err("shadowed wp.cast".into());
                    }
                    let [value, dtype_expr] = c.args.as_slice() else {
                        return Err("wp.cast requires a value and a dtype".into());
                    };
                    let t = dtype(dtype_expr, self.alias, &self.module().types)?;
                    if vector(t).is_some() || t == "bool" {
                        return Err("wp.cast requires a scalar numeric dtype".into());
                    }
                    let (arg, ty) = self.scalar_expression(value, false)?;
                    if t == ty {
                        return Ok((arg, t));
                    }
                    let code = match (ty, t) {
                        ("f64", "u64") => format!("({arg}).to_bits()"),
                        ("f64", "i64") => format!("({arg}).to_bits() as i64"),
                        ("u64", "f64") => format!("f64::from_bits(({arg}))"),
                        ("i64", "f64") => format!("f64::from_bits(({arg}) as u64)"),
                        ("f32", "u32") => format!("({arg}).to_bits()"),
                        ("f32", "i32") => format!("({arg}).to_bits() as i32"),
                        ("u32", "f32") => format!("f32::from_bits(({arg}))"),
                        ("i32", "f32") => format!("f32::from_bits(({arg}) as u32)"),
                        ("i64", "u64") | ("u64", "i64") | ("i32", "u32") | ("u32", "i32") => {
                            format!("({arg}) as {t}")
                        }
                        _ => {
                            return Err(format!(
                                "wp.cast bitcast requires equal-width scalar types, got {ty} to {t}"
                            ))
                        }
                    };
                    return Ok((code, t));
                }
                let mut cast = dtype(&c.func, self.alias, &self.module().types);
                if let Expr::Attribute(attribute) = c.func.as_ref() {
                    if attribute.attr.as_str() == "dtype" {
                        let key = self
                            .reference(&attribute.value)
                            .ok_or("expected an array for dtype")?;
                        if self.vectors.contains_key(&key) {
                            return Err("expected scalar array dtype".into());
                        }
                        cast = Ok(*self.arrays.get(&key).ok_or("expected array dtype")?);
                    }
                }
                if let Ok(t) = cast {
                    if vector(t).is_some() {
                        return Err("select a vector component or assign to a vector".into());
                    }
                    let [value] = c.args.as_slice() else {
                        return Err("cast requires one operand".into());
                    };
                    // Large non-negative integer constants passed to 64-bit (or
                    // uint32) constructors must be typed in the target type, not
                    // routed through default i32 literal typing first.
                    if matches!(t, "u64" | "i64" | "u32") {
                        if let Expr::Constant(ec) = value {
                            if let Constant::Int(v) = &ec.value {
                                let s = v.to_string();
                                let fits = match t {
                                    "u64" => s.parse::<u64>().is_ok(),
                                    "u32" => s.parse::<u32>().is_ok(),
                                    _ => s.parse::<i64>().is_ok(),
                                };
                                if fits {
                                    return Ok((format!("({s}{t})"), t));
                                }
                            }
                        }
                    }
                    // An explicit double constant must not pass through f32.
                    if t == "f64" {
                        if let Some(x) = self.module().double_literal(value, |root| {
                            self.effects.rebinds(root) || self.locals.contains_key(root)
                        }) {
                            if x.is_finite() {
                                return Ok((format!("({x:?}f64)"), t));
                            }
                        }
                    }
                    let (arg, ty) = self.scalar_expression(value, t == "f64")?;
                    // Consume the rounded value before a subsequent widening
                    // can erase this cast during shader optimization.
                    if t == "f32" && ty == "f64" {
                        return Ok((format!("{{let mut __gpu_narrow=({arg}) as f32; if __gpu_narrow.is_nan(){{__gpu_narrow=f32::NAN;}} __gpu_narrow}}"),t));
                    }
                    if t == "bool" && ty != "bool" {
                        return Ok((format!("({arg} != 0{ty})"), t));
                    }
                    if ty == "bool" && t != "bool" {
                        return Ok((format!("(if {arg} {{1{t}}} else {{0{t}}})"), t));
                    }
                    return Ok((
                        if t == ty {
                            arg
                        } else {
                            format!("({arg} as {t})")
                        },
                        t,
                    ));
                }
                if let Some(name) = qualified(&c.func) {
                    if self.module().has_helper(&name) {
                        return self.inline(&name, c);
                    }
                }
                match (warp(&c.func), c.args.as_slice()) {
                    (Some("rand_init"), [seed] | [seed, _]) => {
                        let (seed, ty) = self.expr(seed)?;
                        if ty != "i32" {
                            return Err("rand_init expects an int32 seed".into());
                        }
                        if let Some(offset) = c.args.get(1) {
                            let (offset, ty) = self.expr(offset)?;
                            if ty != "i32" {
                                return Err("rand_init expects an int32 offset".into());
                            }
                            Ok((
                                format!(
                                    "::gpu_execution::noise::rand_init_offset({seed}, {offset})"
                                ),
                                "u32",
                            ))
                        } else {
                            Ok((format!("::gpu_execution::noise::rand_init({seed})"), "u32"))
                        }
                    }
                    (Some(op @ ("randf" | "randn")), [state]) => {
                        let id = ident(state).ok_or("expected a local random state")?;
                        if self.depth != 0
                            || self.pure
                            || self.params.contains(id)
                            || self.locals.get(id) != Some(&"u32")
                            || !self.random_draws.insert(c.range.start().into())
                        {
                            return Err("random draws require a mutable local uint32 state and single evaluation".into());
                        }
                        let step = format!("v_{id}=::gpu_execution::noise::pcg(v_{id});");
                        let code = if op == "randn" {
                            format!("{{{step}let first_bits=v_{id};{step}::gpu_execution::noise::normal(first_bits,v_{id})}}")
                        } else {
                            format!("{{{step}::gpu_execution::noise::uniform(v_{id})}}")
                        };
                        Ok((code, "f32"))
                    }
                    (Some("noise"), [state, position]) => {
                        let (state, ty) = self.expr(state)?;
                        if ty != "u32" {
                            return Err("noise requires a uint32 state".into());
                        }
                        match self.width(position) {
                            Some(2) => {
                                let (bindings, types) = self.bind_product(position, 2)?;
                                if types != ["f32", "f32"] {
                                    return Err("noise requires FP32 components".into());
                                }
                                Ok((format!("{{let __gpu_state={state};{bindings} ::gpu_execution::noise::noise2(__gpu_state, __gpu_tuple_0, __gpu_tuple_1)}}"), "f32"))
                            }
                            None => {
                                let (x, ty) = self.expr(position)?;
                                if ty != "f32" {
                                    return Err("noise requires an FP32 coordinate".into());
                                }
                                Ok((
                                    format!("::gpu_execution::noise::noise1({state}, {x})"),
                                    "f32",
                                ))
                            }
                            _ => Err("noise supports float32 and vec2f coordinates".into()),
                        }
                    }
                    (Some(selector @ ("where" | "select")), [test, a, b]) => {
                        let (cond, ct) = self.expr(test)?;
                        let (x, t) = self.expr(a)?;
                        let (y, u) = self.expr(b)?;
                        if ct != "bool" || t != u {
                            return Err("select requires a bool and matching alternatives".into());
                        }
                        // Calls evaluate every argument once, left to right.
                        // Only a Python IfExp may skip the unselected arm.
                        let (yes, no) = if selector == "select" {
                            ("choice_b", "choice_a")
                        } else {
                            ("choice_a", "choice_b")
                        };
                        let result = conditional("choice_test", yes, no, t);
                        Ok((format!("{{let choice_test={cond};let choice_a={x};let choice_b={y};{result}}}"), t))
                    }
                    (Some("lerp"), [a, b, weight]) => {
                        let left = self.expr(a)?;
                        let right = self.expr(b)?;
                        let t = self.expr(weight)?;
                        values::lerp(left, right, t)
                    }
                    (Some("clamp"), [x, lo, hi]) => {
                        let (v, t) = self.expr(x)?;
                        let (a, u) = self.expr(lo)?;
                        let (b, w) = self.expr(hi)?;
                        if t != u || u != w || t == "bool" {
                            return Err("clamp needs matching numeric operands".into());
                        }
                        Ok((format!("{t}::min({t}::max({v},{a}),{b})"), t))
                    }
                    (Some(predicate @ ("isfinite" | "isnan" | "isinf")), [x]) => {
                        if let Some(n) = self.width(x) {
                            let (bindings, types) = self.bind_product(x, n)?;
                            let mut components = Vec::new();
                            for (i, ty) in types.into_iter().enumerate() {
                                components.push(classify(
                                    predicate,
                                    &format!("__gpu_tuple_{i}"),
                                    ty,
                                )?);
                            }
                            let join = if predicate == "isfinite" {
                                " && "
                            } else {
                                " || "
                            };
                            return Ok((
                                format!("{{{bindings} {} }}", components.join(join)),
                                "bool",
                            ));
                        }
                        let (v, t) = self.expr(x)?;
                        Ok((classify(predicate, &v, t)?, "bool"))
                    }
                    (Some("dot"), [x, y]) => self.inner_product(x, Some(y), false),
                    (Some(method @ ("length" | "length_sq")), [x]) => {
                        self.inner_product(x, None, method == "length")
                    }
                    (Some("sign"), [x]) => {
                        let (value, t) = self.expr(x)?;
                        if !matches!(t, "i32" | "f32" | "f64") {
                            return Err("expected int32 or floating point sign".into());
                        }
                        Ok((
                            conditional(
                                &format!("({value})<0{t}"),
                                &format!("-1{t}"),
                                &format!("1{t}"),
                                t,
                            ),
                            t,
                        ))
                    }
                    (Some("pow"), [x, y]) => {
                        let (value, t) = self.expr(x)?;
                        let (exponent, u) = self.expr(y)?;
                        if t != u {
                            return Err("power requires matching floating point types".into());
                        }
                        power(&value, &exponent, t, widening)
                    }
                    (Some("radians"), [x]) => {
                        let (v, t) = self.expr(x)?;
                        if !matches!(t, "f32" | "f64") {
                            return Err("radians expects a floating point angle".into());
                        }
                        Ok((format!("(({v}) * 0.01745329251994329577{t})"), t))
                    }
                    (Some(method @ ("sin" | "cos")), [x]) => {
                        let (v, t) = self.expr(x)?;
                        if t != "f32" {
                            return Err(format!(
                                "{method} requires float32 on the portable backend"
                            ));
                        }
                        Ok((format!("({v}).{method}()"), t))
                    }
                    (Some("acos"), [x]) => {
                        let (v, t) = self.expr(x)?;
                        if t != "f64" {
                            return Err("acos requires a float64 argument".into());
                        }
                        Ok((format!("::gpu_execution::math::acos64({v})"), t))
                    }
                    (Some(method @ ("log" | "log2" | "exp")), [x]) => {
                        let (value, t) = self.expr(x)?;
                        match t {
                            "f64" => {
                                let function = match method {
                                    "log" => "log64",
                                    "log2" => "log2_64",
                                    _ => "exp64",
                                };
                                Ok((format!("::gpu_execution::math::{function}({value})"), t))
                            }
                            "f32" => {
                                if method == "log2" {
                                    return Ok((
                                        format!("(({value}).ln()*::std::f32::consts::LOG2_E)"),
                                        t,
                                    ));
                                }
                                let op = if method == "log" { "ln" } else { method };
                                Ok((format!("({value}).{op}()"), t))
                            }
                            _ => Err("floating point argument required".into()),
                        }
                    }
                    (Some(method @ ("sqrt" | "abs" | "floor" | "ceil")), [x]) => {
                        let (v, t) = self.expr(x)?;
                        if t == "i32" && method == "abs" {
                            return Ok((format!("::gpu_execution::math::abs_i32({v})"), t));
                        }
                        if !t.starts_with('f') {
                            return Err("floating point operand required".into());
                        }
                        Ok((format!("({v}).{method}()"), t))
                    }
                    (Some(method @ ("min" | "max")), [x, y]) => {
                        let (a, t) = self.expr(x)?;
                        let (b, u) = self.expr(y)?;
                        if t != u || t == "bool" {
                            return Err("matching numeric operands required".into());
                        }
                        Ok((format!("{t}::{method}({a},{b})"), t))
                    }
                    _ => Err(format!(
                        "unsupported call {}",
                        warp(&c.func)
                            .or_else(|| ident(&c.func))
                            .unwrap_or("expression")
                    )),
                }
            }
            _ => Err("unsupported expression".into()),
        }
    }
}

impl Compiler<'_> {
    // Use a preflight span check for host counts. Device counts are read
    // from their resident arrays inside the kernel.
    pub(super) fn range(&mut self, f: &ast::StmtFor) -> Result<String> {
        let index = checked_name(ident(&f.target).ok_or("expected a range index")?)?;
        if !f.orelse.is_empty() || self.locals.contains_key(index) || self.params.contains(index) {
            return Err("range requires a new local index and no else block".into());
        }
        let Expr::Call(range) = &*f.iter else {
            return Err("only for loops over range are supported".into());
        };
        if ident(&range.func) != Some("range") || !range.keywords.is_empty() {
            return Err("expected range".into());
        }
        let mut step = None;
        let mut bounds = range.args.as_slice();
        if let [_, _, stride] = bounds {
            if let Some(name) = ident(stride) {
                if self.locals.get(name) != Some(&"i32")
                    || self.effects.modifies(name) && !self.ones.contains(name)
                {
                    return Err("range step requires an immutable integer".into());
                }
                if !self.ones.contains(name) && self.constant_index(stride) != Some(1) {
                    let input = self.scalar_names.get(name).ok_or(
                        "step must be an immutable kernel parameter or a known unit stride",
                    )?;
                    self.positive.insert(input.clone());
                    step = Some(format!("v_{name}"));
                }
            } else if let Some(grid::Axis::Dimension(id, rank, axis)) = self.grid_extent(stride) {
                self.stride_axes.insert((id, rank, axis));
                step = Some(self.expr(stride)?.0);
            } else {
                return Err("expected a positive integer parameter or array extent as step".into());
            }
            bounds = &bounds[..2];
        }
        let (lo, upper) = match bounds {
            [hi] => ("0i32".into(), hi),
            [lo, hi] => {
                let (arg, ty) = self.expr(lo)?;
                if ty != "i32" {
                    return Err("range requires integer bounds".into());
                }
                (arg, hi)
            }
            _ => return Err("expected a unit-stride range".into()),
        };
        let (end, ty) = self.expr(upper)?;
        if ty != "i32" {
            return Err("expected int32 range bound".into());
        }
        let previous = self.locals.clone();
        self.locals.insert(index.into(), "i32");
        if let Some(key) = ident(upper) {
            if self.params.contains(key) && self.depth == 0 {
                let bounded = bounds.len() == 1 && !flow::Effects::of(&f.body).modifies(index);
                self.iterators
                    .insert(index.into(), (key.to_owned(), bounded));
            } else if let Some(count) = self.upper_bounds.get(key) {
                if self.depth == 0 && !count.is_empty() {
                    self.iterators.insert(index.into(), (count.clone(), false));
                }
            }
        }
        // A nonnegative start and positive step keep every visited index
        // in [0, upper). Use the conservative envelope for vector lanes.
        if bounds.len() == 1 || self.constant_index(&bounds[0]).is_some() {
            if let Some(width) = self.constant_index(upper) {
                if width <= usize::from(u16::MAX) && !flow::Effects::of(&f.body).modifies(index) {
                    self.fixed.insert(index.into(), width);
                }
            }
        }
        if (bounds.len() == 1 || self.constant_index(&bounds[0]).is_some())
            && !flow::Effects::of(&f.body).modifies(index)
        {
            if let Some(bound) = self.grid_extent(upper) {
                self.grid_ranges.insert(index.to_string(), bound);
            }
        }
        self.enter_extent(index, bounds, upper, &f.body);
        if step.is_none() {
            self.enter_rows(index, bounds, &f.body);
        }
        let segment = self.segment(bounds, index, &f.body);
        let link = segment
            .as_ref()
            .and_then(|(key, _, _)| self.segment_link(key, &f.body));
        if let Some((name, map)) = &link {
            self.segment_links.insert(name.clone(), map.clone());
        }
        if let Some((key, position, plan)) = &segment {
            self.segment_locals
                .insert(key.clone(), (*position, plan.clone()));
            self.params.insert(index.into());
        }
        let prior = self.active_region.clone();
        if let Some(region) = self.regions.get(&f.start().to_usize()) {
            self.active_region = Some(region.clone());
        }
        let band = if bounds.len() == 1 {
            self.band_loop(index, upper, &f.body)
        } else {
            None
        };
        let prior_band = std::mem::replace(&mut self.bands.active, band);
        let top = self.loop_depth == 0 && self.depth == 0;
        if top && step.is_none() {
            self.sweeps.start(self.sweep(index, bounds, &f.body));
        }
        let peer = self.peer_loop(index, bounds, &f.body);
        let previous_peer = std::mem::replace(&mut self.sweeps.peer, peer);
        let scope = self.orientation_scope(index, &f.body);
        let prior_orientation = std::mem::replace(&mut self.orientation.active, scope);
        let body = self.loop_body(&f.body)?;
        self.range_indices.remove(index);
        self.orientation.active = prior_orientation;
        if top {
            self.sweeps.active = None;
            self.sweeps.coordinates = None;
        }
        self.sweeps.peer = previous_peer;
        self.bands.active = prior_band;
        self.active_region = prior;
        if let Some((name, _)) = link {
            self.segment_links.remove(&name);
        }
        if let Some((key, _, _)) = segment {
            self.segment_locals.remove(&key);
            self.params.remove(index);
        }
        self.loop_ranges.remove(index);
        self.grid_ranges.remove(index);
        self.fixed.remove(index);
        // A positive literal trip count guarantees execution of the first
        // assignment, even if later statements break or continue.
        let mut previous = previous;
        if let ([limit], Some(Stmt::Assign(first))) = (range.args.as_slice(), f.body.first()) {
            if symbols::integer(limit).is_some_and(|n| n > 0) && first.targets.len() == 1 {
                if let Some(id) = ident(&first.targets[0]) {
                    if let Some(&ty @ ("f32" | "f64")) = self.locals.get(id) {
                        previous.insert(id.to_owned(), ty);
                    }
                }
            }
        }
        self.locals = previous;
        self.iterators.remove(index);
        if let Some(step) = step {
            return Ok(format!("{{let mut v_{index}={lo}; let upper_{index}={end}; while v_{index}<upper_{index} {{\n{body}if v_{index}>2147483647i32-({step}) {{break;}} v_{index}+=({step});}}}}"));
        }
        Ok(format!("for v_{index} in {lo}..{end} {{\n{body}}}"))
    }
}

// The sample selects a compile-time dtype. Arbitrary expressions in
// its indices could hide loads or mutations. Only accept a full set
// of constant zero indices on a statically named scalar array.
pub(super) fn type_sample(c: &ast::ExprCall) -> Option<&ast::ExprSubscript> {
    let Expr::Call(sample) = c.func.as_ref() else {
        return None;
    };
    if ident(&sample.func) != Some("type")
        || !sample.keywords.is_empty()
        || !c.keywords.is_empty()
        || c.args.len() != 1
    {
        return None;
    }
    let [Expr::Subscript(a)] = sample.args.as_slice() else {
        return None;
    };
    qualified(&a.value)?;
    if items(&a.slice).iter().all(zero) {
        Some(a)
    } else {
        None
    }
}
pub(super) fn zero(expr: &Expr) -> bool {
    matches!(expr,Expr::Constant(c) if matches!(&c.value,Constant::Int(i) if i.to_string()=="0"))
}
// An empty optional mask is legal only under a matching short-circuit guard.
fn mask_guard(e: &Expr, op: BoolOp) -> Option<&str> {
    let Expr::Compare(c) = e else { return None };
    if c.ops.len() != 1 || !zero(&c.comparators[0]) {
        return None;
    }
    if !matches!(
        (op, c.ops[0]),
        (BoolOp::Or, CmpOp::Eq) | (BoolOp::And, CmpOp::NotEq | CmpOp::Gt)
    ) {
        return None;
    }
    let Expr::Subscript(sub) = c.left.as_ref() else {
        return None;
    };
    let Expr::Attribute(a) = sub.value.as_ref() else {
        return None;
    };
    if a.attr.as_str() != "shape" || !zero(&sub.slice) {
        return None;
    }
    ident(&a.value)
}

fn classify(predicate: &str, v: &str, t: Ty) -> Result<String> {
    let max = match t {
        "f32" => "3.4028235e38f32",
        "f64" => "1.7976931348623157e308f64",
        _ => return Err("expected floating point argument".into()),
    };
    Ok(match predicate {
        "isnan" => format!("({v}).is_nan()"),
        "isinf" => format!("(({v}).abs() > {max})"),
        _ => format!("(({v}).abs() <= {max})"),
    })
}
