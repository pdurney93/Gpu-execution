// SPDX-License-Identifier: AGPL-3.0-only
//! Recognise an optional active-row map as one immutable index. A mapped
//! writer must use it for every access, with checked row and column bounds.
use super::*;

#[derive(Default)]
pub(super) struct ColumnTable {
    pub height: usize,
    pub selectors: std::collections::BTreeMap<String, bool>,
}

#[derive(Clone)]
pub(super) struct Table {
    pub optional: bool,
    pub required_if: Option<String>,
    pub map: Option<String>,
    pub origin: Option<String>,
    pub width: usize,
}

fn zero(e: &Expr) -> bool {
    matches!(e,Expr::Constant(c) if matches!(&c.value,Constant::Int(i) if i.to_string()=="0"))
}
pub(super) fn condition(e: &Expr) -> Option<&str> {
    let size = match e {
        Expr::Compare(c)
            if matches!(c.ops.as_slice(), [ast::CmpOp::Gt | ast::CmpOp::NotEq])
                && zero(&c.comparators[0]) =>
        {
            &*c.left
        }
        other => other,
    };
    let Expr::Subscript(s) = size else {
        return None;
    };
    let Expr::Attribute(a) = &*s.value else {
        return None;
    };
    if !zero(&s.slice) || a.attr.as_str() != "shape" {
        return None;
    }
    ident(&a.value)
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Segment {
    pub offsets: String,
    pub rows: String,
    pub required_if: Option<String>,
}
impl Compiler<'_> {
    pub(super) fn segment_offsets(&self, bounds: &[Expr]) -> Option<String> {
        let [tid] = self.indices.as_slice() else {
            return None;
        };
        let [Expr::Subscript(a), Expr::Subscript(b)] = bounds else {
            return None;
        };
        let offsets = self.reference(&a.value)?;
        if self.reference(&b.value)? != offsets || ident(&a.slice) != Some(tid.as_str()) {
            return None;
        }
        let Expr::BinOp(end) = b.slice.as_ref() else {
            return None;
        };
        if end.op != ast::Operator::Add
            || ident(&end.left) != Some(tid.as_str())
            || symbols::integer(&end.right) != Some(1)
        {
            return None;
        }
        if self.arrays.get(&offsets) != Some(&"i32")
            || self.ranks.get(&offsets) != Some(&1)
            || self.vectors.contains_key(&offsets)
        {
            return None;
        }
        Some(offsets)
    }
    // One thread owns [offsets[i],offsets[i+1]). The first statement
    // binds the row ID. Freeze it for this lexical loop only.
    pub(super) fn segment(
        &self,
        bounds: &[Expr],
        index: &str,
        body: &[Stmt],
    ) -> Option<(String, usize, Segment)> {
        let offsets = self.segment_offsets(bounds)?;
        let Stmt::Assign(set) = body.first()? else {
            return None;
        };
        let [target] = set.targets.as_slice() else {
            return None;
        };
        let key = ident(target)?;
        if self.locals.contains_key(key) || self.params.contains(key) || key == index {
            return None;
        }
        let Expr::Subscript(slot) = set.value.as_ref() else {
            return None;
        };
        if ident(&slot.slice) != Some(index) {
            return None;
        }
        let rows = self.reference(&slot.value)?;
        for name in [&offsets, &rows] {
            if self.arrays.get(name) != Some(&"i32")
                || self.ranks.get(name) != Some(&1)
                || self.vectors.contains_key(name)
            {
                return None;
            }
        }
        Some((
            key.into(),
            target.start().to_usize(),
            Segment {
                offsets,
                rows,
                required_if: self.branch.clone(),
            },
        ))
    }

    pub(super) fn segment_access(
        &mut self,
        name: &str,
        index: &Expr,
        write: bool,
    ) -> Result<Option<String>> {
        let Some(id) = ident(index) else {
            return Ok(None);
        };
        let Some((_, plan)) = self.segment_locals.get(id) else {
            return Ok(None);
        };
        if self.locals.get(id) != Some(&"i32") {
            return Err("undefined segment row".into());
        }
        if !write && plan.required_if.is_some() {
            self.ranges.prove_mapping(name)?;
        }
        if let Some(previous) = self.segmented.get_mut(name) {
            if previous.rows != plan.rows || previous.offsets != plan.offsets {
                return Err("incompatible segmented indexing".into());
            }
            if previous.required_if != plan.required_if {
                previous.required_if = None;
            }
        } else {
            self.segmented.insert(name.into(), plan.clone());
        }
        self.indexed.insert(name.into());
        if write {
            self.writes.insert(name.into());
        }
        Ok(Some(format!("v_{name}[v_{id} as usize]")))
    }
    // A local bound once to rows[tid] preserves the same injectivity
    // requirement as the inline expression. Never infer this from a name.
    pub(super) fn row_source(&self, expr: &Expr) -> Option<String> {
        let [index] = self.indices.as_slice() else {
            return None;
        };
        if let Some(key) = ident(expr) {
            if self.locals.get(key) == Some(&"i32") {
                return self.row_aliases.get(key).cloned();
            }
        }
        let Expr::Subscript(s) = expr else {
            return None;
        };
        let rows = self.reference(&s.value)?;
        if self.ranks.get(&rows) == Some(&1)
            && self.arrays.get(&rows) == Some(&"i32")
            && !self.vectors.contains_key(&rows)
            && (ident(&s.slice) == Some(index) || is_tid(&s.slice))
        {
            return Some(rows);
        }
        None
    }
    pub(super) fn use_rows(&mut self, name: &str, index: &Expr) -> Result<bool> {
        let Some(rows) = self.row_source(index) else {
            return Ok(false);
        };
        if let Some(previous) = self.packed.insert(name.into(), rows.clone()) {
            if previous != rows {
                return Err("multiple row maps for one array".into());
            }
        }
        Ok(true)
    }
    // Recognise a helper choosing between a dense index and a packed
    // index. Prove the function body and selected overload, never its name.
    fn mapped_index<'b>(&self, value: &'b Expr, slot: &str) -> Option<&'b str> {
        let Expr::Call(call) = value else {
            return None;
        };
        let [tid, arg] = call.args.as_slice() else {
            return None;
        };
        let rows = ident(arg)?;
        if ((self.expanded || !is_tid(tid)) && ident(tid) != Some(slot))
            || !call.keywords.is_empty()
            || self.arrays.get(rows) != Some(&"i32")
            || self.ranks.get(rows) != Some(&1)
            || self.vectors.contains_key(rows)
        {
            return None;
        }
        let name = qualified(&call.func)?;
        let owner = self.module();
        let (scope, original) = match owner.imported.get(&name) {
            Some((unit, key)) => (&owner.dependencies[*unit].0, key.as_str()),
            None => (owner, name.as_str()),
        };
        let mut selected = None;
        for &candidate in scope.helpers.get(original)? {
            let [i, m] = candidate.args.args.as_slice() else {
                continue;
            };
            if parameter(i.def.annotation.as_deref()?, self.alias, &scope.types).ok()
                != Some(("i32", 0))
            {
                continue;
            }
            if !matches!(
                parameter(m.def.annotation.as_deref()?, self.alias, &scope.types),
                Ok(("i32" | "generic", 1))
            ) {
                continue;
            }
            if selected.is_some()
                || candidate.args.kwarg.is_some()
                || !candidate.args.kwonlyargs.is_empty()
                || !candidate.args.posonlyargs.is_empty()
                || candidate.args.vararg.is_some()
                || intrinsics::declaration(candidate).is_some()
            {
                return None;
            }
            selected = Some((i.def.arg.as_str(), m.def.arg.as_str(), candidate));
        }
        let (index, map, f) = selected?;
        let [Stmt::If(guard), Stmt::Return(fallback)] = symbols::without_doc(&f.body) else {
            return None;
        };
        if !guard.orelse.is_empty()
            || condition(&guard.test) != Some(map)
            || ident(fallback.value.as_deref()?) != Some(index)
        {
            return None;
        }
        let [Stmt::Return(hit)] = guard.body.as_slice() else {
            return None;
        };
        let Expr::Subscript(access) = hit.value.as_deref()? else {
            return None;
        };
        if ident(&access.value) != Some(map) || ident(&access.slice) != Some(index) {
            return None;
        }
        Some(rows)
    }
    pub(super) fn optional_rows(&mut self, stmts: &[Stmt]) -> Option<(String, usize)> {
        let [Stmt::Assign(index), ..] = stmts else {
            return None;
        };
        let [name] = index.targets.as_slice() else {
            return None;
        };
        let row = checked_name(ident(name)?).ok()?;
        let [slot] = self.indices.as_slice() else {
            return None;
        };
        if self.params.contains(row) || slot == row {
            return None;
        }
        let (map, consumed) = if let Some(rows) = self.mapped_index(&index.value, slot) {
            (rows, 1)
        } else {
            let Stmt::If(guard) = stmts.get(1)? else {
                return None;
            };
            if ident(&index.value) != Some(slot) || !guard.orelse.is_empty() {
                return None;
            }
            let map = condition(&guard.test)?;
            if self.ranks.get(map) != Some(&1) || self.arrays.get(map) != Some(&"i32") {
                return None;
            }
            let [Stmt::Assign(mapped)] = guard.body.as_slice() else {
                return None;
            };
            if mapped.targets.len() != 1 || ident(&mapped.targets[0]) != Some(row) {
                return None;
            }
            let Expr::Subscript(read) = &*mapped.value else {
                return None;
            };
            if ident(&read.value) != Some(map) || ident(&read.slice) != Some(slot) {
                return None;
            }
            (map, 2)
        };
        if self.vectors.contains_key(map) {
            return None;
        }
        self.lengths.insert(map.into());
        self.optional.insert(map.into());
        self.params.insert(row.into());
        self.locals.insert(row.into(), "i32");
        self.row = Some((row.into(), map.into()));
        Some((
            format!("let v_{row}=if length_{map}>0i32 {{v_{map}[tid_0]}} else {{v_{slot}}};\n"),
            consumed,
        ))
    }

    // A missing table is legal only if all of its row accesses are
    // dominated by a nonnegative test on the same immutable parameter.
    pub(super) fn assume_rows(&mut self, test: &Expr) {
        if let Expr::BoolOp(b) = test {
            if b.op == ast::BoolOp::And {
                for term in &b.values {
                    self.assume_rows(term);
                }
            }
        }
        let Expr::Compare(c) = test else { return };
        let [rhs] = c.comparators.as_slice() else {
            return;
        };
        let selector = match c.ops.as_slice() {
            [ast::CmpOp::GtE] if self.constant_index(rhs) == Some(0) => ident(&c.left),
            [ast::CmpOp::LtE] if self.constant_index(&c.left) == Some(0) => ident(rhs),
            _ => None,
        };
        if let Some(key) = selector {
            if let Some(source) = self.scalar_names.get(key) {
                self.row_guards.insert(source.clone());
            }
        }
    }

    // Each thread owns one column even if the same column is updated
    // several times in a loop. Verify all rows in the host launcher.
    pub(super) fn column_access(
        &mut self,
        name: &str,
        axes: &[Expr],
        write: bool,
    ) -> Result<Option<String>> {
        let [row, column] = axes else {
            return Ok(None);
        };
        let [thread] = self.indices.as_slice() else {
            return Ok(None);
        };
        if ident(column) != Some(thread.as_str()) && !is_tid(column) {
            return Ok(None);
        }
        let mut height = 0;
        let mut control = None;
        if let Some(i) = self.constant_index(row) {
            height = i + 1;
        } else if let Some(id) = ident(row) {
            if let Some(&bound) = self.fixed.get(id) {
                height = bound;
            } else if let Some(original) = self.scalar_names.get(id) {
                let guarded = self.row_guards.contains(original);
                control = Some((original.clone(), guarded));
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        }
        let (r, rt) = self.expr(row)?;
        let (c, ct) = self.expr(column)?;
        if rt != "i32" || ct != "i32" {
            return Err("expected int32 table indices".into());
        }
        let layout = self.column_tables.entry(name.into()).or_default();
        layout.height = layout.height.max(height);
        if let Some((id, guarded)) = control {
            let optional = layout.selectors.entry(id).or_insert(true);
            *optional &= guarded;
        }
        self.axes.insert((name.into(), 1));
        if write {
            self.writes.insert(name.into());
        }
        Ok(Some(format!(
            "v_{name}[(({r})*size_{name}_1+({c})) as usize]"
        )))
    }
    pub(super) fn table_access(
        &mut self,
        name: &str,
        axes: &[Expr],
        write: bool,
    ) -> Result<Option<String>> {
        if self.indices.len() != 1 || axes.len() > 2 {
            return Ok(None);
        }
        let (index, map, origin) = if let Some(index) = ident(&axes[0]) {
            let map = match &self.row {
                Some((key, map)) if key == index => Some(map.clone()),
                _ if axes.len() == 2 && index == self.indices[0] => None,
                _ => return Ok(None),
            };
            (format!("v_{index}"), map, None)
        } else if let Expr::BinOp(b) = &axes[0] {
            if b.op != ast::Operator::Add || axes.len() != 2 {
                return Ok(None);
            }
            let thread = self.indices[0].as_str();
            let (left, right) = (ident(&b.left), ident(&b.right));
            let scalar = if left == Some(thread) {
                right
            } else if right == Some(thread) {
                left
            } else {
                None
            };
            let Some(base) = scalar else {
                return Ok(None);
            };
            let Some(original) = self.scalar_names.get(base) else {
                return Ok(None);
            };
            (
                format!("(v_{base}+v_{thread})"),
                None,
                Some(original.clone()),
            )
        } else {
            return Ok(None);
        };
        let (width, offset) = if axes.len() == 2 {
            let (n, col) = match &axes[1] {
                Expr::Name(y) if self.fixed.contains_key(y.id.as_str()) => {
                    (self.fixed[y.id.as_str()], format!("v_{}", y.id))
                }
                Expr::BinOp(a) if a.op == ast::Operator::FloorDiv => {
                    let Some(k) = ident(&a.left) else {
                        return Ok(None);
                    };
                    let Some(width) = self.fixed.get(k) else {
                        return Ok(None);
                    };
                    let Some(divisor) = self.constant_index(&a.right) else {
                        return Ok(None);
                    };
                    if divisor == 0 || divisor > i32::MAX as usize {
                        return Err("invalid table column divisor".into());
                    }
                    (
                        width.div_ceil(divisor).max(1),
                        format!("(v_{k}/{divisor}i32)"),
                    )
                }
                Expr::BinOp(a) if a.op == ast::Operator::Add => {
                    let (first, var) = if let Some(c) = self.constant_index(&a.left) {
                        (c, &a.right)
                    } else if let Some(c) = self.constant_index(&a.right) {
                        (c, &a.left)
                    } else {
                        return Ok(None);
                    };
                    let Some(k) = ident(var) else { return Ok(None) };
                    let Some(width) = self.fixed.get(k) else {
                        return Ok(None);
                    };
                    let limit = first.checked_add(*width).ok_or("table column overflow")?;
                    if limit > i32::MAX as usize {
                        return Err("table column exceeds int32".into());
                    }
                    (limit, format!("({first}i32+v_{k})"))
                }
                Expr::Constant(c) if matches!(&c.value, Constant::Int(_)) => {
                    let Constant::Int(i) = &c.value else {
                        unreachable!()
                    };
                    let k = i
                        .to_string()
                        .parse::<u16>()
                        .map_err(|_| "column index too large")?;
                    (usize::from(k) + 1, format!("{k}i32"))
                }
                _ => return Ok(None),
            };
            self.axes.insert((name.into(), 1));
            (n, format!("{index}*size_{name}_1+{col}"))
        } else {
            (1, index)
        };
        let mut entry = Table {
            required_if: self.branch.clone(),
            map,
            width,
            origin,
            optional: self.guarded_lengths.get(name).copied().unwrap_or(0) > 0,
        };
        if let Some(prior) = self.tables.get(name) {
            if prior.map != entry.map || prior.origin != entry.origin {
                return Err("cannot mix row mappings in a table".into());
            }
            entry.width = entry.width.max(prior.width);
            entry.optional &= prior.optional;
            if entry.required_if != prior.required_if {
                entry.required_if = None;
            }
        }
        self.tables.insert(name.into(), entry);
        if write {
            self.writes.insert(name.into());
        }
        Ok(Some(format!("v_{name}[({offset}) as usize]")))
    }
}

// Some kernels multiplex a separate schedule and a dense/packed map.
// Compile the latter only when the first selector is empty. Emit that
// constraint in the launcher, registry identity and inventory.
impl Compiler<'_> {
    pub(super) fn empty_schedule(&self, stmts: &[Stmt]) -> Option<(String, Vec<Stmt>)> {
        if !self.ordered {
            return None;
        }
        let [Stmt::Assign(initial), Stmt::If(branch), rest @ ..] = stmts else {
            return None;
        };
        let [worker] = self.indices.as_slice() else {
            return None;
        };
        let [local] = initial.targets.as_slice() else {
            return None;
        };
        let id = ident(local)?;
        if ident(&initial.value) != Some(worker) || self.params.contains(id) || id == worker {
            return None;
        }
        let mask = condition(&branch.test)?;
        if self.ranks.get(mask) != Some(&1)
            || self.arrays.get(mask) != Some(&"i32")
            || self.vectors.contains_key(mask)
        {
            return None;
        }
        let Stmt::Assign(first) = branch.orelse.first()? else {
            return None;
        };
        if !matches!(first.targets.as_slice(),[name] if ident(name)==Some(id))
            || self.mapped_index(&first.value, worker)? == mask
        {
            return None;
        }
        let mut subset = branch.orelse.clone();
        subset.extend_from_slice(rest);
        Some((mask.into(), subset))
    }
}
