// SPDX-License-Identifier: AGPL-3.0-only
//! Source-order control flow, explicit back edges and per-function exits.
//! A storage location can outlive a branch but a definition can only be
//! used after the join if it dominates all remaining paths.
use super::*;
impl Frame<'_> {
    // Local record array members are references to existing bindings.
    // Form aliases once, in unconditional code, never on just one branch
    // or across an iteration boundary. Numeric members remain values.
    fn bind_array(&mut self, target: &Expr, source: Array) -> Result<()> {
        if let Some(name) = ident(target) {
            let name = checked_name(name)?;
            if self.nesting != 1 || self.locals.contains_key(name) {
                return Err("an array alias requires a fresh unconditional name".into());
            }
            // Reuse the descriptor itself, so reads and writes have
            // exactly the same ownership and bounds as the original.
            self.local(name, Value::Array(source));
            return Ok(());
        }
        let Expr::Attribute(attr) = target else {
            return Err("only locals and local record fields can bind arrays".into());
        };
        let root = ident(&attr.value).ok_or("expected a local record")?;
        if self.nesting != 1 || !self.defined.contains(root) {
            return Err("array fields require an unconditional binding".into());
        }
        let Some(Value::Object(_, fields)) = self.locals.get_mut(root) else {
            return Err("expected a local record".into());
        };
        let member = fields
            .get_mut(attr.attr.as_str())
            .ok_or("unknown array field")?;
        let Value::Unbound(shape, rank) = member else {
            return Err("array field is already bound or has a different type".into());
        };
        if *shape != Shape::vector(source.ty, source.width) || *rank != source.rank {
            return Err("incompatible local array field".into());
        }
        *member = Value::Array(source);
        Ok(())
    }
    fn forget(&mut self, body: &[Stmt]) {
        let effects = flow::Effects::of(body);
        for (key, v) in &mut self.locals {
            if effects.modifies(key) {
                if let Value::Number(n) = v {
                    n.known = None;
                }
            }
        }
    }
}
impl Builder {
    pub(super) fn jump(&mut self, op: Code, cond: u32) -> usize {
        let patch = self.instructions.len();
        self.emit(op, 0, cond, 0);
        patch
    }
    pub(super) fn patch(&mut self, label: usize) {
        self.instructions[label].dest = self.instructions.len() as u32;
    }
    fn join(&mut self, labels: Vec<usize>) {
        for label in labels {
            self.patch(label);
        }
    }
    pub(super) fn body<'a>(&mut self, s: &mut Frame<'a>, stmts: &[Stmt]) -> Result<Value<'a>> {
        self.face_updates(s, stmts);
        let falls = self.block(s, symbols::without_doc(stmts))?;
        self.join(std::mem::take(&mut s.exits));
        let value = s.result.take().unwrap_or(Value::Void);
        if falls && !matches!(value, Value::Void) {
            return Err("a helper can exit without a value".into());
        }
        Ok(value)
    }
    fn save<'a>(&mut self, s: &mut Frame<'a>, target: &Expr, v: &Value<'a>) -> Result<()> {
        if let Value::Array(source) = v {
            return s.bind_array(target, *source);
        }
        if matches!(v, Value::Void | Value::Unbound(..)) {
            return Err("array aliases and void assignments are unsupported".into());
        }
        if let Expr::Tuple(t) = target {
            let Value::Tuple(parts) = v else {
                return Err("expected a tuple to unpack".into());
            };
            if t.elts.len() != parts.len() {
                return Err("tuple arity mismatch".into());
            }
            // Evaluate all components before changing any destination.
            let mut rhs = vec![];
            for part in parts {
                rhs.push(self.duplicate(part, false)?);
            }
            for (dst, val) in t.elts.iter().zip(&rhs) {
                self.save(s, dst, val)?;
            }
            return Ok(());
        }
        if let Some(key) = ident(target) {
            let key = checked_name(key)?;
            if let Some(&flag) = s.guarded.get(key) {
                let one = self.int(1);
                self.emit(Code::MOV, flag, one.base, 0);
            }
            if let Some(dest) = s.locals.get_mut(key) {
                self.assign(dest, v)?;
                if let (Value::Number(dst), Value::Number(src)) = (dest, v) {
                    dst.known = src.known;
                }
                s.defined.insert(key.into());
            } else {
                s.local(key, self.duplicate(v, true)?);
            }
            return Ok(());
        }
        let dst = self.place(s, target)?;
        self.write(&dst, v)
    }
    fn branch(
        &mut self,
        s: &mut Frame<'_>,
        test: &ast::StmtIf,
        facts: &mut guards::Facts<()>,
    ) -> Result<bool> {
        if self.depth == 0 {
            if let (Some(group), [Stmt::Expr(e)]) = (&self.group, test.orelse.as_slice()) {
                if group.paired()
                    && matches!(e.value.as_ref(), Expr::Call(c) if Some(c.range) == group.call)
                {
                    return self.block(s, &test.orelse);
                }
            }
        }
        if let Some((register, scalar_branch, minimum)) = scalar_specialization(s, test) {
            if let Some(width) = self.width_inputs.get(&register) {
                let bound = self.scalar_tiles.entry(width.clone()).or_default();
                *bound = (*bound).max(minimum);
                return self.block(s, scalar_branch);
            }
        }
        let cond = self.condition(s, &test.test)?;
        if let Some(x) = cond.known {
            return self.block(s, if x != 0 { &test.body } else { &test.orelse });
        }
        let no = self.jump(Code::BRANCH_ZERO, cond.base);
        let before = s.defined.clone();
        facts.restore_names(&test.test, &mut s.defined);
        let yes_falls = self.block(s, &test.body)?;
        let yes = std::mem::replace(&mut s.defined, before);
        if yes_falls {
            facts.remember_names(&test.test, &s.defined, &yes);
        }
        s.forget(&test.body);
        let exit = self.jump(Code::JUMP, 0);
        self.patch(no);
        let no_falls = self.block(s, &test.orelse)?;
        self.patch(exit);
        s.forget(&test.orelse);
        if yes_falls {
            if no_falls {
                s.defined = yes.intersection(&s.defined).cloned().collect();
            } else {
                s.defined = yes;
            }
        }
        Ok(yes_falls || no_falls)
    }
    fn for_loop(&mut self, s: &mut Frame<'_>, f: &ast::StmtFor) -> Result<()> {
        if !matches!(&*f.iter, Expr::Call(c) if ident(&c.func) == Some("range")) {
            let (state, next) = match self.expr(s, &f.iter)? {
                Value::GridQuery(state) => (state, Code::HASH_GRID_QUERY_NEXT),
                Value::MeshAabbQuery(state) => (state, Code::MESH_AABB_QUERY_NEXT),
                _ => return Err("expected range() or a supported Warp query iterator".into()),
            };
            if !f.orelse.is_empty() || ident(&f.target).is_none() {
                return Err("expected a plain hash-grid query loop".into());
            }
            return self.native_query_loop(s, f, state, next);
        }
        let Expr::Call(c) = &*f.iter else {
            return Err("expected range()".into());
        };
        if ident(&c.func) != Some("range")
            || !c.keywords.is_empty()
            || !f.orelse.is_empty()
            || ident(&f.target).is_none()
        {
            return Err("expected a plain range loop".into());
        }
        let mut bounds = vec![];
        for arg in &c.args {
            let v = self.expr(s, arg)?;
            bounds.push(self.duplicate(&v, false)?.number()?.index()?);
        }
        let zero = self.int(0);
        let one = self.int(1);
        let (start, end, step) = match bounds.as_slice() {
            [end] => (zero, *end, one),
            [start, end] => (*start, *end, one),
            [start, end, step] => {
                // The checked divider rejects zero even if the loop is empty.
                self.calc(Code::I_DIV, zero, *step)?;
                (*start, *end, *step)
            }
            _ => return Err("expected one to three range arguments".into()),
        };
        let induction = self.scalar("i32");
        self.copy(induction, start)?;
        let positive = self.calc(Code::GT, step, zero)?;
        let head = self.instructions.len() as u32;
        let cmp = self.scalar("bool");
        let negative = self.jump(Code::BRANCH_ZERO, positive.base);
        self.emit(Code::LT, cmp.base, induction.base, end.base);
        let done = self.jump(Code::JUMP, 0);
        self.patch(negative);
        self.emit(Code::GT, cmp.base, induction.base, end.base);
        self.patch(done);
        let exit = self.jump(Code::BRANCH_ZERO, cmp.base);
        let before = s.defined.clone();
        self.save(s, &f.target, &Value::Number(induction))?;
        s.forget(&f.body);
        s.loops.push(Loop::default());
        self.block(s, &f.body)?;
        let labels = s.loops.pop().unwrap();
        self.join(labels.continues);
        self.emit(Code::I_ADD, induction.base, induction.base, step.base);
        if self.host_flag && s.span_loop.is_some_and(|span| std::ptr::eq(span, f)) {
            self.span_latch = Some((self.instructions.len(), exit + 1 - head as usize));
        }
        self.emit(Code::JUMP, head, 0, 0);
        self.patch(exit);
        self.join(labels.exits);
        s.defined = before;
        s.forget(&f.body);
        Ok(())
    }
    fn native_query_loop(
        &mut self,
        s: &mut Frame<'_>,
        f: &ast::StmtFor,
        state: Number,
        next: Code,
    ) -> Result<()> {
        let index = self.scalar("i32");
        let before = s.defined.clone();
        let head = self.instructions.len() as u32;
        self.emit(next, index.base, state.base, 0);
        let zero = self.int(0);
        let valid = self.calc(Code::GE, index, zero)?;
        let exit = self.jump(Code::BRANCH_ZERO, valid.base);
        self.save(s, &f.target, &Value::Number(index))?;
        s.forget(&f.body);
        s.loops.push(Loop::default());
        self.block(s, &f.body)?;
        let labels = s.loops.pop().unwrap();
        self.join(labels.continues);
        self.emit(Code::JUMP, head, 0, 0);
        self.patch(exit);
        self.join(labels.exits);
        s.defined = before;
        s.forget(&f.body);
        Ok(())
    }
    fn while_loop(&mut self, s: &mut Frame<'_>, w: &ast::StmtWhile) -> Result<bool> {
        if !w.orelse.is_empty() {
            return Err("while with else is unsupported".into());
        }
        s.forget(&w.body);
        let before = s.defined.clone();
        let head = self.instructions.len() as u32;
        let always = matches!(&*w.test, Expr::Constant(c) if c.value == ast::Constant::Bool(true));
        let exit = if always {
            None
        } else {
            let test = self.condition(s, &w.test)?;
            Some(self.jump(Code::BRANCH_ZERO, test.base))
        };
        s.loops.push(Loop::default());
        self.block(s, &w.body)?;
        let labels = s.loops.pop().unwrap();
        self.join(labels.continues);
        self.emit(Code::JUMP, head, 0, 0);
        if let Some(exit) = exit {
            self.patch(exit);
        }
        let falls = !always || !labels.exits.is_empty();
        self.join(labels.exits);
        s.defined = before;
        s.forget(&w.body);
        Ok(falls)
    }
    fn block<'a>(&mut self, s: &mut Frame<'a>, stmts: &[Stmt]) -> Result<bool> {
        s.nesting += 1;
        let result = self.statements(s, stmts);
        s.nesting -= 1;
        result
    }
    fn statements<'a>(&mut self, s: &mut Frame<'a>, stmts: &[Stmt]) -> Result<bool> {
        let mut facts = guards::Facts::<()>::default();
        for (position, stmt) in stmts.iter().enumerate() {
            self.limit()?;
            match stmt {
                Stmt::Assign(a) if a.targets.len() == 1 => {
                    if let Some((alias, cond, yes, no)) = symbols::named_choice(a) {
                        if let (Some(Value::Object(a, left)), Some(Value::Object(b, right))) =
                            (s.locals.get(yes), s.locals.get(no))
                        {
                            let tail = &stmts[position + 1..];
                            // Neither buffers nor references can be selected
                            // with scalar arithmetic. Select a continuation
                            // once, keeping each branch's original bindings.
                            if self.depth != 0
                                || s.nesting != 1
                                || !std::ptr::eq(*a, *b)
                                || !s.defined.contains(yes)
                                || !s.defined.contains(no)
                                || left
                                    .values()
                                    .chain(right.values())
                                    .any(|v| !matches!(v, Value::Array(_)))
                                || s.locals.contains_key(alias)
                                || flow::Effects::of(tail).rebinds(alias)
                                || s.effects.rebinds("wp")
                                || s.defined.contains("wp")
                            {
                                return Err("record selection requires two matching array-only inputs and a fresh local".into());
                            }
                            let alias = checked_name(alias)?;
                            let choice = self.condition(s, cond)?;
                            let otherwise = self.jump(Code::BRANCH_ZERO, choice.base);
                            let locals = s.locals.clone();
                            let defined = s.defined.clone();
                            s.local(alias, s.locals[yes].clone());
                            let yes_falls = self.block(s, tail)?;
                            let end = self.jump(Code::JUMP, 0);
                            self.patch(otherwise);
                            s.locals = locals;
                            s.defined = defined;
                            s.local(alias, s.locals[no].clone());
                            let no_falls = self.block(s, tail)?;
                            self.patch(end);
                            return Ok(yes_falls || no_falls);
                        }
                    }
                    let value = self.expr(s, &a.value)?;
                    if let (Some(name), Expr::Call(c)) = (ident(&a.targets[0]), &*a.value) {
                        if qualified(&c.func)
                            .and_then(|key| s.module.constructors.get(&key))
                            .is_some_and(|(n, _)| *n == 1)
                        {
                            s.singleton_vectors.insert(name.into());
                        }
                    }
                    self.save(s, &a.targets[0], &value)?;
                }
                Stmt::AugAssign(a) => {
                    let dst = self.place(s, &a.target)?;
                    let old = self.read(&dst)?.number()?;
                    let rhs = self.expr(s, &a.value)?.number()?;
                    let value = Value::Number(self.binary(a.op, old, rhs)?);
                    if ident(&a.target).is_some() {
                        self.save(s, &a.target, &value)?;
                    } else {
                        self.write(&dst, &value)?;
                    }
                }
                Stmt::If(test) => {
                    // If two branches introduce the same local but the
                    // chain lacks a final else, check initialization at
                    // the point of use. Unused paths remain legal.
                    if s.nesting == 1 {
                        if let [Stmt::If(other)] = test.orelse.as_slice() {
                            if other.orelse.is_empty() {
                                let direct = |body: &[Stmt]| {
                                    body.iter()
                                        .filter_map(|stmt| {
                                            let Stmt::Assign(a) = stmt else { return None };
                                            let [dst] = a.targets.as_slice() else {
                                                return None;
                                            };
                                            Some(ident(dst)?.to_owned())
                                        })
                                        .collect::<HashSet<_>>()
                                };
                                for name in direct(&test.body).intersection(&direct(&other.body)) {
                                    if !s.locals.contains_key(name)
                                        && compaction::uses(&stmts[position + 1..])
                                            .contains_key(name)
                                    {
                                        s.guarded.insert(name.clone(), self.int(0).base);
                                    }
                                }
                            }
                        }
                    }
                    if !self.branch(s, test, &mut facts)? {
                        return Ok(false);
                    }
                }
                Stmt::For(f) => self.for_loop(s, f)?,
                Stmt::While(w) => {
                    if !self.while_loop(s, w)? {
                        return Ok(false);
                    }
                }
                Stmt::Continue(_) | Stmt::Break(_) => {
                    let labels = s.loops.last_mut().ok_or("loop control outside a loop")?;
                    let pc = self.jump(Code::JUMP, 0);
                    if matches!(stmt, Stmt::Continue(_)) {
                        labels.continues.push(pc);
                    } else {
                        labels.exits.push(pc);
                    }
                    return Ok(false);
                }
                Stmt::Return(r) => {
                    let value = match &r.value {
                        Some(e) => self.expr(s, e)?,
                        None => Value::Void,
                    };
                    if let Some(dst) = &s.result {
                        self.assign(dst, &value)?;
                    } else {
                        s.result = Some(self.duplicate(&value, false)?);
                    }
                    s.exits.push(self.jump(Code::JUMP, 0));
                    return Ok(false);
                }
                Stmt::Expr(e) if matches!(&*e.value, Expr::Call(_)) => {
                    self.expr(s, &e.value)?;
                }
                Stmt::Pass(_) => {}
                _ => return Err("unsupported checked statement".into()),
            }
            facts.invalidate(stmt);
        }
        Ok(true)
    }
}

// Compile only the source's own scalar path. The generated entry checks the
// original argument before touching storage, even for a renamed helper formal.
// A computed or reassigned width has no immutable input register to guard.
fn scalar_specialization<'a>(
    s: &Frame<'_>,
    test: &'a ast::StmtIf,
) -> Option<(u32, &'a [Stmt], i32)> {
    let Expr::Compare(c) = &*test.test else { return None };
    let width = ident(&c.left)?;
    let [one] = c.comparators.as_slice() else { return None };
    let n = s.locals.get(width)?.number().ok()?;
    if symbols::integer(one) != Some(1)
        || s.effects.rebinds(width)
        || s.effects.rebinds("wp")
        || s.defined.contains("wp")
        || !s.defined.contains(width)
        || n.shape != Shape::scalar("i32")
    {
        return None;
    }
    match c.ops.as_slice() {
        [ast::CmpOp::Eq] => {
            let Stmt::Expr(e) = test.orelse.first()? else { return None };
            let Expr::Call(store) = e.value.as_ref() else { return None };
            if warp(&store.func) != Some("tile_store") {
                return None;
            }
            tiles::reduction(store.args.get(1)?)?;
            Some((n.base, &test.body, 1))
        }
        [ast::CmpOp::Gt] => {
            let Stmt::Assign(a) = test.body.first()? else { return None };
            let fold = match a.value.as_ref() {
                Expr::Subscript(item) => item.value.as_ref(),
                expr => expr,
            };
            tiles::reduction(fold)?;
            Some((n.base, &test.orelse, 0))
        }
        _ => None,
    }
}
