// SPDX-License-Identifier: AGPL-3.0-only
//! Lower a restricted, fully converged 1D tile tail into an ordered
//! fold per logical tile. No subgroup size or warp width is assumed.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Op {
    Sum,
    Min,
    Max,
}
pub(super) fn reduction(expr: &Expr) -> Option<(Op, &Expr)> {
    let Expr::Call(c) = expr else {
        return None;
    };
    let op = match warp(&c.func)? {
        "tile_sum" => Op::Sum,
        "tile_max" => Op::Max,
        "tile_min" => Op::Min,
        _ => return None,
    };
    let [Expr::Call(tile)] = c.args.as_slice() else {
        return None;
    };
    let [value] = tile.args.as_slice() else {
        return None;
    };
    if warp(&tile.func) != Some("tile") || !tile.keywords.is_empty() || !c.keywords.is_empty() {
        return None;
    }
    Some((op, value))
}
fn literal(e: &Expr, k: &str) -> bool {
    matches!(e,Expr::Constant(c) if matches!(&c.value,Constant::Int(i) if i.to_string()==k))
}
fn compare(e: &Expr, op: ast::CmpOp, k: &str) -> Option<String> {
    let Expr::Compare(c) = e else {
        return None;
    };
    if c.ops.as_slice() != [op] || !literal(&c.comparators[0], k) {
        return None;
    }
    Some(ident(&c.left)?.into())
}
fn valid_block(body: &[Stmt], offset: &Expr, tid: &str, lanes: &str) -> bool {
    let mut candidate = offset;
    if let Some(key) = ident(offset) {
        // Require a single definition, before any lane-specific code.
        let Some(Stmt::Assign(first)) = body.first() else {
            return false;
        };
        if first.targets.len() != 1 || ident(&first.targets[0]) != Some(key) {
            return false;
        }
        candidate = &first.value;
    }
    matches!(candidate,Expr::BinOp(b) if matches!(b.op,ast::Operator::FloorDiv|ast::Operator::Div) && ident(&b.left)==Some(tid)&&ident(&b.right)==Some(lanes))
}

fn tiled_store(stmt: &Stmt) -> Option<&ast::ExprCall> {
    let Stmt::Expr(e) = stmt else { return None };
    let Expr::Call(c) = e.value.as_ref() else {
        return None;
    };
    if warp(&c.func) == Some("tile_store") {
        Some(c)
    } else {
        None
    }
}
fn unpaired_width(stmt: &Stmt, tid: &str) -> Option<String> {
    let call = tiled_store(stmt)?;
    let [kw] = call.keywords.as_slice() else {
        return None;
    };
    let Expr::BinOp(offset) = &kw.value else {
        return None;
    };
    if ident(&offset.left) != Some(tid) {
        return None;
    }
    Some(ident(&offset.right)?.to_owned())
}
enum Action<'a> {
    Store {
        direct: &'a [Stmt],
        collective: &'a [Stmt],
    },
    Finish {
        collective: &'a [Stmt],
        after: &'a [Stmt],
    },
}

impl Compiler<'_> {
    /// Recognize both the CPU stores and the collective form of the same
    /// program. Reject divergent collectives, early exit, and any lane
    /// side effects which would be reordered by sequential lane execution.
    pub(super) fn tiled(&mut self, stmts: &[Stmt]) -> Result<Option<String>> {
        let [tid] = self.indices.as_slice() else {
            return Ok(None);
        };
        let tid = tid.clone();
        if let Some(plan) = self.combine_plan(stmts, &tid) {
            return self.combine_partials(plan).map(Some);
        }
        let mut leader = None;
        let stmts = match stmts {
            [prefix @ .., Stmt::If(fold), Stmt::If(tail)]
                if fold.orelse.first().and_then(tiled_store).is_some() =>
            {
                leader = Some(tail);
                &stmts[..prefix.len() + 1]
            }
            _ => stmts,
        };
        let (body, lanes, action) = match stmts {
            [body @ .., last] if tiled_store(last).is_some() => {
                let width = unpaired_width(last, &tid)
                    .ok_or("tile_store needs a thread divided by a scalar width")?;
                self.partial_tile = true;
                (
                    body,
                    width,
                    Action::Store {
                        direct: &[],
                        collective: std::slice::from_ref(last),
                    },
                )
            }
            [body @ .., Stmt::If(last)]
                if !last.orelse.is_empty()
                    && matches!(last.orelse.first(),Some(Stmt::Expr(e)) if matches!(&*e.value,Expr::Call(c) if warp(&c.func)==Some("tile_store"))) =>
            {
                let lanes = compare(&last.test, ast::CmpOp::Eq, "1")
                    .ok_or("expected lanes == 1 before tile stores")?;
                (
                    body,
                    lanes,
                    Action::Store {
                        direct: &last.body,
                        collective: &last.orelse,
                    },
                )
            }
            [body @ .., Stmt::If(fold), Stmt::If(last)]
                if fold.orelse.is_empty()
                    && last.orelse.is_empty()
                    && compare(&last.test, ast::CmpOp::Eq, "0").as_deref()
                        == Some(tid.as_str())
                    && matches!(fold.body.first(),Some(Stmt::Assign(a)) if matches!(&*a.value,Expr::Subscript(s) if reduction(&s.value).is_some())) =>
            {
                let lanes = compare(&fold.test, ast::CmpOp::Gt, "1")
                    .ok_or("expected lanes > 1 before tile fold")?;
                (
                    body,
                    lanes,
                    Action::Finish {
                        collective: &fold.body,
                        after: &last.body,
                    },
                )
            }
            _ => return Ok(None),
        };
        if !self.params.contains(&lanes)
            || self.locals.get(&lanes) != Some(&"i32")
            || self.row.is_some()
        {
            return Err("tile width must be an integer parameter".into());
        }
        self.tile_width = Some(lanes.clone());
        let per_lane = self.statements(body)?;
        for output in &self.writes.all {
            if !self.partitions.contains_key(output) {
                return Err("tile lane writes require an injective partition".into());
            }
        }
        if flow::Effects::of(body).exits {
            return Err("tile lanes must converge without writes".into());
        }
        let mut setup = String::new();
        let mut combine = String::new();
        let mut results = String::new();
        let mut seen = HashSet::new();
        let reductions = match action {
            Action::Store { direct, collective } => {
                if !self.partial_tile && direct.len() != collective.len() {
                    return Err("tile and scalar store counts differ".into());
                }
                let mut values = Vec::new();
                for (i, tiled) in collective.iter().enumerate() {
                    let c = tiled_store(tiled).ok_or("expected tile_store")?;
                    let [dest, fold] = c.args.as_slice() else {
                        return Err("expected tile_store output and tile".into());
                    };
                    let [offset] = c.keywords.as_slice() else {
                        return Err("expected tile_store offset".into());
                    };
                    let id = self.reference(dest).ok_or("unknown tile array")?;
                    if warp(&c.func) != Some("tile_store")
                        || offset.arg.as_deref() != Some("offset")
                        || !valid_block(body, &offset.value, &tid, &lanes)
                        || self.ranks.get(&id) != Some(&1)
                        || self.indexed.contains(&id)
                        || self.uniform.contains(&id)
                        || !seen.insert(id.clone())
                    {
                        return Err("incompatible tile and scalar offsets".into());
                    }
                    if let Some(key) = ident(&offset.value) {
                        if !self.effects.stable(key) {
                            return Err("tile index must be immutable".into());
                        }
                    }
                    let (op, expr) = reduction(fold).ok_or("expected tile reduction")?;
                    let (code, t) = self.expr(expr)?;
                    if let Some(normal) = direct.get(i) {
                        let Stmt::Assign(assign) = normal else {
                            return Err("expected paired tile stores".into());
                        };
                        let [Expr::Subscript(target)] = assign.targets.as_slice() else {
                            return Err("expected direct scalar store".into());
                        };
                        if self.reference(&target.value).as_deref() != Some(&id)
                            || !valid_block(body, &target.slice, &tid, &lanes)
                            || (ident(&target.slice).is_some()
                                && !self.effects.stable(ident(&target.slice).unwrap()))
                            || self.expr(&assign.value)? != (code.clone(), t)
                        {
                            return Err("tile and scalar stores differ".into());
                        }
                    }
                    if t != self.arrays[&id]
                        || self.indexed.contains(&id)
                        || self.uniform.contains(&id)
                    {
                        return Err("tile and scalar values differ".into());
                    }
                    self.writes.insert(id.clone());
                    self.tile_outputs.insert(id.clone());
                    values.push((op, code, t, format!("v_{id}[tid_0]")));
                }
                values
            }
            Action::Finish { collective, .. } => {
                let mut values = Vec::new();
                for stmt in collective {
                    let Stmt::Assign(a) = stmt else {
                        return Err("expected tile result assignment".into());
                    };
                    let [dst] = a.targets.as_slice() else {
                        return Err("expected a single tile target".into());
                    };
                    let name = ident(dst).ok_or("expected a local tile result")?;
                    let Expr::Subscript(sub) = &*a.value else {
                        return Err("expected tile result at zero".into());
                    };
                    let (op, expr) = reduction(&sub.value).ok_or("expected a tile reduction")?;
                    if !literal(&sub.slice, "0")
                        || ident(expr) != Some(name)
                        || !self.declarations.contains_key(name)
                        || !seen.insert(name.into())
                    {
                        return Err("expected a unique reduction of a private accumulator".into());
                    }
                    let (code, t) = self.expr(expr)?;
                    values.push((op, code, t, format!("v_{name}")));
                }
                values
            }
        };
        for (k, (op, code, t, dst)) in reductions.into_iter().enumerate() {
            if t == "bool" {
                return Err("expected numeric tile values".into());
            }
            let acc = format!("tile_acc_{k}");
            setup.push_str(&format!("let mut {acc}=0{t};\n"));
            let step = match op {
                Op::Sum => format!("{acc}+={code}"),
                Op::Min => format!("{acc}={t}::min({acc},{code})"),
                Op::Max => format!("{acc}={t}::max({acc},{code})"),
            };
            combine.push_str(&format!(
                "if tile_lane==0i32 {{{acc}={code};}} else {{{step};}}\n"
            ));
            results.push_str(&format!("{dst}={acc};\n"));
        }
        if let Some(last) = leader {
            let store = self
                .leader(last)?
                .ok_or("expected exclusive thread-zero update after a tile store")?;
            combine.push_str(&store);
        }
        if let Action::Finish { after, .. } = action {
            // The finalizer is only allowed to see reduced lane locals.
            let locals = self.locals.clone();
            for name in locals.keys() {
                if self.declarations.contains_key(name) && !seen.contains(name) {
                    self.locals.remove(name);
                }
            }
            self.single = true;
            results.push_str(&self.statements(after)?);
        }
        if self.writes.is_empty() || !self.reductions.is_empty() {
            return Err("expected tile outputs without atomics".into());
        }
        let width = if self.partial_tile {
            format!("i32::min(v_{lanes},len_0-(tid_0 as i32)*v_{lanes})")
        } else {
            format!("v_{lanes}")
        };
        Ok(Some(format!("{setup}for tile_lane in 0i32..{width} {{\nlet v_{tid}=(tid_0 as i32)*v_{lanes}+tile_lane;\n{per_lane}{combine}}}\n{results}")))
    }
}

// A fixed tile combines a column of partials in lane-strided order.
// A scalar result has exactly one group, while a table has one per
// column. Warp CPU normally launches the equivalent serial column sum.
pub(super) struct Combine {
    pub input: String,
    pub count: String,
    pub output: String,
    pub width: usize,
    pub rank: usize,
}

fn quotient(stmt: &Stmt, thread: &str, width: usize, remainder: bool) -> Option<String> {
    let Stmt::Assign(assign) = stmt else {
        return None;
    };
    let [target] = assign.targets.as_slice() else {
        return None;
    };
    let Expr::BinOp(b) = assign.value.as_ref() else {
        return None;
    };
    if ident(&b.left) != Some(thread) || symbols::integer(&b.right)? != width as i32 {
        return None;
    }
    match (remainder, b.op) {
        (true, ast::Operator::Mod) | (false, ast::Operator::Div | ast::Operator::FloorDiv) => {
            Some(ident(target)?.into())
        }
        _ => None,
    }
}
impl Compiler<'_> {
    fn combine_plan(&self, stmts: &[Stmt], thread: &str) -> Option<Combine> {
        let [prefix @ .., Stmt::Assign(init), Stmt::For(f), tail] = stmts else {
            return None;
        };
        let store = tiled_store(tail)?;
        let [dest, fold] = store.args.as_slice() else {
            return None;
        };
        let [kw] = store.keywords.as_slice() else {
            return None;
        };
        if kw.arg.as_deref() != Some("offset") || !f.orelse.is_empty() {
            return None;
        }
        let (Op::Sum, acc) = reduction(fold)? else {
            return None;
        };
        let [initial] = init.targets.as_slice() else {
            return None;
        };
        let name = ident(initial)?;
        if ident(acc) != Some(name) {
            return None;
        }
        let Expr::Call(zero) = init.value.as_ref() else {
            return None;
        };
        let [value] = zero.args.as_slice() else {
            return None;
        };
        if symbols::decimal(value) != Some(0.) || !zero.keywords.is_empty() {
            return None;
        }
        let Expr::Call(range) = f.iter.as_ref() else {
            return None;
        };
        let [start, limit, step] = range.args.as_slice() else {
            return None;
        };
        let count = ident(limit)?;
        let width = usize::try_from(symbols::integer(step)?).ok()?;
        if ident(&range.func) != Some("range")
            || !range.keywords.is_empty()
            || !(1..=1024).contains(&width)
            || !self.params.contains(count)
            || self.locals.get(count) != Some(&"i32")
        {
            return None;
        }
        let [Stmt::AugAssign(add)] = f.body.as_slice() else {
            return None;
        };
        if add.op != ast::Operator::Add || ident(&add.target) != Some(name) {
            return None;
        }
        let Expr::Subscript(load) = add.value.as_ref() else {
            return None;
        };
        let row = ident(&f.target)?;
        let input = self.reference(&load.value)?;
        let output = self.reference(dest)?;
        let rank = *self.ranks.get(&input)?;
        let ty = *self.arrays.get(&input)?;
        if self.arrays.get(&output) != Some(&ty)
            || self.ranks.get(&output) != Some(&1)
            || input == output
            || !matches!(
                (warp(&zero.func), ty),
                (Some("float64"), "f64") | (Some("float32"), "f32")
            )
            || self.vectors.contains_key(&input)
            || self.vectors.contains_key(&output)
        {
            return None;
        }
        let mut names = HashSet::new();
        for id in [name, thread, row] {
            if self.params.contains(id) || !names.insert(id.to_owned()) {
                return None;
            }
        }
        match (rank, prefix, items(&load.slice)) {
            (1, [], [index])
                if ident(index) == Some(row)
                    && ident(start) == Some(thread)
                    && literal(&kw.value, "0") => {}
            (2, [group, lane], [index, col]) if ident(index) == Some(row) => {
                let group = quotient(group, thread, width, false)?;
                let lane = quotient(lane, thread, width, true)?;
                if ident(col) != Some(&group)
                    || ident(&kw.value) != Some(&group)
                    || ident(start) != Some(&lane)
                    || self.params.contains(&group)
                    || self.params.contains(&lane)
                    || !names.insert(group)
                    || !names.insert(lane)
                {
                    return None;
                }
            }
            _ => return None,
        }
        Some(Combine {
            input: input.clone(),
            count: count.into(),
            output,
            width,
            rank,
        })
    }
    fn combine_partials(&mut self, plan: Combine) -> Result<String> {
        if self.single
            || self.ordered
            || self.expanded
            || self.checked_single
            || !self.writes.is_empty()
        {
            return Err("incompatible partial reduction geometry".into());
        }
        let Combine {
            input,
            output,
            count,
            width,
            rank,
        } = &plan;
        self.single = *rank == 1;
        self.writes.insert(output.clone());
        self.tile_outputs.insert(output.clone());
        let ty = self.arrays[input];
        let offset = if *rank == 1 {
            "block".into()
        } else {
            self.axes.insert((input.clone(), 1));
            format!("(block*size_{input}_1+tid_0 as i32)")
        };
        let code = format!(
            "let mut result=0{ty};
            for lane in 0i32..{width}i32 {{
                let mut partial=0{ty};
                let mut block=lane;
                while block<v_{count}{{
                    partial+=v_{input}[{offset} as usize];
                    if v_{count}-block<={width}i32{{break;}}
                    block+={width}i32;
                }}
                result+=partial;
            }}
            v_{output}[tid_0]=result;"
        );
        self.combine = Some(plan);
        Ok(code)
    }
}
