// SPDX-License-Identifier: AGPL-3.0-only
//! Lower a restricted, fully converged 1D tile tail into an ordered
//! fold per logical tile. No subgroup size or warp width is assumed.
use super::*;

#[derive(Clone, Copy)]
enum Op {
    Sum,
    Min,
    Max,
}
fn reduction(expr: &Expr) -> Option<(Op, &Expr)> {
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
        for output in &self.writes {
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
