// SPDX-License-Identifier: AGPL-3.0-only
//! An unconditional tile store reduces into a disjoint destination per group.
//! The checked packet journal owns the output and supplies the identity.
use super::*;

#[derive(Clone)]
pub(super) struct Group {
    pub call: Option<ast::text_size::TextRange>,
    pub width_slot: Option<usize>,
    pub fixed: Option<usize>,
    width: Option<String>,
    schedule: Schedule,
}
#[derive(Clone)]
enum Schedule {
    Ballot(String),
    Reduction,
    BlockReduction,
    Paired,
    SingleWarp,
    Blocks,
}

impl Group {
    pub fn virtualized(width: usize, single: bool) -> Self {
        Self {
            call: None,
            width_slot: None,
            width: None,
            fixed: Some(width),
            schedule: if single {
                Schedule::SingleWarp
            } else {
                Schedule::Blocks
            },
        }
    }
    pub fn ballot(width: usize, target: String) -> Self {
        Self {
            schedule: Schedule::Ballot(target),
            ..Self::virtualized(width, false)
        }
    }
    pub fn destination(&self) -> Option<(&str, usize)> {
        if let Schedule::Ballot(name) = &self.schedule {
            Some((name, self.fixed?))
        } else {
            None
        }
    }
    pub fn paired(&self) -> bool {
        matches!(self.schedule, Schedule::Paired)
    }

    pub fn schedule(&self) -> (bool, bool) {
        (
            matches!(self.schedule, Schedule::SingleWarp | Schedule::Blocks),
            matches!(self.schedule, Schedule::SingleWarp | Schedule::Reduction),
        )
    }

    pub fn checks(&self, checks: &mut String) {
        if let Some(width) = &self.width {
            writeln!(
                checks,
                r#"if v_{width}<=0 {{return Err("expected a positive tile width".into());}}"#
            )
            .unwrap();
        }
        if let Some(width) = self.fixed {
            let (collapse, single) = self.schedule();
            let test = if single {
                format!("n!={width}")
            } else {
                format!("n%{width}!=0")
            };
            writeln!(
                checks,
                r#"if {test} {{return Err("invalid collective dimensions".into());}}"#
            )
            .unwrap();
            if collapse {
                writeln!(checks, "let n=n/{width};").unwrap();
            }
        }
    }
}
fn store(stmt: &Stmt) -> Option<(&ast::ExprCall, &Expr)> {
    let Stmt::Expr(e) = stmt else { return None };
    let Expr::Call(c) = &*e.value else {
        return None;
    };
    let [kw] = c.keywords.as_slice() else {
        return None;
    };
    let [_, Expr::Call(reduction)] = c.args.as_slice() else {
        return None;
    };
    if !matches!(warp(&reduction.func), Some("tile_sum" | "tile_max")) {
        return None;
    }
    (warp(&c.func) == Some("tile_store") && kw.arg.as_deref() == Some("offset"))
        .then_some((c, &kw.value))
}
fn binary(e: &Expr, op: ast::Operator) -> Option<(&Expr, &Expr)> {
    let Expr::BinOp(b) = e else { return None };
    (b.op == op).then_some((&b.left, &b.right))
}
// A terminal lanes == 1 store and its collective alternative must
// target the same output, offset and value. An optional leader epilogue
// may update other arrays after the reduction.
pub(super) fn paired(f: &ast::StmtFunctionDef) -> Option<Group> {
    let body = symbols::without_doc(&f.body);
    let lane = adapters::tid(body.first()?)?;
    let effects = flow::Effects::of(body);
    if effects.exits || !effects.stable(lane) {
        return None;
    }
    let (guard, tail) = match body {
        [.., Stmt::If(g), last] if !g.orelse.is_empty() => (g, Some(last)),
        [.., Stmt::If(g)] => (g, None),
        _ => return None,
    };
    let Expr::Compare(test) = &*guard.test else {
        return None;
    };
    let width = ident(&test.left)?;
    if effects.modifies(width)
        || test.ops != [ast::CmpOp::Eq]
        || symbols::integer(test.comparators.first()?) != Some(1)
    {
        return None;
    }
    let [Stmt::Assign(direct)] = guard.body.as_slice() else {
        return None;
    };
    let [Expr::Subscript(dest)] = direct.targets.as_slice() else {
        return None;
    };
    let [stmt] = guard.orelse.as_slice() else {
        return None;
    };
    let (call, offset) = store(stmt)?;
    let output = ident(&dest.value)?;
    let (_, value) = tiles::reduction(&call.args[1])?;
    let key = ident(offset)?;
    if ident(&call.args[0])? != output
        || ident(&dest.slice)? != key
        || ident(value)? != ident(&direct.value)?
        || !effects.stable(key)
        || adapters::references(body, output) != 2
    {
        return None;
    }
    let Stmt::Assign(block) = &body[1] else {
        return None;
    };
    let [target] = block.targets.as_slice() else {
        return None;
    };
    let (tid, divisor) = binary(&block.value, ast::Operator::FloorDiv)
        .or_else(|| binary(&block.value, ast::Operator::Div))?;
    if ident(target)? != key || ident(tid)? != lane || ident(divisor)? != width {
        return None;
    }
    if let Some(stmt) = tail {
        let Stmt::If(leader) = stmt else { return None };
        let Expr::Compare(cond) = &*leader.test else {
            return None;
        };
        if !leader.orelse.is_empty()
            || cond.ops != [ast::CmpOp::Eq]
            || ident(&cond.left)? != lane
            || symbols::integer(cond.comparators.first()?) != Some(0)
        {
            return None;
        }
    }
    let slot = f
        .args
        .args
        .iter()
        .position(|p| p.def.arg.as_str() == width)?;
    Some(Group {
        call: Some(call.range),
        width_slot: Some(slot),
        fixed: None,
        width: Some(width.into()),
        schedule: Schedule::Paired,
    })
}

pub(super) fn reduction(
    f: &ast::StmtFunctionDef,
    constants: &HashMap<String, i32>,
) -> Option<Group> {
    let body = symbols::without_doc(&f.body);
    let lane = adapters::tid(body.first()?)?;
    let effects = flow::Effects::of(body);
    if !effects.stable(lane) || effects.exits {
        return None;
    }
    // A block sum may precede a conditional side effect. Preserve the
    // source order and check the lowered accesses to the tile destination
    // after helper inlining. Only fixed, disjoint blocks admit this form.
    let trailing = matches!(body, [.., item, Stmt::If(_)] if store(item).is_some());
    let last = if trailing {
        &body[body.len() - 2]
    } else {
        body.last()?
    };
    match last {
        Stmt::For(y) => {
            let [one] = y.body.as_slice() else {
                return None;
            };
            let (call, offset) = store(one)?;
            let metric = ident(&y.target)?;
            let Expr::Call(range) = &*y.iter else {
                return None;
            };
            let [length] = range.args.as_slice() else {
                return None;
            };
            let (base, index) = binary(offset, ast::Operator::Add)?;
            let (block, stride) = binary(base, ast::Operator::Mult)?;
            let (worker, width) = binary(block, ast::Operator::Div)
                .or_else(|| binary(block, ast::Operator::FloorDiv))?;
            let width = ident(width)?;
            if metric == width
                || metric == lane
                || ident(&range.func) != Some("range")
                || ident(index) != Some(metric)
                || ident(worker) != Some(lane)
                || effects.modifies(width)
                || ident(stride).is_none()
                || ident(stride) != ident(length)
                || effects.modifies(ident(stride)?)
            {
                return None;
            }
            let slot = f
                .args
                .args
                .iter()
                .position(|a| a.def.arg.as_str() == width)?;
            Some(Group {
                call: Some(call.range),
                width_slot: Some(slot),
                fixed: None,
                width: Some(width.into()),
                schedule: Schedule::Reduction,
            })
        }
        last => {
            let (call, offset) = store(last)?;
            if let Some((worker, divisor)) = binary(offset, ast::Operator::Div)
                .or_else(|| binary(offset, ast::Operator::FloorDiv))
            {
                if ident(worker) != Some(lane) {
                    return None;
                }
                let fixed = if let Some(name) = ident(divisor) {
                    if effects.modifies(name) {
                        return None;
                    }
                    if let Some(slot) = f.args.args.iter().position(|a| a.def.arg.as_str() == name)
                    {
                        if trailing {
                            return None;
                        }
                        return Some(Group {
                            call: Some(call.range),
                            width_slot: Some(slot),
                            fixed: None,
                            width: Some(name.into()),
                            schedule: Schedule::Reduction,
                        });
                    }
                    *constants.get(name)?
                } else {
                    symbols::integer(divisor)?
                };
                let width = usize::try_from(fixed).ok()?;
                if !(1..=1024).contains(&width) {
                    return None;
                }
                return Some(Group {
                    call: Some(call.range),
                    width_slot: None,
                    fixed: Some(width),
                    width: None,
                    schedule: Schedule::BlockReduction,
                });
            }
            if trailing {
                return None;
            }
            // A fixed-width reduction can also address one output per
            // block through a stable local bound to tid / width.
            if let Some(key) = ident(offset).filter(|k| effects.stable(k)) {
                for stmt in &body[1..] {
                    let Stmt::Assign(a) = stmt else { continue };
                    if !matches!(a.targets.as_slice(),[target] if ident(target)==Some(key)) {
                        continue;
                    }
                    let (worker, divisor) = binary(&a.value, ast::Operator::Div)
                        .or_else(|| binary(&a.value, ast::Operator::FloorDiv))?;
                    let width = usize::try_from(symbols::integer(divisor)?).ok()?;
                    if ident(worker) != Some(lane) || !(1..=1024).contains(&width) {
                        return None;
                    }
                    return Some(Group {
                        call: Some(call.range),
                        width_slot: None,
                        fixed: Some(width),
                        width: None,
                        schedule: Schedule::BlockReduction,
                    });
                }
            }
            let [.., Stmt::For(y), _] = body else {
                return None;
            };
            let Expr::Call(range) = &*y.iter else {
                return None;
            };
            let [first, _, step] = range.args.as_slice() else {
                return None;
            };
            let width = usize::try_from(symbols::integer(step)?).ok()?;
            if ident(&range.func) != Some("range")
                || ident(first) != Some(lane)
                || symbols::integer(offset) != Some(0)
                || !(1..=1024).contains(&width)
            {
                return None;
            }
            Some(Group {
                call: Some(call.range),
                width_slot: None,
                fixed: Some(width),
                width: None,
                schedule: Schedule::Reduction,
            })
        }
    }
}
impl Builder {
    pub(super) fn reduce<'a>(
        &mut self,
        s: &mut Frame<'a>,
        c: &ast::ExprCall,
        array: Array,
        tile: &Expr,
    ) -> Result<Value<'a>> {
        let invalid = "expected an unconditional fp64 tile reduction";
        let Expr::Call(reduction) = tile else {
            return Err(invalid.into());
        };
        let [Expr::Call(input)] = reduction.args.as_slice() else {
            return Err(invalid.into());
        };
        let [value] = input.args.as_slice() else {
            return Err(invalid.into());
        };
        if !input.keywords.is_empty()
            || !reduction.keywords.is_empty()
            || warp(&input.func) != Some("tile")
            || array.rank != 1
            || array.ty != "f64"
            || array.width != 1
        {
            return Err(invalid.into());
        }
        let op = match warp(&reduction.func) {
            Some("tile_sum") => Code::TILE_SUM,
            Some("tile_max") => Code::TILE_MAX,
            _ => return Err(invalid.into()),
        };
        let value = self.expr(s, value)?.number()?.scalar()?;
        let index = self.expr(s, &c.keywords[0].value)?.number()?.index()?;
        self.atomic(op, array, &[index], value)?;
        Ok(Value::Void)
    }
}
