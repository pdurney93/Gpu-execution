// SPDX-License-Identifier: AGPL-3.0-only
//! A terminal tile store reduces into a disjoint destination per group.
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
    pub fn checks(&self, checks: &mut String) {
        if let Some(width) = &self.width {
            writeln!(
                checks,
                r#"if v_{width}<=0 {{return Err("expected a positive tile width".into());}}"#
            )
            .unwrap();
        }
        if let Some(width) = self.fixed {
            let test = if matches!(self.schedule, Schedule::Blocks | Schedule::Ballot(_)) {
                format!("n%{width}!=0")
            } else {
                format!("n!={width}")
            };
            writeln!(
                checks,
                r#"if {test} {{return Err("invalid collective dimensions".into());}}"#
            )
            .unwrap();
            if matches!(self.schedule, Schedule::SingleWarp | Schedule::Blocks) {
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
pub(super) fn reduction(f: &ast::StmtFunctionDef) -> Option<Group> {
    let body = symbols::without_doc(&f.body);
    let lane = adapters::tid(body.first()?)?;
    let effects = flow::Effects::of(body);
    if !effects.stable(lane) || effects.exits {
        return None;
    }
    match body.last()? {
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
                let width = ident(divisor)?;
                if ident(worker) != Some(lane) || effects.modifies(width) {
                    return None;
                }
                let slot = f
                    .args
                    .args
                    .iter()
                    .position(|a| a.def.arg.as_str() == width)?;
                return Some(Group {
                    call: Some(call.range),
                    width_slot: Some(slot),
                    fixed: None,
                    width: Some(width.into()),
                    schedule: Schedule::Reduction,
                });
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
        let invalid = "expected a terminal fp64 tile reduction";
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
