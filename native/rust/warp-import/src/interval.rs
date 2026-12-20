// SPDX-License-Identifier: AGPL-3.0-only
//! Per-statement bounds for a loop-carried local counter. The proof is
//! optional. If the transfer functions don't cover a mutation, or the
//! back edge doesn't converge, no fact is exposed to the compiler.
use super::*;
use ast::{BoolOp, CmpOp, Operator};
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Bound {
    lo: i32,
    hi: i32,
}
type State = Option<Bound>;

impl Bound {
    fn merge(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
    fn constrain(self, op: CmpOp, value: i32) -> State {
        let mut result = self;
        match op {
            CmpOp::Eq => {
                result.lo = result.lo.max(value);
                result.hi = result.hi.min(value);
            }
            CmpOp::NotEq if self.lo == value => result.lo = value.checked_add(1)?,
            CmpOp::NotEq if self.hi == value => result.hi = value.checked_sub(1)?,
            CmpOp::Gt => result.lo = result.lo.max(value.checked_add(1)?),
            CmpOp::Lt => result.hi = result.hi.min(value.checked_sub(1)?),
            CmpOp::GtE => result.lo = result.lo.max(value),
            CmpOp::LtE => result.hi = result.hi.min(value),
            _ => {}
        }
        (result.lo <= result.hi).then_some(result)
    }
}
fn join(a: State, b: State) -> State {
    match (a, b) {
        (Some(first), Some(second)) => Some(first.merge(second)),
        (None, other) | (other, None) => other,
    }
}
fn invert(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::NotEq,
        CmpOp::NotEq => CmpOp::Eq,
        CmpOp::Lt => CmpOp::GtE,
        CmpOp::GtE => CmpOp::Lt,
        CmpOp::Gt => CmpOp::LtE,
        CmpOp::LtE => CmpOp::Gt,
        other => other,
    }
}

struct Pass<'a> {
    key: &'a str,
    before: HashMap<usize, Bound>,
    budget: usize,
}
impl Pass<'_> {
    fn restrict(&self, mut state: Bound, condition: &Expr, yes: bool) -> State {
        match condition {
            Expr::BoolOp(b) if (b.op == BoolOp::And) == yes => {
                // All conjuncts held, or all disjuncts failed.
                for value in &b.values {
                    state = self.restrict(state, value, yes)?;
                }
            }
            Expr::Compare(c) if c.ops.len() == 1 && ident(&c.left) == Some(self.key) => {
                if let Some(k) = symbols::integer(&c.comparators[0]) {
                    let op = if yes { c.ops[0] } else { invert(c.ops[0]) };
                    return state.constrain(op, k);
                }
            }
            _ => {}
        }
        Some(state)
    }
    fn block(&mut self, mut state: State, stmts: &[Stmt]) -> Option<State> {
        for stmt in stmts {
            self.budget = self.budget.checked_sub(1)?;
            let Some(current) = state else { break };
            let fact = self
                .before
                .entry(stmt.start().to_usize())
                .or_insert(current);
            *fact = fact.merge(current);
            state = match stmt {
                Stmt::Return(_) => None,
                Stmt::Continue(_) | Stmt::Break(_) | Stmt::While(_) => return None,
                Stmt::If(b) => {
                    let yes = self.block(self.restrict(current, &b.test, true), &b.body)?;
                    let no = self.block(self.restrict(current, &b.test, false), &b.orelse)?;
                    join(yes, no)
                }
                Stmt::For(f) => {
                    if !f.orelse.is_empty() || ident(&f.target)? == self.key {
                        return None;
                    }
                    let mut header = current;
                    // Include zero iterations. Each pass unions observations
                    // at the same syntax node. Only a fixed point is usable.
                    loop {
                        let back = self.block(Some(header), &f.body)?;
                        let Some(next) = back else { break };
                        let widened = header.merge(next);
                        if widened == header {
                            break;
                        }
                        header = widened;
                        if i64::from(header.hi) - i64::from(header.lo) > values::LOCAL_LIMIT as i64
                        {
                            return None;
                        }
                    }
                    Some(header)
                }
                Stmt::AugAssign(a) if ident(&a.target) == Some(self.key) => {
                    let amount = symbols::integer(&a.value)?;
                    let delta = match a.op {
                        Operator::Add => amount,
                        Operator::Sub => amount.checked_neg()?,
                        _ => return None,
                    };
                    Some(Bound {
                        lo: current.lo.checked_add(delta)?,
                        hi: current.hi.checked_add(delta)?,
                    })
                }
                _ => {
                    if flow::Effects::of(std::slice::from_ref(stmt)).modifies(self.key) {
                        return None;
                    }
                    state
                }
            };
        }
        Some(state)
    }
}
#[derive(Default)]
pub(super) struct Facts {
    bounds: HashMap<String, HashMap<usize, Bound>>,
    pub statement: usize,
}
impl Facts {
    pub fn of(body: &[Stmt], parameters: &HashSet<String>) -> Self {
        let mut bounds = HashMap::new();
        for (i, stmt) in body.iter().enumerate() {
            let Stmt::Assign(a) = stmt else { continue };
            let [place] = a.targets.as_slice() else {
                continue;
            };
            let Some(key) = ident(place) else { continue };
            if parameters.contains(key) {
                continue;
            }
            let Expr::Call(c) = a.value.as_ref() else {
                continue;
            };
            if ident(&c.func) != Some("int") || !c.keywords.is_empty() || c.args.len() != 1 {
                continue;
            }
            let Some(initial) = symbols::integer(&c.args[0]) else {
                continue;
            };
            let mut pass = Pass {
                key,
                before: HashMap::new(),
                budget: 16384,
            };
            if pass
                .block(
                    Some(Bound {
                        lo: initial,
                        hi: initial,
                    }),
                    &body[i + 1..],
                )
                .is_some()
            {
                bounds.insert(key.into(), pass.before);
            }
        }
        Self {
            bounds,
            statement: 0,
        }
    }
    pub fn lanes(&self, name: &str, offset: usize) -> Option<Range<usize>> {
        let b = self.bounds.get(name)?.get(&self.statement)?;
        let first = usize::try_from(b.lo).ok()?.checked_add(offset)?;
        let end = usize::try_from(b.hi)
            .ok()?
            .checked_add(offset)?
            .checked_add(1)?;
        Some(first..end)
    }
}
