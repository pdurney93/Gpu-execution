// SPDX-License-Identifier: AGPL-3.0-only
//! Definite assignment across sibling conditionals. A second branch can
//! reuse facts from an earlier test on the same unchanged local scalars.
//! Keep facts in the current statement sequence only.
use super::*;
type Pair = (String, String);

#[derive(Default)]
pub(super) struct Facts(HashMap<Pair, HashMap<String, Ty>>);

fn unequal(test: &Expr) -> Option<Pair> {
    let Expr::Compare(compare) = test else {
        return None;
    };
    if compare.ops.as_slice() != [ast::CmpOp::NotEq] {
        return None;
    }
    Some((
        ident(&compare.left)?.into(),
        ident(compare.comparators.first()?)?.into(),
    ))
}
fn changed(pair: &Pair, stmt: &Stmt) -> bool {
    match stmt {
        Stmt::If(branch) => {
            for inner in branch.body.iter().chain(&branch.orelse) {
                if changed(pair, inner) {
                    return true;
                }
            }
            false
        }
        Stmt::Assign(a) => {
            for target in &a.targets {
                if assigned(pair, target) {
                    return true;
                }
            }
            false
        }
        Stmt::AugAssign(a) => assigned(pair, &a.target),
        Stmt::For(_) | Stmt::While(_) => true,
        _ => false,
    }
}
fn assigned(pair: &Pair, target: &Expr) -> bool {
    for e in items(target) {
        if let Some(name) = ident(e) {
            if name == pair.0 || name == pair.1 {
                return true;
            }
        }
    }
    false
}
impl Facts {
    pub fn restore(&self, test: &Expr, locals: &mut HashMap<String, Ty>) {
        let predicate = match test {
            Expr::BoolOp(and) if and.op == ast::BoolOp::And => &and.values[0],
            other => other,
        };
        if let Some(key) = unequal(predicate) {
            if let Some(fields) = self.0.get(&key) {
                for (k, ty) in fields {
                    locals.insert(k.clone(), *ty);
                }
            }
        }
    }
    pub fn remember(
        &mut self,
        test: &Expr,
        before: &HashMap<String, Ty>,
        defined: &HashMap<String, Ty>,
    ) {
        if let Some(key) = unequal(test) {
            let entry = self.0.entry(key).or_default();
            for (k, t) in defined {
                if !before.contains_key(k) {
                    entry.insert(k.clone(), *t);
                }
            }
        }
    }
    pub fn invalidate(&mut self, stmt: &Stmt) {
        let mut removed = Vec::new();
        for key in self.0.keys() {
            if changed(key, stmt) {
                removed.push(key.clone());
            }
        }
        for key in removed {
            self.0.remove(&key);
        }
    }
}

pub(super) type Slot = (String, usize);

// A floating point sentinel guard 'status[k] >= 0' cannot change truth
// during a dispatch when every contribution is a finite nonnegative
// addition under that same guard. A negative (or NaN) initial value
// disables all additions. Other reads and any unproven contribution
// still prohibit using the reduction target as an input.
impl Compiler<'_> {
    pub(super) fn nonnegative_guard(&self, test: &Expr) -> Option<(usize, Slot)> {
        if let Expr::BoolOp(and) = test {
            if and.op == ast::BoolOp::And {
                for term in &and.values {
                    if let Some(found) = self.nonnegative_guard(term) {
                        return Some(found);
                    }
                }
            }
            return None;
        }
        let Expr::Compare(c) = test else {
            return None;
        };
        if c.ops.as_slice() != [ast::CmpOp::GtE] {
            return None;
        }
        let Expr::Subscript(read) = c.left.as_ref() else {
            return None;
        };
        let name = self.reference(&read.value)?;
        let ty = self.arrays.get(&name)?;
        let rhs = &c.comparators[0];
        if !matches!(*ty, "f32" | "f64") || literal(rhs) != Some(0.0) {
            return None;
        }
        Some((
            read.start().to_usize(),
            (name, self.constant_index(&read.slice)?),
        ))
    }
    pub(super) fn stable_addition(&self, slot: &Slot, call: &ast::ExprCall, value: &Expr) -> bool {
        if !self.nonnegative.contains(slot) || warp(&call.func) != Some("atomic_add") {
            return false;
        }
        matches!(literal(value),Some(x) if x.is_finite() && x>=0.0)
    }
}
fn literal(expr: &Expr) -> Option<f64> {
    if let Expr::Call(c) = expr {
        if matches!(warp(&c.func), Some("float64" | "float32"))
            && c.args.len() == 1
            && c.keywords.is_empty()
        {
            return symbols::decimal(&c.args[0]);
        }
    }
    None
}
