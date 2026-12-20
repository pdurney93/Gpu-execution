// SPDX-License-Identifier: AGPL-3.0-only
//! Definite assignment across sibling conditionals. A second branch can
//! reuse facts from an earlier test on the same unchanged local scalars.
//! Keep facts in the current statement sequence only.
use super::*;
type Pair = (String, String);

#[derive(Default)]
pub(super) struct Facts<T = Ty>(HashMap<Pair, HashMap<String, T>>);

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
impl<T> Facts<T> {
    fn established(&self, test: &Expr) -> Option<&HashMap<String, T>> {
        let predicate = match test {
            Expr::BoolOp(and) if and.op == ast::BoolOp::And => and.values.first()?,
            other => other,
        };
        self.0.get(&unequal(predicate)?)
    }
    pub fn invalidate(&mut self, stmt: &Stmt) {
        if self.0.is_empty() {
            return;
        }
        let effects = flow::Effects::of(std::slice::from_ref(stmt));
        let mut removed = Vec::new();
        for key in self.0.keys() {
            if effects.modifies(&key.0) || effects.modifies(&key.1) {
                removed.push(key.clone());
            }
        }
        for key in removed {
            self.0.remove(&key);
        }
    }
}
impl Facts<()> {
    pub fn restore_names(&self, test: &Expr, defined: &mut HashSet<String>) {
        if let Some(fields) = self.established(test) {
            defined.extend(fields.keys().cloned());
        }
    }
    pub fn remember_names(
        &mut self,
        test: &Expr,
        before: &HashSet<String>,
        defined: &HashSet<String>,
    ) {
        if let Some(key) = unequal(test) {
            let entry = self.0.entry(key).or_default();
            for k in defined.difference(before) {
                entry.insert(k.clone(), ());
            }
        }
    }
}
impl Facts {
    pub fn restore(&self, test: &Expr, locals: &mut HashMap<String, Ty>) {
        if let Some(fields) = self.established(test) {
            for (k, ty) in fields {
                locals.insert(k.clone(), *ty);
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

// A compensated sum needs a rounded intermediate. An unconstrained
// backend may reassociate (new_sum - old_sum) - increment to zero.
// Recognise the data flow, independent of local names and vector width.
pub(super) fn compensated<'a>(
    assignment: &'a ast::StmtAssign,
    next: Option<&Stmt>,
) -> Option<&'a str> {
    let name = ident(assignment.targets.first()?)?;
    let Expr::BinOp(add) = assignment.value.as_ref() else {
        return None;
    };
    let Stmt::Assign(next) = next? else {
        return None;
    };
    let Expr::BinOp(sub) = next.value.as_ref() else {
        return None;
    };
    let Expr::BinOp(first) = sub.left.as_ref() else {
        return None;
    };
    if add.op != ast::Operator::Add
        || first.op != ast::Operator::Sub
        || sub.op != ast::Operator::Sub
        || ident(&first.left) != Some(name)
    {
        return None;
    }
    let a = ident(&add.left)?;
    let b = ident(&add.right)?;
    let x = ident(&first.right)?;
    let y = ident(&sub.right)?;
    if (a == x && b == y) || (a == y && b == x) {
        Some(name)
    } else {
        None
    }
}

impl Compiler<'_> {
    pub(super) fn observe_sum(&self, local: &str, code: &mut String) {
        // Canonicalise NaNs at this rounding point. The classification
        // consumes the actual rounded sum before compensation is applied.
        // Finite numbers, signed zero and infinities remain unchanged.
        let lanes = self.products.get(local).copied().unwrap_or(1);
        for i in 0..lanes {
            let key = if lanes == 1 {
                local.to_owned()
            } else {
                values::lane_name(local, i)
            };
            if let Some(t @ ("f32" | "f64")) = self.locals.get(&key).copied() {
                code.push_str(&format!("if v_{key}.is_nan(){{v_{key}={t}::NAN;}}\n"));
            }
        }
    }
}

// The leading length of a vector or table can prove that rows exist.
// Keep this proof lexical, including across helper calls.
impl Compiler<'_> {
    pub(super) fn assume_length(&mut self, test: &Expr) {
        if let Some(grid::Axis::Dimension(id, 1 | 2, 0)) = self.grid_extent(test) {
            let bound = self.guarded_lengths.entry(id).or_default();
            *bound = (*bound).max(1);
            return;
        }
        if let Expr::BoolOp(and) = test {
            if and.op == ast::BoolOp::And {
                for expr in &and.values {
                    self.assume_length(expr);
                }
            }
            return;
        }
        let Expr::Compare(c) = test else {
            return;
        };
        let Expr::Subscript(shape) = &*c.left else {
            return;
        };
        let Expr::Attribute(a) = &*shape.value else {
            return;
        };
        if a.attr.as_str() != "shape" || self.constant_index(&shape.slice) != Some(0) {
            return;
        }
        let Some(name) = self.reference(&a.value) else {
            return;
        };
        if !matches!(self.ranks.get(&name), Some(1 | 2)) {
            return;
        }
        let Some(n) = self.constant_index(&c.comparators[0]) else {
            return;
        };
        let length = match c.ops.as_slice() {
            [ast::CmpOp::Eq | ast::CmpOp::GtE] => n,
            [ast::CmpOp::Gt] => n + 1,
            [ast::CmpOp::NotEq] if n == 0 => 1,
            _ => return,
        };
        let bound = self.guarded_lengths.entry(name).or_default();
        *bound = (*bound).max(length);
    }
    pub(super) fn require_slot(&mut self, name: &str, slot: usize) {
        if slot >= self.guarded_lengths.get(name).copied().unwrap_or_default() {
            let min = self.required_lengths.entry(name.into()).or_default();
            *min = (*min).max(slot + 1);
        }
    }
}
