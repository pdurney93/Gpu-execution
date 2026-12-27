// SPDX-License-Identifier: AGPL-3.0-only
//! A sign-selected face update reads both adjacent faces, then scales the
//! outgoing one. Read from the launch snapshot and retain exclusive stores.
use super::*;

fn zero(e: &Expr) -> bool {
    match e {
        Expr::Call(c) if c.args.len() == 1 && c.keywords.is_empty() => {
            matches!(
                qualified(&c.func).as_deref(),
                Some("WP_FLOAT" | "wp.float32" | "wp.float64" | "float")
            ) && zero(&c.args[0])
        }
        Expr::Constant(c) if matches!(c.value, Constant::Float(0.0)) => true,
        _ => crate::expression::zero(e),
    }
}

fn cell(e: &Expr) -> Option<(&str, Vec<(&str, bool)>)> {
    let Expr::Subscript(sub) = e else { return None };
    let axes = items(&sub.slice).iter().map(|x| match x {
        Expr::BinOp(op) if op.op == ast::Operator::Add
            && matches!(op.right.as_ref(), Expr::Constant(c) if matches!(&c.value, Constant::Int(i) if i.to_string()=="1")) =>
            Some((ident(&op.left)?, true)),
        _ => Some((ident(x)?, false)),
    }).collect::<Option<Vec<_>>>()?;
    Some((ident(&sub.value)?, axes))
}

fn pair<'a>(
    body: &'a [Stmt],
    test: &'a ast::StmtIf,
) -> Option<(&'a str, Vec<(&'a str, bool)>, bool)> {
    let Expr::Compare(c) = test.test.as_ref() else {
        return None;
    };
    let positive = match c.ops.as_slice() {
        [ast::CmpOp::Gt] => true,
        [ast::CmpOp::Lt] => false,
        _ => return None,
    };
    if !test.orelse.is_empty() || !zero(&c.comparators[0]) {
        return None;
    }
    let read = ident(&c.left)?;
    let Stmt::Assign(write) = test.body.last()? else {
        return None;
    };
    let [target] = write.targets.as_slice() else {
        return None;
    };
    let dest = cell(target)?;
    let Expr::BinOp(product) = write.value.as_ref() else {
        return None;
    };
    if product.op != ast::Operator::Mult || ident(&product.left) != Some(read) {
        return None;
    }
    let load = body.iter().find_map(|stmt| match stmt {
        Stmt::Assign(a) if matches!(a.targets.as_slice(), [e] if ident(e)==Some(read)) => {
            cell(&a.value)
        }
        _ => None,
    })?;
    if load != dest {
        return None;
    }
    if dest.1.iter().filter(|(_, plus)| *plus).count() != usize::from(positive) {
        return None;
    }
    Some((dest.0, dest.1, positive))
}

// A comparison can skip an atomic min or max that cannot change the
// result. Other readers still require ordinary ownership checks.
fn extreme(test: &ast::StmtIf) -> Option<&str> {
    let Expr::Compare(c) = test.test.as_ref() else {
        return None;
    };
    let operation = match c.ops.as_slice() {
        [ast::CmpOp::Gt] => "wp.atomic_max",
        [ast::CmpOp::Lt] => "wp.atomic_min",
        _ => return None,
    };
    let Expr::Subscript(cell) = &c.comparators[0] else {
        return None;
    };
    let [Stmt::Expr(stmt)] = test.body.as_slice() else {
        return None;
    };
    let Expr::Call(call) = stmt.value.as_ref() else {
        return None;
    };
    let [array, offset, value] = call.args.as_slice() else {
        return None;
    };
    let key = ident(array)?;
    (test.orelse.is_empty()
        && qualified(&call.func).as_deref() == Some(operation)
        && ident(&cell.value) == Some(key)
        && ident(offset)? == ident(&cell.slice)?
        && ident(&c.left)? == ident(value)?)
    .then_some(key)
}

impl Builder {
    pub(super) fn face_updates(&mut self, scope: &Frame<'_>, body: &[Stmt]) {
        let mut pairs = HashMap::new();
        for (i, statement) in body.iter().enumerate() {
            let Stmt::If(test) = statement else { continue };
            if let Some(Value::Array(a)) = extreme(test).and_then(|name| scope.locals.get(name)) {
                if a.rank == 1 && a.width == 1 && matches!(a.ty, "f32" | "f64") {
                    *self.extreme_reads.entry(a.slot).or_default() += 1;
                }
            }
            for guard in std::iter::once(test).chain(test.body.iter().filter_map(|s| match s {
                Stmt::If(nested) => Some(nested),
                _ => None,
            })) {
                let Some((name, axes, positive)) = pair(&body[..i], guard) else {
                    continue;
                };
                let Some(Value::Array(a)) = scope.locals.get(name) else {
                    continue;
                };
                if a.width == 1 && matches!(a.ty, "f32" | "f64") {
                    *pairs
                        .entry((a.slot, axes.into_iter().map(|(v, _)| v).collect::<Vec<_>>()))
                        .or_insert(0u8) |= if positive { 1 } else { 2 };
                }
            }
        }
        self.faces.extend(
            pairs
                .into_iter()
                .filter_map(|((slot, _), flags)| (flags == 3).then_some(slot)),
        );
    }

    pub(super) fn snapshot_faces(&mut self) {
        for (&slot, &expected) in &self.extreme_reads {
            let mut reads = 0;
            let mut folds = 0;
            let safe = self
                .instructions
                .iter()
                .filter(|op| op.left == slot && storage_op(op.code))
                .all(|op| match op.code {
                    Code::LOAD => {
                        reads += 1;
                        true
                    }
                    Code::F_ATOMIC_MIN | Code::F_ATOMIC_MAX => {
                        folds += 1;
                        true
                    }
                    Code::SIZE | Code::BOUNDS => true,
                    _ => false,
                });
            if safe && reads == expected && folds == expected {
                self.snapshots.insert(slot, 0);
            }
        }
        for &slot in &self.faces {
            if self.storage[slot as usize].access != Access::Update {
                continue;
            }
            let ops: Vec<_> = self
                .instructions
                .iter()
                .enumerate()
                .filter(|(_, op)| op.left == slot && matches!(op.code, Code::LOAD | Code::STORE))
                .map(|(i, op)| (i, op.code))
                .collect();
            let [(first, Code::LOAD), (_, Code::LOAD), (_, Code::STORE), (last, Code::STORE)] =
                ops.as_slice()
            else {
                continue;
            };
            if !self.instructions.iter().enumerate().any(|(i, inst)| {
                matches!(inst.code, Code::JUMP | Code::BRANCH_ZERO)
                    && inst.dest as usize <= i
                    && inst.dest as usize <= *last
                    && i >= *first
            }) {
                self.snapshots.insert(slot, 0);
            }
        }
    }
}
