// SPDX-License-Identifier: AGPL-3.0-only
//! One invocation owns a strided column. A forward and a backward
//! substitution may share that column, but never another worker's row.
use super::*;
use ast::Operator;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Shape {
    stride: String,
    height: String,
}
pub(super) struct Sweep {
    shape: Shape,
    induction: String,
    row: String,
    backward: bool,
    pub previous: bool,
}
#[derive(Default)]
pub(super) struct Lines {
    pub active: Option<Sweep>,
    accessed: HashMap<String, (Shape, usize)>,
}
impl Lines {
    pub fn current(&self, key: &str) -> bool {
        matches!(&self.active, Some(plan) if plan.row==key)
    }
    pub fn assume(&mut self, test: &Expr) -> bool {
        let Some(plan) = &mut self.active else {
            return false;
        };
        let prior = plan.previous;
        if let Expr::Compare(c) = test {
            if c.ops.as_slice() == [ast::CmpOp::Gt]
                && expression::zero(&c.comparators[0])
                && ident(&c.left) == Some(&plan.induction)
                && !plan.backward
            {
                plan.previous = true;
            }
        }
        prior
    }
    pub fn restore(&mut self, previous: bool) {
        if let Some(plan) = &mut self.active {
            plan.previous = previous;
        }
    }
}
fn binary(e: &Expr, op: Operator) -> Option<(&Expr, &Expr)> {
    let Expr::BinOp(b) = e else { return None };
    (b.op == op).then_some((b.left.as_ref(), b.right.as_ref()))
}
impl Compiler<'_> {
    pub(super) fn sweep(&self, index: &str, bounds: &[Expr], body: &[Stmt]) -> Option<Sweep> {
        let [column] = self.indices.as_slice() else {
            return None;
        };
        if self.depth != 0
            || self.loop_depth != 0
            || self.expanded
            || self.checked_single
            || !self.effects.stable(column)
        {
            return None;
        }
        let (height, backward) = match bounds {
            [end] => (self.reference(end)?, false),
            [start, end] if self.constant_index(start) == Some(1) => (self.reference(end)?, true),
            _ => return None,
        };
        let Stmt::Assign(start) = body.first()? else {
            return None;
        };
        let [target] = start.targets.as_slice() else {
            return None;
        };
        let row = ident(target)?;
        let effects = flow::Effects::of(body);
        if !effects.stable(row)
            || effects.modifies(index)
            || self.locals.contains_key(row)
            || self.params.contains(row)
        {
            return None;
        }
        let (multiple, thread) = binary(&start.value, Operator::Add)?;
        let (level, step) = binary(multiple, Operator::Mult)?;
        let stride = self.reference(step)?;
        if ident(thread) != Some(column) {
            return None;
        }
        for parameter in [&height, &stride] {
            if self.locals.get(parameter) != Some(&"i32")
                || !self.params.contains(parameter)
                || self.effects.modifies(parameter)
            {
                return None;
            }
        }
        if backward {
            let (last, k) = binary(level, Operator::Sub)?;
            let (end, one) = binary(last, Operator::Sub)?;
            if ident(k) != Some(index)
                || self.reference(end).as_ref() != Some(&height)
                || self.constant_index(one) != Some(1)
            {
                return None;
            }
        } else if ident(level) != Some(index) {
            return None;
        }
        Some(Sweep {
            shape: Shape { stride, height },
            row: row.into(),
            induction: index.into(),
            backward,
            previous: false,
        })
    }
    pub(super) fn line_access(&mut self, name: &str, e: &Expr, write: bool) -> Result<bool> {
        let Some(plan) = &self.sweeps.active else {
            return Ok(false);
        };
        let [row, rest @ ..] = items(e) else {
            return Ok(false);
        };
        if ident(row) != Some(&plan.row) {
            let Expr::BinOp(adj) = row else {
                return Ok(false);
            };
            if ident(&adj.left) != Some(&plan.row)
                || self.reference(&adj.right).as_ref() != Some(&plan.shape.stride)
            {
                return Ok(false);
            }
            if write
                || !matches!(
                    (adj.op, plan.backward, plan.previous),
                    (Operator::Add, true, _) | (Operator::Sub, false, true)
                )
            {
                return Err("adjacent level access requires a proven interior row".into());
            }
        }
        let required = match rest {
            [] if self.ranks[name] == 1 => self.vectors.get(name).copied().unwrap_or(1),
            [column] if !write && self.ranks[name] == 2 => {
                if let Some(k) = self.constant_index(column) {
                    k.checked_add(1).ok_or("invalid sweep width")?
                } else {
                    *self
                        .fixed
                        .get(ident(column).ok_or("expected bounded column")?)
                        .ok_or("unbounded sweep column")?
                }
            }
            _ => return Err("invalid strided line access".into()),
        };
        let (previous, width) = self
            .sweeps
            .accessed
            .entry(name.into())
            .or_insert((plan.shape.clone(), required));
        if previous != &plan.shape {
            return Err("incompatible line shapes".into());
        }
        *width = (*width).max(required);
        self.indexed.insert(name.into());
        if write {
            self.writes.insert(name.into());
        }
        Ok(true)
    }
    pub(super) fn line_check(&self, name: &str) -> Result<String> {
        let Some((shape, width)) = self.sweeps.accessed.get(name) else {
            return Ok(String::new());
        };
        if self.packed.contains_key(name)
            || self.direct.contains(name)
            || self.tables.contains_key(name)
            || self.segmented.contains_key(name)
            || self.partitions.contains_key(name)
            || self.slots.contains_key(name)
            || self.neighbours.contains(name)
            || self.band_accesses.contains_key(name)
            || self.reductions.contains_key(name)
            || self.tile_width.is_some()
            || self.single
            || self.ordered
        {
            return Err("cannot mix line ownership and other access patterns".into());
        }
        let rank = self.ranks[name];
        let policy = if self.vectors.contains_key(name) {
            format!("#[vectors({width})] ")
        } else if self.writes.contains(name) {
            "#[covers(1)] ".to_owned()
        } else {
            format!("#[independent({rank})] ")
        };
        Ok(format!(
            "#[sweep(v_{},v_{},{width},{rank})] {policy}",
            shape.stride, shape.height
        ))
    }
}
