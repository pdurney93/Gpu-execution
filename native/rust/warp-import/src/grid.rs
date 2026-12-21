// SPDX-License-Identifier: AGPL-3.0-only
//! A logical record consists of one to four tightly packed scalars. The
//! launch axes can be permuted. Other axes may be bounded loops or fixed
//! lanes. All accesses to a written array must agree on worker ownership.
use super::*;
use std::collections::BTreeSet;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Axis {
    Worker(usize),
    Next { axis: usize, excluded: usize },
    Shifted(usize),
    Small(usize),
    Remainder(String),
    Quotient(String),
    Fixed(usize),
    Input(String),
    Dimension(String, usize, usize),
}
impl Axis {
    fn extent(&self) -> String {
        match self {
            Self::Remainder(divisor) => format!("__gpu_shape[0].min(v_{divisor} as usize)"),
            Self::Quotient(divisor) => {
                format!("__gpu_shape[0].div_ceil((v_{divisor} as usize).max(1usize))")
            }
            Self::Shifted(start) => format!("__gpu_shape[0]+{start}usize"),
            Self::Small(n) => format!("{n}usize"),
            // The guard excludes exactly one coordinate. Only when
            // it is the last worker does +1 need no additional record.
            Self::Next { axis, excluded } => {
                let stop = excluded + 1;
                format!("(__gpu_shape[{axis}]+usize::from(__gpu_shape[{axis}]!={stop}usize))")
            }
            Self::Worker(i) => format!("__gpu_shape[{i}]"),
            Self::Fixed(n) => format!("{n}usize"),
            Self::Input(id) => format!("v_{id} as usize"),
            Self::Dimension(id, rank, axis) => {
                format!("v_{id}.dimensions({rank},&__gpu_shape)?[{axis}]")
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Grid {
    accesses: BTreeSet<Vec<Axis>>,
}
impl Compiler<'_> {
    pub(super) fn grid_extent(&self, e: &Expr) -> Option<Axis> {
        if let Some(width) = self.constant_index(e) {
            return Some(Axis::Fixed(width));
        }
        if let Some(key) = self.reference(e) {
            if self.depth == 0
                && self.params.contains(&key)
                && self.locals.get(&key) == Some(&"i32")
                && !self.effects.modifies(&key)
            {
                return Some(Axis::Input(key));
            }
        }
        let Expr::Subscript(s) = e else { return None };
        let Expr::Attribute(a) = s.value.as_ref() else {
            return None;
        };
        if a.attr.as_str() != "shape" {
            return None;
        }
        let key = self.reference(&a.value)?;
        let rank = *self.ranks.get(&key)?;
        let axis = self.constant_index(&s.slice)?;
        if axis >= rank || rank == 1 && self.vectors.contains_key(&key) {
            return None;
        }
        Some(Axis::Dimension(key, rank, axis))
    }
    // A one-to-one decomposition of a flat worker survives tuple
    // unpacking only when both names have a single dominating definition.
    // Keep the divisor as a binding identity, not its textual spelling.
    pub(super) fn split_worker(&mut self, target: &Expr, value: &Expr) {
        let (Expr::Tuple(lhs), Expr::Tuple(rhs)) = (target, value) else {
            return;
        };
        let ([first, second], [Expr::BinOp(a), Expr::BinOp(b)]) =
            (lhs.elts.as_slice(), rhs.elts.as_slice())
        else {
            return;
        };
        let (Some(first), Some(second)) = (ident(first), ident(second)) else {
            return;
        };
        let [tid] = self.indices.as_slice() else {
            return;
        };
        if self.depth != 0
            || self.expanded
            || !self.effects.unpacked_once(first)
            || !self.effects.unpacked_once(second)
            || self.locals.contains_key(first)
            || self.locals.contains_key(second)
            || ident(&a.left) != Some(tid.as_str())
            || ident(&b.left) != Some(tid.as_str())
        {
            return;
        }
        let (col, layer) = match (a.op, b.op) {
            (ast::Operator::Mod, ast::Operator::FloorDiv) => (first, second),
            (ast::Operator::FloorDiv, ast::Operator::Mod) => (second, first),
            _ => return,
        };
        let Some(width) = self.reference(&a.right) else {
            return;
        };
        if self.reference(&b.right).as_ref() != Some(&width)
            || !self.params.contains(&width)
            || self.locals.get(&width) != Some(&"i32")
            || self.effects.modifies(&width)
        {
            return;
        }
        self.positive.insert(width.clone());
        self.grid_ranges
            .insert(col.into(), Axis::Remainder(width.clone()));
        self.grid_ranges.insert(layer.into(), Axis::Quotient(width));
    }
    pub(super) fn uses_record_coordinates(&self, axes: &[Expr]) -> bool {
        for e in axes {
            if let Some(name) = ident(e) {
                if self.sweeps.coordinate(name).is_some()
                    || matches!(
                        self.grid_ranges.get(name),
                        Some(Axis::Remainder(_) | Axis::Quotient(_))
                    )
                {
                    return true;
                }
            }
        }
        false
    }
    // Only accept a dominating kernel-level "if i == K: return".
    // Distinct launch sizes are checked at binding time. This fact
    // cannot justify writing a neighbour or aliasing an output.
    pub(super) fn note_excluded_index(&mut self, test: &Expr) {
        let Expr::Compare(c) = test else { return };
        let ([ast::CmpOp::Eq], [rhs]) = (c.ops.as_slice(), c.comparators.as_slice()) else {
            return;
        };
        let Some(name) = ident(&c.left) else { return };
        let Some(axis) = self.indices.iter().position(|s| s == name) else {
            return;
        };
        let excluded = match rhs {
            Expr::BinOp(op) if op.op == ast::Operator::Sub => {
                let Some(end) = self.constant_index(&op.left) else {
                    return;
                };
                let Some(delta) = self.constant_index(&op.right) else {
                    return;
                };
                end.checked_sub(delta)
            }
            _ => self.constant_index(rhs),
        };
        if let Some(k) = excluded {
            self.excluded_indices.insert(axis, k);
        }
    }

    fn neighbour_axis(&self, e: &Expr) -> Option<Axis> {
        if self.depth != 0 || self.expanded {
            return None;
        }
        let Expr::BinOp(op) = e else { return None };
        if op.op != ast::Operator::Add || self.constant_index(&op.right)? != 1 {
            return None;
        }
        let name = ident(&op.left)?;
        let axis = self.indices.iter().position(|s| s == name)?;
        let excluded = *self.excluded_indices.get(&axis)?;
        Some(Axis::Next { axis, excluded })
    }

    fn grid_axis(&self, e: &Expr) -> Option<Axis> {
        if let Some(key) = ident(e) {
            for (axis, name) in self.indices.iter().enumerate() {
                if name == key {
                    return Some(Axis::Worker(axis));
                }
            }
            if let Some(axis) = self.sweeps.coordinate(key) {
                return Some(axis);
            }
            if let Some(width) = self.fixed.get(key) {
                return Some(Axis::Fixed(*width));
            }
            if let Some(extent) = self.grid_ranges.get(key) {
                return Some(extent.clone());
            }
        }
        if self.indices.len() == 1 && is_tid(e) {
            return Some(Axis::Worker(0));
        }
        if let Some(bound) = self.summary_column(e) {
            return Some(bound);
        }
        Some(Axis::Fixed(self.constant_index(e)?.checked_add(1)?))
    }
    pub(super) fn grid_offset(&mut self, name: &str, slice: &Expr, write: bool) -> Result<String> {
        let axes = items(slice);
        if axes.len() != self.ranks[name] {
            return Err("record index rank mismatch".into());
        }
        let mut offset = String::new();
        let mut access = Vec::new();
        for (axis, e) in axes.iter().enumerate() {
            let bound = self
                .grid_axis(e)
                .or_else(|| self.neighbour_axis(e))
                .ok_or("expected a launch axis or bounded record coordinate")?;
            let (value, t) = self.expr(e)?;
            if t != "i32" {
                return Err("expected integer record coordinate".into());
            }
            access.push(bound);
            if axis == 0 {
                offset = value;
            } else {
                self.axes.insert((name.into(), axis));
                offset = format!("(({offset})*size_{name}_{axis}+({value}))");
            }
        }
        self.grids
            .entry(name.into())
            .or_default()
            .accesses
            .insert(access);
        self.indexed.insert(name.into());
        if write {
            self.writes.insert(name.into());
        }
        Ok(offset)
    }
    pub(super) fn record_policy(&self, name: &str) -> Result<String> {
        let rank = self.ranks[name];
        let width = self.vectors.get(name).copied().unwrap_or(1);
        let mut checks = String::new();
        let mut owner = None;
        let Some(grid) = self.grids.get(name) else {
            let dims = vec!["0usize"; rank].join(",");
            return Ok(format!("#[record_grid({width},{dims})] "));
        };
        for access in &grid.accesses {
            let mut extents = Vec::new();
            let mut positions = vec![None; self.indices.len()];
            let mut remainder = None;
            let mut quotient = None;
            for (axis, bound) in access.iter().enumerate() {
                if let Axis::Worker(id) = bound {
                    if positions[*id].replace(axis).is_some() {
                        return Err("repeated record launch axis".into());
                    }
                }
                match bound {
                    Axis::Next { .. } if self.writes.contains(name) => {
                        return Err("neighbour reads require immutable grid storage".into());
                    }
                    Axis::Small(_) => {
                        checks.push_str(&format!("#[worker_limit({})] ", finite::DOMAIN))
                    }
                    Axis::Remainder(_) if remainder.is_some() => {
                        return Err("repeated remainder axis".into())
                    }
                    Axis::Quotient(_) if quotient.is_some() => {
                        return Err("repeated quotient axis".into())
                    }
                    Axis::Remainder(id) => remainder = Some((axis, id)),
                    Axis::Quotient(id) => quotient = Some((axis, id)),
                    _ => {}
                }
                extents.push(bound.extent());
            }
            if self.writes.contains(name) {
                let split = match (remainder, quotient) {
                    (Some((col, a)), Some((layer, b))) if a == b && positions == [None] => {
                        Some((col, layer, a))
                    }
                    (None, None) if !positions.contains(&None) => None,
                    _ => {
                        return Err(
                            "a split worker must own both quotient and remainder axes".into()
                        )
                    }
                };
                let current = (positions, split);
                if matches!(&owner,Some(previous) if *previous!=current) {
                    return Err(
                        "writable records require a common owner on every launch axis".into(),
                    );
                }
                owner = Some(current);
            }
            let policy = if width == 1 && !self.writes.contains(name) {
                "record_input"
            } else {
                "record_grid"
            };
            checks.push_str(&format!("#[{policy}({width},{})] ", extents.join(",")));
        }
        Ok(checks)
    }
}
