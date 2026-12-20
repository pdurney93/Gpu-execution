// SPDX-License-Identifier: AGPL-3.0-only
//! A logical record consists of one to four tightly packed scalars. The
//! launch axes can be permuted. Other axes may be bounded loops or fixed
//! lanes. All accesses to a written array must agree on worker ownership.
use super::*;
use std::collections::BTreeSet;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Axis {
    Worker(usize),
    Fixed(usize),
    Input(String),
    Dimension(String, usize, usize),
}
impl Axis {
    fn extent(&self) -> String {
        match self {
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
    fn grid_axis(&self, e: &Expr) -> Option<Axis> {
        if let Some(key) = ident(e) {
            for (axis, name) in self.indices.iter().enumerate() {
                if name == key {
                    return Some(Axis::Worker(axis));
                }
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
        let width = self.vectors[name];
        let mut checks = String::new();
        let mut owner = None;
        let Some(grid) = self.grids.get(name) else {
            let dims = vec!["0usize"; rank].join(",");
            return Ok(format!("#[record_grid({width},{dims})] "));
        };
        for access in &grid.accesses {
            let mut extents = Vec::new();
            let mut positions = vec![None; self.indices.len()];
            for (axis, bound) in access.iter().enumerate() {
                if let Axis::Worker(id) = bound {
                    if positions[*id].replace(axis).is_some() {
                        return Err("repeated record launch axis".into());
                    }
                }
                extents.push(bound.extent());
            }
            if self.writes.contains(name) {
                if positions.contains(&None)
                    || matches!(&owner,Some(previous) if *previous!=positions)
                {
                    return Err(
                        "writable records require a common owner on every launch axis".into(),
                    );
                }
                owner = Some(positions);
            }
            checks.push_str(&format!("#[record_grid({width},{})] ", extents.join(",")));
        }
        Ok(checks)
    }
}
