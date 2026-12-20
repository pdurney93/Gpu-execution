// SPDX-License-Identifier: AGPL-3.0-only
//! A range with an injective ownership proof. Group b owns
//! [b * span, min((b + 1) * span, n)). Within a group each lane
//! visits one residue modulo lanes. The launcher checks extent arithmetic.
use super::*;
use ast::Operator::{Add, Div, FloorDiv, Mod, Mult};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Region {
    start: usize,
    iterator: String,
    length: String,
    span: String,
    lanes: Option<String>,
}
pub(super) struct Access {
    region: Region,
    optional: bool,
}
fn operands(e: &Expr, op: ast::Operator) -> Option<(&Expr, &Expr)> {
    let Expr::BinOp(node) = e else { return None };
    if node.op != op {
        return None;
    }
    Some((&node.left, &node.right))
}
fn definition<'a>(body: &'a [Stmt], id: &str) -> Option<&'a Expr> {
    for stmt in body {
        if let Stmt::Assign(a) = stmt {
            if a.targets.len() == 1 && ident(&a.targets[0]) == Some(id) {
                return Some(&a.value);
            }
        }
    }
    None
}
impl Compiler<'_> {
    fn region(&self, prior: &[Stmt], f: &ast::StmtFor) -> Option<Region> {
        let [thread] = self.indices.as_slice() else {
            return None;
        };
        let iterator = ident(&f.target)?;
        if flow::Effects::of(&f.body).modifies(iterator) {
            return None;
        }
        let Expr::Call(range) = f.iter.as_ref() else {
            return None;
        };
        let (start, end, lanes) = match range.args.as_slice() {
            [start, end] => (ident(start)?, end, None),
            [first, end, width] => {
                let lanes = ident(width)?;
                let (start, offset) = operands(first, Add)?;
                let (tid, divisor) = operands(offset, Mod)?;
                if ident(tid) != Some(thread)
                    || ident(divisor) != Some(lanes)
                    || !self.params.contains(lanes)
                    || self.locals.get(lanes) != Some(&"i32")
                {
                    return None;
                }
                (ident(start)?, end, Some(lanes.to_owned()))
            }
            _ => return None,
        };
        if !self.effects.stable(start) {
            return None;
        }
        let (block, span) = operands(definition(prior, start)?, Mult)?;
        let span = ident(span)?;
        if !self.params.contains(span) || self.locals.get(span) != Some(&"i32") {
            return None;
        }
        let group = ident(block)?;
        if let Some(width) = &lanes {
            let Expr::BinOp(div) = definition(prior, group)? else {
                return None;
            };
            if !self.effects.stable(group)
                || !matches!(div.op, FloorDiv | Div)
                || ident(&div.left) != Some(thread)
                || ident(&div.right) != Some(width)
            {
                return None;
            }
        } else if group != thread {
            return None;
        }
        let Expr::Call(limit) = end else { return None };
        let [stop, bound] = limit.args.as_slice() else {
            return None;
        };
        let (base, step) = operands(stop, Add)?;
        if warp(&limit.func) != Some("min")
            || !limit.keywords.is_empty()
            || ident(base) != Some(start)
            || ident(step) != Some(span)
        {
            return None;
        }
        let length = spans::dim(bound)?;
        if self.ranks.get(length) != Some(&1) || self.vectors.contains_key(length) {
            return None;
        }
        Some(Region {
            start: f.start().to_usize(),
            iterator: iterator.into(),
            length: length.into(),
            span: span.into(),
            lanes,
        })
    }
    pub(super) fn plan_partitions(&mut self, body: &[Stmt]) {
        if self.ordered || self.expanded || self.checked_single {
            return;
        }
        for (i, stmt) in body.iter().enumerate() {
            if let Stmt::For(f) = stmt {
                if let Some(region) = self.region(&body[..i], f) {
                    self.regions.insert(region.start, region);
                }
            }
        }
    }
    pub(super) fn forward_partition(
        &self,
        inner: &mut Compiler<'_>,
        key: &str,
        actual: &Expr,
    ) -> Result<()> {
        let Some(region) = &self.active_region else {
            return Ok(());
        };
        if ident(actual) != Some(&region.iterator) || region.lanes != self.tile_width {
            return Ok(());
        }
        if let Some(known) = &inner.active_region {
            if known.iterator != key {
                return Err("duplicate aliases of a partition iterator".into());
            }
        }
        let mut nested = region.clone();
        nested.iterator = key.into();
        inner.active_region = Some(nested);
        inner.tile_width = self.tile_width.clone();
        Ok(())
    }
    pub(super) fn partition_access(
        &mut self,
        name: &str,
        slice: &Expr,
        write: bool,
    ) -> Result<Option<String>> {
        let Some(region) = &self.active_region else {
            return Ok(None);
        };
        if ident(slice) != Some(&region.iterator) {
            return Ok(None);
        }
        if region.lanes != self.tile_width {
            return Ok(None);
        }
        let optional = !write && self.guarded.contains(name);
        let record = self.partitions.entry(name.to_owned()).or_insert(Access {
            region: region.clone(),
            optional,
        });
        if record.region.start != region.start {
            return Err("incompatible loop partitions for one array".into());
        }
        record.optional &= optional;
        self.indexed.insert(name.into());
        if write {
            self.writes.insert(name.into());
        }
        Ok(Some(format!("v_{name}[v_{} as usize]", region.iterator)))
    }
    pub(super) fn has_partition_span(&self, span: &str) -> bool {
        for access in self.partitions.values() {
            if access.region.span == span && access.region.lanes.is_none() {
                return true;
            }
        }
        false
    }
    pub(super) fn partition_attribute(&self, name: &str) -> Result<String> {
        let access = &self.partitions[name];
        if self.direct.contains(name)
            || self.packed.contains_key(name)
            || self.spans.contains_key(name)
            || self.segmented.contains_key(name)
            || self.tile_outputs.contains(name)
            || self.reductions.contains_key(name)
            || self.writes.contains(name)
                && (self.slots.contains_key(name) || self.neighbours.contains(name) || self.single)
        {
            return Err("cannot mix a partitioned write with another mapping".into());
        }
        let lanes = match &access.region.lanes {
            Some(k) => format!("v_{k}"),
            None => "1i32".into(),
        };
        Ok(format!(
            "#[partition(v_{},v_{},{lanes},{})] ",
            access.region.length, access.region.span, access.optional
        ))
    }
}
