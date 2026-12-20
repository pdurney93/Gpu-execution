// SPDX-License-Identifier: AGPL-3.0-only
//! Prove ownership of row-wise loops over disjoint column bands.
//! Reads via a link table can overlap other rows, never a written band.
use super::*;
use ast::Operator;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct Scope {
    halves: HashMap<String, String>,
    pub active: Option<Loop>,
    pub nonnegative: HashSet<String>,
}
pub(super) struct Loop {
    array: String,
    index: String,
    width: Option<String>,
    links: HashMap<String, String>,
}
#[derive(Default)]
pub(super) struct Access {
    reference: Option<String>,
    upper: bool,
    direct: bool,
    indirect_reads: u8,
    writes: u8,
    rows: BTreeSet<String>,
    links: BTreeMap<String, bool>,
}

impl Scope {
    pub fn scatter_column(&self, column: &Expr) -> Option<String> {
        let band = self.active.as_ref()?;
        if ident(column) == Some(&band.index) {
            Some(band.array.clone())
        } else {
            None
        }
    }
    pub fn assume(&mut self, test: &Expr) {
        match test {
            Expr::BoolOp(b) if b.op == ast::BoolOp::And => {
                for item in &b.values {
                    self.assume(item);
                }
            }
            Expr::Compare(c)
                if c.ops.as_slice() == [ast::CmpOp::GtE] && expression::zero(&c.comparators[0]) =>
            {
                if let Some(name) = ident(&c.left) {
                    self.nonnegative.insert(name.into());
                }
            }
            _ => {}
        }
    }
}

impl Compiler<'_> {
    fn half(&self, e: &Expr) -> Option<String> {
        let Expr::BinOp(div) = e else { return None };
        if !matches!(div.op, Operator::FloorDiv | Operator::Div)
            || symbols::integer(&div.right) != Some(2)
        {
            return None;
        }
        let Expr::Subscript(shape) = &*div.left else {
            return None;
        };
        let Expr::Attribute(attr) = &*shape.value else {
            return None;
        };
        let name = self.reference(&attr.value)?;
        if attr.attr.as_str() != "shape"
            || symbols::integer(&shape.slice) != Some(1)
            || self.ranks.get(&name) != Some(&2)
        {
            return None;
        }
        Some(name)
    }
    pub fn track_half(&mut self, key: &str, value: &Expr) {
        if let Some(name) = self.half(value) {
            self.bands.halves.insert(key.into(), name);
        }
    }
    pub fn band_loop(&self, index: &str, upper: &Expr, body: &[Stmt]) -> Option<Loop> {
        if self.indices.len() != 1 || self.checked_single || self.depth != 0 || self.expanded {
            return None;
        }
        let (array, width) = match ident(upper) {
            Some(k) => (self.bands.halves.get(k)?.clone(), Some(k.to_owned())),
            None => (self.half(upper)?, None),
        };
        let effects = flow::Effects::of(body);
        if effects.modifies(index) {
            return None;
        }
        let mut links = HashMap::new();
        for stmt in body {
            let Stmt::Assign(a) = stmt else { continue };
            let ([Expr::Name(id)], Expr::Subscript(read)) =
                (a.targets.as_slice(), a.value.as_ref())
            else {
                continue;
            };
            let name = id.id.as_str();
            if self.locals.contains_key(name) || !effects.stable(name) {
                continue;
            }
            let key = self.reference(&read.value)?;
            if self.ranks.get(&key) == Some(&2) && self.arrays.get(&key) == Some(&"i32") {
                links.insert(name.into(), key);
            }
        }
        Some(Loop {
            array,
            index: index.into(),
            width,
            links,
        })
    }

    pub fn band_access(
        &mut self,
        name: &str,
        coords: &[Expr],
        write: bool,
    ) -> Result<Option<String>> {
        let Some(plan) = &self.bands.active else {
            return Ok(None);
        };
        let Some(row) = coords.first().and_then(ident) else {
            return Ok(None);
        };
        let linked = plan.links.get(row).cloned();
        let mut upper = false;
        if let [_, col] = coords {
            match col {
                Expr::BinOp(add)
                    if add.op == Operator::Add
                        && ident(&add.left) == Some(&plan.index)
                        && plan.width.is_some()
                        && ident(&add.right) == plan.width.as_deref() =>
                {
                    upper = true
                }
                _ if ident(col) == Some(&plan.index) => {}
                _ => return Ok(None),
            }
        } else if coords.len() != 1 || linked.is_none() || write {
            return Ok(None);
        }
        let direct = row == self.indices[0];
        let map = self.row_source(&coords[0]);
        if write && !direct {
            return Ok(None);
        }
        if !direct && linked.is_none() && map.is_none() {
            return Ok(None);
        }
        let reference = plan.array.clone();
        let (r, t) = self.expr(&coords[0])?;
        if t != "i32" {
            return Err("expected an integer row".into());
        }
        let offset = if coords.len() == 2 {
            let (c, ct) = self.expr(&coords[1])?;
            if ct != "i32" {
                return Err("expected an integer table column".into());
            }
            self.axes.insert((name.into(), 1));
            format!("({r}*size_{name}_1+({c}))")
        } else {
            r
        };
        let access = self.band_accesses.entry(name.into()).or_default();
        if coords.len() == 2 {
            if let Some(prev) = access.reference.replace(reference) {
                if Some(&prev) != access.reference.as_ref() {
                    return Err("mismatched table extents".into());
                }
            }
        }
        access.upper |= upper;
        access.direct |= direct;
        if let Some(key) = linked {
            let allowed = self.bands.nonnegative.contains(row);
            let signed = access.links.entry(key).or_insert(true);
            *signed &= allowed;
        }
        if let Some(rows) = map {
            access.rows.insert(rows);
        }
        let bit = if upper { 2 } else { 1 };
        if write {
            access.writes |= bit;
            self.writes.insert(name.into());
        } else if !direct {
            access.indirect_reads |= bit;
        }
        self.indexed.insert(name.into());
        Ok(Some(format!("v_{name}[({offset}) as usize]")))
    }

    pub fn band_policy(&self, name: &str) -> Result<String> {
        let access = &self.band_accesses[name];
        if (access.indirect_reads & access.writes) != 0
            || (access.writes != 0) != self.writes.contains(name)
            || self.tables.contains_key(name)
            || self.column_tables.contains_key(name)
            || self.direct.contains(name)
            || self.packed.contains_key(name)
            || self.spans.contains_key(name)
            || self.neighbours.contains(name)
            || self.partitions.contains_key(name)
            || self.single
            || self.tile_width.is_some()
            || self.reductions.contains_key(name)
        {
            return Err("overlapping or ambiguous column-band accesses".into());
        }
        let rank = self.ranks[name];
        let mut attrs = if let Some(reference) = &access.reference {
            format!(
                "#[bands(v_{reference},{},{})] ",
                access.upper, access.direct
            )
        } else {
            "#[independent(1)] ".into()
        };
        for map in &access.rows {
            if self.writes.contains(map) {
                return Err("row maps must be immutable".into());
            }
            attrs.push_str(&format!("#[row_bounds(v_{map},{rank})] "));
        }
        for (map, signed) in &access.links {
            if self.writes.contains(map) || !self.band_accesses.contains_key(map) {
                return Err("expected an immutable link table".into());
            }
            attrs.push_str(&format!("#[link_bounds(v_{map},{rank},{signed})] "));
        }
        Ok(attrs)
    }
}
