// SPDX-License-Identifier: AGPL-3.0-only
//! Split a linear launch into repeated passes over one row map. A
//! selected row may also index a second immutable map for gathers.
//! Only the first (validated injective) map can address a writer.
use super::*;
use ast::Operator;
use column_grid::{assignment, binary};

pub(super) struct Plan {
    rows: String,
    lookup: usize,
    layer: String,
    column: String,
    gathers: HashMap<String, (String, usize)>,
    buffers: HashMap<String, (String, Option<String>)>,
}

fn extent(c: &Compiler<'_>, e: &Expr) -> Option<String> {
    let Expr::Subscript(item) = e else {
        return None;
    };
    let Expr::Attribute(a) = item.value.as_ref() else {
        return None;
    };
    if a.attr.as_str() != "shape" || symbols::integer(&item.slice) != Some(0) {
        return None;
    }
    c.reference(&a.value)
}

impl Plan {
    pub(super) fn detect(c: &Compiler<'_>, body: &[Stmt]) -> Option<Self> {
        let [tid] = c.indices.as_slice() else {
            return None;
        };
        let [first, second, rest @ ..] = body else {
            return None;
        };
        if rest.is_empty()
            || c.ordered
            || c.expanded
            || c.fusing
            || c.single
            || c.depth != 0
            || c.scatter.is_some()
        {
            return None;
        }
        let (layer, quotient) = assignment(first)?;
        let (index, divisor) = binary(quotient, Operator::FloorDiv)?;
        let rows = extent(c, divisor)?;
        let (column, read) = assignment(second)?;
        let Expr::Subscript(access) = read else {
            return None;
        };
        let (worker, modulus) = binary(&access.slice, Operator::Mod)?;
        if ident(index) != Some(tid)
            || ident(worker) != Some(tid)
            || extent(c, modulus)? != rows
            || c.reference(&access.value)? != rows
            || c.ranks.get(&rows) != Some(&1)
            || c.arrays.get(&rows) != Some(&"i32")
            || c.vectors.contains_key(&rows)
        {
            return None;
        }
        let writes = flow::Effects::of(body);
        if writes.modifies(tid) || !writes.stable(column) || !writes.stable(layer) {
            return None;
        }
        let mut gathers = HashMap::new();
        for stmt in rest {
            let Some((key, Expr::Subscript(source))) = assignment(stmt) else {
                break;
            };
            let name = c.reference(&source.value)?;
            if ident(&source.slice) != Some(column)
                || !writes.stable(key)
                || name == rows
                || c.ranks.get(&name) != Some(&1)
                || c.arrays.get(&name) != Some(&"i32")
                || c.vectors.contains_key(&name)
            {
                break;
            }
            gathers.insert(key.to_string(), (name, source.start().to_usize()));
        }
        Some(Self {
            rows,
            lookup: access.start().to_usize(),
            layer: layer.into(),
            column: column.into(),
            gathers,
            buffers: HashMap::new(),
        })
    }
    pub(super) fn validate(&self) -> Result<()> {
        // Computing a parent index already reads its map, even if the
        // resulting local is unused. Each such read needs a launch proof.
        for (name, _) in self.gathers.values() {
            if !self
                .buffers
                .values()
                .any(|(_, map)| map.as_ref() == Some(name))
            {
                return Err("a secondary row map needs a validated gather".into());
            }
        }
        Ok(())
    }

    pub(super) fn declaration(&self, arg: &mut Argument) -> Result<String> {
        let id = &arg.name;
        let marker = if let Some((width, map)) = self.buffers.get(id) {
            let extra = match map {
                Some(key) => format!(",v_{key}"),
                None => String::new(),
            };
            format!("mapped_layers(v_{},v_{width}{extra})", self.rows)
        } else if arg.writable {
            return Err("a layer selector must be immutable".into());
        } else {
            "independent(1)".into()
        };
        let access = if arg.writable { "mut " } else { "" };
        arg.layout = Layout::Shaped { rank: 1 };
        Ok(format!("#[{marker}] v_{id}:&{access}[{}]", arg.ty))
    }
}

impl Compiler<'_> {
    pub(super) fn layer_offset(
        &mut self,
        name: &str,
        item: &ast::ExprSubscript,
        write: bool,
    ) -> Result<String> {
        let plan = self.layer_map.as_ref().unwrap();
        let at = item.start().to_usize();
        let mut selector = false;
        if name == plan.rows {
            if write || at != plan.lookup {
                return Err("unexpected row map access".into());
            }
            selector = true;
        }
        for (input, location) in plan.gathers.values() {
            if name == input {
                if write || at != *location {
                    return Err("unexpected secondary row map access".into());
                }
                selector = true;
            }
        }
        if self.depth != 0 || self.ranks[name] != 1 || self.vectors.contains_key(name) {
            return Err("expected a scalar layered array".into());
        }
        if !selector {
            let (base, col) = binary(&item.slice, Operator::Add)
                .ok_or("expected a layer offset plus a column")?;
            let (level, width) =
                binary(base, Operator::Mult).ok_or("expected layer times stride")?;
            let key = self.reference(width).ok_or("expected a scalar stride")?;
            if ident(level) != Some(&plan.layer)
                || !self.params.contains(&key)
                || self.effects.modifies(&key)
                || self.locals.get(&key) != Some(&"i32")
            {
                return Err("expected a constant layer stride".into());
            }
            let mapped = match ident(col) {
                Some(c) if c == plan.column => None,
                Some(c) if !write && plan.gathers.contains_key(c) => {
                    Some(plan.gathers[c].0.clone())
                }
                _ => return Err("layer writes need an injective primary column".into()),
            };
            let policy = (key, mapped);
            let plan = self.layer_map.as_mut().unwrap();
            if let Some(old) = plan.buffers.insert(name.to_string(), policy.clone()) {
                if old != policy {
                    return Err("mixed layer mappings for one array".into());
                }
            }
        }
        let (offset, ty) = self.expr(&item.slice)?;
        if ty != "i32" {
            return Err("expected integer layered offset".into());
        }
        self.indexed.insert(name.to_string());
        if write {
            self.writes.insert(name.to_string());
        }
        Ok(offset)
    }
}
