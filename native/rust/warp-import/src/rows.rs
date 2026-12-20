// SPDX-License-Identifier: AGPL-3.0-only
//! Recognise an optional active-row map as one immutable index. A mapped
//! writer must use it for every access, with checked row and column bounds.
use super::*;

#[derive(Clone)]
pub(super) struct Table {
    pub map: Option<String>,
    pub width: usize,
}

fn zero(e: &Expr) -> bool {
    matches!(e,Expr::Constant(c) if matches!(&c.value,Constant::Int(i) if i.to_string()=="0"))
}
fn condition(e: &Expr) -> Option<&str> {
    let size = match e {
        Expr::Compare(c)
            if matches!(c.ops.as_slice(), [ast::CmpOp::Gt | ast::CmpOp::NotEq])
                && zero(&c.comparators[0]) =>
        {
            &*c.left
        }
        other => other,
    };
    let Expr::Subscript(s) = size else {
        return None;
    };
    let Expr::Attribute(a) = &*s.value else {
        return None;
    };
    if !zero(&s.slice) || a.attr.as_str() != "shape" {
        return None;
    }
    ident(&a.value)
}

impl Compiler<'_> {
    // A local bound once to rows[tid] preserves the same injectivity
    // requirement as the inline expression. Never infer this from a name.
    pub(super) fn row_source(&self, expr: &Expr) -> Option<String> {
        let [index] = self.indices.as_slice() else {
            return None;
        };
        if let Some(key) = ident(expr) {
            if self.locals.get(key) == Some(&"i32") {
                return self.row_aliases.get(key).cloned();
            }
        }
        let Expr::Subscript(s) = expr else {
            return None;
        };
        let rows = self.reference(&s.value)?;
        if self.ranks.get(&rows) == Some(&1)
            && self.arrays.get(&rows) == Some(&"i32")
            && !self.vectors.contains_key(&rows)
            && (ident(&s.slice) == Some(index) || is_tid(&s.slice))
        {
            return Some(rows);
        }
        None
    }
    pub(super) fn use_rows(&mut self, name: &str, index: &Expr) -> Result<bool> {
        let Some(rows) = self.row_source(index) else {
            return Ok(false);
        };
        if let Some(previous) = self.packed.insert(name.into(), rows.clone()) {
            if previous != rows {
                return Err("multiple row maps for one array".into());
            }
        }
        Ok(true)
    }
    pub(super) fn optional_rows(&mut self, stmts: &[Stmt]) -> Option<String> {
        let [Stmt::Assign(index), Stmt::If(guard), ..] = stmts else {
            return None;
        };
        let [name] = index.targets.as_slice() else {
            return None;
        };
        let row = checked_name(ident(name)?).ok()?;
        let [slot] = self.indices.as_slice() else {
            return None;
        };
        if ident(&index.value) != Some(slot)
            || self.params.contains(row)
            || slot == row
            || !guard.orelse.is_empty()
        {
            return None;
        }
        let map = condition(&guard.test)?;
        if self.ranks.get(map) != Some(&1) || self.arrays.get(map) != Some(&"i32") {
            return None;
        }
        let [Stmt::Assign(mapped)] = guard.body.as_slice() else {
            return None;
        };
        if mapped.targets.len() != 1 || ident(&mapped.targets[0]) != Some(row) {
            return None;
        }
        let Expr::Subscript(read) = &*mapped.value else {
            return None;
        };
        if ident(&read.value) != Some(map) || ident(&read.slice) != Some(slot) {
            return None;
        }
        self.lengths.insert(map.into());
        self.optional.insert(map.into());
        self.params.insert(row.into());
        self.locals.insert(row.into(), "i32");
        self.row = Some((row.into(), map.into()));
        Some(format!(
            "let v_{row}=if length_{map}>0i32 {{v_{map}[tid_0]}} else {{v_{slot}}};\n"
        ))
    }

    pub(super) fn table_access(
        &mut self,
        name: &str,
        axes: &[Expr],
        write: bool,
    ) -> Result<Option<String>> {
        if self.indices.len() != 1 || axes.len() > 2 {
            return Ok(None);
        }
        let Some(index) = ident(&axes[0]) else {
            return Ok(None);
        };
        let map = match &self.row {
            Some((key, map)) if key == index => Some(map.clone()),
            _ if axes.len() == 2 && index == self.indices[0] => None,
            _ => return Ok(None),
        };
        let (width, offset) = if axes.len() == 2 {
            let (n, col) = match &axes[1] {
                Expr::Name(y) if self.fixed.contains_key(y.id.as_str()) => {
                    (self.fixed[y.id.as_str()], format!("v_{}", y.id))
                }
                Expr::Constant(c) if matches!(&c.value, Constant::Int(_)) => {
                    let Constant::Int(i) = &c.value else {
                        unreachable!()
                    };
                    let k = i
                        .to_string()
                        .parse::<u16>()
                        .map_err(|_| "column index too large")?;
                    (usize::from(k) + 1, format!("{k}i32"))
                }
                _ => return Ok(None),
            };
            self.axes.insert((name.into(), 1));
            (n, format!("v_{index}*size_{name}_1+{col}"))
        } else {
            (1, format!("v_{index}"))
        };
        let mut entry = Table { map, width };
        if let Some(prior) = self.tables.get(name) {
            if prior.map != entry.map {
                return Err("cannot mix packed and dense writes in a row table".into());
            }
            entry.width = entry.width.max(prior.width);
        }
        self.tables.insert(name.into(), entry);
        if write {
            self.writes.insert(name.into());
        }
        Ok(Some(format!("v_{name}[({offset}) as usize]")))
    }
}
