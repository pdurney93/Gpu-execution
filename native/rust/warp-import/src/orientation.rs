// SPDX-License-Identifier: AGPL-3.0-only
//! Maps with an orientation bit encoded in the sign of a one-based
//! identifier. The map itself and all derived records are immutable.
use super::*;
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct Scope {
    effects: flow::Effects,
    column: String,
    signed: HashMap<String, String>,
    offsets: HashMap<String, String>,
    pub guard: Option<(String, String)>,
}
#[derive(Default)]
pub(super) struct Reads {
    pub active: Option<Scope>,
    oriented: BTreeSet<(String, String, usize)>,
    nested: BTreeSet<(String, String, bool)>,
}
impl Compiler<'_> {
    pub(super) fn orientation_scope(&self, index: &str, body: &[Stmt]) -> Option<Scope> {
        if self.depth != 0 || self.indices.len() != 1 || !self.fixed.contains_key(index) {
            return None;
        }
        let effects = flow::Effects::of(body);
        if effects.modifies(index) {
            return None;
        }
        Some(Scope {
            effects,
            column: index.to_owned(),
            ..Default::default()
        })
    }
    fn signed_id(&self, e: &Expr) -> Option<String> {
        let scope = self.orientation.active.as_ref()?;
        if let Some(id) = ident(e) {
            return scope.signed.get(id).cloned();
        }
        let Expr::Subscript(s) = e else { return None };
        let [row, col] = items(&s.slice) else {
            return None;
        };
        let table = self.reference(&s.value)?;
        if self.ranks.get(&table) != Some(&2)
            || self.arrays.get(&table) != Some(&"i32")
            || ident(col) != Some(&scope.column)
        {
            return None;
        }
        let key = ident(row)?;
        if key != self.indices[0] && !self.sweeps.current(key) {
            return None;
        }
        Some(table)
    }
    fn oriented_id(&self, e: &Expr) -> Option<String> {
        let scope = self.orientation.active.as_ref()?;
        if let Some(id) = ident(e) {
            return scope.offsets.get(id).cloned();
        }
        let Expr::BinOp(expr) = e else { return None };
        if expr.op != ast::Operator::Sub || self.constant_index(&expr.right) != Some(1) {
            return None;
        }
        let Expr::Call(abs) = expr.left.as_ref() else {
            return None;
        };
        if warp(&abs.func) != Some("abs") || !abs.keywords.is_empty() {
            return None;
        }
        let [index] = abs.args.as_slice() else {
            return None;
        };
        self.signed_id(index)
    }
    pub(super) fn bind_orientation(&mut self, key: &str, value: &Expr) {
        let Some(scope) = self.orientation.active.as_ref() else {
            return;
        };
        if self.depth != 0 || self.locals.contains_key(key) || !scope.effects.stable(key) {
            return;
        }
        let raw = self.signed_id(value);
        let offset = self.oriented_id(value);
        if let Some(scope) = &mut self.orientation.active {
            if let Some(name) = raw {
                scope.signed.insert(key.to_owned(), name);
            }
            if let Some(name) = offset {
                scope.offsets.insert(key.to_owned(), name);
            }
        }
    }
    fn nested_map(&self, e: &Expr) -> Option<(String, String)> {
        let Expr::Subscript(item) = e else {
            return None;
        };
        let offset = ident(&item.slice)?;
        self.oriented_id(&item.slice)?;
        let map = self.reference(&item.value)?;
        if self.arrays.get(&map) != Some(&"i32") || self.ranks.get(&map) != Some(&1) {
            return None;
        }
        Some((map, offset.to_owned()))
    }
    pub(super) fn sign_guard(&mut self, test: &Expr) -> Option<(String, String)> {
        let Expr::Compare(c) = test else { return None };
        if c.ops.as_slice() != [ast::CmpOp::GtE] || !expression::zero(&c.comparators[0]) {
            return None;
        }
        let guard = self.nested_map(&c.left)?;
        let scope = self.orientation.active.as_mut()?;
        if scope.guard.is_some() {
            return None;
        }
        scope.guard = Some(guard.clone());
        Some(guard)
    }
    pub(super) fn note_orientation(&mut self, name: &str, index: &Expr) {
        if self.depth != 0 || self.ranks[name] != 1 || self.orientation.active.is_none() {
            return;
        }
        if let Some(map) = self.oriented_id(index) {
            let width = self.vectors.get(name).copied().unwrap_or(1);
            self.orientation.oriented.insert((name.into(), map, width));
        } else if !self.vectors.contains_key(name) {
            if let Some(entry) = self.nested_map(index) {
                let guarded =
                    self.orientation.active.as_ref().and_then(Scope::guarded) == Some(&entry);
                self.orientation
                    .nested
                    .insert((name.into(), entry.0, guarded));
            }
        }
    }
    pub(super) fn orientation_checks(&self, name: &str) -> Result<String> {
        let mut checks = String::new();
        for (input, table, width) in &self.orientation.oriented {
            if name == input {
                if self.writes.contains(table) || self.writes.contains(name) {
                    return Err("oriented records require immutable inputs".into());
                }
                checks.push_str(&format!("#[oriented_records(v_{table},{width})] "));
            }
        }
        for (input, map, guarded) in &self.orientation.nested {
            if name == input {
                if self.writes.contains(map) || self.writes.contains(name) {
                    return Err("oriented neighbours require immutable inputs".into());
                }
                checks.push_str(&format!("#[link_bounds(v_{map},1,{guarded})] "));
            }
        }
        Ok(checks)
    }
}
impl Scope {
    fn guarded(&self) -> Option<&(String, String)> {
        self.guard.as_ref()
    }
}
