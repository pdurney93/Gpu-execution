// SPDX-License-Identifier: AGPL-3.0-only
//! Track reads through immutable packed IDs and per-row neighbour tables.
//! A colour is safe only when each ID occurs once and every selected
//! neighbour is either the same row or outside the set of writers.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

pub(super) type WidthGuard = (String, usize);
#[derive(Default)]
pub(super) struct Reads {
    selected: BTreeMap<(String, Option<WidthGuard>), usize>,
    neighbours: BTreeSet<(String, String)>,
}
impl Compiler<'_> {
    pub(super) fn width_guard(&self, e: &Expr) -> Option<WidthGuard> {
        let Expr::Compare(c) = e else { return None };
        if c.ops.as_slice() != [ast::CmpOp::Eq] {
            return None;
        }
        let Expr::Subscript(axis) = c.left.as_ref() else {
            return None;
        };
        let Expr::Attribute(a) = axis.value.as_ref() else {
            return None;
        };
        if a.attr.as_str() != "shape" || self.constant_index(&axis.slice) != Some(1) {
            return None;
        }
        let buffer = self.reference(&a.value)?;
        if self.ranks.get(&buffer) != Some(&2) {
            return None;
        }
        Some((buffer, self.constant_index(&c.comparators[0])?))
    }
    fn mapped_column(&self, s: &ast::ExprSubscript) -> Option<(String, usize)> {
        let [row, col] = items(&s.slice) else {
            return None;
        };
        let map = self.row_source(row)?;
        let n = if let Some(slot) = self.constant_index(col) {
            slot.checked_add(1)?
        } else {
            *self.fixed.get(ident(col)?)?
        };
        Some((map, n))
    }
    pub(super) fn note_gather(&mut self, name: &str, s: &ast::ExprSubscript) -> bool {
        if self.checked_single || self.vectors.contains_key(name) {
            return false;
        }
        if self.ranks[name] == 1 {
            if let Expr::Subscript(edge) = s.slice.as_ref() {
                if let Some(table) = self.reference(&edge.value) {
                    if self.ranks.get(&table) == Some(&2) && self.arrays.get(&table) == Some(&"i32")
                    {
                        if let Some((map, _)) = self.mapped_column(edge) {
                            self.gathers
                                .entry(name.into())
                                .or_default()
                                .neighbours
                                .insert((map, table));
                            return true;
                        }
                    }
                }
            }
        }
        let (map, n) = if self.ranks[name] == 2 {
            let Some(pair) = self.mapped_column(s) else {
                return false;
            };
            pair
        } else if self.ranks[name] == 1 && ident(&s.slice).is_some() {
            let Some(rows) = self.row_source(&s.slice) else {
                return false;
            };
            (rows, 1)
        } else {
            return false;
        };
        let width = self
            .gathers
            .entry(name.into())
            .or_default()
            .selected
            .entry((map, self.width_guard.clone()))
            .or_default();
        *width = (*width).max(n);
        false
    }
    pub(super) fn gather_checks(&self, name: &str) -> Result<String> {
        let Some(reads) = self.gathers.get(name) else {
            return Ok(String::new());
        };
        let mut checks = String::new();
        let rank = self.ranks[name];
        let writing = self.writes.contains(name);
        for ((map, guard), n) in &reads.selected {
            if self.writes.contains(map) || writing && self.packed.get(name) != Some(map) {
                return Err("packed read requires an immutable matching map".into());
            }
            checks.push_str(&format!("#[row_bounds(v_{map},{rank})] "));
            if rank == 2 {
                if let Some((other, k)) = guard {
                    checks.push_str(&format!("#[checked_width({n},v_{other},{k})] "));
                } else {
                    checks.push_str(&format!("#[checked_width({n})] "));
                }
            }
        }
        for (map, table) in &reads.neighbours {
            if self.writes.contains(table) || self.writes.contains(map) {
                return Err("in-place graph reads need immutable indices".into());
            }
            if writing {
                if self.packed.get(name) != Some(map)
                    || self.ordered
                    || self.single
                    || self.tile_width.is_some()
                {
                    return Err("in-place graph reads need a common injective row map".into());
                }
                checks.push_str(&format!("#[independent_rows(v_{map},v_{table})] "));
            } else {
                checks.push_str(&format!("#[link_bounds(v_{table},1,false)] "));
            }
        }
        Ok(checks)
    }
}
