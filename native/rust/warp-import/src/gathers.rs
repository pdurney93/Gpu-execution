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
    records: BTreeSet<(String, usize, bool)>,
    conditional_record: bool,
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
    // Only a single immutable rows[tid] definition can inherit a
    // lexical j >= 0 check. A second unguarded use keeps its own check.
    pub(super) fn note_record(&mut self, name: &str, slice: &Expr, width: usize) -> bool {
        let Some(key) = ident(slice) else {
            return false;
        };
        let Some(map) = self.row_source(slice) else {
            return false;
        };
        let signed = self.bands.nonnegative.contains(key);
        if !signed && width == 1 {
            return false;
        }
        let reads = self.gathers.entry(name.into()).or_default();
        reads.conditional_record |= self.in_branch && width > 1 && !signed;
        reads.records.insert((map, width, signed));
        true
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
        if self.ranks[name] == 1 && self.note_record(name, &s.slice, 1) {
            return false;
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
        // Offset maps can contain end sentinels and empty segments. A
        // whole-map precheck would inspect rows skipped by the branch.
        if reads.conditional_record && self.allow_checked {
            return Err("conditional record indexing needs checked loads".into());
        }
        let rank = self.ranks[name];
        let writing = self.writes.contains(name);
        for (map, width, signed) in &reads.records {
            if self.writes.contains(map) || writing {
                return Err("indirect record loads need immutable arrays".into());
            }
            checks.push_str(&format!("#[record_bounds(v_{map},{width},{signed})] "));
        }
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

// Bind only the three exact AST accesses justified by an early dense
// return and a subsequent signed map guard. Other uses retain their
// normal checks and can invalidate this policy.
#[derive(Default)]
pub(super) struct OptionalLookup {
    pub map: String,
    pub guarded: bool,
}
fn returned(body: &[Stmt]) -> Option<&ast::ExprSubscript> {
    let [Stmt::Return(r)] = body else { return None };
    let Expr::Subscript(s) = r.value.as_deref()? else {
        return None;
    };
    Some(s)
}
impl Compiler<'_> {
    pub fn lookup_pattern(&mut self, stmts: &[Stmt]) -> Option<()> {
        let [Stmt::If(dense), Stmt::Assign(mapped), Stmt::If(valid), Stmt::Return(_)] = stmts
        else {
            return None;
        };
        let [thread] = self.indices.as_slice() else {
            return None;
        };
        let Expr::Compare(empty) = &*dense.test else {
            return None;
        };
        let Expr::Compare(sign) = &*valid.test else {
            return None;
        };
        if !dense.orelse.is_empty()
            || !valid.orelse.is_empty()
            || empty.ops.as_slice() != [ast::CmpOp::Eq]
            || !expression::zero(&empty.comparators[0])
            || sign.ops.as_slice() != [ast::CmpOp::GtE]
            || !expression::zero(&sign.comparators[0])
        {
            return None;
        }
        let (before, after) = (returned(&dense.body)?, returned(&valid.body)?);
        let ([target], Expr::Subscript(read)) = (mapped.targets.as_slice(), mapped.value.as_ref())
        else {
            return None;
        };
        let slot = ident(target)?;
        let field = self.reference(&before.value)?;
        let map = self.reference(&read.value)?;
        if !self.effects.stable(slot)
            || self.params.contains(slot)
            || ident(&before.slice) != Some(thread)
            || ident(&read.slice) != Some(thread)
            || ident(&sign.left) != Some(slot)
            || ident(&after.slice) != Some(slot)
            || spans::dim(&empty.left)? != ident(&read.value)?
            || self.reference(&after.value)? != field
            || self.ranks.get(&map) != Some(&1)
            || self.arrays.get(&map) != Some(&"i32")
            || self.vectors.contains_key(&map)
            || !self.vectors.contains_key(&field)
            || self.ranks.get(&field) != Some(&1)
        {
            return None;
        }
        let guarded = self
            .guarded_lengths
            .get(&field)
            .copied()
            .unwrap_or_default()
            > 0;
        let entry = self.lookups.entry(field.clone()).or_insert(OptionalLookup {
            map: map.clone(),
            guarded,
        });
        if entry.map != map {
            return None;
        }
        entry.guarded &= guarded;
        self.lookup_reads.insert(read.start().to_usize());
        self.lookup_reads.insert(before.slice.start().to_usize());
        self.lookup_reads.insert(after.slice.start().to_usize());
        Some(())
    }
}
