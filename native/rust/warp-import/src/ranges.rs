// SPDX-License-Identifier: AGPL-3.0-only
//! A range from offsets[i] to offsets[i + 1] requires n+1 endpoints.
//! Reads of values[j] need both endpoints in 0..=values.len(). No
//! monotonicity or injectivity is needed for a read-only range.
use super::*;
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct Ranges {
    bounds: BTreeSet<(String, String)>,
    data: BTreeSet<(String, String, String)>,
    guards: HashMap<String, Option<String>>,
}

impl Ranges {
    pub(super) fn read(&mut self, name: &str, guard: &Option<String>) {
        let prior = self.guards.entry(name.to_owned()).or_insert(guard.clone());
        if *prior != *guard {
            *prior = None;
        }
    }
}

impl Compiler<'_> {
    pub(super) fn enter_rows(&mut self, index: &str, bounds: &[Expr], body: &[Stmt]) {
        let Some(guard) = self.branch.clone() else {
            return;
        };
        if self.depth != 0
            || self.expanded
            || self.checked_single
            || self.fusing
            || flow::Effects::of(body).modifies(index)
        {
            return;
        }
        let Some(name) = self.segment_offsets(bounds) else {
            return;
        };
        self.ranges.bounds.insert((name.clone(), guard.clone()));
        self.range_indices.insert(index.to_owned(), (name, guard));
    }

    pub(super) fn row_input(&mut self, name: &str, slice: &Expr) {
        let Some(index) = ident(slice) else { return };
        if let Some((offsets, guard)) = self.range_indices.get(index) {
            self.ranges
                .data
                .insert((name.to_owned(), offsets.clone(), guard.clone()));
        }
    }

    pub(super) fn range_checks(&self, a: &mut Argument) -> Result<String> {
        let mut checks = String::new();
        for (name, guard) in &self.ranges.bounds {
            if name == &a.name {
                checks.push_str(&format!("#[csr_offsets({guard})] "));
            }
        }
        for (name, offsets, guard) in &self.ranges.data {
            if name == &a.name {
                checks.push_str(&format!("#[csr_values(v_{offsets},{guard})] "));
            }
        }
        if !checks.is_empty() {
            if a.writable || a.rank != 1 || a.width != 1 || self.tile_width.is_some() {
                return Err("conditional offset ranges require read-only scalar buffers".into());
            }
            if matches!(a.layout, Layout::Shaped { rank: 1 })
                && matches!(self.ranges.guards.get(&a.name), Some(Some(_)))
            {
                a.layout = Layout::Optional;
            }
        }
        Ok(checks)
    }
}
