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
    // Reads left without a corresponding guarded addressing proof.
    unproven: HashMap<String, usize>,
    non_prefix: HashMap<String, usize>,
    links: BTreeSet<(String, String, String)>,
    flat_records: BTreeSet<(String, String, String)>,
}

impl Ranges {
    pub(super) fn has_reads(&self, name: &str) -> bool {
        self.guards.contains_key(name)
    }

    pub(super) fn only_prefix(&self, name: &str) -> bool {
        self.non_prefix.get(name) == Some(&0)
    }

    pub(super) fn prefix_read(&mut self, name: &str) -> Result<()> {
        let count = self.non_prefix.get_mut(name).ok_or("missing prefix read")?;
        *count = count.checked_sub(1).ok_or("duplicate prefix proof")?;
        Ok(())
    }

    pub(super) fn prove_mapping(&mut self, name: &str) -> Result<()> {
        let count = self.unproven.get_mut(name).ok_or("missing guarded read")?;
        *count = count.checked_sub(1).ok_or("duplicate guarded read proof")?;
        Ok(())
    }
    pub(super) fn read(&mut self, name: &str, guard: &Option<String>) {
        *self.non_prefix.entry(name.into()).or_default() += 1;
        *self.unproven.entry(name.into()).or_default() += 1;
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

    // For a guarded segmented loop, the first assignment is row = ids[j].
    // A second immutable local owner = links[row] gives the index range of
    // independent inputs accessed as values[owner]. Do not infer this from
    // names outside this exact lexical loop.
    pub(super) fn segment_link(&self, row: &str, body: &[Stmt]) -> Option<(String, String)> {
        self.branch.as_ref()?;
        let Stmt::Assign(a) = body.get(1)? else {
            return None;
        };
        let [target] = a.targets.as_slice() else {
            return None;
        };
        let name = ident(target)?;
        let Expr::Subscript(sub) = a.value.as_ref() else {
            return None;
        };
        let map = self.reference(&sub.value)?;
        if ident(&sub.slice) != Some(row)
            || self.arrays.get(&map) != Some(&"i32")
            || self.ranks.get(&map) != Some(&1)
            || self.vectors.contains_key(&map)
            || self.segment_links.contains_key(name)
            || self.locals.contains_key(name)
            || self.params.contains(name)
            || !flow::Effects::of(body).stable(name)
        {
            return None;
        }
        Some((name.to_owned(), map))
    }

    pub(super) fn mapped_input(&mut self, name: &str, slice: &Expr) -> Result<()> {
        if let (Some(index), Some(test)) = (ident(slice), &self.branch) {
            if let Some(map) = self.segment_links.get(index) {
                self.ranges
                    .links
                    .insert((name.into(), map.clone(), test.clone()));
                self.ranges.prove_mapping(name)?;
            }
        }
        Ok(())
    }

    // A read at row * immutable_stride + column has a launch-wide
    // bound even when the stride includes padding between rows.
    pub(super) fn flat_record_read(&mut self, name: &str, slice: &Expr) -> Result<()> {
        let [row, col] = self.indices.as_slice() else {
            return Ok(());
        };
        let Expr::BinOp(sum) = slice else {
            return Ok(());
        };
        let Expr::BinOp(product) = sum.left.as_ref() else {
            return Ok(());
        };
        let Some(stride) = ident(&product.right) else {
            return Ok(());
        };
        if self.depth != 0
            || self.expanded
            || self.tile_width.is_some()
            || sum.op != ast::Operator::Add
            || ident(&sum.right) != Some(col)
            || product.op != ast::Operator::Mult
            || ident(&product.left) != Some(row)
            || !self.params.contains(stride)
            || self.locals.get(stride) != Some(&"i32")
            || self.effects.modifies(stride)
        {
            return Ok(());
        }
        let active = self.branch.clone().unwrap_or_else(|| "true".into());
        self.ranges
            .flat_records
            .insert((name.into(), stride.into(), active));
        self.ranges.prove_mapping(name)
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
        let csr = !checks.is_empty();
        for (name, map, guard) in &self.ranges.links {
            if name == &a.name {
                if self.writes.contains(map) {
                    return Err("segmented lookups require immutable indices".into());
                }
                checks.push_str(&format!("#[link_bounds(v_{map},1,false,{guard})] "));
            }
        }
        if !checks.is_empty()
            && (a.writable || a.rank != 1 || a.width != 1 || self.tile_width.is_some())
        {
            return Err("conditional offset ranges require read-only scalar buffers".into());
        }
        for (name, stride, guard) in &self.ranges.flat_records {
            if name == &a.name {
                if a.writable || a.rank != 1 || a.width <= 1 {
                    return Err("a flattened record input must be read-only".into());
                }
                checks.push_str(&format!("#[flat_records(v_{stride},{},{guard})] ", a.width));
            }
        }
        // An inactive uniform branch may omit storage only when all reads
        // are guarded and the active branch has a corresponding check.
        if !a.writable
            && (a.width == 1
                || self
                    .ranges
                    .flat_records
                    .iter()
                    .any(|(name, _, _)| name == &a.name))
            && matches!(a.layout, Layout::Shaped { rank: 1 })
            && matches!(self.ranges.guards.get(&a.name), Some(Some(_)))
            && (csr || self.ranges.unproven.get(&a.name) == Some(&0))
        {
            a.layout = Layout::Optional;
        }
        Ok(checks)
    }
}
