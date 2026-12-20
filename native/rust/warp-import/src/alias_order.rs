// SPDX-License-Identifier: AGPL-3.0-only
//! An input snapshot is invalid if a prior store through an alias can
//! reach a read. Carry source binding IDs through helpers and include
//! loop back edges, independently of the generated text.
use super::*;
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct Order {
    reads: Vec<String>,
    after: BTreeSet<(String, String)>,
    pub redirect: Option<(String, String)>,
}
impl Order {
    pub(super) fn scope(&self) -> usize {
        self.reads.len()
    }
    pub(super) fn back_edge(&mut self, start: usize, writes: &HashSet<String>) {
        for input in &self.reads[start..] {
            for writer in writes {
                if input != writer {
                    self.after.insert((input.clone(), writer.clone()));
                }
            }
        }
    }
    pub(super) fn resolve(&self, key: &str) -> String {
        if let Some((from, to)) = &self.redirect {
            if key == from {
                return to.clone();
            }
        }
        key.into()
    }
}
impl Compiler<'_> {
    pub(super) fn observe_read(&mut self, name: &str) {
        self.ranges.read(name, &self.branch);
        let nonempty = self.guarded_lengths.get(name).copied().unwrap_or(0) > 0;
        *self.all_reads_guarded.entry(name.into()).or_insert(true) &= nonempty;
        let start = self.order.scope();
        self.order.reads.push(name.into());
        self.order.back_edge(start, &self.writes);
    }
    pub(super) fn alias_plans(&self, f: &ast::StmtFunctionDef, main: &mut Translation) {
        if self.order.redirect.is_some() || self.exclude.is_some() {
            return;
        }
        for (src, a) in main.arguments.iter().enumerate() {
            if a.writable || !a.array {
                continue;
            }
            for (dst, b) in main.arguments.iter().enumerate() {
                if !b.writable || !self.order.after.contains(&(a.name.clone(), b.name.clone())) {
                    continue;
                }
                let mut entry = None;
                if a.ty == b.ty
                    && a.rank == 1
                    && b.rank == 1
                    && a.width == 1
                    && b.width == 1
                    && self.indices.len() == 1
                    && self.generic.is_none()
                    && !main.single
                    && !main.ordered
                    && main.tile_width.is_none()
                    && self.reductions.is_empty()
                    && self.scatter.is_none()
                    && self.append_plan.is_none()
                    && self.grouped.is_none()
                    && self.combine.is_none()
                    && !self.expanded
                    && main.rust.len() < 65536
                    && main.aliases.len() < 4
                {
                    let mut alternate = Compiler {
                        symbols: self.symbols,
                        lines: self.lines,
                        constants: self.constants.clone(),
                        alias: self.alias,
                        order: Order {
                            redirect: Some((a.name.clone(), b.name.clone())),
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    // A loop may read its row before the first store.
                    // Seed the writer's proven map so those loads are
                    // checked against it even on the first iteration.
                    if let Layout::Packed { rows, unique: true } = &b.layout {
                        alternate.packed.insert(b.name.clone(), rows.clone());
                    }
                    if let Ok(variant) = alternate.translate(f) {
                        if valid(&variant, main, dst) && !alternate.order.reads.contains(&a.name) {
                            let key = format!("__gpu_in_place_{src}_{dst}");
                            main.rust
                                .push_str(&format!("\npub mod {key} {{ {} }}\n", variant.rust));
                            entry = Some(format!("{key}::{}", variant.name));
                        }
                    }
                }
                main.rust.push_str(&format!(
                    "\n// read-after-write alias {src} {dst} {entry:?}\n"
                ));
                main.aliases.push((src, dst, entry));
            }
        }
    }
}
fn valid(t: &Translation, main: &Translation, dst: usize) -> bool {
    if t.arguments.len() != main.arguments.len()
        || t.rank != main.rank
        || t.single
        || t.ordered
        || t.checked
        || t.requires_empty != main.requires_empty
    {
        return false;
    }
    for (a, b) in t.arguments.iter().zip(&main.arguments) {
        if a.name != b.name
            || a.ty != b.ty
            || a.writable != b.writable
            || a.rank != b.rank
            || a.width != b.width
        {
            return false;
        }
    }
    let out = &t.arguments[dst];
    matches!(
        out.layout,
        Layout::Direct | Layout::Packed { unique: true, .. }
    ) && out.layout == main.arguments[dst].layout
}
