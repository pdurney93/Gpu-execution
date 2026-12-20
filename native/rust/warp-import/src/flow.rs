// SPDX-License-Identifier: AGPL-3.0-only
//! Conservative definition and control-flow analysis, one lexical
//! function at a time. A value used to prove ownership must dominate
//! the use and have no alternate definition, including a loop back edge.
//! This deliberately forgets facts even when two paths write equal values.
use super::*;

#[derive(Default)]
pub(super) struct Effects {
    bindings: HashMap<String, Definition>,
    elements: HashSet<String>,
    pub sums: guards::Sums,
    pub exits: bool,
    pub breaks: bool,
    pub continues: bool,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Definition {
    Once,
    Unpacked,
    Unstable,
}

fn root(e: &Expr) -> Option<&str> {
    match e {
        Expr::Attribute(a) => root(&a.value),
        Expr::Subscript(s) => root(&s.value),
        _ => ident(e),
    }
}
impl Effects {
    pub fn of(body: &[Stmt]) -> Self {
        let mut effects = Self::default();
        effects.scan(body, 0, 0);
        effects
    }
    fn write(&mut self, place: &Expr, single: bool) {
        match place {
            Expr::Tuple(t) => {
                for e in &t.elts {
                    if let Some(id) = ident(e) {
                        if single && !self.bindings.contains_key(id) {
                            self.bindings.insert(id.to_string(), Definition::Unpacked);
                            continue;
                        }
                    }
                    self.write(e, false);
                }
            }
            Expr::List(t) => {
                for e in &t.elts {
                    self.write(e, false);
                }
            }
            Expr::Name(n) => {
                let id = n.id.to_string();
                let definition = if single && !self.bindings.contains_key(&id) {
                    Definition::Once
                } else {
                    Definition::Unstable
                };
                self.bindings.insert(id, definition);
            }
            _ => {
                if let Some(key) = root(place) {
                    self.elements.insert(key.to_owned());
                }
            }
        }
    }
    fn scan(&mut self, body: &[Stmt], depth: usize, loops: usize) {
        for stmt in body {
            match stmt {
                Stmt::Assign(a) => {
                    for dst in &a.targets {
                        self.sums.assign(dst, &a.value);
                        self.write(dst, depth == 0 && a.targets.len() == 1);
                    }
                }
                Stmt::AnnAssign(a) => {
                    if let Some(value) = &a.value {
                        self.sums.assign(&a.target, value);
                    }
                    self.write(&a.target, false);
                }
                Stmt::AugAssign(a) => {
                    self.sums.note(&a.target, a.op, &a.target, &a.value);
                    self.write(&a.target, false);
                }
                Stmt::If(b) => {
                    self.scan(&b.body, depth + 1, loops);
                    self.scan(&b.orelse, depth + 1, loops);
                }
                Stmt::For(f) => {
                    self.write(&f.target, false);
                    self.scan(&f.body, depth + 1, loops + 1);
                    self.scan(&f.orelse, depth + 1, loops);
                }
                Stmt::While(w) => {
                    self.scan(&w.body, depth + 1, loops + 1);
                    self.scan(&w.orelse, depth + 1, loops);
                }
                Stmt::Break(_) if loops == 0 => self.breaks = true,
                Stmt::Continue(_) if loops == 0 => self.continues = true,
                Stmt::Return(_) => self.exits = true,
                // Unsupported statements are rejected by lowering. Do not
                // import definitions from a nested function into this one.
                _ => {}
            }
        }
    }
    pub fn stable(&self, key: &str) -> bool {
        self.bindings.get(key) == Some(&Definition::Once) && !self.elements.contains(key)
    }
    pub fn unpacked_once(&self, key: &str) -> bool {
        self.bindings.get(key) == Some(&Definition::Unpacked) && !self.elements.contains(key)
    }
    pub fn rebinds(&self, key: &str) -> bool {
        self.bindings.contains_key(key)
    }
    pub fn modifies(&self, key: &str) -> bool {
        self.rebinds(key) || self.elements.contains(key)
    }
}
