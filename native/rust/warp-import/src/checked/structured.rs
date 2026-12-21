// SPDX-License-Identifier: AGPL-3.0-only
//! Recover natural loops and structured forward exits from verified IR.
//! Every jump must target a label in the current or an enclosing scope.
//! Reject crossing loops and branches into loop interiors.
use execution_ir::{op::*, WORDS};
use std::collections::BTreeSet;
use std::fmt::Write;

pub(super) struct Flow {
    // Half-open instruction ranges. The last instruction is a back edge.
    loops: Vec<(usize, usize)>,
    labels: BTreeSet<usize>,
}

impl Flow {
    pub(super) fn new(ops: &[[u32; WORDS]]) -> Option<Self> {
        let mut loops = Vec::new();
        let mut labels = BTreeSet::new();
        for (pc, &[op, dest, ..]) in ops.iter().enumerate() {
            if !matches!(op, JUMP | BRANCH_ZERO) {
                continue;
            }
            let target = dest as usize;
            if target >= ops.len() {
                return None;
            }
            if target > pc {
                labels.insert(target);
            } else if op == JUMP && target < pc {
                for &(start, end) in &loops {
                    if target < end && target >= start {
                        return None;
                    }
                }
                loops.push((target, pc + 1));
            } else {
                return None;
            }
        }
        if labels.len() > 48 || loops.is_empty() || loops.len() > 6 {
            return None;
        }
        for &(start, end) in &loops {
            for (pc, &[op, dest, ..]) in ops.iter().enumerate() {
                if matches!(op, JUMP | BRANCH_ZERO)
                    && (start + 1..end).contains(&(dest as usize))
                    && !(start..end).contains(&pc)
                {
                    return None;
                }
            }
        }
        Some(Self { loops, labels })
    }

    // Open a label immediately inside its innermost enclosing loop.
    // A jump *to* a loop header is an exit in the enclosing scope.
    fn open(&self, out: &mut String, scope: Option<usize>) {
        for &dest in self.labels.iter().rev() {
            let mut owner = None;
            for &(first, end) in &self.loops {
                if first < dest && dest < end {
                    owner = Some(first);
                    break;
                }
            }
            if owner == scope {
                writeln!(out, "'exit{dest}:{{").unwrap();
            }
        }
    }

    pub(super) fn at(&self, out: &mut String, pc: usize, inst: [u32; WORDS]) -> bool {
        if pc == 0 {
            self.open(out, None);
        }
        if self.labels.contains(&pc) {
            out.push_str("}\n");
        }
        for &(start, _) in &self.loops {
            if start == pc {
                out.push_str("loop {\n");
                self.open(out, Some(pc));
            }
        }
        let [op, d, a, _] = inst;
        match op {
            JUMP if (d as usize) < pc => {
                // Every traversal of a back edge can add at most one
                // program length. Exceeding one quantum retries from the
                // unchanged inputs using normal suspension and watchdogs.
                out.push_str("if fuel==0 {return 1;} fuel-=1; }\n");
            }
            JUMP => writeln!(out, "break 'exit{d};").unwrap(),
            BRANCH_ZERO => writeln!(out, "if r[{}]==0.{{break 'exit{d};}}", a + 1).unwrap(),
            _ => return false,
        }
        true
    }
}
