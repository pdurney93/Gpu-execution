// SPDX-License-Identifier: AGPL-3.0-only
//! Recover natural loops and structured forward exits from verified IR.
//! Every jump must target a label in the current or an enclosing scope.
//! Reject crossing loops and branches into loop interiors.
use execution_ir::{op::*, WORDS};
use std::collections::BTreeMap;
use std::fmt::Write;

pub(super) struct Flow {
    // Half-open instruction ranges. The last instruction is a back edge.
    loops: Vec<(usize, usize)>,
    labels: BTreeMap<usize, usize>,
    starts: BTreeMap<usize, Vec<usize>>,
}

impl Flow {
    pub(super) fn new(ops: &[[u32; WORDS]]) -> Option<Self> {
        let mut loops = Vec::new();
        let mut labels = BTreeMap::new();
        for (pc, &[op, dest, ..]) in ops.iter().enumerate() {
            if !matches!(op, JUMP | BRANCH_ZERO) {
                continue;
            }
            let target = dest as usize;
            if target >= ops.len() {
                return None;
            }
            if target > pc {
                labels.entry(target).or_insert(pc);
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
        if labels.len() > 512 || loops.len() > 6 {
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
        // Enclose the earliest jump to each label. Widen an interval
        // only when it would otherwise cross a loop or a previous exit.
        // Keeping disjoint conditionals separate bounds Rust AST depth
        // even for hundreds of branches from inlined helper functions.
        let mut starts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut scopes = Vec::new();
        for (&end, first) in &mut labels {
            for &(head, tail) in &loops {
                if head < *first && *first < tail && tail <= end {
                    *first = head;
                }
            }
            for &(head, tail) in scopes.iter().rev() {
                if head < *first && *first < tail {
                    *first = head;
                }
            }
            starts.entry(*first).or_default().push(end);
            scopes.push((*first, end));
        }
        let mut depth = 0;
        for pc in 0..ops.len() {
            if labels.contains_key(&pc) {
                depth -= 1;
            }
            if let Some(list) = starts.get(&pc) {
                depth += list.len();
                if depth > 96 {
                    return None;
                }
            }
        }
        Some(Self {
            loops,
            labels,
            starts,
        })
    }

    pub(super) fn has_loops(&self) -> bool {
        !self.loops.is_empty()
    }

    /// Prove a single final induction update and immutable step/bound
    /// throughout the loop. A forward exit may skip the latch and finish.
    pub(super) fn unit_range(&self, ops: &[[u32; WORDS]]) -> Option<(usize, execution_ir::Grid)> {
        let [(head, end)] = self.loops.as_slice() else {
            return None;
        };
        // A jump directly to the header could bypass the runtime
        // bounds guard emitted immediately before the loop.
        if *end + 1 != ops.len() || self.labels.contains_key(head) {
            return None;
        }
        let grid = execution_ir::Grid::recognize(ops)?;
        for &[op, d, ..] in &ops[*head..end - 2] {
            // Writes through a dynamic lane can change several registers.
            if op == LANE_SET {
                return None;
            }
            if !matches!(op, BRANCH_ZERO | JUMP | STORE | BOUNDS | END)
                && [grid.index, grid.bound, grid.stride].contains(&(d as usize + 1))
            {
                return None;
            }
            // The only path back must pass the increment.
            if matches!(op, JUMP | BRANCH_ZERO) && d as usize == end - 1 {
                return None;
            }
        }
        Some((*head, grid))
    }

    pub(super) fn at(&self, out: &mut String, pc: usize, inst: [u32; WORDS]) -> bool {
        if self.labels.contains_key(&pc) {
            out.push_str("}\n");
        }
        // Open outer exits before a loop starting at the same instruction.
        // Labels wholly contained by the loop open inside its body.
        let mut latch = None;
        for &(start, end) in &self.loops {
            if start == pc {
                latch = Some(end);
            }
        }
        if let Some(dests) = self.starts.get(&pc) {
            for &dest in dests.iter().rev() {
                if let Some(end) = latch {
                    if dest < end {
                        out.push_str("loop {\n");
                        latch = None;
                    }
                }
                writeln!(out, "'exit{dest}:{{").unwrap();
            }
        }
        if latch.is_some() {
            out.push_str("loop {\n");
        }
        let [op, d, a, _] = inst;
        match op {
            JUMP if (d as usize) < pc => {
                // Every traversal of a back edge can add at most one
                // program length. Exhausting the budget retries from the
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_exit_scopes() {
        let mut ops = Vec::new();
        for _ in 0..144 {
            let pc = ops.len() as u32;
            ops.extend([
                [BRANCH_ZERO, pc + 3, 0, 0],
                [MOV, 1, 0, 0],
                [JUMP, pc + 4, 0, 0],
                [MOV, 1, 2, 0],
            ]);
        }
        ops.push([END, 0, 0, 0]);
        let plan = Flow::new(&ops).unwrap();
        // The second branch crosses the first, but neither needs to
        // enclose an unrelated conditional in a previous statement.
        assert_eq!(plan.starts.len(), 144);
        assert_eq!(plan.starts[&4], vec![7, 8]);
        let mut loop_ops = [
            [BRANCH_ZERO, 4, 0, 0],
            [BRANCH_ZERO, 4, 0, 0],
            [MOV, 1, 0, 0],
            [JUMP, 1, 0, 0],
            [END, 0, 0, 0],
        ];
        assert_eq!(Flow::new(&loop_ops).unwrap().starts[&0], vec![4]);
        loop_ops[0][1] = 2;
        assert!(Flow::new(&loop_ops).is_none());
    }
}
