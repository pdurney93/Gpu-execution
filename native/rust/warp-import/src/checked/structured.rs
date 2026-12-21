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
        if labels.len() > 1024 || loops.len() > 24 {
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

    // A fused run of loads/stores must never swallow a block
    // boundary. Its instruction sequence contains no jumps itself.
    pub(super) fn linear(&self, span: std::ops::Range<usize>) -> bool {
        for &(head, _) in &self.loops {
            if span.contains(&head) {
                return false;
            }
        }
        self.labels.range(span.clone()).next().is_none() && self.starts.range(span).next().is_none()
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
        self.prove_range(ops, *head, *end)
    }

    /// Nested loops need a separate budget for each bounded outer pass.
    /// Do not admit backedges outside the final grid-stride loop.
    pub(super) fn nested_range(&self, ops: &[[u32; WORDS]]) -> Option<(usize, execution_ir::Grid)> {
        let &(head, end) = self.loops.last()?;
        if self.loops.len() < 2 || self.labels.contains_key(&(end - 1)) {
            return None;
        }
        for &(inner, tail) in &self.loops[..self.loops.len() - 1] {
            if inner < head + 5 || tail > end - 2 {
                return None;
            }
        }
        self.prove_range(ops, head, end)
    }

    fn prove_range(
        &self,
        ops: &[[u32; WORDS]],
        head: usize,
        end: usize,
    ) -> Option<(usize, execution_ir::Grid)> {
        // A jump directly to the header could bypass the runtime
        // bounds guard emitted immediately before the loop.
        if end + 1 != ops.len() || self.labels.contains_key(&head) {
            return None;
        }
        let grid = execution_ir::Grid::recognize(ops)?;
        for &[op, d, a, _] in &ops[head..end - 2] {
            if op == LANE_SET {
                let first = (a >> 8) as usize + 1;
                let slots = first..first + (a & 255) as usize;
                for cursor in [grid.index, grid.bound, grid.stride] {
                    if slots.contains(&cursor) {
                        return None;
                    }
                }
                continue;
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
        Some((head, grid))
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
    fn nested_grid_requires_a_stable_cursor_and_mandatory_latch() {
        let mut ops = [
            [BRANCH_ZERO, 3, 4, 0],
            [LT, 5, 2, 3],
            [JUMP, 4, 0, 0],
            [GT, 5, 2, 3],
            [BRANCH_ZERO, 10, 5, 0],
            [BRANCH_ZERO, 8, 6, 0],
            [LANE_SET, 6, (7 << 8) | 3, 0],
            [JUMP, 5, 0, 0],
            [I_ADD, 2, 2, 1],
            [JUMP, 0, 0, 0],
            [END, 0, 0, 0],
        ];
        let flow = Flow::new(&ops).unwrap();
        assert!(flow.unit_range(&ops).is_none());
        assert!(flow.nested_range(&ops).is_some());
        for base in 0..=3 {
            ops[6][2] = (base << 8) | 2;
            assert!(flow.nested_range(&ops).is_none());
        }
        ops[6] = [MOV, 3, 7, 0];
        assert!(flow.nested_range(&ops).is_none());
        ops[6] = [MOV, 6, 7, 0];
        ops[5][1] = 9;
        assert!(Flow::new(&ops).unwrap().nested_range(&ops).is_none());
    }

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
        assert!(plan.linear(1..3));
        assert!(!plan.linear(1..4));
        assert!(!plan.linear(4..6));
        let mut loop_ops = [
            [BRANCH_ZERO, 4, 0, 0],
            [BRANCH_ZERO, 4, 0, 0],
            [MOV, 1, 0, 0],
            [JUMP, 1, 0, 0],
            [END, 0, 0, 0],
        ];
        let nested = Flow::new(&loop_ops).unwrap();
        assert_eq!(nested.starts[&0], vec![4]);
        assert!(!nested.linear(1..2));
        loop_ops[0][1] = 2;
        assert!(Flow::new(&loop_ops).is_none());
    }
}
