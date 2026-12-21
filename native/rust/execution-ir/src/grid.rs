// SPDX-License-Identifier: AGPL-3.0-only
//! A grid-stride loop may give one worker a long queue. Extend a time
//! slice only on monotone, integral progress through a storage-bounded
//! range. Check the final allocated registers, not pre-allocation names.
use super::{op::*, WORDS};

#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub index: usize,
    pub bound: usize,
    pub stride: usize,
}

impl Grid {
    // The final top-level for statement emitted by the importer has one
    // induction update, a backedge and a two-way signed range test. If
    // optimization changes this form keep the ordinary hard limit.
    pub fn recognize(code: &[[u32; WORDS]]) -> Option<Self> {
        let end = code.iter().position(|i| i[0] == END)?;
        Self::ending_at(code, end)
    }

    pub(crate) fn ending_at(code: &[[u32; WORDS]], end: usize) -> Option<Self> {
        let [.., [I_ADD, next, current, step], [JUMP, head, _, _]] = &code[..end] else {
            return None;
        };
        if next != current || current == step || (*head as usize) + 5 > end - 2 {
            return None;
        }
        let [[BRANCH_ZERO, negative, _, _], [LT, test, index, bound], [JUMP, exit, _, _], [GT, other, reverse, stop], [BRANCH_ZERO, finish, condition, _], ..] =
            &code[*head as usize..]
        else {
            return None;
        };
        if *negative != head + 3
            || *exit != head + 4
            || *finish as usize != end
            || test != other
            || test != condition
            || index != reverse
            || index != current
            || bound != stop
            || bound == current
        {
            return None;
        }
        Some(Self {
            index: *index as usize + 1,
            bound: *bound as usize + 1,
            stride: *step as usize + 1,
        })
    }

    // A repeated index, descending/invalid stride, or oversized bound
    // cannot buy more ticks. Only this worker's registers are inspected.
    pub fn advance(
        &self,
        regs: &[f64],
        n: usize,
        lane: usize,
        prior: &mut u32,
        limit: u32,
    ) -> bool {
        if regs[lane] < 0. {
            return true;
        }
        let index = regs[self.index * n + lane];
        let bound = regs[self.bound * n + lane];
        let step = regs[self.stride * n + lane];
        if !(index > *prior as f64
            && index == index.floor()
            && step >= 1.
            && step <= i32::MAX as f64
            && step == step.floor()
            && index <= bound
            && bound == bound.floor()
            && bound <= limit as f64)
        {
            return false;
        }
        *prior = index as u32;
        true
    }
}

#[test]
fn progress_needs_a_live_increasing_cursor_and_storage() {
    let grid = Grid {
        index: 1,
        bound: 2,
        stride: 3,
    };
    let mut last = 0;
    let mut r = [-1., 4., 0., 42., 0., 80., 0., 1.];
    assert!(grid.advance(&r, 2, 0, &mut last, 80));
    assert!(!grid.advance(&r, 2, 1, &mut last, 79));
    assert!(grid.advance(&r, 2, 1, &mut last, 80));
    assert!(!grid.advance(&r, 2, 1, &mut last, 80));
    r[3] = 43.;
    r[7] = 0.;
    assert!(!grid.advance(&r, 2, 1, &mut last, 80));
    r[7] = 1.;
    assert!(grid.advance(&r, 2, 1, &mut last, 80));
}
