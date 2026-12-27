// SPDX-License-Identifier: AGPL-3.0-only
//! Conservative local register allocation for the checked interpreter.
//! Lifetimes cover every static mention plus all predecessor paths
//! carrying a value into a block. Never reuse a slot on its last use.
//! Dynamic component addressing keeps the original lane order.
use super::{lanes, verify, Code, Instruction, Layout};
use std::collections::BTreeSet;
mod forward;
mod lanes;
mod queue;
pub use forward::optimize;
pub use lanes::specialize;
pub use queue::Queue;

struct Block {
    start: usize,
    end: usize,
    predecessors: Vec<usize>,
    writes: Option<usize>,
    visited: Option<usize>,
}

fn blocks(code: &[Instruction]) -> (Vec<Block>, Vec<usize>) {
    let mut leader = vec![false; code.len() + 1];
    leader[0] = true;
    for (pc, ins) in code.iter().enumerate() {
        if matches!(ins.code, Code::JUMP | Code::BRANCH_ZERO) {
            leader[ins.dest as usize] = true;
            leader[pc + 1] = true;
        } else if ins.code == Code::END {
            leader[pc + 1] = true;
        }
    }
    let mut graph = vec![];
    let mut at = Vec::with_capacity(code.len());
    for (pc, &starts) in leader[..code.len()].iter().enumerate() {
        if starts {
            graph.push(Block {
                start: pc,
                end: pc,
                predecessors: vec![],
                writes: None,
                visited: None,
            });
        }
        let block = graph.len() - 1;
        graph[block].end = pc;
        at.push(block);
    }
    for i in 0..graph.len() {
        let last = code[graph[i].end];
        if matches!(last.code, Code::JUMP | Code::BRANCH_ZERO) {
            graph[at[last.dest as usize]].predecessors.push(i);
        }
        if !matches!(last.code, Code::END | Code::JUMP) {
            graph[i + 1].predecessors.push(i);
        }
    }
    (graph, at)
}

struct Range {
    first: usize,
    last: usize,
    fixed: bool,
    uses: Vec<usize>,
    definitions: Vec<usize>,
}
impl Range {
    fn new() -> Self {
        Self {
            first: usize::MAX,
            last: 0,
            fixed: false,
            uses: vec![],
            definitions: vec![],
        }
    }
    fn use_at(&mut self, pc: usize, block: usize, write: bool) {
        self.first = self.first.min(pc);
        self.last = pc;
        // Visit reads before writes in a read/modify/write instruction.
        if self.definitions.last() != Some(&block) {
            if write {
                self.definitions.push(block);
            } else if self.uses.last() != Some(&block) {
                self.uses.push(block);
            }
        }
    }
    fn extend(&mut self, id: usize, graph: &mut [Block], budget: &mut usize) {
        for &b in &self.definitions {
            graph[b].writes = Some(id);
        }
        while let Some(b) = self.uses.pop() {
            if graph[b].visited == Some(id) {
                continue;
            }
            // Bound compilation cost on adversarial control flow. Keeping
            // the entire lifetime is always a safe fallback.
            let Some(rest) = budget.checked_sub(graph[b].predecessors.len() + 1) else {
                self.fixed = true;
                return;
            };
            *budget = rest;
            graph[b].visited = Some(id);
            self.first = self.first.min(graph[b].start);
            for &p in &graph[b].predecessors {
                self.last = self.last.max(graph[p].end);
                if graph[p].writes != Some(id) {
                    self.uses.push(p);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Operand {
    Read,
    Write,
    ReadWrite,
    Lanes,
    WriteLanes,
    ReadWriteLanes,
    Immediate,
}
fn operands(code: Code) -> [Operand; 3] {
    use Code::*;
    use Operand::*;
    match code {
        END | JUMP => [Immediate, Immediate, Immediate],
        PRINT_I32 => [Read, Immediate, Immediate],
        RNG_INIT => [Write, Read, Read],
        RNG_INIT_ONE => [Write, Read, Immediate],
        RNG_STEP => [ReadWrite, Immediate, Write],
        BRANCH_ZERO => [Immediate, Read, Immediate],
        REQUIRE => [Read, Immediate, Immediate],
        TID | LITERAL | SIZE => [Write, Immediate, Immediate],
        BOUNDS => [Read, Immediate, Immediate],
        LOAD | I_FETCH_INC | I_ATOMIC_LOAD => [Write, Immediate, Read],
        I_ATOMIC_CAS => [ReadWrite, Immediate, Read],
        I_ATOMIC_MIN => [ReadWrite, Immediate, Read],
        I_ATOMIC_CAS_IDX => [Lanes, Immediate, Read],
        I_ATOMIC_EXCH => [ReadWrite, Immediate, Read],
        STORE | I_ATOMIC_ADD | I_ATOMIC_MAX | I_ATOMIC_OR | F_ATOMIC_ADD | F_ATOMIC_MIN
        | F_ATOMIC_MAX | W_ATOMIC_ADD | W_ATOMIC_MAX | TILE_SUM | TILE_MAX => {
            [Read, Immediate, Read]
        }
        LANE_GET => [Write, Lanes, Read],
        LANE_SET => [Read, Lanes, Read],
        W_FROM_INT | W_TO_INT | W_TO_UINT | W_TO_DOUBLE | W_UNSIGNED_TO_DOUBLE
        | MOV | NEG | ABS | SQRT | LOG | EXP | FLOOR | FINITE | IS_NAN | NOT | INT | SHORT | BYTE
        | USHORT | FLOAT | U_CAST | U_TO_INT | LOG2 | ACOS | SIN | COS | ATAN | TAN | TANH | CBRT => [Write, Read, Immediate],
        MESH_EVAL_POSITION => [ReadWriteLanes, Lanes, Immediate],
        HASH_GRID_POINT_ID => [Write, Read, Read],
        HASH_GRID_QUERY_NEW => [Write, Lanes, Immediate],
        HASH_GRID_QUERY_NEXT => [Write, Read, Immediate],
        MESH_QUERY_POINT | MESH_QUERY_RAY | VOLUME_WORLD_TO_INDEX | VOLUME_SAMPLE_GRAD_F => {
            [WriteLanes, Lanes, Immediate]
        }
        INTERSECT_TRI_TRI => [Write, Lanes, Immediate],
        MESH_AABB_QUERY_NEW => [Write, Lanes, Immediate],
        MESH_AABB_QUERY_NEXT => [Write, Read, Immediate],
        W_ADD | W_SUB | W_MUL | W_AND | W_OR | W_XOR | W_SHL | W_SHR | W_UNSIGNED_SHR
        | W_EQ | W_LT | W_UNSIGNED_LT
        | ADD | SUB | MUL | DIV | POW | POW32 | MIN | MAX | EQ | NE | LT | LE | GT | GE | I_ADD
        | I_SUB | I_MUL | I_DIV | I_MOD | I_AND | I_OR | I_XOR | I_SHL | I_SHR | U_AND | U_OR
        | U_XOR | U_SHL | U_SHR => [Write, Read, Read],
    }
}

impl Instruction {
    /// Does the instruction read this virtual register, including a lane
    /// that can be selected dynamically?
    pub fn reads_register(&self, register: u32) -> bool {
        operands(self.code)
            .into_iter()
            .zip([self.dest, self.left, self.right])
            .any(|(kind, value)| match kind {
                Operand::Read | Operand::ReadWrite => register == value,
                Operand::Lanes | Operand::ReadWriteLanes => {
                    register.wrapping_sub(value >> 8) < (value & 255)
                }
                _ => false,
            })
    }
}

// Every written operand invalidates previous copy and constant facts.
// RNG_STEP writes two fields. Indirect lane writes may touch any component.
fn writes(ins: &Instruction, mut invalidate: impl FnMut(usize)) {
    for (kind, value) in operands(ins.code)
        .into_iter()
        .zip([ins.dest, ins.left, ins.right])
    {
        match kind {
            Operand::Write | Operand::ReadWrite => invalidate(value as usize),
            Operand::ReadWriteLanes | Operand::WriteLanes => {
                for lane in 0..(value & 255) {
                    invalidate(((value >> 8) + lane) as usize);
                }
            }
            Operand::Lanes if ins.code == Code::LANE_SET || ins.code == Code::I_ATOMIC_CAS_IDX => {
                for lane in 0..(value & 255) {
                    invalidate(((value >> 8) + lane) as usize);
                }
            }
            _ => {}
        }
    }
}

fn assign(ranges: &mut [Range], graph: &mut [Block]) -> (Vec<u32>, u32) {
    let mut slots = vec![0; ranges.len()];
    let mut next = 0;
    let mut pending = vec![];
    let mut budget = 4_000_000;
    for (id, r) in ranges.iter_mut().enumerate() {
        if !r.fixed {
            r.extend(id, graph, &mut budget);
        }
        if r.fixed {
            // Fixed lanes are numbered in source order, so overlapping
            // slices remain contiguous and agree on their intersection.
            slots[id] = next;
            next += 1;
        } else if r.first != usize::MAX {
            pending.push((r.first, id));
        }
    }
    pending.sort_unstable();
    let mut active = BTreeSet::new();
    let mut free = vec![];
    for (first, id) in pending {
        while matches!(active.first(),Some(&(end,_)) if end<first) {
            let (_, slot) = active.pop_first().unwrap();
            free.push(slot);
        }
        let slot = if let Some(slot) = free.pop() {
            slot
        } else {
            next += 1;
            next - 1
        };
        active.insert((ranges[id].last, slot));
        slots[id] = slot;
    }
    (slots, next.max(1))
}

/// Verify all source operands, reuse noninterfering slots, and verify the
/// rewritten code again. Branch addresses, storage indices and constants
/// are not registers. The serialized instruction count is unchanged.
pub fn allocate(
    code: &[Instruction],
    registers: u32,
    literals: usize,
    bindings: &[Layout],
) -> Result<(Vec<u32>, u32), String> {
    let mut words = Vec::with_capacity(code.len() * super::WORDS);
    for ins in code {
        words.extend(ins.words());
    }
    verify(&words, registers, literals, bindings)?;
    if registers > 131072 || code.len() > 131072 {
        return Ok((words, registers));
    }
    let (mut graph, at) = blocks(code);
    let mut ranges = Vec::with_capacity(registers as usize);
    ranges.resize_with(registers as usize, Range::new);
    for (pc, ins) in code.iter().enumerate() {
        let fields = [ins.dest, ins.left, ins.right];
        for (kind, value) in operands(ins.code).into_iter().zip(fields).rev() {
            match kind {
                Operand::Read | Operand::Write => {
                    ranges[value as usize].use_at(pc, at[pc], matches!(kind, Operand::Write))
                }
                Operand::ReadWrite => {
                    ranges[value as usize].use_at(pc, at[pc], false);
                    ranges[value as usize].use_at(pc, at[pc], true);
                }
                Operand::Lanes => {
                    let first = (value >> 8) as usize;
                    for r in &mut ranges[first..first + (value & 255) as usize] {
                        r.fixed = true;
                    }
                }
                Operand::WriteLanes => {
                    let first = (value >> 8) as usize;
                    for r in &mut ranges[first..first + (value & 255) as usize] {
                        r.fixed = true;
                    }
                }
                Operand::ReadWriteLanes => {
                    let first = (value >> 8) as usize;
                    for r in &mut ranges[first..first + (value & 255) as usize] {
                        r.fixed = true;
                    }
                }
                Operand::Immediate => {}
            }
        }
    }
    let (slots, count) = assign(&mut ranges, &mut graph);
    for (ins, word) in code.iter().zip(words.as_chunks_mut::<{ super::WORDS }>().0) {
        for (kind, value) in operands(ins.code).into_iter().zip(&mut word[1..]) {
            *value = match kind {
                Operand::Read | Operand::Write | Operand::ReadWrite => slots[*value as usize],
                Operand::Lanes => lanes(slots[(*value >> 8) as usize], *value & 255)?,
                Operand::WriteLanes => lanes(slots[(*value >> 8) as usize], *value & 255)?,
                Operand::ReadWriteLanes => lanes(slots[(*value >> 8) as usize], *value & 255)?,
                Operand::Immediate => *value,
            }
        }
    }
    verify(&words, count, literals, bindings)?;
    Ok((words, count))
}
