// SPDX-License-Identifier: AGPL-3.0-only
//! Shape-specialized control flow for transactional shaders.
//!
//! The input is already verified. Lower nested sections to basic blocks,
//! propagate exact integer facts through both successors, then remove only
//! operations whose safety is independent of numerical array contents.
//! All memory side effects, ownership checks and original fuel costs remain.
use super::*;
use crate::checked::{expansion, Binding};
use execution_ir::HEADER;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Unknown,
    Integer(u32, u32),
}

impl Value {
    fn fixed(x: u32) -> Self {
        Self::Integer(x, x)
    }

    fn literal(x: f64) -> Self {
        if !x.is_sign_negative() && x <= i32::MAX as f64 && x == x.trunc() {
            Self::fixed(x as u32)
        } else {
            Self::Unknown
        }
    }

    fn constant(self) -> Option<u32> {
        match self {
            Self::Integer(lo, hi) if lo == hi => Some(lo),
            _ => None,
        }
    }

    fn within(self, bound: u32) -> bool {
        matches!(self, Self::Integer(_, hi) if hi < bound)
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Integer(a, b), Self::Integer(c, d)) => Self::Integer(a.min(c), b.max(d)),
            _ => Self::Unknown,
        }
    }

    fn binary(self, op: u32, rhs: Self) -> Self {
        let (Self::Integer(a, b), Self::Integer(c, d)) = (self, rhs) else {
            return Self::Unknown;
        };
        let zero = Self::fixed(0);
        let one = Self::fixed(1);
        match op {
            I_ADD if b <= i32::MAX as u32 - d => Self::Integer(a + c, b + d),
            I_SUB if a >= d => Self::Integer(a - d, b - c),
            I_MUL if u64::from(b) * u64::from(d) <= i32::MAX as u64 => Self::Integer(a * c, b * d),
            I_DIV if c > 0 => Self::Integer(a / d, b / c),
            I_MOD if c > 0 && a == b && c == d => Self::fixed(a % c),
            I_MOD if c > 0 => Self::Integer(0, b.min(d - 1)),
            MIN => Self::Integer(a.min(c), b.min(d)),
            MAX => Self::Integer(a.max(c), b.max(d)),
            EQ if a == b && a == c && a == d => one,
            NE if a == b && a == c && a == d => zero,
            EQ if b < c || d < a => zero,
            NE if b < c || d < a => one,
            LT if b < c => one,
            LT if a >= d => zero,
            LE if b <= c => one,
            LE if a > d => zero,
            GE if a >= d => one,
            GE if b < c => zero,
            GT if a > d => one,
            GT if b <= c => zero,
            EQ..=GE => Self::Integer(0, 1),
            _ => Self::Unknown,
        }
    }
}

// Scalar payloads are only specialized when exactly representable.
// No array value, pointer or index-table contents enter this analysis.
#[derive(PartialEq, Eq)]
struct Signature {
    workers: u32,
    axes: Vec<[u32; 3]>,
    scalars: Vec<Value>,
}

impl Signature {
    fn new(n: usize, bindings: &[Binding<'_>], table: &[u32]) -> Self {
        let mut axes = Vec::with_capacity(bindings.len());
        let mut scalars = Vec::with_capacity(bindings.len());
        for (arg, h) in bindings.iter().zip(table.as_chunks::<HEADER>().0) {
            axes.push([h[4], h[5], h[6]]);
            scalars.push(match arg {
                Binding::Scalar(x) => Value::literal(*x),
                _ => Value::Unknown,
            });
        }
        Self {
            workers: n as u32,
            axes,
            scalars,
        }
    }
}

#[derive(Default)]
pub(in crate::checked) struct Cache(Mutex<Option<(Signature, Structured)>>);

impl Cache {
    pub(in crate::checked) fn specialize(
        &self,
        base: &Structured,
        n: usize,
        bindings: &[Binding<'_>],
        table: &[u32],
    ) -> Option<Structured> {
        if !base.large
            || n == 0
            || n > i32::MAX as usize
            || base.chunk.is_some()
            || base.tile.is_some()
        {
            return None;
        }
        let key = Signature::new(n, bindings, table);
        let mut cache = self.0.lock().ok()?;
        if let Some((current, compiled)) = cache.as_ref() {
            if current == &key {
                expansion::note("flow_cache_hit");
                return Some(compiled.clone());
            }
            expansion::note("flow_rebind");
        }
        let graph = Graph::build(base, &key)?;
        let mut compiled = base.clone();
        let mut sections = base.body.sections.to_vec();
        graph.lower(&mut sections, &key);
        compiled.body.hash = cubecl::hash::StableHasher::hash_one(&sections);
        compiled.body.sections = sections.into();
        expansion::note("flow_compiled");
        *cache = Some((key, compiled.clone()));
        Some(compiled)
    }
}

struct Block<'a> {
    source: &'a Section,
    entry: Option<Vec<Value>>,
    queued: bool,
}

struct Graph<'a> {
    blocks: BTreeMap<i32, Block<'a>>,
}

impl<'a> Graph<'a> {
    fn flatten(&mut self, sections: &'a [Section]) {
        for section in sections {
            if section.nested.is_empty() {
                self.blocks.insert(
                    section.first,
                    Block {
                        source: section,
                        entry: None,
                        queued: false,
                    },
                );
            } else {
                self.flatten(&section.nested);
            }
        }
    }

    fn build(base: &'a Structured, key: &Signature) -> Option<Self> {
        let mut graph = Self {
            blocks: BTreeMap::new(),
        };
        graph.flatten(&base.body.sections);
        let start = graph.blocks.get_mut(&1)?;
        start.entry = Some(vec![Value::Unknown; base.slots]);
        let mut pending = VecDeque::from([1]);
        let mut budget = graph.blocks.len() * 8;
        while let Some(first) = pending.pop_front() {
            budget = budget.checked_sub(1)?;
            let block = graph.blocks.get_mut(&first)?;
            block.queued = false;
            let mut state = block.entry.clone()?;
            let mut edges = [Some(block.source.next), None];
            for &op in &block.source.block {
                match op[0] {
                    RETRY_ORIGINAL => edges = [None, None],
                    JUMP => edges = [Some(op[1] as i32), None],
                    BRANCH_ZERO => {
                        let value = state[op[2] as usize];
                        match value {
                            Value::Integer(0, 0) => edges = [Some(op[1] as i32), None],
                            Value::Integer(lo, _) if lo > 0 => {}
                            _ => edges[1] = Some(op[1] as i32),
                        }
                    }
                    _ => {
                        transfer(op, &mut state, key);
                    }
                }
            }
            for next in edges.into_iter().flatten() {
                if next == base.finish {
                    continue;
                }
                let successor = graph.blocks.get_mut(&next)?;
                let mut changed = false;
                if let Some(entry) = &mut successor.entry {
                    for (old, &new) in entry.iter_mut().zip(&state) {
                        if *old != new {
                            // Widen a loop-carried range immediately. This
                            // must terminate even for data-dependent loops.
                            let joined = if next <= first {
                                Value::Unknown
                            } else {
                                old.join(new)
                            };
                            changed |= *old != joined;
                            *old = joined;
                        }
                    }
                } else {
                    successor.entry = Some(state.clone());
                    changed = true;
                }
                if changed && !successor.queued {
                    pending.push_back(next);
                    successor.queued = true;
                }
            }
        }
        Some(graph)
    }

    fn lower(&self, sections: &mut [Section], key: &Signature) {
        for section in sections {
            if !section.nested.is_empty() {
                self.lower(&mut section.nested, key);
                continue;
            }
            let block = &self.blocks[&section.first];
            let Some(mut state) = block.entry.clone() else {
                // An unreachable block cannot spend fuel. Keep the label so
                // that runtime loop exits still use original PC numbers.
                section.block.clear();
                continue;
            };
            let mut body = Vec::with_capacity(section.block.len());
            for &op in &section.block {
                if let Some(new) = transfer(op, &mut state, key) {
                    body.push(new);
                }
            }
            eliminate_dead_definitions(&mut body, state.len());
            section.block = body;
        }
    }
}

fn transfer(op: Inst, state: &mut [Value], key: &Signature) -> Option<Inst> {
    let [code, dst, left, right] = op;
    let (d, a, b) = (dst as usize, left as usize, right as usize);
    let value = match code {
        IMMEDIATE => Value::fixed(left),
        TID => Value::Integer(0, key.workers - 1),
        SIZE => Value::fixed(key.axes[a][b]),
        LOAD if state[b].constant() == Some(0) => key.scalars[a],
        BOUNDS => return (!state[d].within(key.axes[a][b])).then_some(op),
        BRANCH_ZERO => {
            return match state[a] {
                Value::Integer(0, 0) => Some([JUMP, dst, 0, 0]),
                Value::Integer(lo, _) if lo > 0 => None,
                _ => Some(op),
            };
        }
        MOV => state[a],
        NOT => match state[a] {
            Value::Integer(0, 0) => Value::fixed(1),
            Value::Integer(lo, _) if lo > 0 => Value::fixed(0),
            _ => Value::Integer(0, 1),
        },
        FINITE | IS_NAN => Value::Integer(0, 1),
        MIN..=I_MOD => state[a].binary(code, state[b]),
        LITERAL
        | LOAD
        | NEG
        | ABS
        | SQRT
        | LOG
        | FLOOR
        | POW32
        | INT
        | SHORT
        | BYTE
        | USHORT
        | FLOAT
        | ADD..=POW
        | I_AND..=I_SHR
        | U_CAST..=U_SHR
        | W_FROM_INT
        | W_ADD
        | W_SUB
        | LANE_GET => Value::Unknown,
        STORE | PACKET_MIN | PACKET_MAX | PACKET_SUM | PACKET_REDUCE | F_ATOMIC_ADD
        | W_ATOMIC_ADD | JUMP | RETRY_ORIGINAL => return Some(op),
        // Atomics returning a value, random state and dynamic vector writes
        // may invalidate several registers. Never infer a layout through one.
        _ => {
            state.fill(Value::Unknown);
            return Some(op);
        }
    };
    state[d] = value;
    if let Some(x) = value.constant() {
        // A proven scalar load always names the sole immutable element.
        return Some([IMMEDIATE, dst, x, 0]);
    }
    if matches!(value, Value::Integer(..)) {
        // On a proven nonnegative i32 interval the overflow check is redundant.
        // Retain the FP64 operation, including its evaluation order.
        let simple = match code {
            I_ADD => ADD,
            I_SUB => SUB,
            I_MUL => MUL,
            _ => return Some(op),
        };
        return Some([simple, dst, left, right]);
    }
    Some(op)
}

// Build local use-def chains. Every live-out register is a root, as is every
// memory access, guard and possibly fallible instruction. Do not merge floating
// expressions, which could change contraction or NaN propagation.
fn eliminate_dead_definitions(body: &mut Vec<Inst>, registers: usize) {
    let mut live = vec![true; registers];
    let mut keep = vec![true; body.len()];
    for (pos, &[code, d, a, b]) in body.iter().enumerate().rev() {
        let (d, a, b) = (d as usize, a as usize, b as usize);
        let uses = match code {
            IMMEDIATE | LITERAL | SIZE | TID => 0,
            MOV | NOT | NEG | ABS | SQRT | FINITE | IS_NAN | FLOAT | FLOOR => 1,
            ADD..=DIV | MIN..=GE => 2,
            BRANCH_ZERO => {
                live[a] = true;
                continue;
            }
            BOUNDS => {
                live[d] = true;
                continue;
            }
            STORE | PACKET_MIN | PACKET_MAX | PACKET_SUM | PACKET_REDUCE | F_ATOMIC_ADD
            | W_ATOMIC_ADD => {
                live[d] = true;
                live[b] = true;
                continue;
            }
            LOAD => {
                live[d] = false;
                live[b] = true;
                continue;
            }
            JUMP | RETRY_ORIGINAL => continue,
            _ => {
                live.fill(true);
                continue;
            }
        };
        if !live[d] {
            keep[pos] = false;
            continue;
        }
        live[d] = false;
        if uses >= 1 {
            live[a] = true;
        }
        if uses == 2 {
            live[b] = true;
        }
    }
    let mut flags = keep.into_iter();
    body.retain(|_| flags.next().expect("one liveness decision per instruction"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::{Program, ShaderBudget};

    #[test]
    fn nonnegative_range_proofs_refuse_overflow_and_bad_divisors() {
        let n = Value::Integer(0, 262_143);
        assert_eq!(n.binary(I_MUL, Value::fixed(3)), Value::Integer(0, 786_429));
        assert_eq!(n.binary(I_MUL, Value::fixed(65536)), Value::Unknown);
        assert_eq!(n.binary(I_DIV, Value::Integer(0, 1)), Value::Unknown);
        assert_eq!(n.binary(I_SUB, Value::fixed(1)), Value::Unknown);
        for value in [-0., -1., f64::NAN, 0.5, 2147483648.] {
            assert_eq!(Value::literal(value), Value::Unknown);
        }
    }

    #[test]
    fn loop_carried_definitions_keep_their_guards() {
        let code = [
            [LITERAL, 0, 0, 0],
            [LITERAL, 1, 1, 0],
            [LITERAL, 2, 2, 0],
            [LT, 3, 0, 2],
            [BRANCH_ZERO, 8, 3, 0],
            [BOUNDS, 0, 0, 0],
            [I_ADD, 0, 0, 1],
            [JUMP, 3, 0, 0],
            [END, 0, 0, 0],
        ];
        let shader = Structured::lower(code.as_flattened(), 4, &[0., 1., 5.]).unwrap();
        let key = Signature {
            workers: 1,
            axes: vec![[1, 0, 0]],
            scalars: vec![Value::Unknown],
        };
        let graph = Graph::build(&shader, &key).unwrap();
        let mut sections = shader.body.sections.to_vec();
        graph.lower(&mut sections, &key);
        let mut found = false;
        for section in sections {
            for inner in section.nested {
                found |= inner.block.contains(&[BOUNDS, 0, 0, 0]);
            }
        }
        assert!(found);
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn specialization_rebinds_shapes_scalars_and_extents() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let mut code = vec![
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [LOAD, 2, 0, 1],
            [BRANCH_ZERO, 7, 2, 0],
            [BOUNDS, 0, 1, 0],
            [LOAD, 3, 1, 0],
            [JUMP, 8, 0, 0],
            [SIZE, 3, 1, 0],
            [STORE, 3, 2, 0],
        ];
        // Exercise the large shader policy without exceeding its fuel budget.
        for _ in 0..25 {
            code.push([MOV, 1, 3, 0]);
        }
        code.push([END, 0, 0, 0]);
        let program = Program::new(4, code.as_flattened(), &[0.])
            .with_structured_shader_budget(ShaderBudget::Large);
        for (len, flag, workers) in [(5, 0., 7), (5, 1., 7), (7, 1., 7), (7, 0., 5), (7, 1., 5)] {
            let input = device.upload(&vec![44.; len])?;
            let mut output = device.upload(&[17.; 7])?;
            let result = program.execute(
                &device,
                workers,
                &mut [
                    Binding::Scalar(flag),
                    Binding::Input(&input, 1, 1),
                    Binding::Update(&mut output, 1, 1),
                ],
            );
            if flag == 1. && workers > len {
                assert!(result.is_err());
                assert_eq!(output.read()?, [17.; 7]);
            } else {
                result?;
                let mut expected = [17.; 7];
                expected[..workers].fill(if flag == 0. { len as f64 } else { 44. });
                assert_eq!(output.read()?, expected);
            }
        }
        Ok(())
    }
}
