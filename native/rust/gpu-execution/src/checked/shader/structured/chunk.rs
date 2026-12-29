// SPDX-License-Identifier: AGPL-3.0-only
//! A workgroup evaluates independent terms of one logical worker's sum.
//! Preserve its serial FP64 addition order, output ownership and rollback.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Chunk {
    pub(super) slots: usize,
    pub(super) prefix: Vec<Inst>,
    pub(super) body: Vec<Section>,
    pub(super) suffix: Vec<Section>,
    pub(super) index: usize,
    pub(super) limit: usize,
    pub(super) step: usize,
    pub(super) positive: usize,
    pub(super) sum: usize,
    pub(super) term: usize,
}

// Only verified scalar instructions. Exclude atomics, indirect register
// writes, RNG and operations with hidden inputs or side effects.
fn destination([op, d, ..]: Inst) -> Option<u32> {
    (!matches!(op, STORE | BOUNDS | JUMP | BRANCH_ZERO)).then_some(d)
}

// Track registers definitely available at each join. A scratch register
// must be defined on every incoming path before it can be read. In
// particular, it cannot silently carry a value from the previous iteration.
fn independent(code: &[Inst], first: usize, unavailable: u128) -> Option<u128> {
    let mut missing = vec![0u128; code.len() + 1];
    missing[0] = unavailable;
    for (pc, &[op, d, a, b]) in code.iter().enumerate() {
        let mut mask = missing[pc];
        let reads = match op {
            TID | LITERAL | SIZE | JUMP => 0,
            BOUNDS => 1 << d,
            LOAD => 1 << b,
            STORE => (1 << d) | (1 << b),
            MOV | BRANCH_ZERO => 1 << a,
            ADD | SUB | MUL | DIV | MIN | MAX | EQ..=GE | I_ADD..=I_MOD => (1 << a) | (1 << b),
            _ => return None,
        };
        if reads & mask != 0 {
            return None;
        }
        if matches!(op, JUMP | BRANCH_ZERO) {
            let to = (d as usize).checked_sub(first)?;
            if to <= pc {
                return None;
            }
            *missing.get_mut(to)? |= mask;
        } else if let Some(reg) = destination(code[pc]) {
            mask &= !(1u128 << reg);
        }
        if op != JUMP {
            missing[pc + 1] |= mask;
        }
    }
    missing.last().copied()
}

impl Chunk {
    // Symbolically evaluate only the small integer prelude and epilogue.
    // The existing chunk verifier proves the induction, accumulator, and
    // that the suffix cannot read any loop scratch register.
    pub(super) fn plain_sum(&self, constants: &[f64], explicit_count: bool) -> bool {
        #[derive(Clone, Copy, PartialEq)]
        enum Expr {
            Zero,
            One,
            Width,
            Lane,
            Count,
            Begin,
            Next,
            End,
            Total,
            Unknown,
        }
        use Expr::*;
        let [body] = self.body.as_slice() else {
            return false;
        };
        let &[[MOV, copy, i, _], [BOUNDS, b, 0, 0], [LOAD, term, 0, index]] = body.block.as_slice()
        else {
            return false;
        };
        if i as usize != self.index || copy != b || copy != index || term as usize != self.term {
            return false;
        }
        let output = if explicit_count { 2 } else { 1 };
        let mut r = [Unknown; 96];
        let mut stored = false;
        for (phase, ops) in std::iter::once(self.prefix.as_slice())
            .chain(self.suffix.iter().map(|s| s.block.as_slice()))
            .enumerate()
        {
            if phase == 1 {
                if r[self.index] != Begin
                    || r[self.limit] != End
                    || r[self.sum] != Zero
                    || r[self.step] != One
                    || r[self.positive] != One
                {
                    return false;
                }
                r[self.index] = Unknown;
                r[self.sum] = Total;
            }
            for &[op, d, a, b] in ops {
                let (d, a, b) = (d as usize, a as usize, b as usize);
                // A constant-true branch falls through. The only permitted
                // jump is the final exit, after the result was stored.
                match op {
                    BRANCH_ZERO if r[a] == One => continue,
                    JUMP if phase > 0
                        && d as i32 == self.suffix.last().unwrap().next
                        && phase == self.suffix.len()
                        && stored =>
                    {
                        continue
                    }
                    BOUNDS if phase > 0 && a == output && b == 0 && r[d] == Lane => continue,
                    STORE if phase > 0 && a == output && r[b] == Lane && r[d] == Total => {
                        stored = true;
                        continue;
                    }
                    _ => {}
                }
                let value = match op {
                    // The prefix still has the original bytecode. Suffix
                    // sections have already folded small positive literals.
                    IMMEDIATE if a == 0 => Zero,
                    IMMEDIATE if a == 1 => One,
                    IMMEDIATE if a == 256 => Width,
                    LITERAL => match constants.get(a).copied() {
                        Some(x) if x.to_bits() == 0 => Zero,
                        Some(1.) => One,
                        Some(256.) => Width,
                        _ => return false,
                    },
                    LOAD if explicit_count && a == 1 && r[b] == Zero => Count,
                    SIZE if !explicit_count && a == 0 && b == 0 => Count,
                    TID => Lane,
                    MOV => r[a],
                    I_DIV if r[b] == One && matches!(r[a], Zero | Lane) => r[a],
                    I_MOD if r[a] == Lane && r[b] == One => Zero,
                    I_MUL if r[a] == Lane && r[b] == Width => Begin,
                    I_ADD if r[a] == Begin && r[b] == Width => Next,
                    I_ADD if r[a] == Begin && r[b] == Zero => Begin,
                    MIN if r[a] == Next && r[b] == Count => End,
                    EQ if r[a] == Zero && r[b] == Zero => One,
                    GT if r[a] == One && r[b] == Zero => One,
                    _ => return false,
                };
                r[d] = value;
            }
        }
        stored
    }

    pub(super) fn use_workgroup(&self, n: usize) -> bool {
        // A short, read-only dot product already has enough independent
        // workers on large grids. Avoid a barrier and a serial shared-memory
        // fold per group there. Keep cooperative stores and longer maps.
        let simple = matches!(self.body.as_slice(), [section]
            if section.block.len() <= 8 && section.block.iter().all(|op| op[0] != STORE));
        (32..=65_535).contains(&n) && (!simple || n < 1024)
    }

    pub(super) fn new(
        ops: &[Inst],
        slots: u32,
        head: usize,
        last: usize,
        sections: &[Section],
    ) -> Option<Self> {
        // Match a forward range, a single sum += term and the increment.
        if slots > 128 || ops.len() > 128 || head == 0 || last < head + 10 {
            return None;
        }
        let [GT, positive, step, _] = ops[head - 1] else {
            return None;
        };
        let [LT, cond, i, limit] = ops[head + 1] else {
            return None;
        };
        let [ADD, temp, sum, term] = ops[last - 3] else {
            return None;
        };
        let h = head as u32;
        if ops[head] != [BRANCH_ZERO, h + 3, positive, 0]
            || ops[head + 2] != [JUMP, h + 4, 0, 0]
            || ops[head + 3] != [GT, cond, i, limit]
            || ops[head + 4] != [BRANCH_ZERO, last as u32 + 1, cond, 0]
            || ops[last - 2] != [MOV, sum, temp, 0]
            || ops[last - 1] != [I_ADD, i, i, step]
            || [i, limit, step, positive, sum]
                .into_iter()
                .collect::<BTreeSet<_>>()
                .len()
                != 5
        {
            return None;
        }
        let prefix = &ops[..head];
        let body = &ops[head + 5..last - 3];
        let suffix = &ops[last + 1..ops.len() - 1];
        if prefix
            .iter()
            .any(|op| matches!(op[0], JUMP | BRANCH_ZERO | STORE))
        {
            return None;
        }
        independent(prefix, 0, 0)?;
        let mut scratch = (1u128 << cond) | (1u128 << temp);
        for reg in body.iter().copied().filter_map(destination) {
            if reg >= slots {
                return None;
            }
            scratch |= 1u128 << reg;
        }
        for reg in [i, limit, step, positive, sum] {
            if scratch & (1u128 << reg) != 0 {
                return None;
            }
        }
        if independent(body, head + 5, scratch | (1u128 << sum))? & (1u128 << term) != 0 {
            return None;
        }
        independent(suffix, last + 1, scratch | (1u128 << i))?;

        // Stores are allowed only at the induction index or a live copy
        // of it. No other iteration or pre/postlude may depend on that slot.
        let [MOV, copy, src, _] = body[0] else {
            return None;
        };
        if src != i {
            return None;
        }
        let mut copied = true;
        for &ins @ [op, _, slot, index] in &body[1..] {
            if op == LOAD || op == STORE {
                if suffix.iter().any(|x| x[0] == STORE && x[2] == slot) {
                    return None;
                }
                if body.iter().any(|x| x[0] == STORE && x[2] == slot)
                    && ((index != i && (!copied || index != copy))
                        || prefix
                            .iter()
                            .chain(suffix)
                            .any(|x| x[0] == LOAD && x[2] == slot))
                {
                    return None;
                }
            }
            copied &= destination(ins) != Some(copy);
        }
        // Reuse the verified branch targets. Cut off the loop guard and
        // serial accumulation, leaving the original acyclic sections.
        let pos = sections.iter().position(|s| s.first == h as i32 + 1)?;
        let loop_section = &sections[pos];
        let after = &sections[pos + 1..];
        let mut map: Vec<_> = loop_section
            .nested
            .iter()
            .filter(|s| s.first >= h as i32 + 6)
            .cloned()
            .collect();
        let tail = map.last_mut()?;
        tail.block.truncate(tail.block.len().checked_sub(4)?);
        if map.iter().map(|s| s.block.len()).sum::<usize>() != body.len() || after.is_empty() {
            return None;
        }
        Some(Self {
            slots: slots as usize,
            prefix: prefix.to_vec(),
            body: map,
            suffix: after.to_vec(),
            index: i as usize,
            limit: limit as usize,
            step: step as usize,
            positive: positive as usize,
            sum: sum as usize,
            term: term as usize,
        })
    }
}

#[cube(launch)]
pub(super) fn execute(
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    direct: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    #[comptime] slots: Vec<Source>,
    #[comptime] plan: Chunk,
) {
    let lane = UNIT_POS as usize;
    let owner = CUBE_POS as i32 + 1i32;
    let mut terms: Shared<[f64]> = Shared::new_slice(256usize);
    let mut r = Array::<f64>::new(comptime!(plan.slots));
    #[unroll]
    for j in 0..comptime!(plan.slots) {
        r[j] = 0.0f64;
    }
    let mut status = block(
        &mut r,
        bind,
        input,
        staged,
        tags,
        owner,
        partials,
        report,
        count,
        direct,
        indices,
        comptime!(slots.clone()),
        comptime!(plan.prefix.clone()),
    );
    let begin = r[comptime!(plan.index)];
    let end = r[comptime!(plan.limit)];
    let positive = r[comptime!(plan.positive)];
    let mut len = 0usize;
    if status == 0i32 {
        if positive != 0.0f64
            && r[comptime!(plan.step)] == 1.0f64
            && begin >= 0.0f64
            && begin <= 2147483647.0f64
            && begin.floor() == begin
            && end >= 0.0f64
            && end <= 2147483647.0f64
            && end.floor() == end
            && end - begin <= 256.0f64
        {
            len = (end - begin).max(0.0f64) as usize;
        } else {
            status = -1i32;
        }
    }
    let mut fuel = Array::<u32>::new(1usize);
    fuel[0usize] = 4096u32;
    for round in 0..2usize {
        let pos = lane + round * 128usize;
        let mut value = 0.0f64;
        if pos < len && status == 0i32 {
            r[comptime!(plan.index)] = begin + pos as f64;
            let result = region(
                &mut r,
                &mut fuel,
                bind,
                input,
                staged,
                tags,
                partials,
                report,
                count,
                owner,
                comptime!(plan.body[0].first),
                direct,
                indices,
                comptime!(slots.clone()),
                comptime!(plan.body.clone()),
            );
            if result == comptime!(plan.suffix[0].first) {
                value = r[comptime!(plan.term)];
            } else {
                status = -1i32;
            }
        }
        terms[pos] = value;
    }
    sync_cube();
    if lane == 0usize {
        if status == 0i32 {
            let mut total = r[comptime!(plan.sum)];
            for j in 0..len {
                total += terms[j];
            }
            r[comptime!(plan.sum)] = total;
            let result = region(
                &mut r,
                &mut fuel,
                bind,
                input,
                staged,
                tags,
                partials,
                report,
                count,
                owner,
                comptime!(plan.suffix[0].first),
                direct,
                indices,
                comptime!(slots.clone()),
                comptime!(plan.suffix.clone()),
            );
            if result != comptime!(plan.suffix.last().unwrap().next) {
                status = -1i32;
            }
        }
        report[1].fetch_add(1i32);
    }
    if status != 0i32 {
        report[0].fetch_max(status.abs().max(1i32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::{take_compiled_path, take_device_retry, Binding, CompiledPath, Program};

    // For each contiguous range, negate x in place and sum its original values.
    fn program() -> Vec<Inst> {
        vec![
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [I_MUL, 2, 0, 1],
            [I_ADD, 3, 2, 1],
            [SIZE, 4, 0, 0],
            [MIN, 3, 3, 4],
            [LITERAL, 4, 1, 0],
            [LITERAL, 5, 2, 0],
            [LITERAL, 6, 1, 0],
            [GT, 7, 5, 4],
            [BRANCH_ZERO, 13, 7, 0],
            [LT, 8, 2, 3],
            [JUMP, 14, 0, 0],
            [GT, 8, 2, 3],
            [BRANCH_ZERO, 24, 8, 0],
            [MOV, 8, 2, 0],
            [BOUNDS, 8, 0, 0],
            [LOAD, 9, 0, 8],
            [SUB, 10, 4, 9],
            [STORE, 10, 0, 8],
            [ADD, 10, 6, 9],
            [MOV, 6, 10, 0],
            [I_ADD, 2, 2, 5],
            [JUMP, 10, 0, 0],
            [STORE, 6, 1, 0],
            [END, 0, 0, 0],
        ]
    }

    #[test]
    fn amortize_cooperative_work_for_simple_sums() {
        let mut code = program();
        let schedule = |code: &[Inst]| {
            Structured::new(code.as_flattened(), 11)
                .unwrap()
                .chunk
                .unwrap()
        };
        let update = schedule(&code);
        assert!(!update.use_workgroup(31));
        assert!(update.use_workgroup(65_535));
        assert!(!update.use_workgroup(65_536));
        code[19] = [MOV, 9, 10, 0];
        let sum = schedule(&code);
        assert!(sum.use_workgroup(32));
        assert!(!sum.use_workgroup(1024));
    }

    #[test]
    fn reject_loop_carried_values_and_cross_iteration_writes() {
        let eligible = |code: &[Inst]| {
            Structured::new(code.as_flattened(), 11)
                .unwrap()
                .chunk
                .is_some()
        };
        assert!(eligible(&program()));
        for (pc, change) in [
            (17, [LOAD, 9, 0, 0]),   // read another iteration's output
            (18, [SUB, 10, 6, 9]),   // read running sum
            (18, [ADD, 10, 10, 9]),  // reuse prior scratch
            (18, [MOV, 8, 4, 0]),    // overwrite the copied index
            (19, [STORE, 10, 0, 0]), // shared destination
            (24, [STORE, 9, 1, 0]),  // use the last iteration's scratch
        ] {
            let mut code = program();
            code[pc] = change;
            assert!(!eligible(&code), "accepted change at {pc}");
        }
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn ordered_terms_tail_retry_and_rollback() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").expect("device").parse()?)?;
        let code = program();
        for width in [256, 257] {
            let constants = [width as f64, 0., 1.];
            let kernel =
                Program::new(11, code.as_flattened(), &constants).with_structured_shader(true);
            let values: Vec<f64> = [1e18, 1., -1e18, 3.]
                .into_iter()
                .cycle()
                .take(33 * width + 137)
                .collect();
            let sums: Vec<_> = values
                .chunks(width)
                .map(|row| row.iter().fold(0., |a, b| a + b))
                .collect();
            let mut x = device.upload(&values)?;
            for n in [33, 34] {
                let mut out = device.upload(&vec![-1f64; n])?;
                let result = kernel.execute(
                    &device,
                    34,
                    &mut [
                        Binding::Update(&mut x, 1, 1),
                        Binding::Update(&mut out, 1, 1),
                    ],
                );
                if n == 33 {
                    assert!(result.is_err());
                    assert_eq!(out.read()?, vec![-1.; n]);
                    assert_eq!(x.read()?, values);
                } else {
                    result?;
                    assert_eq!(take_device_retry().is_some(), width > 256);
                    if width == 256 {
                        assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
                    }
                    assert_eq!(out.read()?, sums);
                    assert_eq!(x.read()?, values.iter().map(|v| -v).collect::<Vec<_>>());
                    if width == 256 {
                        let before = device.stats();
                        kernel.execute(
                            &device,
                            34,
                            &mut [
                                Binding::Update(&mut x, 1, 1),
                                Binding::Update(&mut out, 1, 1),
                            ],
                        )?;
                        let after = device.stats();
                        assert_eq!(after.replay_hits, before.replay_hits + 1);
                        assert_eq!(after.d2h_count, before.d2h_count);
                        assert_eq!(after.dispatches, before.dispatches + 1);
                        assert_eq!(out.read()?, sums.iter().map(|v| -v).collect::<Vec<_>>());
                        assert_eq!(x.read()?, values);
                    }
                }
            }
        }
        Ok(())
    }
}
