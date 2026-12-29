// SPDX-License-Identifier: AGPL-3.0-only
//! Lower a small verified program into nested blocks at shader expansion
//! time. Backedges can only return to the beginning of their own loop.
//! Forward exits may leave any number of enclosing loops. No operation
//! or branch target is loaded from an instruction buffer on the device.
use super::*;
mod bins;
mod chunk;
pub(in crate::checked) mod flow;
#[cfg(test)]
mod guard_tests;
mod partial;
mod replay;
#[cfg(feature = "vulkan")]
pub use replay::batch;
pub(in crate::checked) use replay::{Key, Replay};
mod tile;

use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

// The interpreter's non-spatial packet stride fixes FP64 parenthesization.
// Compiled reductions need the logical boundaries, never the register bank.
fn packet_window(window: u32) -> usize {
    super::super::BANK_SLOTS / (window as usize + 2 + 2 * execution_ir::PACKET)
}

// Repeated contributions reuse the evaluator's ordered
// packet fold. This sentinel is never written to an ownership tag.
const EXTREMA: i32 = 0;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Section {
    // Targets are one based. Zero means fallthrough and negatives are errors.
    first: i32,
    next: i32,
    cost: u32,
    block: Vec<Inst>,
    nested: Vec<Section>,
}

// CubeCL clones and hashes its compile-time arguments when it looks
// up a kernel. Share the immutable tree and compute its hash once.
// Equality still compares the complete program on a hash collision.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Body {
    hash: u128,
    sections: Arc<[Section]>,
}

impl Hash for Body {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u128(self.hash);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(in crate::checked) struct Structured {
    slots: usize,
    guarded: bool,
    separate_products: bool,
    short_tiles: bool,
    typed: bool,
    affine: bool,
    large: bool,
    fuel: u32,
    body: Body,
    finish: i32,
    chunk: Option<chunk::Chunk>,
    tile: Option<usize>,
    overwrite: Vec<usize>,
    scatter: Option<usize>,
    packet: Option<(usize, i32)>,
    other_destinations: Vec<usize>,
    counter: Option<u32>,
}

impl Structured {
    // Existing single-window shaders may contract products. Only launches
    // previously routed through the packet interpreter require a rounding
    // boundary. Keep the choice in the shader key, including graph capture.
    fn packet_launch(&self, multiple: bool) -> Self {
        let mut plan = self.clone();
        plan.separate_products = multiple;
        plan
    }

    // The destination extent proposes a grouping, never a proof. The
    // checked trial still verifies every destination before publication.
    // Replay keys include both the input count and all binding shapes.
    fn tile_launch(&self, n: usize, capacity: usize, outputs: usize) -> Self {
        let mut plan = self.packet_launch(n > capacity);
        // Below a full workgroup favour the existing padded 256-wide path.
        plan.short_tiles = n >= 256 && outputs == n.div_ceil(32);
        // Both forms previously retried in the interpreter even within
        // one packet window. Preserve the product rounding in that case.
        plan.separate_products |= plan.short_tiles || self.counter.is_some();
        plan
    }

    // Invoked at code generation only, after analysis of the original IR.
    fn sections(&self) -> Vec<Section> {
        fn separate(blocks: &mut [Section]) {
            for block in blocks {
                for op in &mut block.block {
                    if op[0] == MUL {
                        op[0] = PACKET_PRODUCT;
                    }
                }
                separate(&mut block.nested);
            }
        }
        let mut sections = self.body.sections.to_vec();
        if self.separate_products {
            separate(&mut sections);
        }
        sections
    }

    /// Called only on verified code. Bound compilation and register cost
    /// independently of the dynamic loop trip counts.
    #[cfg(test)]
    fn new(code: &[u32], slots: u32) -> Option<Self> {
        Self::compile(code, slots, &[])
    }

    #[cfg(test)]
    fn compile(code: &[u32], slots: u32, constants: &[f64]) -> Option<Self> {
        Self::lower(code, slots, constants).ok()
    }

    pub(in crate::checked) fn lower(
        code: &[u32],
        slots: u32,
        constants: &[f64],
    ) -> std::result::Result<Self, &'static str> {
        let (ops, tail) = code.as_chunks::<WORDS>();
        let expanded = std::env::var("GPU_EXECUTION_EXTENDED_SHADER").as_deref() == Ok("on");
        let slot_limit = if expanded { 256 } else { 96 };
        let length_limit = if expanded { 4096 } else { 2560 };
        if !tail.is_empty() || ops.len() < 2 || ops.last().is_none_or(|op| op[0] != END) {
            return Err("compiler_program_format");
        }
        if slots > slot_limit {
            return Err("compiler_register_limit");
        }
        if ops.len() > length_limit {
            return Err("compiler_instruction_limit");
        }
        // pow64 expands to a sizeable polynomial and special cases.
        if ops.iter().filter(|op| matches!(op[0], POW | POW32)).count() > 2 {
            return Err("compiler_pow_limit");
        }
        if ops.iter().filter(|op| op[0] == LOG).count() > 4 {
            return Err("compiler_log_limit");
        }
        let finish = ops.len() - 1;
        let mut starts = BTreeSet::from([0, finish]);
        let mut loops = Vec::new();
        let mut tile = None;
        let mut counter = None;
        let mut scatter = None;
        let mut packet = None;
        let mut other_destinations = Vec::new();
        let mut products = false;
        let mut guarded = false;
        for (pc, &[op, d, ..]) in ops[..finish].iter().enumerate() {
            products |= op == MUL;
            match op {
                TID
                | LITERAL
                | MOV
                | SIZE
                | BOUNDS
                | LOAD
                | STORE
                | NEG
                | ABS
                | SQRT
                | LOG
                | FLOOR
                | POW32
                | FINITE
                | IS_NAN
                | W_FROM_INT
                | W_ADD
                | W_SUB
                | NOT
                | ADD
                | SUB
                | MUL
                | DIV
                | POW
                | MIN
                | MAX
                | EQ
                | NE
                | LT
                | LE
                | GT
                | GE
                | I_ADD
                | I_SUB
                | I_MUL
                | I_DIV
                | I_MOD
                | I_AND
                | I_OR
                | I_XOR
                | I_SHL
                | I_SHR
                | BYTE
                | INT
                | SHORT
                | USHORT
                | FLOAT
                | LANE_GET
                | LANE_SET
                | U_CAST..=U_SHR
                | I_ATOMIC_OR
                | I_ATOMIC_ADD
                | I_ATOMIC_LOAD
                | I_ATOMIC_CAS
                | I_ATOMIC_EXCH
                | I_ATOMIC_MAX
                | I_FETCH_INC
                | RNG_INIT
                | RNG_INIT_ONE
                | RNG_STEP => {}
                // Inlining exp64 can change contraction on some drivers.
                // A guarded block exits into a full transactional retry. An
                // unconditional exponential goes straight to the evaluator.
                EXP if starts.len() > 2 => guarded = true,
                EXP => return Err("compiler_unconditional_exp"),
                // An isolated final scatter uses the same segmented fold
                // as the interpreter, with one packet entry per worker.
                F_ATOMIC_ADD | F_ATOMIC_MIN | F_ATOMIC_MAX => {
                    let slot = ops[pc][2];
                    if op != F_ATOMIC_ADD
                        || pc + 1 != finish
                        || !loops.is_empty()
                        || tile.is_some()
                        || packet.is_some()
                        || counter.is_some()
                        || ops.iter().any(|x| {
                            matches!(x[0], LOAD | STORE) && x[2] == slot
                                || matches!(x[0], BRANCH_ZERO | JUMP) && x[1] as usize == finish
                        })
                    {
                        let mode = match op {
                            F_ATOMIC_MAX => execution_ir::MAXIMUM,
                            F_ATOMIC_MIN => EXTREMA,
                            _ => execution_ir::SUM,
                        };
                        if let Some((previous, _)) = packet.replace((slot as usize, mode)) {
                            // The stream encoding stores absolute addresses
                            // in the checked staging allocation. Destinations
                            // in different bindings require a joint sort.
                            if previous != slot as usize
                                && !other_destinations.contains(&(slot as usize))
                            {
                                other_destinations.push(slot as usize);
                            }
                            packet = Some((previous, EXTREMA));
                        }
                    } else {
                        scatter = Some(slot as usize);
                    }
                }
                W_ATOMIC_ADD => {
                    let slot = ops[pc][2];
                    if counter.replace(slot).is_some()
                        || ops
                            .iter()
                            .any(|x| matches!(x[0], LOAD | STORE) && x[2] == slot)
                    {
                        return Err("compiler_word_atomic_conflict");
                    }
                }
                TILE_SUM => {
                    if tile.replace((pc, ops[pc][2])).is_some() || slots > 46 {
                        return Err("compiler_tile_count_or_registers");
                    }
                }
                BRANCH_ZERO | JUMP => {
                    let dest = d as usize;
                    if dest > finish || dest == pc {
                        return Err("compiler_branch_destination");
                    }
                    if dest < pc {
                        if op != JUMP || loops.len() >= 8 {
                            return Err("compiler_loop_form_or_depth");
                        }
                        loops.push((dest, pc));
                    }
                    starts.insert(dest);
                    starts.insert(pc + 1);
                }
                _ => return Err("compiler_unsupported_opcode"),
            }
        }
        // Only one contribution per worker, with a dedicated destination.
        // Reject loops around the reduction and any other data access to it.
        if guarded && tile.is_some() {
            return Err("compiler_guarded_tile");
        }
        if let Some((pc, slot)) = tile {
            // A separate integer counter uses the existing checked
            // lane-zero update. Multiple contributors retry the whole
            // launch, including the tile and any ordinary writes.
            if counter == Some(slot)
                || loops.iter().any(|&(a, b)| a <= pc && pc <= b)
                || ops
                    .iter()
                    .any(|op| matches!(op[0], LOAD | STORE) && op[2] == slot)
            {
                return Err("compiler_tile_dependency");
            }
        }
        if packet.is_some() && (counter.is_some() || scatter.is_some() || tile.is_some()) {
            return Err("compiler_mixed_reductions");
        }
        if starts.len() > if expanded { 640 } else { 320 } {
            return Err("compiler_block_limit");
        }
        for &(head, last) in &loops {
            // A branch entering the middle would skip the loop guard.
            for (pc, &[op, to, ..]) in ops.iter().enumerate() {
                if matches!(op, BRANCH_ZERO | JUMP)
                    && !(head..=last).contains(&pc)
                    && (head + 1..=last).contains(&(to as usize))
                {
                    return Err("compiler_loop_entry");
                }
            }
        }
        let large = (loops.is_empty() && (ops.len() >= 32 || starts.len() > 6))
            || slots > 48
            || ops.len() > 320
            || loops.len() > 4
            || starts.len() > 40;
        // A 256-element chunk can take more than one quantum even with a
        // short loop body. Keep the same hard cap as the large shader path.
        let stream = packet.is_some_and(|(_, mode)| mode == EXTREMA);
        let fuel = if stream {
            execution_ir::QUANTUM
        } else if large || super::super::program::chunked_loop(code) {
            8 * execution_ir::QUANTUM
        } else {
            execution_ir::QUANTUM
        };
        let starts: Vec<_> = starts.into_iter().collect();
        let mut sections = Vec::new();
        for pair in starts.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            let mut body = ops[from..to].to_vec();
            if let Some(exit) = body.iter().position(|op| op[0] == EXP) {
                body.truncate(exit + 1);
                body[exit] = [RETRY_ORIGINAL, 0, 0, 0];
            }
            // Fold a literal vector component into a register move within
            // its basic block. No branch can bypass the literal here.
            for i in 1..body.len() {
                let [op, d, vector, index] = body[i];
                if matches!(op, LANE_GET | LANE_SET) {
                    // A read/modify/write may compute the new component
                    // between the literal index and the write. Stop at any
                    // possible clobber, including an unfurled vector write.
                    let literal = body[..i].iter().rev().find(|&&[code, dst, ..]| {
                        !matches!(
                            code,
                            TID | LITERAL
                                | SIZE
                                | LOAD
                                | BOUNDS
                                | MOV
                                | NEG
                                | ABS
                                | SQRT
                                | FINITE
                                | NOT
                                | ADD..=I_MOD
                        ) || (dst == index && code != BOUNDS)
                    });
                    let Some(&[LITERAL, _, literal, _]) = literal else {
                        continue;
                    };
                    if let Some(&v) = constants.get(literal as usize) {
                        let lane = v as u32;
                        if lane < vector % 256 && v == lane as f64 {
                            let component = vector / 256 + lane;
                            body[i] = if op == LANE_SET {
                                [MOV, component, d, 0]
                            } else {
                                [MOV, d, component, 0]
                            };
                        }
                    }
                }
            }
            for op in &mut body {
                if stream && matches!(op[0], F_ATOMIC_MIN | F_ATOMIC_MAX | F_ATOMIC_ADD) {
                    op[0] = match op[0] {
                        F_ATOMIC_MIN => PACKET_MIN,
                        F_ATOMIC_MAX => PACKET_MAX,
                        _ => PACKET_SUM,
                    };
                } else if packet.is_some() && matches!(op[0], F_ATOMIC_ADD | F_ATOMIC_MAX) {
                    op[0] = PACKET_REDUCE;
                }
                // Allow constant folding of small integer loop bounds and
                // indices. Keep signed zero and all other FP64 bits intact.
                if op[0] == LITERAL {
                    if let Some(&value) = constants.get(op[2] as usize) {
                        let integer = value as u16;
                        if value.to_bits() == f64::from(integer).to_bits() {
                            *op = [IMMEDIATE, op[1], integer as u32, 0];
                        }
                    }
                }
            }
            let [op, dest, ..] = body.last_mut().ok_or("compiler_empty_block")?;
            if matches!(*op, BRANCH_ZERO | JUMP) {
                *dest += 1;
            }
            // Save the value and destination in two private registers.
            // Branch targets still use original instruction positions.
            if let Some((pc, _)) = tile.filter(|(pc, _)| (from..to).contains(pc)) {
                let [_, value, _, dest] = ops[pc];
                body.splice(
                    pc - from..=pc - from,
                    [[MOV, slots, value, 0], [MOV, slots + 1, dest, 0]],
                );
            }
            sections.push(Section {
                first: (from + 1) as i32,
                next: (to + 1) as i32,
                cost: body.len() as u32,
                block: body,
                nested: vec![],
            });
            let [op, d, ..] = ops[to - 1];
            if op == JUMP && (d as usize) < to - 1 {
                let first = d as i32 + 1;
                let mut idx = sections
                    .len()
                    .checked_sub(1)
                    .ok_or("compiler_loop_nesting")?;
                while sections[idx].first != first {
                    idx = idx.checked_sub(1).ok_or("compiler_loop_nesting")?;
                }
                let nested = sections.split_off(idx);
                sections.push(Section {
                    first,
                    next: (to + 1) as i32,
                    cost: 0,
                    block: vec![],
                    nested,
                });
            }
        }
        // When forcing the expanded compiler, ordinary programs that
        // would otherwise use the evaluator must also keep its MUL
        // rounding boundary. The short-tile and scatter paths select
        // their arithmetic separately at launch.
        let strict_map = products
            && scatter.is_none()
            && tile.is_none()
            && counter.is_none()
            && packet.is_none()
            && std::env::var("GPU_EXECUTION_STRUCTURED_SHADER").as_deref() == Ok("large");
        Ok(Self {
            // A write-only slot with an unavoidable store can skip its
            // snapshot if every access also passes the lane check at runtime.
            overwrite: ops
                .iter()
                .enumerate()
                .filter_map(|(pc, &[op, _, slot, _])| {
                    (op == STORE
                        && !ops.iter().any(|x| {
                            x[2] == slot && (x[0] == LOAD || execution_ir::packet_atomic(x[0]))
                        })
                        && !ops[..pc]
                            .iter()
                            .any(|x| matches!(x[0], JUMP | BRANCH_ZERO) && x[1] as usize > pc))
                    .then_some(slot as usize)
                })
                .collect(),
            slots: slots as usize,
            affine: slots <= 96
                && finish <= 1536
                && !guarded
                && packet.is_none()
                && scatter.is_none()
                && counter.is_none()
                && tile.is_none()
                && std::env::var("GPU_EXECUTION_CONTRACT").as_deref() == Ok("affine")
                && replay::typed::eligible(&sections),
            typed: !strict_map
                && slots <= 32
                && !guarded
                && packet.is_none()
                && scatter.is_none()
                && counter.is_none()
                && tile.is_none()
                && std::env::var("GPU_EXECUTION_TYPED_REPLAY").as_deref() == Ok("on")
                && replay::typed::eligible(&sections),
            guarded,
            // These streams previously ran in the evaluator, which rounds
            // each multiplication independently of subsequent additions.
            separate_products: strict_map || !other_destinations.is_empty(),
            short_tiles: false,
            large,
            fuel: if packet.is_some() || scatter.is_some() {
                execution_ir::QUANTUM
            } else {
                fuel
            },
            packet,
            other_destinations,
            counter,
            scatter,
            tile: tile.map(|(_, slot)| slot as usize),
            chunk: match loops.as_slice() {
                &[(head, last)]
                    if !guarded && tile.is_none() && packet.is_none() && fuel >= 32_768 =>
                {
                    chunk::Chunk::new(ops, slots, head, last, &sections)
                }
                _ => None,
            },
            body: Body {
                hash: cubecl::hash::StableHasher::hash_one(&sections),
                sections: sections.into(),
            },
            finish: (finish + 1) as i32,
        })
    }

    pub(in crate::checked) fn enabled(&self, mode: crate::checked::ShaderBudget) -> bool {
        use crate::checked::ShaderBudget;
        match mode {
            ShaderBudget::Disabled => false,
            ShaderBudget::Compact => !self.large,
            ShaderBudget::Large => true,
        }
    }
    // Exact aliases share the owner's staged storage and tags. The caller
    // excludes every reduction destination from the alias set. Other packet
    // operands can therefore use the same transactional checks as maps.
    pub(in crate::checked) fn allows_aliases(&self) -> bool {
        self.tile.is_none() && self.chunk.is_none() && self.scatter.is_none()
    }

    pub(in crate::checked) fn overwrites(&self, slot: usize) -> bool {
        self.overwrite.contains(&slot)
    }

    pub(in crate::checked) fn supports(&self, device: &Device, n: usize, window: u32) -> bool {
        let Some(gpu) = device.accelerator() else {
            return false;
        };
        if gpu.storage_bindings < 11 {
            return false;
        }
        let capacity = packet_window(window);
        if self.tile.is_none() {
            return self.scatter.is_none() || capacity > 0;
        }
        let hw = &gpu.client.properties().hardware;
        // A workgroup may contain at most one packet boundary.
        hw.max_units_per_cube >= 256 && hw.max_cube_dim.0 >= 256 && n > 32 && capacity >= 256
    }

    pub(in crate::checked) fn unsupported(
        &self,
        device: &Device,
        n: usize,
        window: u32,
    ) -> &'static str {
        let Some(gpu) = device.accelerator() else {
            return "compiler_no_device";
        };
        if gpu.storage_bindings < 11 {
            return "compiler_binding_limit";
        }
        if self.tile.is_some() && n <= 32 {
            return "compiler_short_tile";
        }
        let capacity = packet_window(window);
        if (self.tile.is_some() && capacity < 256) || (self.scatter.is_some() && capacity == 0) {
            return "compiler_packet_window";
        }
        "compiler_tile_geometry"
    }

    pub(in crate::checked) fn prepare(
        &self,
        device: &Device,
        n: usize,
        len: usize,
    ) -> Result<(Buffer<i32>, Buffer<i32>)> {
        let gpu = device.accelerator().ok_or("expected an accelerator")?;
        let tags = device.scratch_empty::<i32>(len)?;
        // Slot zero is the sticky error code. Spread large grids' completion
        // atomics over 64 counters to avoid a single contended address.
        let counters = if n >= 65_536 { 64 } else { 1 };
        let report =
            device.scratch_empty::<i32>(1 + counters + usize::from(self.packet.is_some()))?;
        initialize::launch(
            &gpu.client,
            crate::accelerator::count(len.max(report.len())),
            CubeDim::new_1d(crate::LANES),
            tags.arg(),
            report.arg(),
        );
        device.submitted();
        Ok((tags, report))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::checked) fn run(
        &self,
        device: &Device,
        n: usize,
        table: &[u32],
        input: &Buffer<f64>,
        staged: &mut Buffer<f64>,
        tags: &mut Buffer<i32>,
        report: &mut Buffer<i32>,
        sources: &[(usize, &Buffer<f64>)],
        indices: &[(usize, &Buffer<i32>)],
        active: usize,
        reports: Option<&crate::checked::deferred::Reports>,
    ) -> Result<i32> {
        let gpu = device.accelerator().ok_or("expected an accelerator")?;
        let bind = device.resident(table)?;
        // Only read-only ports with no staged alias may use direct
        // bindings. The checked shader still validates every address.
        let mut slots = vec![Source::Bank; table.len() / execution_ir::HEADER];
        for (index, &(slot, _)) in sources.iter().enumerate() {
            slots[slot] = Source::Float(index);
        }
        for (index, &(slot, _)) in indices.iter().enumerate() {
            slots[slot] = Source::Index(index);
        }
        fn direct_args<T: crate::Element>(buffers: &[(usize, &Buffer<T>)]) -> SequenceArg<Box<[T]>>
        where
            Box<[T]>: LaunchArg<RuntimeArg = BufferArg>,
        {
            let mut args = SequenceArg::new();
            for (_, buffer) in buffers {
                args.push(buffer.arg());
            }
            args
        }
        // Preserve the interpreter's window boundaries and per-lane
        // packet order. The shader may only finish in one quantum and
        // one packet per worker. A spill retries the entire transaction.
        if let Some((slot, mode)) = self.packet {
            let header = &table[slot * execution_ir::HEADER..];
            // Only floating destinations determine packet rounding. Read-only
            // indices and masks may have different storage types.
            if header[7] != 0 {
                return Ok(5);
            }
            for &other in &self.other_destinations {
                if table[other * execution_ir::HEADER + 7] != 0 {
                    return Ok(5);
                }
            }
            let bins = BINS.min(header[1] as usize);
            // Never reorder integer atomics across a dispatch boundary.
            // A masked packet has at most one value per worker and bin.
            // Checked owner tags span the entire trial, even on aliases.
            let batch = if mode != EXTREMA
                && bins > 0
                && active > 32
                && table
                    .chunks_exact(execution_ir::HEADER)
                    .all(|row| row[3] != 2)
                && matches!(
                    std::env::var("GPU_EXECUTION_REDUCER").as_deref(),
                    Ok("windows" | "segmented")
                ) {
                bins::batch(active, n, bins)
            } else {
                1
            };
            let columns = if mode == EXTREMA { BINS } else { bins };
            let partials = device.scratch_empty::<f64>(active * batch * (1 + columns))?;
            // Keep window boundaries and reduction order unchanged. The
            // error is sticky and completions are additive. Mixed extrema
            // only need the packet width on the original sorted path.
            // Bound work before observing a failure. Every write stays
            // transactional until all windows have passed validation.
            let mut pending = 0;
            let mut first = 0;
            while first < n {
                crate::checked::expansion::phase(device, "numerical");
                let mut size = (active * batch).min(n - first);
                // A tiny tail can include the existing destination in its
                // first fold. Keep the original isolated dispatch for it.
                if size > active && size % active <= 32 {
                    size -= size % active;
                }
                execute::launch(
                    &gpu.client,
                    crate::accelerator::count(size),
                    CubeDim::new_1d(crate::LANES),
                    bind.arg(),
                    input.arg(),
                    staged.arg(),
                    tags.arg(),
                    partials.arg(),
                    report.arg(),
                    size as u32,
                    first as u32,
                    -0.0,
                    direct_args(sources),
                    direct_args(indices),
                    slots.clone(),
                    self.clone(),
                );
                device.submitted();
                // Small destination sets can be grouped entirely on device.
                // Retain the evaluator's tiny-packet and general sort paths
                // for short tails and wider scatters respectively.
                let sorted = !self.other_destinations.is_empty()
                    || (mode == EXTREMA && (size <= 256 || header[1] > 32));
                if !sorted && header[1] != 0 {
                    crate::checked::expansion::phase(device, "reduction");
                    bins::reduce(&partials, staged, tags, report, header, size, active, mode)?;
                }
                pending += size;
                first += size;
                let remaining = n - first;
                // A tiny tail needs its own packet width to reproduce the
                // evaluator's small-packet cutoff exactly.
                let independent_tail = mode == EXTREMA && remaining <= 256;
                if !sorted
                    && !independent_tail
                    && remaining > 0
                    && active > 32
                    && pending < 8 * active
                {
                    continue;
                }
                crate::checked::expansion::phase(device, "completion");
                if !sorted && remaining == 0 {
                    if let Some(batch) = reports {
                        batch.save(report, pending, true)?;
                        return Ok(0);
                    }
                }
                let result = report.read()?;
                if result[2..].iter().sum::<i32>() != pending as i32 {
                    return Err("incomplete packet dispatch".into());
                }
                if result[0] != 0 {
                    return Ok(result[0]);
                }
                if sorted && result[1] != 0 {
                    let width = result[1] as usize;
                    if width >= execution_ir::PACKET {
                        return Ok(5);
                    }
                    crate::checked::expansion::phase(device, "reduction");
                    crate::checked::packets::DevicePacket {
                        device,
                        registers: &partials,
                        tags,
                        staged_len: staged.len(),
                        staged,
                        packet: 0,
                        active: size,
                    }
                    .flush(width, false, false)?;
                }
                if remaining > 0 {
                    report.fill(0)?;
                    pending = 0;
                }
            }
            return Ok(0);
        }
        if let Some(slot) = self.scatter {
            if table[slot * execution_ir::HEADER + 7] != 0 {
                return Ok(5);
            }
            // Validate once per original packet window. Keep all tags,
            // including ordinary ownership tokens, live across the entire
            // launch. A failure in the last group discards earlier folds.
            let partials = device.scratch_empty::<f64>(3 * active)?;
            for first in (0..n).step_by(active) {
                let size = active.min(n - first);
                if first != 0 {
                    report.fill(0)?;
                }
                crate::checked::expansion::phase(device, "numerical");
                execute::launch(
                    &gpu.client,
                    crate::accelerator::count(size),
                    CubeDim::new_1d(crate::LANES),
                    bind.arg(),
                    input.arg(),
                    staged.arg(),
                    tags.arg(),
                    partials.arg(),
                    report.arg(),
                    size as u32,
                    first as u32,
                    -0.0,
                    direct_args(sources),
                    direct_args(indices),
                    slots.clone(),
                    self.packet_launch(n > active),
                );
                device.submitted();
                crate::checked::expansion::phase(device, "completion");
                let status = completion(report, size)?;
                if status != 0 {
                    return Ok(status);
                }
                crate::checked::expansion::phase(device, "reduction");
                crate::checked::packets::DevicePacket {
                    device,
                    registers: &partials,
                    tags,
                    staged_len: staged.len(),
                    staged,
                    packet: 0,
                    active: size,
                }
                .flush(1, false, false)?;
            }
            return Ok(0);
        }
        let partials = device.scratch_empty::<f64>(1)?;
        if let Some(slot) = self.tile {
            if table[slot * execution_ir::HEADER + 3] != 1
                || table[slot * execution_ir::HEADER + 7] != 0
                || (table[slot * execution_ir::HEADER + 1] as usize) < n.div_ceil(256)
            {
                return Ok(2);
            }
            crate::checked::expansion::note("combined_tile_reduction");
            tile::execute::launch(
                &gpu.client,
                tile::groups(n),
                CubeDim::new_1d(256),
                bind.arg(),
                input.arg(),
                staged.arg(),
                tags.arg(),
                partials.arg(),
                report.arg(),
                n as u32,
                active as u32,
                -0.0,
                direct_args(sources),
                direct_args(indices),
                slots.clone(),
                self.tile_launch(n, active, table[slot * execution_ir::HEADER + 1] as usize),
                slot * execution_ir::HEADER,
            );
        } else if let Some(chunk) = self.chunk.as_ref().filter(|chunk| {
            chunk.use_workgroup(n) && table.chunks_exact(execution_ir::HEADER).all(|h| h[3] != 2)
        }) {
            crate::checked::expansion::note("combined_chunk_reduction");
            chunk::execute::launch(
                &gpu.client,
                CubeCount::Static(n as u32, 1, 1),
                CubeDim::new_1d(128),
                bind.arg(),
                input.arg(),
                staged.arg(),
                tags.arg(),
                partials.arg(),
                report.arg(),
                n as u32,
                direct_args(sources),
                direct_args(indices),
                slots.clone(),
                chunk.clone(),
            );
        } else {
            let launch = device.plan_launch(
                n,
                &[n],
                Kernel {
                    id: 0,
                    family: Family::StructuredGather,
                    precision: Precision::F64,
                    multiple: false,
                    tiled: false,
                },
            )?;
            execute::launch(
                &gpu.client,
                launch.count,
                launch.dim,
                bind.arg(),
                input.arg(),
                staged.arg(),
                tags.arg(),
                partials.arg(),
                report.arg(),
                n as u32,
                0,
                -0.0,
                direct_args(sources),
                direct_args(indices),
                slots.clone(),
                self.clone(),
            );
        }
        device.submitted();
        crate::checked::expansion::phase(device, "completion");
        if let Some(batch) = reports {
            batch.save(report, n, false)?;
            return Ok(0);
        }
        completion(report, n)
    }
}

fn completion(report: &Buffer<i32>, n: usize) -> Result<i32> {
    let counters = report.len() - 1;
    let status = report.read()?;
    if status[1..]
        .iter()
        .enumerate()
        .any(|(i, &done)| done as usize != n / counters + usize::from(i < n % counters))
    {
        return Err("incomplete structured dispatch".into());
    }
    Ok(status[0])
}

#[cube(launch)]
fn initialize(tags: &mut [i32], report: &mut [i32]) {
    let lane = ABSOLUTE_POS;
    if lane < tags.len() {
        tags[lane] = crate::checked::machine::UNTOUCHED;
    }
    if lane < report.len() {
        report[lane] = 0i32;
    }
}

// The only recursion is over a bounded tree during expansion. Dynamic
// loops consume one instruction budget per worker. On exhaustion the
// caller discards the transaction and resumes with the original program.
#[cube]
fn region(
    r: &mut Array<f64>,
    fuel: &mut Array<u32>,
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    owner: i32,
    start: i32,
    direct: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    #[comptime] slots: Vec<Source>,
    #[comptime] sections: Vec<Section>,
) -> i32 {
    let mut cursor = start;
    #[unroll]
    for i in 0..comptime!(sections.len()) {
        let first = comptime!(sections[i].first);
        if comptime!(sections[i].nested.is_empty()) {
            if cursor == first {
                let cost = comptime!(sections[i].cost);
                if fuel[0usize] >= cost {
                    fuel[0usize] -= cost;
                    cursor = block(
                        r,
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
                        comptime!(sections[i].block.clone()),
                    );
                    if cursor == 0i32 {
                        cursor = comptime!(sections[i].next);
                    }
                } else {
                    cursor = -1i32;
                }
            }
        } else {
            while cursor == first {
                cursor = region(
                    r,
                    fuel,
                    bind,
                    input,
                    staged,
                    tags,
                    partials,
                    report,
                    count,
                    owner,
                    cursor,
                    direct,
                    indices,
                    comptime!(slots.clone()),
                    comptime!(sections[i].nested.clone()),
                );
            }
        }
    }
    cursor
}

#[cube(launch)]
fn execute(
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    first: u32,
    negative_zero: f64,
    direct: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    #[comptime] slots: Vec<Source>,
    #[comptime] plan: Structured,
) {
    let lane = ABSOLUTE_POS;
    if lane < count as usize {
        if comptime!(plan.packet.is_some()) {
            partials[lane] = 0.0f64;
        }
        let mut r = Array::<f64>::new(comptime!(plan.slots + usize::from(plan.separate_products)));
        if comptime!(plan.separate_products) {
            r[comptime!(plan.slots)] = negative_zero;
        }
        #[unroll]
        for i in 0..comptime!(plan.slots) {
            r[i] = 0.0f64;
        }
        let mut fuel = Array::<u32>::new(1usize);
        fuel[0usize] = comptime!(plan.fuel);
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
            (first as usize + lane) as i32 + 1i32,
            1i32,
            direct,
            indices,
            comptime!(slots.clone()),
            comptime!(plan.sections()),
        );
        if result != comptime!(plan.finish) {
            report[0].fetch_max(result.abs().max(1i32));
        }
        if comptime!(plan.packet.is_some()) {
            if comptime!(plan.packet.is_some_and(|(_, mode)| mode == EXTREMA)) {
                report[1].fetch_max(partials[lane] as i32);
            } else if count <= 32u32 {
                let mask = partials[lane] as u32;
                report[1].fetch_max(mask.count_ones() as i32);
            }
            report[2usize + (lane & (report.len() - 3usize))].fetch_add(1i32);
        } else {
            report[1usize + (lane & (report.len() - 2usize))].fetch_add(1i32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::{take_compiled_path, Binding, CompiledPath, Program};

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn joint_packet_keeps_binding_order_and_rollback() -> Result<()> {
        use crate::checked::ShaderBudget;
        let d = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [LITERAL, 3, 1, 0],
            [LOAD, 4, 4, 0],
            [I_MOD, 4, 4, 3],
            [F_ATOMIC_ADD, 1, 1, 2],
            [F_ATOMIC_ADD, 1, 2, 4],
            [F_ATOMIC_MAX, 1, 3, 2],
            [END, 0, 0, 0],
        ];
        // Force 516 lanes per packet with a tiny final window. In the
        // failing case only the very last lane exceeds the second output.
        for (n, bins) in [(7, 3), (1037, 11), (1037, 1037)] {
            let terms: Vec<_> = [1.0e18, 1., -1.0e18, 3., -0.2, 0.1]
                .into_iter()
                .cycle()
                .take(n)
                .collect();
            let input = d.upload(&terms)?;
            let indices = d.upload(&(0..n as i32).collect::<Vec<_>>())?;
            let constants = [0., bins as f64];
            let mut results = Vec::new();
            let initial = vec![9.; bins.min(n - 1)];
            for budget in [ShaderBudget::Disabled, ShaderBudget::Large] {
                let kernel = Program::new(5, code.as_flattened(), &constants)
                    .with_window_registers(8100)
                    .with_structured_shader_budget(budget);
                let mut total = d.upload(&[5.])?;
                let mut groups = d.upload(&initial)?;
                let mut peak = d.upload(&[-8.])?;
                take_compiled_path();
                let status = kernel.execute(
                    &d,
                    n,
                    &mut [
                        Binding::Input(&input, 1, 1),
                        Binding::Update(&mut total, 1, 1),
                        Binding::Update(&mut groups, 1, 1),
                        Binding::Update(&mut peak, 1, 1),
                        Binding::Input(&indices, 1, 1),
                    ],
                );
                if bins == n {
                    assert!(status.is_err());
                    assert_eq!(total.read()?, [5.]);
                    assert_eq!(groups.read()?, initial);
                    assert_eq!(peak.read()?, [-8.]);
                } else {
                    status?;
                    if budget == ShaderBudget::Large {
                        assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
                    }
                    results.push((total.read()?, groups.read()?, peak.read()?));
                }
            }
            if bins != n {
                assert_eq!(results[0], results[1]);
                assert_eq!(results[1].2, [1.0e18]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn mixed_extrema_match_interpreter_and_reject_conflicts() -> Result<()> {
        use crate::checked::ShaderBudget;
        let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [LITERAL, 3, 1, 0],
            [F_ATOMIC_MIN, 1, 1, 2],
            [F_ATOMIC_MAX, 1, 1, 3],
            [F_ATOMIC_MAX, 1, 1, 3],
            [END, 0, 0, 0],
        ];
        // A retained width of 8,100 registers forces 516 lanes per window.
        // Include a tiny tail and a run spanning two batches of reports.
        for (n, window, reports) in [
            (7, 4, 1),
            (1025, 4, 1),
            (1025, 8100, 1),
            (1040, 8100, 2),
            (4600, 8100, 2),
        ] {
            let values = device.upload(&(0..n).map(|i| i as f64 - 3.5).collect::<Vec<_>>())?;
            for dest in [17., 0., 18.] {
                let constants = [0., dest];
                let mut expected = vec![];
                for budget in [ShaderBudget::Disabled, ShaderBudget::Large] {
                    let p = Program::new(4, code.as_flattened(), &constants)
                        .with_window_registers(window)
                        .with_structured_shader_budget(budget);
                    let mut out = device.upload(&[0.; 18])?;
                    take_compiled_path();
                    let before = device.stats().d2h_count;
                    let status = p.execute(
                        &device,
                        n,
                        &mut [
                            Binding::Input(&values, 1, 1),
                            Binding::Update(&mut out, 1, 1),
                        ],
                    );
                    let result = out.read()?;
                    if dest != 17. {
                        assert!(status.is_err());
                        assert_eq!(result, [0.; 18]);
                    } else {
                        status?;
                        assert_eq!(result[0], -3.5);
                        assert_eq!(result[17], n as f64 - 4.5);
                        if budget == ShaderBudget::Large {
                            assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
                            assert_eq!(device.stats().d2h_count - before, reports + 1);
                        }
                    }
                    if budget == ShaderBudget::Disabled {
                        expected = result;
                    } else {
                        assert_eq!(result, expected);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn compiled_transcendentals_use_the_evaluator_math() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let values = device.upload(&[0.125, 0.55, 1., 1.125, 3.75])?;
        // The driver may contract the polynomial in exp64 differently
        // after inlining. Keep EXP on the existing evaluator.
        assert!(Structured::new([[EXP, 0, 0, 0], [END, 0, 0, 0]].as_flattened(), 1).is_none());
        for op in [FLOOR, LOG, POW32] {
            let code = [
                [TID, 0, 0, 0],
                [LOAD, 1, 0, 0],
                [LITERAL, 2, 0, 0],
                [op, 3, 1, if op == POW32 { 2 } else { 0 }],
                [STORE, 3, 1, 0],
                [END, 0, 0, 0],
            ];
            let mut expected = Vec::new();
            for compiled in [false, true] {
                let p =
                    Program::new(4, code.as_flattened(), &[2.25]).with_structured_shader(compiled);
                let mut out = device.upload(&[0.; 5])?;
                take_compiled_path();
                p.execute(
                    &device,
                    5,
                    &mut [
                        Binding::Input(&values, 1, 1),
                        Binding::Update(&mut out, 1, 1),
                    ],
                )?;
                if compiled {
                    assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
                    assert_eq!(out.read()?, expected);
                } else {
                    expected = out.read()?;
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn isolated_word_counter_and_contended_retry() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").expect("device").parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [LOAD, 2, 1, 1],
            [LT, 3, 0, 2],
            [BRANCH_ZERO, 7, 3, 0],
            [LITERAL, 4, 1, 0],
            [W_ATOMIC_ADD, 4, 0, 1],
            [END, 0, 0, 0],
        ];
        let kernel = Program::owned(5, code.as_flattened().to_vec(), vec![0., f64::from_bits(1)]);
        for contributors in [0, 1, 1, 5, 5] {
            let mut out = device.upload(&[i64::MAX])?;
            take_compiled_path();
            kernel.execute(
                &device,
                257,
                &mut [
                    Binding::Update(&mut out, 1, 1),
                    Binding::Scalar(contributors as f64),
                ],
            )?;
            assert_eq!(out.read()?, [i64::MAX.wrapping_add(contributors)]);
            assert_eq!(
                crate::checked::take_device_retry().is_some(),
                contributors > 1
            );
            if contributors <= 1 {
                assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn final_scatter_matches_original_folds() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").expect("device").parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [I_MOD, 3, 0, 2],
            [F_ATOMIC_ADD, 1, 1, 3],
            [END, 0, 0, 0],
        ];
        let kernel = Program::new(4, code.as_flattened(), &[3.])
            .with_window_registers(7900)
            .with_structured_shader(true);
        let original = Program::new(4, code.as_flattened(), &[3.])
            .with_window_registers(7900)
            .with_structured_shader(false);
        let values: Vec<_> = (0..1025)
            .map(|i| match i % 9 {
                0 => 1e18,
                3 => -1e18,
                _ => i as f64,
            })
            .collect();
        let src = device.upload(&values)?;
        for n in [17, 127, 1025] {
            let apply = |p: &Program<'_>, dst: &mut Buffer<f64>| {
                p.execute(
                    &device,
                    n,
                    &mut [Binding::Input(&src, 1, 1), Binding::Update(dst, 1, 1)],
                )
            };
            let mut expected = device.upload(&[2., 3., 4.])?;
            let mut actual = device.upload(&[2., 3., 4.])?;
            apply(&original, &mut expected)?;
            take_compiled_path();
            apply(&kernel, &mut actual)?;
            assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
            assert_eq!(actual.read()?, expected.read()?);
            let mut short = device.upload(&[5., 6.])?;
            assert!(apply(&kernel, &mut short).is_err());
            assert_eq!(short.read()?, [5., 6.]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn conditional_max_publishes_earlier_stores_once() -> Result<()> {
        let device = Device::open(std::env::var("DW_TEST_DEVICE").expect("device").parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [ADD, 3, 1, 2],
            [STORE, 3, 0, 0],
            [LT, 4, 1, 2],
            [BRANCH_ZERO, 10, 4, 0],
            [LITERAL, 5, 1, 0],
            [F_ATOMIC_MAX, 2, 1, 5],
            [JUMP, 10, 0, 0],
            [END, 0, 0, 0],
        ];
        for (last, index) in [(2., 0), (0., 0), (0., BINS)] {
            let constants = [1., index as f64];
            let kernel =
                Program::new(6, code.as_flattened(), &constants).with_structured_shader(true);
            let mut values = vec![2f64; 513];
            values[512] = last;
            let mut x = device.upload(&values)?;
            let mut flag = device.upload(&[0f64; BINS + 1])?;
            take_compiled_path();
            kernel.execute(
                &device,
                values.len(),
                &mut [
                    Binding::Update(&mut x, 1, 1),
                    Binding::Update(&mut flag, 1, 1),
                ],
            )?;
            let retry = crate::checked::take_device_retry();
            if index == BINS {
                assert_eq!(retry.unwrap().reason, "reduction guard");
            } else {
                assert!(retry.is_none());
                assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
            }
            let mut expected = [0.; BINS + 1];
            if last == 0. {
                expected[index] = 1.;
            }
            assert_eq!(flag.read()?, expected);
            assert_eq!(x.read()?, values.iter().map(|v| v + 1.).collect::<Vec<_>>());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn packet_max_matches_interpreter() -> Result<()> {
        let d = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LOAD, 2, 1, 0],
            [F_ATOMIC_MAX, 1, 2, 2],
            [END, 0, 0, 0],
        ];
        for n in [1, 17, 33, 513, 4097] {
            let values = [
                f64::NEG_INFINITY,
                -0.,
                f64::NAN,
                -7.,
                0.,
                -3.,
                f64::INFINITY,
                -0.,
                2.,
            ];
            let input = d.upload(&(0..n).map(|i| values[i % values.len()]).collect::<Vec<_>>())?;
            let keys = d.upload(&(0..n as i32).map(|i| i % 3).collect::<Vec<_>>())?;
            let run = |structured| {
                let program = Program::new(3, code.as_flattened(), &[])
                    .with_window_registers(if n == 513 { 20_000 } else { 3 })
                    .with_structured_shader(structured);
                let mut out = d.upload(&[-4., 0., -9., 12.])?;
                take_compiled_path();
                program.execute(
                    &d,
                    n,
                    &mut [
                        Binding::Input(&input, 1, 1),
                        Binding::Input(&keys, 1, 1),
                        Binding::Update(&mut out, 1, 1),
                    ],
                )?;
                Ok::<_, String>(
                    out.read()?
                        .into_iter()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>(),
                )
            };
            let expected = run(false)?;
            assert_eq!(run(true)?, expected);
            assert_eq!(take_compiled_path(), Some(CompiledPath::DeviceStructured));
            assert!(crate::checked::take_device_retry().is_none());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn contended_exchange_and_cas() -> Result<()> {
        use crate::checked::ShaderBudget;
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let gpu = Device::open(target)?;
        let cpu = Device::cpu();
        for device in [&cpu, &gpu] {
            for structured in [false, true] {
                for (operation, initial, replacement) in [
                    (I_ATOMIC_CAS, 0, -17),
                    (I_ATOMIC_CAS, 42, -17),
                    (I_ATOMIC_EXCH, -4, 0),
                    (I_ATOMIC_EXCH, 0, 11),
                    (I_ATOMIC_EXCH, 13, -19),
                ] {
                    let mut code = vec![[LITERAL, 1, 0, 0]; 32];
                    code.extend([
                        [TID, 0, 0, 0],
                        [LITERAL, 2, 1, 0],
                        [operation, 1, 1, 2],
                        [STORE, 1, 2, 0],
                        [BOUNDS, 0, 0, 0],
                        [END, 0, 0, 0],
                    ]);
                    let constants = [0., replacement as f64];
                    // Keep the interpreter control independent of the
                    // process-wide compiler setting being tested.
                    let budget = if structured {
                        ShaderBudget::Large
                    } else {
                        ShaderBudget::Disabled
                    };
                    let program = Program::new(3, code.as_flattened(), &constants)
                        .with_structured_shader_budget(budget);
                    for n in [1usize, 33, 513] {
                        let mut state = device.upload(&[initial])?;
                        let mut result = device.upload(&vec![77i32; n])?;
                        for size in [n - 1, n] {
                            let bound = device.upload(&vec![0i32; size])?;
                            take_compiled_path();
                            let run = program.execute(
                                device,
                                n,
                                &mut [
                                    Binding::Input(&bound, 1, 1),
                                    Binding::Atomic(&mut state, 1),
                                    Binding::Update(&mut result, 1, 1),
                                ],
                            );
                            let path = take_compiled_path();
                            if size < n {
                                assert!(run.is_err());
                                assert_eq!(state.read()?, [initial]);
                                assert_eq!(result.read()?, vec![77; n]);
                                continue;
                            }
                            run?;
                            if structured && std::ptr::eq(device, &gpu) {
                                assert_eq!(path, Some(CompiledPath::DeviceStructured));
                            } else {
                                assert_eq!(path, None);
                            }
                            let last = if operation == I_ATOMIC_CAS && initial != 0 {
                                initial
                            } else {
                                replacement
                            };
                            assert_eq!(state.read()?, [last]);
                            let mut expected = vec![last; n];
                            expected[0] = initial;
                            let mut observed = result.read()?;
                            observed.sort();
                            expected.sort();
                            assert_eq!(observed, expected);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // Each worker repeatedly gathers a triplet. Dynamic vector loads
    // and a sign-dependent branch run inside the inner loop.
    const NESTED: [[u32; WORDS]; 32] = [
        [LITERAL, 0, 0, 0],
        [LITERAL, 1, 1, 0],
        [LITERAL, 2, 2, 0],
        [TID, 3, 0, 0],
        [LOAD, 4, 0, 0],
        [MOV, 5, 0, 0],
        [MOV, 6, 0, 0],
        [LOAD, 7, 1, 3],
        [LT, 8, 5, 4],
        [BRANCH_ZERO, 30, 8, 0],
        [MOV, 9, 0, 0],
        [LT, 10, 9, 2],
        [BRANCH_ZERO, 26, 10, 0],
        [I_ADD, 11, 7, 9],
        [BOUNDS, 11, 2, 0],
        [LOAD, 12, 2, 11],
        [ADD, 13, 12, 1],
        [ADD, 14, 13, 1],
        [LANE_GET, 15, (12 << 8) | 3, 9],
        [GT, 16, 15, 0],
        [BRANCH_ZERO, 23, 16, 0],
        [ADD, 6, 6, 15],
        [JUMP, 24, 0, 0],
        [SUB, 6, 6, 15],
        [I_ADD, 9, 9, 1],
        [JUMP, 11, 0, 0],
        [BOUNDS, 3, 3, 0],
        [STORE, 6, 3, 3],
        [I_ADD, 5, 5, 1],
        [JUMP, 8, 0, 0],
        [BOUNDS, 7, 2, 0],
        [END, 0, 0, 0],
    ];

    #[test]
    fn reject_branch_into_nested_loop_and_unhandled_op() {
        assert!(Structured::new(NESTED.as_flattened(), 17).is_some());
        let mut bad = NESTED;
        bad[9][1] = 13;
        assert!(Structured::new(bad.as_flattened(), 17).is_none());
        bad = NESTED;
        bad[16][0] = ACOS;
        assert!(Structured::new(bad.as_flattened(), 17).is_none());
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn nested_gather_budget_and_rollback() -> Result<()> {
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let device = Device::open(target)?;
        let program =
            Program::new(17, NESTED.as_flattened(), &[0., 1., 3.]).with_structured_shader(true);
        let values: Vec<f64> = (-10..=10).map(f64::from).collect();
        let field = device.upload(&values)?;
        for (passes, invalid) in [(3, false), (200, false), (2, true)] {
            let mut rows: Vec<i32> = (0..19).rev().collect();
            if invalid {
                rows[18] = 19;
            }
            let indices = device.upload(&rows)?;
            let mut out = device.upload(&[-1f64; 19])?;
            take_compiled_path();
            let result = program.execute(
                &device,
                19,
                &mut [
                    Binding::Scalar(passes as f64),
                    Binding::Input(&indices, 1, 1),
                    Binding::Input(&field, 1, 1),
                    Binding::Update(&mut out, 1, 1),
                ],
            );
            let path = take_compiled_path();
            let retry = crate::checked::take_device_retry();
            if passes == 200 {
                let retry = retry.expect("budget must discard the trial");
                assert_eq!(retry.schedule, "structured_shader");
                assert_eq!(retry.reason, "instruction budget");
            } else if !invalid {
                assert!(retry.is_none());
            }
            if invalid {
                assert!(result.is_err());
                assert_eq!(out.read()?, [-1.; 19]);
                assert_eq!(path, None);
                continue;
            }
            result?;
            let mut expected = Vec::new();
            for row in rows {
                let mut total = 0.;
                for i in 0..3 {
                    total += (values[row as usize + i] + i as f64).abs();
                }
                expected.push(total * passes as f64);
            }
            assert_eq!(out.read()?, expected);
            assert_eq!(
                path,
                (passes == 3).then_some(CompiledPath::DeviceStructured)
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn acyclic_lane_replacement_and_invalid_selector() -> Result<()> {
        use crate::checked::ShaderBudget;
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let device = Device::open(target)?;
        // Replace one of (1,2,3) with 8, then check all three entries
        // and the dynamic readback. Cover a partial workgroup.
        const TRIPLE: u32 = (2 << 8) | 3;
        let mut ops = vec![
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LITERAL, 2, 0, 0],
            [LITERAL, 3, 1, 0],
            [LITERAL, 4, 2, 0],
            [LITERAL, 5, 3, 0],
            [LANE_SET, 5, TRIPLE, 1],
            [LANE_GET, 6, TRIPLE, 1],
        ];
        for _ in 0..4 {
            for component in 2..=4 {
                ops.push([MUL, 6, 6, 5]);
                ops.push([ADD, 6, 6, component]);
            }
        }
        ops.extend([[STORE, 6, 1, 0], [END, 0, 0, 0]]);
        let code = ops.as_flattened();
        let policy = Structured::new(code, 7).unwrap();
        assert!(!policy.enabled(ShaderBudget::Compact));
        let program = Program::new(7, code, &[1., 2., 3., 8.])
            .with_structured_shader_budget(ShaderBudget::Large);
        let mut selectors = Vec::new();
        let mut expected = Vec::new();
        for i in 0..35 {
            selectors.push((i % 3) as i32);
            let mut triple = [1., 2., 3.];
            triple[i % 3] = 8.;
            let mut value = 8.;
            for _ in 0..4 {
                for component in triple {
                    value = 8. * value + component;
                }
            }
            expected.push(value);
        }
        for last in [1, 3, -1] {
            selectors[34] = last;
            let input = device.upload(&selectors)?;
            let mut output = device.upload(&[-2f64; 35])?;
            take_compiled_path();
            let result = program.execute(
                &device,
                35,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Update(&mut output, 1, 1),
                ],
            );
            let path = take_compiled_path();
            let retry = crate::checked::take_device_retry();
            if last == 1 {
                result?;
                assert!(retry.is_none());
                assert_eq!(path, Some(CompiledPath::DeviceStructured));
                assert_eq!(output.read()?, expected);
            } else {
                let discarded = retry.expect("discard invalid lane updates");
                assert_eq!(discarded.schedule, "structured_shader");
                assert_eq!(discarded.reason, "index check");
                assert!(result.is_err());
                assert_eq!(path, None);
                assert_eq!(output.read()?, [-2.; 35]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn reservations_masks_and_late_integer_failure() -> Result<()> {
        use crate::checked::ShaderBudget;
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let device = Device::open(target)?;
        // Reserve one list slot and update a packed mask twice. Include
        // bit 31, a partial final word, signed casts and a late bad shift.
        const CODE: [[u32; WORDS]; 33] = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [LITERAL, 2, 1, 0],
            [LITERAL, 3, 2, 0],
            [LITERAL, 4, 3, 0],
            [I_DIV, 5, 0, 3],
            [I_MOD, 6, 0, 3],
            [LOAD, 7, 0, 0],
            [MOV, 8, 1, 0],
            [U_CAST, 9, 2, 0],
            [I_FETCH_INC, 10, 1, 1],
            [BOUNDS, 10, 2, 0],
            [STORE, 0, 2, 10],
            [LT, 11, 8, 4],
            [BRANCH_ZERO, 27, 11, 0],
            [U_CAST, 12, 7, 0],
            [U_SHL, 13, 9, 12],
            [U_TO_INT, 14, 13, 0],
            [I_ATOMIC_OR, 14, 3, 5],
            [I_ATOMIC_ADD, 2, 4, 1],
            [I_ATOMIC_MAX, 0, 5, 1],
            [I_SHL, 15, 2, 6],
            [I_XOR, 16, 15, 14],
            [USHORT, 17, 15, 0],
            [SHORT, 18, 17, 0],
            [I_ADD, 8, 8, 2],
            [JUMP, 13, 0, 0],
            [U_CAST, 19, 14, 0],
            [U_SHR, 20, 19, 12],
            [I_OR, 21, 16, 18],
            [I_ADD, 22, 21, 20],
            [STORE, 22, 6, 0],
            [END, 0, 0, 0],
        ];
        let code = CODE.as_flattened();
        let policy = Structured::new(code, 52).unwrap();
        assert!(!policy.enabled(ShaderBudget::Compact));
        assert!(policy.enabled(ShaderBudget::Large));
        let program = Program::new(52, code, &[0., 1., 32., 2.])
            .with_structured_shader_budget(ShaderBudget::Large);
        let expected: Vec<i32> = (0..35).collect();
        for (start, last) in [(0, 2), (0, 32), (i32::MAX, 2), (1, 2)] {
            let mut shifts = Vec::new();
            let mut signed = Vec::new();
            for &index in &expected {
                shifts.push(index % 32);
                signed.push((1i32 << (index % 32)) as i16 as i32 + 1);
            }
            shifts[34] = last;
            let input = device.upload(&shifts)?;
            let mut count = device.upload(&[start])?;
            let mut records = device.upload(&[-1i32; 35])?;
            let mut bits = device.upload(&[0u32, 8])?;
            let mut total = device.upload(&[3i32])?;
            let mut peak = device.upload(&[-1i32])?;
            let mut output = device.upload(&[-2i32; 35])?;
            take_compiled_path();
            let result = program.execute(
                &device,
                35,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Atomic(&mut count, 1),
                    Binding::Update(&mut records, 1, 1),
                    Binding::AtomicBits(&mut bits, 1),
                    Binding::Atomic(&mut total, 1),
                    Binding::Atomic(&mut peak, 1),
                    Binding::Update(&mut output, 1, 1),
                ],
            );
            let path = take_compiled_path();
            if start == 0 && last == 2 {
                result?;
                assert_eq!(path, Some(CompiledPath::DeviceStructured));
                let mut list = records.read()?;
                list.sort_unstable();
                assert_eq!(list, expected);
                assert_eq!(output.read()?, signed);
                assert_eq!(count.read()?, [35]);
                assert_eq!(bits.read()?, [u32::MAX, 15]);
                assert_eq!(total.read()?, [73]);
                assert_eq!(peak.read()?, [34]);
            } else {
                assert!(result.is_err());
                assert_eq!(path, None);
                assert_eq!(count.read()?, [start]);
                assert_eq!(records.read()?, [-1; 35]);
                assert_eq!(bits.read()?, [0, 8]);
                assert_eq!(total.read()?, [3]);
                assert_eq!(peak.read()?, [-1]);
                assert_eq!(output.read()?, [-2; 35]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn packet_conflict_cannot_publish_staged_writes() -> Result<()> {
        use crate::checked::ShaderBudget;
        let device = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        // The store and sum both touch the same cell in each lane. The
        // fold must see the ordinary access and discard the entire trial.
        let code = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [STORE, 1, 0, 0],
            [F_ATOMIC_ADD, 1, 0, 0],
            [END, 0, 0, 0],
        ];
        let run = |budget| {
            let program =
                Program::new(2, code.as_flattened(), &[4.]).with_structured_shader_budget(budget);
            let mut out = device.upload(&[2.; 16])?;
            let result = program.execute(&device, 16, &mut [Binding::Update(&mut out, 1, 1)]);
            Ok::<_, String>((result, out.read()?))
        };
        let expected = run(ShaderBudget::Disabled)?;
        let actual = run(ShaderBudget::Large)?;
        assert_eq!(actual, expected);
        assert!(crate::checked::take_device_retry().is_some());
        assert!(actual.0.is_err());
        assert_eq!(actual.1, [2.; 16]);
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn packet_loop_and_spill_match_interpreter() -> Result<()> {
        use crate::checked::ShaderBudget;
        let d = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        // Each worker contributes to a variable number of distinct
        // cells. Use a small retained window to exercise the final tail.
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LOAD, 2, 1, 0],
            [LITERAL, 3, 0, 0],
            [LITERAL, 4, 1, 0],
            [LITERAL, 5, 2, 0],
            [LT, 6, 3, 1],
            [BRANCH_ZERO, 12, 6, 0],
            [I_MOD, 7, 3, 5],
            [F_ATOMIC_ADD, 2, 2, 7],
            [I_ADD, 3, 3, 4],
            [JUMP, 6, 0, 0],
            [END, 0, 0, 0],
        ];
        for (n, limit, modulus, fast) in [
            (7, 3, 10, true),
            (31, 5, 10, true),
            (513, 0, 10, true),
            (513, 5, 10, true),
            (513, 8, 10, true),
            (513, 9, 10, false),
            (513, 5, 3, false),
            (4097, 8, 10, true),
        ] {
            let constants = [0., 1., modulus as f64];
            let program = || {
                Program::new(8, code.as_flattened(), &constants)
                    .with_window_registers(if n == 513 { 20_000 } else { 8 })
            };
            let baseline = program().with_structured_shader(false);
            let trial = program().with_structured_shader_budget(ShaderBudget::Large);
            let input = d.upload(
                &(0..n)
                    .map(|i| [1e18, 1., -1e18, 2.][i % 4])
                    .collect::<Vec<f64>>(),
            )?;
            let count = d.upload(&(0..n as i32).map(|i| i % (limit + 1)).collect::<Vec<i32>>())?;
            let run = |p: &Program| {
                let mut out = d.upload(&[1.; 10])?;
                take_compiled_path();
                p.execute(
                    &d,
                    n,
                    &mut [
                        Binding::Input(&count, 1, 1),
                        Binding::Input(&input, 1, 1),
                        Binding::Update(&mut out, 1, 1),
                    ],
                )?;
                out.read()
            };
            let expected = run(&baseline)?;
            let before = d.stats().d2h_count;
            assert_eq!(run(&trial)?, expected);
            if n == 4097 || (n == 513 && fast) {
                // A full window or a group of short windows reads one
                // completion report, then the test reads the result.
                assert_eq!(d.stats().d2h_count - before, 2);
            }
            assert_eq!(take_compiled_path().is_some(), fast);
            assert_eq!(crate::checked::take_device_retry().is_some(), !fast);
        }
        Ok(())
    }
}
