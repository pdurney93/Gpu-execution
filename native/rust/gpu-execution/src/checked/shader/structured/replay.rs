// SPDX-License-Identifier: AGPL-3.0-only
//! Reuse a checked access pattern across solver iterations. Only FP64
//! payloads may vary. The proof includes every index buffer's version,
//! every scalar, the launch extent and all array shapes. No allocation
//! or kernel argument is retained between calls.
use super::*;
mod affine;
#[cfg(feature = "vulkan")]
pub mod batch;
mod signal;
pub(super) mod typed;
use crate::checked::{Binding, Program};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub(in crate::checked) struct Replay(Mutex<Vec<Key>>);

#[derive(Clone)]
enum Version {
    Allocation(Arc<()>),
    Scalar(i32),
}
impl PartialEq for Version {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Allocation(a), Self::Allocation(b)) => Arc::ptr_eq(a, b),
            (Self::Scalar(a), Self::Scalar(b)) => a == b,
            _ => false,
        }
    }
}
impl Version {
    fn current(cache: &mut crate::memory::IndexValidation) -> Self {
        match cache.filled {
            Some(value) => Self::Scalar(value),
            None => Self::Allocation(cache.identity.get_or_insert_with(|| Arc::new(())).clone()),
        }
    }
}

#[derive(Clone, PartialEq)]
pub(in crate::checked) struct Key {
    n: usize,
    shapes: Vec<[u32; 4]>,
    scalars: Vec<u64>,
    indices: Vec<Version>,
    ports: Vec<Port>,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Port {
    Scalar { tile_width: bool },
    Index(usize),
    Input(usize),
    Output(usize),
    Word(usize),
    Flag(usize),
}

impl Replay {
    fn rejected(reason: &'static str) -> Result<Option<Key>> {
        crate::checked::expansion::note(reason);
        Ok(None)
    }

    pub(in crate::checked) fn key(
        &self,
        device: &Device,
        n: usize,
        bindings: &[Binding<'_>],
        plan: &Structured,
        aliases: &[(usize, usize)],
    ) -> Result<Option<Key>> {
        let _lookup = crate::memory::time_host(&device.0.metrics.proof_lookup_ns);
        if plan.guarded {
            return Self::rejected("replay_guarded_exit");
        }
        if plan
            .packet
            .is_some_and(|(_, mode)| mode != execution_ir::MAXIMUM || !aliases.is_empty())
        {
            return Self::rejected("replay_packet_schedule");
        }
        if plan.slots > 32 && !plan.affine {
            return Self::rejected("replay_register_limit");
        }
        if plan.finish > 320 && !plan.affine {
            return Self::rejected("replay_instruction_limit");
        }
        if bindings.len() > 24 {
            return Self::rejected("replay_argument_limit");
        }
        if n >= execution_ir::GROUP_MAX as usize {
            return Self::rejected("replay_grid_limit");
        }
        let mut key = Key {
            n,
            shapes: Vec::with_capacity(bindings.len()),
            scalars: vec![],
            indices: vec![],
            ports: Vec::with_capacity(bindings.len()),
        };
        let (mut inputs, mut outputs) = (0, 0);
        let mut flags = 0;
        let mut alias_count = 0;
        for (slot, arg) in bindings.iter().enumerate() {
            let (array, rank, width, port) = match arg {
                Binding::Scalar(v) => {
                    // Noninteger coefficients are payloads just like FP64 buffers.
                    key.scalars.push(if *v == *v as i32 as f64 {
                        v.to_bits()
                    } else {
                        f64::NAN.to_bits()
                    });
                    key.shapes.push([0; 4]);
                    // Match the workgroup width already selected for a tile.
                    key.ports.push(Port::Scalar {
                        tile_width: plan.tile.is_some() && *v == 256.,
                    });
                    continue;
                }
                Binding::Alias(_, 1) => {
                    alias_count += 1;
                    key.shapes.push([0; 4]);
                    key.ports.push(Port::Output(usize::MAX));
                    continue;
                }
                Binding::Update(x, rank, 1) if plan.counter == Some(slot as u32) => {
                    if !device.supports_i64() || !device.supports_u64() {
                        return Self::rejected("replay_counter_capability");
                    }
                    outputs += 1;
                    (&**x, rank, 1, Port::Word(outputs - 1))
                }
                Binding::Input(x, rank, width) => {
                    let port = if let Some(index) = x.device_indices() {
                        let mut cache = index
                            .index_cache
                            .lock()
                            .map_err(|_| "index cache unavailable")?;
                        key.indices.push(Version::current(&mut cache));
                        Port::Index(key.indices.len() - 1)
                    } else if x.device_input().is_some() {
                        inputs += 1;
                        Port::Input(inputs - 1)
                    } else {
                        return Self::rejected("replay_input_storage");
                    };
                    (*x, rank, *width, port)
                }
                Binding::Update(x, rank, 1) if n == 1 && x.device_indices().is_some() => {
                    flags += 1;
                    (&**x, rank, 1, Port::Flag(flags - 1))
                }
                // A captured scalar flag can use the atomic storage class
                // even when its program only contains ordinary stores.
                // bounded_paths refuses all atomic instructions.
                Binding::Atomic(x, rank) if n == 1 => {
                    flags += 1;
                    (
                        &**x as &dyn crate::checked::storage::Array,
                        rank,
                        1,
                        Port::Flag(flags - 1),
                    )
                }
                Binding::Update(x, rank, width) if x.device_input().is_some() => {
                    outputs += 1;
                    (&**x, rank, *width, Port::Output(outputs - 1))
                }
                _ => return Self::rejected("replay_output_storage"),
            };
            let h = array.describe(device, *rank, width, n)?;
            if matches!(port, Port::Word(_))
                && !matches!(
                    h[7],
                    crate::checked::storage::SIGNED | crate::checked::storage::UNSIGNED
                )
            {
                return Self::rejected("replay_word_kind");
            }
            if h[1] == 0 && !matches!(port, Port::Index(_)) {
                return Self::rejected("replay_empty_buffer");
            }
            key.shapes.push([h[1], h[4], h[5], h[6]]);
            key.ports.push(port);
        }
        // An exact read alias uses the same shader binding as the writer.
        // The previous successful launch proved the alias layout and all
        // access conflicts for this precise mapping.
        if alias_count != aliases.len() {
            return Self::rejected("replay_alias_count");
        }
        for &(src, dst) in aliases {
            if key.ports[src] != Port::Output(usize::MAX)
                || !matches!(key.ports[dst], Port::Output(_))
            {
                return Self::rejected("replay_alias_target");
            }
            key.shapes[src] = key.shapes[dst];
            key.ports[src] = key.ports[dst];
        }
        // Allow a parameter buffer and CubeCL's scalar/metadata bindings.
        let gpu = device.accelerator().ok_or("expected accelerator")?;
        if plan.scatter.is_some() && outputs != 1 {
            return Self::rejected("replay_scatter_outputs");
        }
        if outputs + flags == 0 {
            return Self::rejected("replay_no_output");
        }
        if inputs + outputs + flags + key.indices.len() + 3 > gpu.storage_bindings {
            return Self::rejected("replay_device_bindings");
        }
        Ok(Some(key))
    }

    pub(in crate::checked) fn cached(
        &self,
        key: &Key,
        device: &Device,
        bindings: &mut [Binding<'_>],
        plan: &Structured,
        program: &Program<'_>,
    ) -> Result<bool> {
        let lookup = crate::memory::time_host(&device.0.metrics.proof_lookup_ns);
        if !self.0.lock().is_ok_and(|cache| cache.contains(key)) {
            device.0.metrics.replay_misses.fetch_add(1, Relaxed);
            return Ok(false);
        }
        drop(lookup);
        let launched = key.launch(device, bindings, plan, program)?;
        if launched {
            device.0.metrics.replay_hits.fetch_add(1, Relaxed);
        }
        Ok(launched)
    }

    // A proof over the complete control flow and immutable layout can
    // avoid even the initial trial. A failure only declines this route.
    pub(in crate::checked) fn static_map(
        &self,
        key: &Key,
        device: &Device,
        bindings: &mut [Binding<'_>],
        plan: &Structured,
        program: &Program<'_>,
    ) -> Result<bool> {
        if !plan.affine {
            return Ok(false);
        }
        if let Err(reason) = affine::prove(key, &plan.body.sections, plan.slots, &program.constants)
        {
            crate::checked::expansion::note(reason);
            return Ok(false);
        }
        if !key.launch(device, bindings, plan, program)? {
            return Ok(false);
        }
        crate::checked::expansion::note("direct_static_map");
        self.remember(key.clone(), device);
        Ok(true)
    }

    // Called after all workers have passed the staged dispatch. Always
    // publish with the same shader, even on a cache miss. Different shader
    // variants can contract different FP64 multiply-add expressions.
    pub(in crate::checked) fn validated(
        &self,
        key: Key,
        device: &Device,
        bindings: &mut [Binding<'_>],
        plan: &Structured,
        program: &Program<'_>,
    ) -> Result<bool> {
        // The original dynamic proof uses 32-bit register masks. Larger
        // programs must have the complete static proof or stay checked.
        if plan.slots > 32 || plan.finish > 320 {
            return Ok(false);
        }
        let ops = program.code.as_chunks::<WORDS>().0;
        let flags = key.ports.iter().any(|p| matches!(p, Port::Flag(_)));
        let safe = if plan.packet.is_some() {
            signal::verify(ops, &program.constants, &key)
        } else {
            (!flags && independent(ops, &program.constants, &key))
                || bounded_paths(ops, &program.constants, &key)
        };
        if !safe || !fixed_components(&plan.body.sections) {
            crate::checked::expansion::note(if !safe {
                "replay_access_proof"
            } else {
                "replay_dynamic_component"
            });
            device.0.metrics.replay_dynamic_access.fetch_add(1, Relaxed);
            return Ok(false);
        }
        if !key.launch(device, bindings, plan, program)? {
            device
                .0
                .metrics
                .replay_scatter_fallback
                .fetch_add(1, Relaxed);
            return Ok(false);
        }
        crate::checked::expansion::note("direct_certified");
        self.remember(key, device);
        Ok(true)
    }

    fn remember(&self, key: Key, device: &Device) {
        if let Ok(mut cache) = self.0.lock() {
            if cache.len() == 64 {
                cache.remove(0);
                device.0.metrics.replay_evictions.fetch_add(1, Relaxed);
            }
            cache.push(key);
        }
    }
}

impl Key {
    fn launch(
        &self,
        device: &Device,
        bindings: &mut [Binding<'_>],
        plan: &Structured,
        program: &Program<'_>,
    ) -> Result<bool> {
        let constants = program.constants.as_ref();
        let code = program.code.as_ref();
        let gpu = device.accelerator().ok_or("expected accelerator")?;
        device.require(true, 7)?;
        let scatter = if let Some(slot) = plan.scatter {
            let Some((mapping, rows)) = scatter_map(code.as_chunks::<WORDS>().0) else {
                return Ok(false);
            };
            let index = |i: usize| match &bindings[i] {
                Binding::Input(x, ..) => x.device_indices(),
                _ => None,
            };
            let (Some(mapping), Some(rows)) = (index(mapping), index(rows)) else {
                return Ok(false);
            };
            if std::ptr::eq(mapping, rows) {
                return Ok(false);
            }
            let groups =
                mapping.grouped_rows(Some(rows), self.n, self.shapes[slot][0] as usize, false)?;
            if groups.widest() > 32 {
                return Ok(false);
            }
            Some((groups, device.scratch_empty::<f64>(self.n)?))
        } else {
            None
        };
        let mut params = Vec::with_capacity(4 * bindings.len() + constants.len());
        let mut input = SequenceArg::new();
        let mut output = SequenceArg::new();
        let mut indices = SequenceArg::new();
        let mut flags = SequenceArg::new();
        let mut dummy = None;
        // Bind the actual storage on every replay. There is no packing,
        // ownership buffer, commit copy or host completion readback.
        for (arg, shape) in bindings.iter_mut().zip(&self.shapes) {
            let mut data = shape.map(f64::from);
            match arg {
                Binding::Scalar(v) => data[0] = *v,
                Binding::Input(x, ..) => {
                    if let Some(index) = x.device_indices() {
                        if index.is_empty() {
                            // Empty masks are never indexed by a certified path.
                            dummy = Some(device.scratch_empty::<i32>(1)?);
                            indices.push(dummy.as_ref().unwrap().arg());
                        } else {
                            indices.push(index.arg());
                        }
                    } else {
                        input.push(x.device_input().unwrap().arg());
                    }
                }
                Binding::Alias(..) => {}
                Binding::Atomic(flag, _) => {
                    flag.invalidate();
                    flags.push(flag.arg());
                }
                Binding::Update(x, ..) if x.device_indices().is_some() => {
                    let flag = x.device_flag().ok_or("expected a writable flag")?;
                    flag.invalidate();
                    flags.push(flag.arg());
                }
                Binding::Update(x, ..) if x.device_input().is_none() => {
                    output.push(x.device_word().ok_or("expected a 64-bit word")?);
                }
                Binding::Update(x, ..) => {
                    let out = x.device_output().unwrap();
                    out.invalidate();
                    output.push(scatter.as_ref().map_or(&*out, |(_, values)| values).arg());
                }
                _ => unreachable!(),
            }
            params.extend(data);
        }
        params.extend_from_slice(constants);
        let packet;
        let plan = if plan.tile.is_some() || plan.scatter.is_some() || plan.separate_products {
            // Graph capture retains this exact parameter image. Keep the
            // packet extent after the addressable literals on every replay.
            params.push(-0.0);
            let capacity = packet_window(program.window_registers.max(program.registers));
            params.push(capacity as f64);
            packet = if let Some(slot) = plan.tile {
                plan.tile_launch(self.n, capacity, self.shapes[slot][0] as usize)
            } else {
                plan.packet_launch(plan.separate_products || self.n > capacity)
            };
            &packet
        } else {
            plan
        };
        let params = device.resident(&params)?;
        if plan.packet.is_some() {
            let report = signal::marker(code.as_chunks::<WORDS>().0, constants)
                .ok_or("missing certified status update")?;
            let Binding::Update(array, ..) = &mut bindings[report.slot] else {
                return Err("missing status buffer".into());
            };
            let status = array.device_output().ok_or("expected FP64 status")?;
            let any = device.scratch(1, 0u32)?;
            signal::collect::launch(
                &gpu.client,
                crate::accelerator::count(self.n),
                CubeDim::new_1d(crate::LANES),
                params.arg(),
                input,
                indices,
                output,
                flags,
                any.arg(),
                self.n as u32,
                self.ports.clone(),
                plan.clone(),
            );
            device.submitted();
            signal::publish::launch(
                &gpu.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                any.arg(),
                status.arg(),
                report.index,
                report.value,
            );
            device.submitted();
            return Ok(true);
        }
        #[cfg(feature = "vulkan")]
        batch::observe(
            device,
            self,
            plan,
            bindings,
            &params,
            scatter.as_ref().map(|(groups, _)| groups),
        );
        if let Some(chunk) = plan.chunk.as_ref().filter(|c| c.use_workgroup(self.n)) {
            let prefix = Section {
                first: 1,
                next: 1 + chunk.prefix.len() as i32,
                cost: chunk.prefix.len() as u32,
                block: chunk.prefix.clone(),
                nested: Vec::new(),
            };
            ordered::launch(
                &gpu.client,
                CubeCount::Static(self.n as u32, 1, 1),
                CubeDim::new_1d(device.ordered_lanes(self.n)),
                params.arg(),
                input,
                indices,
                output,
                flags,
                self.ports.clone(),
                chunk.clone(),
                vec![prefix],
            );
            device.submitted();
            return Ok(true);
        }
        let (count, dim) = if plan.tile.is_some() {
            (tile::groups(self.n), 256)
        } else {
            (crate::accelerator::count(self.n), crate::LANES)
        };
        if plan.typed {
            crate::checked::expansion::note("typed_replay");
        }
        execute::launch(
            &gpu.client,
            count,
            CubeDim::new_1d(dim),
            params.arg(),
            input,
            indices,
            output,
            flags,
            self.n as u32,
            self.ports.clone(),
            plan.clone(),
        );
        device.submitted();
        if let Some((groups, values)) = scatter {
            let Binding::Update(dst, ..) = &mut bindings[plan.scatter.unwrap()] else {
                unreachable!()
            };
            let out = dst.device_output().unwrap();
            accumulate::launch(
                &gpu.client,
                crate::accelerator::count(out.len()),
                CubeDim::new_1d(crate::LANES),
                values.arg(),
                groups.offsets().arg(),
                groups.members().arg(),
                params.arg(),
                out.arg(),
            );
            device.submitted();
        }
        drop(dummy);
        Ok(true)
    }
}

// The direct shader handles scalar registers. Only allow vector accesses
// when compilation has already lowered every component to a register move.
fn fixed_components(sections: &[Section]) -> bool {
    for section in sections {
        if section
            .block
            .iter()
            .any(|inst| matches!(inst[0], LANE_GET | LANE_SET))
            || !fixed_components(&section.nested)
        {
            return false;
        }
    }
    true
}

// Consider both successors of every payload-dependent branch. A mutable
// port, including any read alias of it, may only be accessed by its owning
// lane. This permits conditional overwrites without certifying an untaken
// indirect access or reduction. Revisit backward jumps in program order
// with concrete induction variables. No dynamic loop can exceed the
// proof budget, even if it is never taken during the validating launch.
fn bounded_paths(ops: &[Inst], constants: &[f64], key: &Key) -> bool {
    check_paths(ops, constants, key, 0, 0, None)
}

fn check_paths(
    ops: &[Inst],
    constants: &[f64],
    key: &Key,
    start: usize,
    lanes: u32,
    report: Option<signal::Marker>,
) -> bool {
    #[derive(Clone, Copy, PartialEq)]
    enum Index {
        Known(u32),
        Lane,
        Predicate,
        Unknown,
    }
    use Index::*;

    fn constant(v: f64) -> Index {
        if v >= 0. && v == v as i32 as f64 {
            Known(v as u32)
        } else {
            Unknown
        }
    }
    fn valid(index: Index, n: usize, bound: u32) -> bool {
        match index {
            Known(i) => i < bound,
            Lane => n <= bound as usize,
            Predicate | Unknown => false,
        }
    }
    let mut incoming = vec![None; ops.len()];
    incoming[start] = Some(std::array::from_fn::<_, 32, _>(|i| {
        if lanes & (1 << i) != 0 {
            Lane
        } else {
            Unknown
        }
    }));
    let mut pc = start;
    let mut budget = execution_ir::QUANTUM;
    while pc < ops.len() {
        let Some(mut reg) = incoming[pc].take() else {
            pc += 1;
            continue;
        };
        if budget == 0 {
            return false;
        }
        budget -= 1;
        let [op, d, a, b] = ops[pc];
        let (d, a, b) = (d as usize, a as usize, b as usize);
        let mut jump = false;
        let mut advance = true;
        match op {
            END => return true,
            JUMP if d > pc || (d < pc && key.n == 1) => {
                jump = true;
                advance = false;
            }
            BRANCH_ZERO if d > pc => {
                jump = matches!(reg[a], Unknown | Lane | Predicate | Known(0));
                advance = reg[a] != Known(0);
            }
            BOUNDS if valid(reg[d], key.n, key.shapes[a][1 + b]) => {}
            F_ATOMIC_MAX
                if report.is_some_and(|m| {
                    m.slot == a && reg[b] == Known(m.index) && reg[d] == Known(m.value)
                }) => {}
            STORE
                if valid(reg[b], key.n, key.shapes[a][0])
                    && (key.n == 1 || reg[b] == Lane)
                    && (!matches!(key.ports[a], Port::Flag(_))
                        || matches!(reg[d], Predicate | Known(_))) => {}
            LOAD if matches!(key.ports[a], Port::Scalar { .. }) && reg[b] == Known(0) => {
                reg[d] = constant(key.scalar(a))
            }
            LOAD if valid(reg[b], key.n, key.shapes[a][0])
                && (key.n == 1 || reg[b] == Lane || !matches!(key.ports[a], Port::Output(_))) =>
            {
                reg[d] = Unknown
            }
            SIZE => reg[d] = Known(key.shapes[a][1 + b]),
            TID => reg[d] = if key.n == 1 { Known(0) } else { Lane },
            LITERAL => reg[d] = constant(constants[a]),
            MOV => reg[d] = reg[a],
            INT if matches!(reg[a], Known(_) | Predicate) => reg[d] = reg[a],
            NOT => {
                reg[d] = match reg[a] {
                    Known(v) => Known(u32::from(v == 0)),
                    _ => Predicate,
                }
            }
            LANE_GET => reg[d] = Unknown,
            I_ADD | I_SUB | I_MUL => {
                let (Known(x), Known(y)) = (reg[a], reg[b]) else {
                    return false;
                };
                let value = match op {
                    I_ADD => x.checked_add(y),
                    I_SUB => x.checked_sub(y),
                    _ => x.checked_mul(y),
                };
                let Some(v) = value.filter(|value| *value <= i32::MAX as u32) else {
                    return false;
                };
                reg[d] = Known(v);
            }
            EQ..=GE => {
                reg[d] = match (reg[a], reg[b]) {
                    (Known(x), Known(y)) => Known(u32::from(match op {
                        EQ => x == y,
                        NE => x != y,
                        LT => x < y,
                        LE => x <= y,
                        GT => x > y,
                        _ => x >= y,
                    })),
                    _ => Predicate,
                }
            }
            FINITE => reg[d] = Predicate,
            ADD | SUB | MUL | DIV | NEG | ABS | SQRT | MIN | MAX => reg[d] = Unknown,
            _ => return false,
        }
        let mut merge = |next: usize| {
            let known = incoming[next].get_or_insert(reg);
            for (r, value) in known.iter_mut().zip(reg) {
                if *r != value {
                    *r = if matches!(*r, Predicate | Known(0 | 1))
                        && matches!(value, Predicate | Known(0 | 1))
                    {
                        Predicate
                    } else {
                        Unknown
                    };
                }
            }
        };
        if jump {
            merge(d);
        }
        if advance {
            merge(pc + 1);
        }
        pc = if jump && d < pc { d } else { pc + 1 };
    }
    true
}

impl Key {
    fn scalar(&self, slot: usize) -> f64 {
        let offset = self.ports[..slot]
            .iter()
            .filter(|&&p| matches!(p, Port::Scalar { .. }))
            .count();
        f64::from_bits(self.scalars[offset])
    }
}

// An optional straight-line FP expression may repeat a read from the
// immediately dominating block or use an index checked unconditionally
// at the merge. In both cases the read must use an immutable input and
// an unchanged address. Other effects stay on the checked route.
fn optional_expression(ops: &[Inst], pc: usize, end: usize, key: &Key) -> Option<u32> {
    if end <= pc + 1 || end >= ops.len() {
        return None;
    }
    let mut start = 0;
    for (i, &[op, dst, ..]) in ops.iter().enumerate() {
        if matches!(op, JUMP | BRANCH_ZERO) {
            if i < pc {
                start = start.max(i + 1);
            }
            if dst as usize <= pc {
                start = start.max(dst as usize);
            }
        }
    }
    let mut writes = 0;
    for pos in pc + 1..end {
        let [op, dst, slot, index] = ops[pos];
        match op {
            JUMP if dst as usize == end && pos + 1 == end => {}
            MOV | LITERAL | NEG | ABS | SQRT | FINITE | NOT | ADD..=GE => writes |= 1 << dst,
            BOUNDS | LOAD if matches!(key.ports[slot as usize], Port::Input(_)) => {
                let address = if op == BOUNDS { dst } else { index };
                let mut repeated = false;
                for i in (start..pos).rev() {
                    let [previous, d, a, b] = ops[i];
                    if !matches!(previous, BOUNDS | BRANCH_ZERO)
                        && (d == address
                            || !matches!(
                                previous,
                                TID | LITERAL
                                    | SIZE
                                    | LOAD
                                    | MOV
                                    | NEG
                                    | ABS
                                    | SQRT
                                    | FINITE
                                    | NOT
                                    | ADD..=I_MOD
                            ))
                    {
                        break;
                    }
                    if i < pc
                        && op == previous
                        && slot == a
                        && index == b
                        && (op == LOAD || d == dst)
                    {
                        repeated = true;
                        break;
                    }
                }
                if !repeated {
                    // The optional body is straight-line and both paths
                    // reach this exact bounds check. Independent analysis
                    // must also prove its address is static at the join,
                    // so a later clobber, even conditional, disqualifies it.
                    let [BOUNDS, checked, port, axis] = ops[end] else {
                        return None;
                    };
                    let shape = key.shapes[slot as usize];
                    let limit = if op == LOAD {
                        shape[0]
                    } else {
                        shape[1 + index as usize]
                    };
                    if checked != address
                        || writes & (1 << address) != 0
                        || key.shapes[port as usize][1 + axis as usize] > limit
                    {
                        return None;
                    }
                }
                if op == LOAD {
                    writes |= 1 << dst;
                }
            }
            _ => return None,
        }
    }
    Some(writes)
}

// Propagate registers which might depend on changing data to a fixed
// point, including back edges. Every address, branch, tile destination
// and fallible integer operation must depend only on exact integers
// covered by the key. The original dispatch established all the bounds,
// ownership, division, overflow, iteration and tile checks for those paths.
fn independent(ops: &[Inst], constants: &[f64], key: &Key) -> bool {
    let mut incoming = vec![None; ops.len()];
    incoming[0] = Some(0u32);
    let exact = |v: f64| v == v as i32 as f64;
    loop {
        let mut changed = false;
        for (pc, &[op, dst, a, b]) in ops.iter().enumerate() {
            let Some(mut mask) = incoming[pc] else {
                continue;
            };
            let dynamic = |r| mask & (1u32 << r) != 0;
            let value = match op {
                END => continue,
                JUMP => None,
                BRANCH_ZERO if !dynamic(a) => None,
                BRANCH_ZERO => {
                    let Some(writes) = optional_expression(ops, pc, dst as usize, key) else {
                        return false;
                    };
                    // Either path may run on the next invocation. Mark
                    // every possible result as payload at the merge point.
                    let next = &mut incoming[dst as usize];
                    let joined = Some(next.unwrap_or_default() | mask | writes);
                    changed |= *next != joined;
                    *next = joined;
                    continue;
                }
                BOUNDS if !dynamic(dst) => None,
                STORE | TILE_SUM | F_ATOMIC_ADD | W_ATOMIC_ADD if !dynamic(b) => None,
                TID | SIZE => Some(false),
                LITERAL => Some(!exact(constants[a as usize])),
                LOAD if !dynamic(b) => Some(match key.ports[a as usize] {
                    Port::Index(_) => false,
                    Port::Scalar { .. } => !exact(key.scalar(a as usize)),
                    _ => true,
                }),
                // Only fixed components reach this point. Every component
                // of a written vector is conservatively treated as payload.
                LANE_GET => Some(true),
                LANE_SET => {
                    for i in 0..(a % 256) {
                        mask |= 1u32 << (a / 256 + i);
                    }
                    None
                }
                MOV | NOT => Some(dynamic(a)),
                ADD | SUB | MUL | DIV | NEG | ABS | SQRT | FINITE | POW | FLOAT => Some(true),
                MIN | MAX | EQ..=GE => Some(dynamic(a) || dynamic(b)),
                I_ADD..=I_MOD if !dynamic(a) && !dynamic(b) => Some(false),
                _ => return false,
            };
            if let Some(data) = value {
                mask = (mask & !(1 << dst)) | ((data as u32) << dst);
            }
            let mut merge = |next: usize| {
                let joined = Some(incoming[next].unwrap_or(0) | mask);
                changed |= incoming[next] != joined;
                incoming[next] = joined;
            };
            if matches!(op, JUMP | BRANCH_ZERO) {
                merge(dst as usize);
            }
            if op != JUMP {
                merge(pc + 1);
            }
        }
        if !changed {
            return true;
        }
    }
}

#[cube(launch)]
fn execute(
    params: &[f64],
    input: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    output: &mut Sequence<Box<[f64]>>,
    flags: &mut Sequence<Box<[i32]>>,
    count: u32,
    #[comptime] ports: Vec<Port>,
    #[comptime] plan: Structured,
) {
    let mut r = Array::<f64>::new(comptime!(
        plan.slots + 2 + usize::from(plan.separate_products)
    ));
    #[unroll]
    for i in 0..comptime!(plan.slots + 2) {
        r[i] = 0.0f64;
    }
    if comptime!(plan.separate_products) {
        r[comptime!(plan.slots + 2)] = params[params.len() - 2usize];
    }
    if ABSOLUTE_POS < count as usize {
        if comptime!(plan.typed) {
            typed::emit(
                &mut r,
                params,
                input,
                indices,
                output,
                flags,
                comptime!(plan.slots),
                comptime!(ports.clone()),
                comptime!(typed::lower(&plan.body.sections, &ports)),
            );
        } else {
            region(
                &mut r,
                params,
                input,
                indices,
                output,
                flags,
                ABSOLUTE_POS as u32,
                1i32,
                comptime!(ports.clone()),
                comptime!(plan.sections()),
            );
        }
    }
    if comptime!(plan.tile.is_some()) {
        let capacity = params[params.len() - 1usize] as u32;
        let width = comptime!(if plan.short_tiles { 32usize } else { 256usize });
        let total = tile::reduce(
            r[comptime!(plan.slots)],
            count,
            capacity,
            comptime!(plan.short_tiles),
        );
        let dest = CUBE_POS * (256usize / width) + UNIT_POS as usize;
        if (UNIT_POS as usize) < 256usize / width && dest * width < count as usize {
            let slot = comptime!(ports[plan.tile.unwrap()].index());
            let out = output.index_mut(slot);
            out[dest] = total;
        }
    }
}

// The checked cooperative pass verified the exact loop window (including
// its <= 256 length), term ownership and guard outcomes. The replay proof
// makes all three independent of changing FP64 data. Keep the term order
// and the serial fold used by that pass, including a short final window.
#[cube(launch)]
fn ordered(
    params: &[f64],
    input: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    output: &mut Sequence<Box<[f64]>>,
    flags: &mut Sequence<Box<[i32]>>,
    #[comptime] ports: Vec<Port>,
    #[comptime] plan: chunk::Chunk,
    #[comptime] prefix: Vec<Section>,
) {
    let mut r = Array::<f64>::new(comptime!(plan.slots));
    let mut terms: Shared<[f64]> = Shared::new_slice(256usize);
    #[unroll]
    for j in 0..comptime!(plan.slots) {
        r[j] = 0.0f64;
    }
    let owner = CUBE_POS as u32;
    region(
        &mut r,
        params,
        input,
        indices,
        output,
        flags,
        owner,
        1i32,
        comptime!(ports.clone()),
        comptime!(prefix),
    );
    let begin = r[comptime!(plan.index)];
    let len = (r[comptime!(plan.limit)] - begin).max(0.0f64) as usize;
    let lane = UNIT_POS as usize;
    let width = CUBE_DIM as usize;
    for round in 0..(256usize / width) {
        let pos = lane + round * width;
        if pos < len {
            r[comptime!(plan.index)] = begin + pos as f64;
            region(
                &mut r,
                params,
                input,
                indices,
                output,
                flags,
                owner,
                comptime!(plan.body[0].first),
                comptime!(ports.clone()),
                comptime!(plan.body.clone()),
            );
            terms[pos] = r[comptime!(plan.term)];
        }
    }
    sync_cube();
    if lane == 0usize {
        let mut total = r[comptime!(plan.sum)];
        for j in 0..len {
            total += terms[j];
        }
        r[comptime!(plan.sum)] = total;
        region(
            &mut r,
            params,
            input,
            indices,
            output,
            flags,
            owner,
            comptime!(plan.suffix[0].first),
            comptime!(ports.clone()),
            comptime!(plan.suffix.clone()),
        );
    }
}

impl Port {
    fn index(self) -> usize {
        match self {
            Self::Input(i) | Self::Index(i) | Self::Word(i) | Self::Output(i) | Self::Flag(i) => i,
            Self::Scalar { .. } => 0,
        }
    }
}

#[cube]
fn region(
    r: &mut Array<f64>,
    params: &[f64],
    input: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    output: &mut Sequence<Box<[f64]>>,
    flags: &mut Sequence<Box<[i32]>>,
    worker: u32,
    start: i32,
    #[comptime] ports: Vec<Port>,
    #[comptime] sections: Vec<Section>,
) -> i32 {
    let mut cursor = start;
    #[unroll]
    for i in 0..comptime!(sections.len()) {
        let first = comptime!(sections[i].first);
        if comptime!(sections[i].nested.is_empty()) {
            if cursor == first {
                cursor = comptime!(sections[i].next);
                #[unroll]
                for j in 0..comptime!(sections[i].block.len()) {
                    let op = comptime!(sections[i].block[j][0]);
                    let d = comptime!(sections[i].block[j][1] as usize);
                    let a = comptime!(sections[i].block[j][2] as usize);
                    let b = comptime!(sections[i].block[j][3] as usize);
                    if comptime!(op == TID) {
                        r[d] = worker as f64;
                    } else if comptime!(op == IMMEDIATE) {
                        r[d] = comptime!(a as f64);
                    } else if comptime!(op == LITERAL) {
                        r[d] = params[comptime!(ports.len() * 4 + a)];
                    } else if comptime!(op == JUMP) {
                        cursor = d as i32;
                    } else if comptime!(op == BRANCH_ZERO) {
                        if r[a] == 0.0f64 {
                            cursor = d as i32;
                        }
                    } else if comptime!(op == SIZE) {
                        r[d] = params[comptime!(a * 4 + 1 + b)];
                    } else if comptime!(op == PACKET_REDUCE) {
                        // Only the isolated constant-maximum schedule can
                        // reach this opcode. Its last register is private.
                        let marker = r.len() - 1usize;
                        r[marker] = 1.0f64;
                    } else if comptime!(op == W_ATOMIC_ADD) {
                        let slot = comptime!(ports[a].index());
                        let out = output.index_mut(slot);
                        let index = r[b] as usize;
                        out[index] = f64::from_bits(out[index].to_bits() + r[d].to_bits());
                    } else if comptime!(op == F_ATOMIC_ADD) {
                        let out = output.index_mut(0usize);
                        out[ABSOLUTE_POS] = r[d];
                    } else if comptime!(op == STORE) {
                        let slot = comptime!(ports[a].index());
                        if comptime!(matches!(ports[a], Port::Flag(_))) {
                            let flag = flags.index_mut(slot);
                            flag[r[b] as usize] = r[d] as i32;
                        } else {
                            let out = output.index_mut(slot);
                            out[r[b] as usize] = r[d];
                        }
                    } else if comptime!(op == LOAD) {
                        let slot = comptime!(ports[a].index());
                        if comptime!(matches!(ports[a], Port::Input(_))) {
                            r[d] = input[slot][r[b] as usize];
                        } else if comptime!(matches!(ports[a], Port::Index(_))) {
                            r[d] = indices[slot][r[b] as usize] as f64;
                        } else if comptime!(matches!(ports[a], Port::Flag(_))) {
                            r[d] = flags[slot][r[b] as usize] as f64;
                        } else if comptime!(matches!(ports[a], Port::Output(_))) {
                            r[d] = output[slot][r[b] as usize];
                        } else if comptime!(matches!(ports[a], Port::Scalar { tile_width: true })) {
                            r[d] = 256.0f64;
                        } else {
                            r[d] = params[comptime!(a * 4)];
                        }
                    } else if comptime!(op == I_DIV || op == I_MOD) {
                        // The validated path established range and a nonzero
                        // divisor. A constant tile width can now be folded.
                        let left = r[a] as i32;
                        let right = r[b] as i32;
                        if comptime!(op == I_DIV) {
                            r[d] = (left / right) as f64;
                        } else {
                            r[d] = (left % right) as f64;
                        }
                    } else if comptime!(op != BOUNDS) {
                        arithmetic(r, comptime!(sections[i].block[j]));
                    }
                }
            }
        } else {
            while cursor == first {
                cursor = region(
                    r,
                    params,
                    input,
                    indices,
                    output,
                    flags,
                    worker,
                    cursor,
                    comptime!(ports.clone()),
                    comptime!(sections[i].nested.clone()),
                );
            }
        }
    }
    cursor
}

// Recognize map[rows[tid]] even if unrelated computations and branches
// separate the two loads. Only unconditional definitions establish an
// address. Every possible clobber kills it, including a conditional move.
// Key::launch also requires distinct versioned integer inputs. The staged
// proof covers all bounds before any inverse map can be used.
fn scatter_map(ops: &[Inst]) -> Option<(usize, usize)> {
    #[derive(Clone, Copy)]
    enum Address {
        Unknown,
        Thread,
        Row(usize),
        Destination(usize, usize),
    }
    use Address::*;
    let [body @ .., [F_ATOMIC_ADD, _, _, at], [END, ..]] = ops else {
        return None;
    };
    let mut regs = [Unknown; 32];
    let mut join = 0;
    for (pc, &[op, d, a, b]) in body.iter().enumerate() {
        let value = match op {
            BOUNDS => continue,
            JUMP | BRANCH_ZERO => {
                let target = d as usize;
                if target <= pc || target > body.len() {
                    return None;
                }
                join = join.max(target);
                continue;
            }
            TID => Thread,
            MOV => *regs.get(a as usize)?,
            LOAD => match *regs.get(b as usize)? {
                Thread => Row(a as usize),
                Row(rows) => Destination(a as usize, rows),
                _ => Unknown,
            },
            LITERAL | SIZE | NEG..=I_SHR | POW32 | LANE_GET => Unknown,
            _ => return None,
        };
        *regs.get_mut(d as usize)? = if pc < join { Unknown } else { value };
    }
    match *regs.get(*at as usize)? {
        Destination(map, rows) => Some((map, rows)),
        _ => None,
    }
}

#[cube(launch)]
fn accumulate(values: &[f64], offsets: &[i32], members: &[i32], params: &[f64], out: &mut [f64]) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        if start < end {
            // The inverse map is stable and certified at most 32 wide.
            // Restart its left fold at every original window, skipping
            // windows without contributions. A tiny last packet folds
            // directly into the previous result instead of adding a root.
            let capacity = params[params.len() - 1usize] as usize;
            let mut prior = out[i];
            let mut pos = start;
            while pos < end {
                let member = members[pos] as usize;
                let first = member - member % capacity;
                let limit = (first + capacity).min(values.len());
                let tiny = limit - first <= 32usize;
                let mut sum = values[member];
                if tiny {
                    sum = prior + sum;
                }
                pos += 1usize;
                while pos < end {
                    let next = members[pos] as usize;
                    if next >= limit {
                        break;
                    }
                    sum += values[next];
                    pos += 1usize;
                }
                if tiny {
                    prior = sum;
                } else {
                    prior += sum;
                }
            }
            out[i] = prior;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditional_replay_checks_every_possible_write() {
        let mut key = Key {
            n: 17,
            ports: vec![Port::Input(0), Port::Output(0)],
            indices: vec![],
            shapes: vec![[17, 17, 0, 0]; 2],
            scalars: vec![],
        };
        let mut code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [BRANCH_ZERO, 5, 1, 0],
            [LITERAL, 2, 0, 0],
            [STORE, 1, 1, 0],
            [END, 0, 0, 0],
        ];
        assert!(bounded_paths(&code, &[0.], &key));
        code[4][3] = 2;
        assert!(!bounded_paths(&code, &[0.], &key)); // every lane writes zero
        code[4][3] = 1;
        assert!(!bounded_paths(&code, &[0.], &key)); // payload address
        code[4][3] = 0;
        key.shapes[1][0] = 16;
        assert!(!bounded_paths(&code, &[0.], &key)); // short output
    }

    #[test]
    fn certified_single_worker_loops_check_the_entire_range() {
        let key = Key {
            n: 1,
            ports: vec![Port::Input(0), Port::Flag(0)],
            indices: vec![],
            shapes: vec![[4, 4, 0, 0], [1, 1, 0, 0]],
            scalars: vec![],
        };
        let mut code = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [LITERAL, 2, 1, 0],
            [MOV, 3, 0, 0],
            [LT, 4, 3, 2],
            [BRANCH_ZERO, 12, 4, 0],
            [LOAD, 5, 0, 3],
            [BRANCH_ZERO, 10, 5, 0],
            [FINITE, 6, 5, 0],
            [STORE, 6, 1, 0],
            [I_ADD, 3, 3, 1],
            [JUMP, 4, 0, 0],
            [END, 0, 0, 0],
        ];
        assert!(bounded_paths(&code, &[1., 4.], &key));
        assert!(!bounded_paths(&code, &[1., 5.], &key));
        assert!(!bounded_paths(&code, &[0., 4.], &key));
        assert!(!bounded_paths(&code, &[2147483648., 4.], &key));
        code[9][1] = 5;
        assert!(!bounded_paths(&code, &[1., 4.], &key));
        code[9][1] = 6;
        code[10][3] = 5;
        assert!(!bounded_paths(&code, &[1., 4.], &key));
    }

    #[test]
    fn optional_reads_need_an_identical_dominating_access() {
        let key = Key {
            n: 8,
            ports: vec![Port::Input(0), Port::Output(0)],
            indices: vec![],
            shapes: vec![[8, 8, 0, 0]; 2],
            scalars: vec![],
        };
        let mut code = [
            [TID, 0, 0, 0],
            [BOUNDS, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [FINITE, 2, 1, 0],
            [BRANCH_ZERO, 8, 2, 0],
            [BOUNDS, 0, 0, 0],
            [LOAD, 3, 0, 0],
            [ADD, 1, 1, 3],
            [STORE, 1, 1, 0],
            [END, 0, 0, 0],
        ];
        assert!(independent(&code, &[], &key));
        code[6][2] = 1;
        assert!(!independent(&code, &[], &key));
        code[6][2] = 0;
        code[8][3] = 3;
        assert!(!independent(&code, &[], &key));
        code[8][3] = 0;
        code[3] = [MOV, 0, 1, 0];
        code[4][2] = 1;
        assert!(!independent(&code, &[], &key));
        code[3] = [BRANCH_ZERO, 4, 0, 0];
        assert!(!independent(&code, &[], &key));
    }

    #[test]
    fn optional_read_requires_a_common_bound_and_unchanged_address() {
        let mut key = Key {
            n: 9,
            ports: vec![Port::Input(0), Port::Input(1), Port::Output(0)],
            shapes: vec![[9, 9, 0, 0]; 3],
            indices: vec![],
            scalars: vec![],
        };
        let mut code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [BRANCH_ZERO, 7, 1, 0],
            [BOUNDS, 0, 1, 0],
            [LOAD, 2, 1, 0],
            [MUL, 1, 2, 1],
            [JUMP, 7, 0, 0],
            [BOUNDS, 0, 2, 0],
            [STORE, 1, 2, 0],
            [END, 0, 0, 0],
        ];
        assert!(independent(&code, &[], &key));
        key.shapes[1][0] = 8;
        assert!(!independent(&code, &[], &key));
        key.shapes[1] = [9, 8, 0, 0];
        assert!(!independent(&code, &[], &key));
        key.shapes[1] = [9, 9, 0, 0];
        code[5] = [MOV, 0, 1, 0];
        assert!(!independent(&code, &[], &key));
        code[5] = [MUL, 1, 2, 1];
        code[7] = [BOUNDS, 2, 2, 0];
        assert!(!independent(&code, &[], &key));
        code[7] = [BOUNDS, 0, 2, 0];
        code[3] = [MOV, 0, 1, 0];
        assert!(!independent(&code, &[], &key));
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn replay_activates_a_previously_skipped_input() -> Result<()> {
        let gpu = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [BRANCH_ZERO, 7, 1, 0],
            [BOUNDS, 0, 1, 0],
            [LOAD, 2, 1, 0],
            [MUL, 1, 2, 1],
            [JUMP, 7, 0, 0],
            [BOUNDS, 0, 2, 0],
            [STORE, 1, 2, 0],
            [END, 0, 0, 0],
        ];
        let p =
            Program::owned(3, code.as_flattened().to_vec(), vec![]).with_structured_shader(true);
        let mut coeff = gpu.upload(&[0.; 257])?;
        let full = gpu.upload(&[3.; 257])?;
        let short = gpu.upload(&[3.; 256])?;
        let mut output = gpu.upload(&[19.; 257])?;
        for (value, source) in [(0., &full), (2., &full), (0., &short), (2., &short)] {
            coeff.write(&[value; 257])?;
            let before = gpu.stats();
            let result = p.execute(
                &gpu,
                257,
                &mut [
                    Binding::Input(&coeff, 1, 1),
                    Binding::Input(source, 1, 1),
                    Binding::Update(&mut output, 1, 1),
                ],
            );
            if value != 0. && source.len() == 256 {
                assert!(result.is_err());
                assert_eq!(output.read()?, [0.; 257]);
            } else {
                result?;
                if value != 0. {
                    assert_eq!(gpu.stats().synchronizations, before.synchronizations);
                }
                assert_eq!(output.read()?, [value * 3.; 257]);
            }
        }
        Ok(())
    }

    #[test]
    fn floating_data_cannot_control_replay() {
        let key = Key {
            n: 1,
            ports: vec![Port::Input(0), Port::Output(0)],
            indices: vec![],
            shapes: vec![],
            scalars: vec![],
        };
        let mut code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [STORE, 1, 1, 0],
            [END, 0, 0, 0],
        ];
        assert!(independent(&code, &[], &key));
        for use_value in [
            [STORE, 1, 1, 1],
            [BRANCH_ZERO, 3, 1, 0],
            [I_ADD, 2, 1, 0],
            [BOUNDS, 1, 0, 0],
        ] {
            code[2] = use_value;
            assert!(!independent(&code, &[], &key));
        }
        // The address becomes data dependent only on the second iteration.
        let loop_body = [
            [TID, 0, 0, 0],
            [LOAD, 0, 0, 0],
            [JUMP, 1, 0, 0],
            [END, 0, 0, 0],
        ];
        assert!(!independent(&loop_body, &[], &key));
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn first_and_repeated_fp64_updates_are_identical() -> Result<()> {
        let gpu = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LOAD, 2, 1, 0],
            [MUL, 2, 1, 2],
            [SUB, 1, 1, 2],
            [STORE, 1, 0, 0],
            [END, 0, 0, 0],
        ];
        let p = Program::new(3, code.as_flattened(), &[]).with_structured_shader(true);
        let q = (1..=257).map(|i| i as f64 / 258.).collect::<Vec<_>>();
        let rate = gpu.upload(&[0.9; 257])?;
        let run = |out: &mut Buffer<f64>| {
            p.execute(
                &gpu,
                257,
                &mut [Binding::Update(out, 1, 1), Binding::Input(&rate, 1, 1)],
            )
        };
        let mut a = gpu.upload(&q)?;
        let mut b = gpu.upload(&q)?;
        run(&mut a)?;
        let before = gpu.stats();
        run(&mut b)?;
        assert_eq!(before.synchronizations, gpu.stats().synchronizations);
        assert_eq!(a.read()?, b.read()?);
        assert!((a.read()?[256] - 257. / 258. * 0.1).abs() < 1e-15);
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn scalar_replay_checks_both_branch_paths() -> Result<()> {
        let gpu = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LOAD, 2, 1, 0],
            [FINITE, 3, 1, 0],
            [BRANCH_ZERO, 8, 3, 0],
            [BOUNDS, 2, 2, 0],
            [SQRT, 3, 1, 0],
            [STORE, 3, 2, 2],
            [END, 0, 0, 0],
        ];
        let p = Program::new(4, code.as_flattened(), &[]).with_structured_shader(true);
        let mut output = gpu.upload(&[5., 6.])?;
        let run = |v: f64, index: f64, out: &mut Buffer<f64>| {
            let input = gpu.upload(&[v])?;
            p.execute(
                &gpu,
                1,
                &mut [
                    Binding::Input(&input, 1, 1),
                    Binding::Scalar(index),
                    Binding::Update(out, 1, 1),
                ],
            )
        };
        run(f64::NAN, 1., &mut output)?;
        let before = gpu.stats();
        run(9., 1., &mut output)?;
        assert_eq!(gpu.stats().synchronizations, before.synchronizations);
        assert_eq!(output.read()?, [5., 3.]);
        // An invalid index on the untaken branch must not be certified.
        run(f64::NAN, 2., &mut output)?;
        assert!(run(16., 2., &mut output).is_err());
        assert_eq!(output.read()?, [5., 3.]);
        Ok(())
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn replay_tracks_indices_and_shapes() -> Result<()> {
        let gpu = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [LOAD, 2, 1, 1],
            [LOAD, 3, 2, 1],
            [ADD, 2, 2, 3],
            [STORE, 2, 2, 1],
            [END, 0, 0, 0],
        ];
        let p = Program::new(4, code.as_flattened(), &[]).with_structured_shader(true);
        let mut ids = gpu.upload(&[2i32, 0])?;
        let mut data = gpu.upload(&[1., 2., 3.])?;
        let mut out = gpu.upload(&[5., 6., 7.])?;
        let run = |ids: &Buffer<i32>, data: &Buffer<f64>, out: &mut Buffer<f64>| {
            p.execute(
                &gpu,
                2,
                &mut [
                    Binding::Input(ids, 1, 1),
                    Binding::Input(data, 1, 1),
                    Binding::Update(out, 1, 1),
                ],
            )
        };
        run(&ids, &data, &mut out)?;
        data.write(&[10., 20., 30.])?;
        let before = gpu.stats();
        run(&ids, &data, &mut out)?;
        assert_eq!(gpu.stats().synchronizations, before.synchronizations);
        assert_eq!(out.read()?, [16., 6., 40.]);
        assert!(run(&ids, &gpu.upload(&[1., 2.])?, &mut out).is_err());
        ids.write(&[0, 0])?;
        assert!(run(&ids, &data, &mut out).is_err());
        assert_eq!(out.read()?, [16., 6., 40.]);
        ids.write(&[1, 0])?;
        run(&ids, &data, &mut out)?;
        assert_eq!(out.read()?, [26., 26., 40.]);
        Ok(())
    }

    #[test]
    fn scatter_provenance_survives_only_unrelated_branches() {
        let mut code = [
            [TID, 0, 0, 0],
            [LOAD, 1, 2, 0],
            [BRANCH_ZERO, 5, 0, 0],
            [MOV, 3, 0, 0],
            [JUMP, 6, 0, 0],
            [MOV, 3, 1, 0],
            [LOAD, 2, 4, 1],
            [F_ATOMIC_ADD, 3, 5, 2],
            [END, 0, 0, 0],
        ];
        assert_eq!(scatter_map(&code), Some((4, 2)));
        for replacement in [
            [MOV, 1, 0, 0],   // possible change to the row
            [JUMP, 7, 0, 0],  // bypass the second lookup
            [JUMP, 8, 0, 0],  // bypass the update
            [JUMP, 1, 0, 0],  // loop
            [STORE, 3, 5, 1], // extra write
        ] {
            code[3] = replacement;
            assert_eq!(scatter_map(&code), None);
        }
    }

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn replay_selected_scatter() -> Result<()> {
        let gpu = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [BOUNDS, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [MOV, 0, 1, 0],
            // Select the payload in a different order, while retaining
            // the two-level destination map across this branch.
            [BRANCH_ZERO, 7, 0, 0],
            [TID, 2, 0, 0],
            [JUMP, 8, 0, 0],
            [MOV, 2, 0, 0],
            [BOUNDS, 0, 1, 0],
            [LOAD, 1, 1, 0],
            [LOAD, 2, 2, 2],
            [F_ATOMIC_ADD, 2, 3, 1],
            [END, 0, 0, 0],
        ];
        let p = Program::owned(3, code.as_flattened().to_vec(), vec![]).with_window_registers(7900);
        let reference = Program::new(3, code.as_flattened(), &[])
            .with_window_registers(7900)
            .with_structured_shader(false);
        for size in [16, 250, 513, 546, 561, 562, 2197] {
            let ids = gpu.upload(&(0..size as i32).rev().collect::<Vec<_>>())?;
            let mut map = gpu.upload(&(0..size as i32).map(|x| x / 4).collect::<Vec<_>>())?;
            let data = gpu.upload(
                &(0..size)
                    .map(|i| [1e18, -1e18, 1., 2.][i % 4])
                    .collect::<Vec<f64>>(),
            )?;
            let mut out = gpu.upload(&vec![1.; size.div_ceil(4)])?;
            let run = |map: &Buffer<i32>, out: &mut Buffer<f64>| {
                p.execute(
                    &gpu,
                    size,
                    &mut [
                        Binding::Input(&ids, 1, 1),
                        Binding::Input(map, 1, 1),
                        Binding::Input(&data, 1, 1),
                        Binding::Update(out, 1, 1),
                    ],
                )
            };
            run(&map, &mut out)?;
            let mut original = gpu.upload(&vec![1.; out.len()])?;
            reference.execute(
                &gpu,
                size,
                &mut [
                    Binding::Input(&ids, 1, 1),
                    Binding::Input(&map, 1, 1),
                    Binding::Input(&data, 1, 1),
                    Binding::Update(&mut original, 1, 1),
                ],
            )?;
            let expected = original.read()?;
            assert_eq!(out.read()?, expected);
            for repeat in 0..2 {
                out.write(&vec![1.; out.len()])?;
                let before = gpu.stats();
                run(&map, &mut out)?;
                if repeat == 1 {
                    assert_eq!(gpu.stats().synchronizations, before.synchronizations);
                    assert_eq!(gpu.stats().dispatches - before.dispatches, 2);
                }
                assert_eq!(out.read()?, expected);
            }
            let mut invalid = map.read()?;
            // The reversed selector does not reach this key until the last lane.
            invalid[0] = -1;
            map.write(&invalid)?;
            assert!(run(&map, &mut out).is_err());
            assert_eq!(out.read()?, expected);
        }
        Ok(())
    }
}
