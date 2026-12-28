// SPDX-License-Identifier: AGPL-3.0-only
//! Reuse a checked access pattern across solver iterations. Only FP64
//! payloads may vary. The proof includes every index buffer's version,
//! every scalar, the launch extent and all array shapes. No allocation
//! or kernel argument is retained between calls.
use super::*;
#[cfg(feature = "vulkan")]
pub mod batch;
use crate::checked::{Binding, Program};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub(in crate::checked) struct Replay(Mutex<Vec<Key>>);

struct Version(Arc<()>);
impl PartialEq for Version {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(PartialEq)]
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
    pub(in crate::checked) fn key(
        &self,
        device: &Device,
        n: usize,
        bindings: &[Binding<'_>],
        plan: &Structured,
        aliases: &[(usize, usize)],
    ) -> Result<Option<Key>> {
        if plan.packet.is_some()
            || plan.slots > 24
            || plan.finish > 256
            || bindings.len() > 24
            || n >= execution_ir::GROUP_MAX as usize
        {
            return Ok(None);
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
            let (array, rank, port) = match arg {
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
                        return Ok(None);
                    }
                    outputs += 1;
                    (&**x, rank, Port::Word(outputs - 1))
                }
                Binding::Input(x, rank, 1) => {
                    let port = if let Some(index) = x.device_indices() {
                        let mut cache = index
                            .index_cache
                            .lock()
                            .map_err(|_| "index cache unavailable")?;
                        let token = cache.identity.get_or_insert_with(|| Arc::new(())).clone();
                        key.indices.push(Version(token));
                        Port::Index(key.indices.len() - 1)
                    } else if x.device_input().is_some() {
                        inputs += 1;
                        Port::Input(inputs - 1)
                    } else {
                        return Ok(None);
                    };
                    (*x, rank, port)
                }
                Binding::Update(x, rank, 1) if n == 1 && x.device_indices().is_some() => {
                    flags += 1;
                    (&**x, rank, Port::Flag(flags - 1))
                }
                Binding::Update(x, rank, 1) if x.device_input().is_some() => {
                    outputs += 1;
                    (&**x, rank, Port::Output(outputs - 1))
                }
                _ => return Ok(None),
            };
            let h = array.describe(device, *rank, 1, n)?;
            if matches!(port, Port::Word(_))
                && !matches!(
                    h[7],
                    crate::checked::storage::SIGNED | crate::checked::storage::UNSIGNED
                )
            {
                return Ok(None);
            }
            if h[1] == 0 && !matches!(port, Port::Index(_)) {
                return Ok(None);
            }
            key.shapes.push([h[1], h[4], h[5], h[6]]);
            key.ports.push(port);
        }
        // An exact read alias uses the same shader binding as the writer.
        // The previous successful launch proved the alias layout and all
        // access conflicts for this precise mapping.
        if alias_count != aliases.len() {
            return Ok(None);
        }
        for &(src, dst) in aliases {
            if key.ports[src] != Port::Output(usize::MAX)
                || !matches!(key.ports[dst], Port::Output(_))
            {
                return Ok(None);
            }
            key.shapes[src] = key.shapes[dst];
            key.ports[src] = key.ports[dst];
        }
        // Allow a parameter buffer and CubeCL's scalar/metadata bindings.
        let gpu = device.accelerator().ok_or("expected accelerator")?;
        if (plan.scatter.is_some() && outputs != 1)
            || outputs + flags == 0
            || inputs + outputs + flags + key.indices.len() + 3 > gpu.storage_bindings
        {
            return Ok(None);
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
        if !self.0.lock().is_ok_and(|cache| cache.contains(key)) {
            device.0.metrics.replay_misses.fetch_add(1, Relaxed);
            return Ok(false);
        }
        let launched = key.launch(device, bindings, plan, &program.constants, &program.code)?;
        if launched {
            device.0.metrics.replay_hits.fetch_add(1, Relaxed);
        }
        Ok(launched)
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
        let ops = program.code.as_chunks::<WORDS>().0;
        let flags = key.ports.iter().any(|p| matches!(p, Port::Flag(_)));
        if !((!flags && independent(ops, &program.constants, &key))
            || bounded_paths(ops, &program.constants, &key))
        {
            device.0.metrics.replay_dynamic_access.fetch_add(1, Relaxed);
            return Ok(false);
        }
        if !key.launch(device, bindings, plan, &program.constants, &program.code)? {
            device
                .0
                .metrics
                .replay_scatter_fallback
                .fetch_add(1, Relaxed);
            return Ok(false);
        }
        if let Ok(mut cache) = self.0.lock() {
            if cache.len() == 64 {
                cache.remove(0);
                device.0.metrics.replay_evictions.fetch_add(1, Relaxed);
            }
            cache.push(key);
        }
        Ok(true)
    }
}

impl Key {
    fn launch(
        &self,
        device: &Device,
        bindings: &mut [Binding<'_>],
        plan: &Structured,
        constants: &[f64],
        code: &[u32],
    ) -> Result<bool> {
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
        let params = device.resident(&params)?;
        #[cfg(feature = "vulkan")]
        batch::observe(device, self, plan, bindings, &params);
        if let Some(chunk) = plan.chunk.as_ref().filter(|c| c.use_workgroup(self.n)) {
            let prefix = Section {
                first: 1,
                next: 1 + chunk.prefix.len() as i32,
                block: chunk.prefix.clone(),
                nested: Vec::new(),
            };
            ordered::launch(
                &gpu.client,
                CubeCount::Static(self.n as u32, 1, 1),
                CubeDim::new_1d(128),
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
            (CubeCount::Static(self.n.div_ceil(256) as u32, 1, 1), 256)
        } else {
            (crate::accelerator::count(self.n), crate::LANES)
        };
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
                out.arg(),
            );
            device.submitted();
        }
        drop(dummy);
        Ok(true)
    }
}

// Consider both successors of every payload-dependent branch. A mutable
// port, including any read alias of it, may only be accessed by its owning
// lane. This permits conditional overwrites without certifying an untaken
// indirect access, loop, reduction or integer operation.
fn bounded_paths(ops: &[Inst], constants: &[f64], key: &Key) -> bool {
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
    incoming[0] = Some([Unknown; 24]);
    for (pc, &[op, d, a, b]) in ops.iter().enumerate() {
        let Some(mut reg) = incoming[pc] else {
            continue;
        };
        let (d, a, b) = (d as usize, a as usize, b as usize);
        let mut jump = false;
        let mut advance = true;
        match op {
            END => continue,
            JUMP if d > pc => {
                jump = true;
                advance = false;
            }
            BRANCH_ZERO if d > pc => {
                jump = matches!(reg[a], Unknown | Lane | Predicate | Known(0));
                advance = reg[a] != Known(0);
            }
            BOUNDS if valid(reg[d], key.n, key.shapes[a][1 + b]) => {}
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
            EQ | NE => {
                reg[d] = match (reg[a], reg[b]) {
                    (Known(x), Known(y)) => Known(u32::from((x == y) == (op == EQ))),
                    _ => Predicate,
                }
            }
            FINITE | LT..=GE => reg[d] = Predicate,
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
                BOUNDS if !dynamic(dst) => None,
                STORE | TILE_SUM | F_ATOMIC_ADD | W_ATOMIC_ADD if !dynamic(b) => None,
                TID | SIZE => Some(false),
                LITERAL => Some(!exact(constants[a as usize])),
                LOAD if !dynamic(b) => Some(match key.ports[a as usize] {
                    Port::Index(_) => false,
                    Port::Scalar { .. } => !exact(key.scalar(a as usize)),
                    _ => true,
                }),
                MOV | NOT => Some(dynamic(a)),
                ADD | SUB | MUL | DIV | NEG | ABS | SQRT | FINITE => Some(true),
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
    let mut r = Array::<f64>::new(comptime!(plan.slots + 2));
    #[unroll]
    for i in 0..comptime!(plan.slots + 2) {
        r[i] = 0.0f64;
    }
    if ABSOLUTE_POS < count as usize {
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
            comptime!(plan.body.sections.to_vec()),
        );
    }
    if comptime!(plan.tile.is_some()) {
        let total = tile::reduce(r[comptime!(plan.slots)], count);
        if UNIT_POS == 0 {
            let slot = comptime!(ports[plan.tile.unwrap()].index());
            let out = output.index_mut(slot);
            out[CUBE_POS] = total;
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
    for round in 0..2usize {
        let pos = lane + round * 128usize;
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

// Recognize a scatter to map[rows[tid]]. The key must be computed
// unconditionally, before any branch, and survive until the final add.
// Other writes and all aliases are excluded from this schedule.
fn scatter_map(ops: &[Inst]) -> Option<(usize, usize)> {
    let [[TID, t, ..], [BOUNDS, ..], [LOAD, r, rows, i], [MOV, copy, from, _], [BOUNDS, ..], [LOAD, dest, map, j], body @ .., [F_ATOMIC_ADD, _, _, at], [END, ..]] =
        ops
    else {
        return None;
    };
    if t != i
        || r != from
        || copy != j
        || dest != at
        || body.iter().any(|[op, d, ..]| match *op {
            BOUNDS | JUMP | BRANCH_ZERO => false,
            STORE => true,
            _ => d == dest,
        })
    {
        return None;
    }
    Some((*map as usize, *rows as usize))
}

#[cube(launch)]
fn accumulate(values: &[f64], offsets: &[i32], members: &[i32], out: &mut [f64]) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        if start < end {
            // Match the checked packet tree. Tiny launches fold into
            // the old value, larger launches add the completed group.
            let mut sum = values[members[start] as usize];
            if values.len() <= 32usize {
                sum = out[i] + sum;
            }
            for j in start + 1usize..end {
                sum += values[members[j] as usize];
            }
            if values.len() > 32usize {
                sum = out[i] + sum;
            }
            out[i] = sum;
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
    #[ignore = "requires an explicit accelerator"]
    fn replay_selected_scatter() -> Result<()> {
        let gpu = Device::open(std::env::var("DW_TEST_DEVICE").unwrap().parse()?)?;
        let code = [
            [TID, 0, 0, 0],
            [BOUNDS, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [MOV, 0, 1, 0],
            [BOUNDS, 0, 1, 0],
            [LOAD, 1, 1, 0],
            [LOAD, 2, 2, 0],
            [F_ATOMIC_ADD, 2, 3, 1],
            [END, 0, 0, 0],
        ];
        let p = Program::owned(3, code.as_flattened().to_vec(), vec![]);
        for size in [16, 250, 513] {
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
            let expected = out.read()?;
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
            map.write(&vec![-1; size])?;
            assert!(run(&map, &mut out).is_err());
            assert_eq!(out.read()?, expected);
        }
        Ok(())
    }
}
