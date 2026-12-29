// SPDX-License-Identifier: AGPL-3.0-only
//! Compile small independent work-list loops directly into CubeCL. The
//! instruction stream and block boundaries are compile-time inputs. The
//! shader has no opcode fetch, global register bank or per-tick dispatch.
use super::{
    machine::gpu::{checked_store, claim_read},
    Buffer, Device, Result,
};
use crate::tuning::{Family, Kernel, Precision};
use cubecl::prelude::*;
use execution_ir::{op::*, Grid, Queue, WORDS};

mod structured;
#[cfg(feature = "vulkan")]
pub use structured::batch;
pub(super) use structured::{flow::Cache as FlowCache, Key, Replay, Structured};

type Inst = [u32; WORDS];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    Bank,
    Float(usize),
    Index(usize),
}
impl Source {
    fn position(self) -> usize {
        match self {
            Self::Index(i) | Self::Float(i) => i,
            Self::Bank => unreachable!(),
        }
    }
}

// These markers are emitted only by the verified shader compiler.
const PACKET_REDUCE: u32 = u32::MAX;
const IMMEDIATE: u32 = u32::MAX - 1;
const PACKET_MIN: u32 = u32::MAX - 2;
const PACKET_MAX: u32 = u32::MAX - 3;
const PACKET_SUM: u32 = u32::MAX - 4;
const RETRY_ORIGINAL: u32 = u32::MAX - 5;
const PACKET_PRODUCT: u32 = u32::MAX - 6;
// Reuse the packet storage budget for a bitmask and one value per bin.
const BINS: usize = 2 * execution_ir::PACKET;

// A mask and a column of finite extrema per active lane. This covers
// solver controls without depending on native 64-bit atomic floating
// point features. Larger keys always retry the original schedule.
const KEYS: usize = 32;

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub(super) struct Plan {
    large: bool,
    reduction: Option<usize>,
    prefix: Vec<Inst>,
    body: Vec<Vec<Inst>>,
    slots: usize,
    index: usize,
    condition: usize,
    bound: usize,
    step: usize,
}

impl Plan {
    pub(super) fn new(code: &[u32], slots: u32, queue: Queue) -> Option<Self> {
        let (ops, _) = code.as_chunks::<WORDS>();
        if queue.grouped || slots > 48 || ops.len() > 4096 || ops.len() < 24 {
            return None;
        }
        let cursor = Grid::recognize(ops)?;
        let head = ops[ops.len() - 2][1] as usize;
        let first = head + 5;
        let end = ops.len() - 3;
        let mut reduction = None;
        let mut boundaries = std::collections::BTreeSet::from([first, end]);
        for (pc, &[op, d, a, _]) in ops[..end].iter().enumerate() {
            match op {
                TID | LITERAL | MOV | SIZE | BOUNDS | LOAD | STORE | NEG | ABS | SQRT | FINITE
                | NOT | ADD | SUB | MUL | DIV | MIN | MAX | EQ | NE | LT | LE | GT | GE | I_ADD
                | I_SUB | I_MUL | I_DIV | I_MOD | I_AND | BYTE | INT | FLOAT => {}
                F_ATOMIC_MIN | F_ATOMIC_MAX => {
                    if let Some(slot) = reduction {
                        if slot != a as usize {
                            return None;
                        }
                    }
                    reduction = Some(a as usize);
                }
                BRANCH_ZERO | JUMP if pc >= head && pc < first => {}
                BRANCH_ZERO | JUMP if pc >= first && (pc + 1..=end).contains(&(d as usize)) => {
                    boundaries.insert(pc + 1);
                    boundaries.insert(d as usize);
                }
                _ => return None,
            }
        }
        if boundaries.len() > 768 {
            return None;
        }
        let boundaries: Vec<_> = boundaries.into_iter().collect();
        let mut body = Vec::new();
        for pair in boundaries.windows(2) {
            let mut block = ops[pair[0]..pair[1]].to_vec();
            let [op, d, ..] = block.last_mut()?;
            if matches!(*op, BRANCH_ZERO | JUMP) {
                *d = boundaries.binary_search(&(*d as usize)).ok()? as u32;
            }
            body.push(block);
        }
        Some(Self {
            large: ops.len() > 640 || boundaries.len() > 32,
            reduction,
            prefix: ops[..head].to_vec(),
            body,
            slots: slots as usize,
            index: cursor.index - 1,
            condition: ops[head + 1][1] as usize,
            bound: cursor.bound - 1,
            step: cursor.stride - 1,
        })
    }
    pub(super) fn enabled(&self, mode: super::QueueShader) -> bool {
        match mode {
            super::QueueShader::Disabled => false,
            super::QueueShader::Compact => !self.large,
            super::QueueShader::Large => true,
        }
    }
    pub(super) fn run(
        &self,
        device: &Device,
        count: usize,
        table: &[u32],
        input: &Buffer<f64>,
        staged: &mut Buffer<f64>,
        tags: &mut Buffer<i32>,
        lanes: Option<u32>,
    ) -> Result<i32> {
        let gpu = device.accelerator().ok_or("expected a device queue")?;
        let bind = device.resident(table)?;
        let report = device.scratch(3, 0i32)?;
        let capacity = if self.reduction.is_some() {
            (KEYS + 1)
                .checked_mul(count)
                .ok_or("queue reduction size overflow")?
        } else {
            1
        };
        let partials = device.scratch_empty::<f64>(capacity)?;
        let (groups, dim) = if let Some(lanes) = lanes {
            // The profile validates both factors against the adapter.
            let groups = count as u32 / lanes;
            (CubeCount::Static(groups, 1, 1), CubeDim::new_1d(lanes))
        } else {
            // Keep explicit widths independent of queue capacity profiles.
            let launch = device.plan_launch(
                count,
                &[count],
                Kernel {
                    id: 0,
                    family: Family::CompiledQueue,
                    precision: Precision::F64,
                    multiple: false,
                    tiled: false,
                },
            )?;
            (launch.count, launch.dim)
        };
        direct::launch(
            &gpu.client,
            groups,
            dim,
            bind.arg(),
            input.arg(),
            staged.arg(),
            tags.arg(),
            partials.arg(),
            report.arg(),
            count as u32,
            SequenceArg::new(),
            SequenceArg::new(),
            self.clone(),
        );
        device.submitted();
        let status = report.read()?;
        if status[1] != count as i32 {
            return Err("incomplete compiled queue".into());
        }
        if status[0] == 0 && status[2] != 0 {
            let slot = self.reduction.ok_or("unexpected reduction in a queue")?;
            let base = slot * execution_ir::HEADER;
            merge::launch(
                &gpu.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(KEYS as u32),
                partials.arg(),
                tags.arg(),
                staged.arg(),
                count as u32,
                table[base + 2],
                table[base + 1],
            );
            device.submitted();
        }
        Ok(status[0])
    }
}

// Each invocation owns one key. No staged element is read before all
// workers have successfully claimed the same reduction operator.
#[cube(launch)]
fn merge(partials: &[f64], tags: &[i32], staged: &mut [f64], count: u32, base: u32, length: u32) {
    let key = ABSOLUTE_POS;
    if key < length as usize && key < KEYS {
        let pos = base as usize + key;
        let token = tags[pos];
        if token == execution_ir::MINIMUM || token == execution_ir::MAXIMUM {
            let bit = 1u32 << (key as u32);
            let mut value = staged[pos];
            for lane in 0usize..count as usize {
                if (partials[lane] as u32 & bit) != 0u32 {
                    let other = partials[(key + 1usize) * count as usize + lane];
                    if token == execution_ir::MINIMUM {
                        value = value.min(other);
                    } else {
                        value = value.max(other);
                    }
                }
            }
            staged[pos] = value;
        }
    }
}

#[cube]
fn pcg(state: u32) -> u32 {
    let b = state * 747796405u32 + 2891336453u32;
    let c = ((b >> ((b >> 28u32) + 4u32)) ^ b) * 277803737u32;
    (c >> 22u32) ^ c
}

#[cube]
fn contribute(
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    owner: i32,
    base: u32,
    length: u32,
    index: f64,
    value: f64,
    token: i32,
) -> i32 {
    let mut result = 5i32;
    if index >= 0.0f64
        && index < KEYS as f64
        && index < length as f64
        && index.floor() == index
        && value.abs() <= f64::MAX
        && value != 0.0f64
    {
        let key = index as usize;
        let tag = tags[base as usize + key].fetch_max(token);
        if tag == crate::checked::machine::UNTOUCHED || tag == token {
            let lane = (owner - 1i32) as usize;
            let mask = partials[lane] as u32;
            let bit = 1u32 << (key as u32);
            let offset = (key + 1usize) * count as usize + lane;
            let mut next = value;
            if (mask & bit) != 0u32 {
                let prior = partials[offset];
                if token == execution_ir::MINIMUM {
                    next = prior.min(value);
                } else {
                    next = prior.max(value);
                }
            }
            partials[offset] = next;
            partials[lane] = (mask | bit) as f64;
            report[2].fetch_max(1i32);
            result = 0i32;
        }
    }
    -result
}

// Only verified atomic-only bindings can reach this path. Their
// words live in a private part of the tag buffer until the final
// status check. Return a negative status on conversion or wrap.
#[cube]
fn integer_update(
    tags: &mut [Atomic<i32>],
    offset: usize,
    r: &mut Array<f64>,
    #[comptime] op: u32,
    #[comptime] d: usize,
) -> i32 {
    let mut error = 0i32;
    if comptime!(op == I_ATOMIC_LOAD) {
        r[d] = tags[offset].load() as f64;
    } else if comptime!(op == I_FETCH_INC) {
        let prior = tags[offset].fetch_add(1i32);
        if prior == i32::MAX {
            error = -6i32;
        } else {
            r[d] = prior as f64;
        }
    } else {
        let value = r[d];
        if value >= -2147483648.0f64 && value < 2147483648.0f64 && value == value.floor() {
            if comptime!(op == I_ATOMIC_OR) {
                tags[offset].fetch_or(value as i32);
            } else if comptime!(op == I_ATOMIC_MAX) {
                tags[offset].fetch_max(value as i32);
            } else {
                let prior = tags[offset].fetch_add(value as i32);
                let sum = prior as f64 + value;
                if sum < -2147483648.0f64 || sum >= 2147483648.0f64 {
                    error = -6i32;
                }
            }
        } else {
            error = -6i32;
        }
    }
    error
}

// Match checked integer conversion even for bit 31. Unsigned words
// are exactly representable in the FP64 bank. Guard shifts before
// emitting a native operation with a dynamic count.
#[cube]
fn unsigned_word(r: &mut Array<f64>, #[comptime] inst: Inst) -> i32 {
    let op = comptime!(inst[0]);
    let d = comptime!(inst[1] as usize);
    let x = r[comptime!(inst[2] as usize)];
    let mut value = 0.0f64;
    let mut error = 0i32;
    if comptime!(op == U_CAST) {
        if x >= -2147483648.0f64 && x < 2147483648.0f64 && x == x.floor() {
            value = x;
            if x < 0.0f64 {
                value += 4294967296.0f64;
            }
        } else {
            error = -6i32;
        }
    } else if x >= 0.0f64 && x < 4294967296.0f64 && x == x.floor() {
        if comptime!(op == U_TO_INT) {
            value = x;
            if x >= 2147483648.0f64 {
                value -= 4294967296.0f64;
            }
        } else {
            let y = r[comptime!(inst[3] as usize)];
            if y >= 0.0f64 && y < 4294967296.0f64 && y == y.floor() {
                let left = x as u32;
                let right = y as u32;
                if comptime!(op == U_AND) {
                    value = (left & right) as f64;
                } else if comptime!(op == U_OR) {
                    value = (left | right) as f64;
                } else if comptime!(op == U_XOR) {
                    value = (left ^ right) as f64;
                } else if right >= 32u32 {
                    error = -6i32;
                } else if comptime!(op == U_SHL) {
                    value = (left << right) as f64;
                } else {
                    value = (left >> right) as f64;
                }
            } else {
                error = -6i32;
            }
        }
    } else {
        error = -6i32;
    }
    r[d] = value;
    error
}

// A compile-time instruction selects one branch during expansion.
// The only dynamic branches left are the original conditions and
// validation guards. The owner can never refer to a reserved tag.
#[cube]
fn block(
    r: &mut Array<f64>,
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    owner: i32,
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    direct: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    #[comptime] slots: Vec<Source>,
    #[comptime] ops: Vec<Inst>,
) -> i32 {
    let mut target = 0i32;
    #[unroll]
    for i in 0..comptime!(ops.len()) {
        let op = comptime!(ops[i][0]);
        let d = comptime!(ops[i][1] as usize);
        let a = comptime!(ops[i][2] as usize);
        let b = comptime!(ops[i][3] as usize);
        if comptime!(op == TID) {
            r[d] = (owner - 1i32) as f64;
        } else if comptime!(op == IMMEDIATE) {
            r[d] = comptime!(a as f64);
        } else if comptime!(op == LITERAL) {
            r[d] = input[a];
        } else if comptime!(op == RNG_INIT) {
            let seed = r[a] as i32 as u32;
            let offset = r[b] as i32 as u32;
            let state = seed + pcg(offset);
            r[d] = pcg(state) as f64;
        } else if comptime!(op == RNG_INIT_ONE) {
            r[d] = pcg(r[a] as i32 as u32) as f64;
        } else if comptime!(op == RNG_STEP) {
            let state = pcg(r[d] as u32);
            r[d] = state as f64;
            r[b] = (state >> 8) as f64 / 16777216.0f64;
        } else if comptime!(op == RETRY_ORIGINAL) {
            target = -8i32;
        } else if comptime!(op == PACKET_MIN || op == PACKET_MAX || op == PACKET_SUM) {
            // Preserve lane and slot order with the same token and packet
            // layout as the interpreter. Retry before an instruction can
            // cross the interpreter's packet flush boundary.
            let index = r[b];
            let base = comptime!(a * 8);
            let lane = ABSOLUTE_POS;
            let pending = partials[lane] as usize;
            if target == 0i32
                && pending + 1usize < execution_ir::PACKET
                && index >= 0.0f64
                && index < bind[base + 1usize] as f64
                && index == index.floor()
            {
                let pos = bind[base + 2usize] as usize + index as usize;
                let token = comptime!(if op == PACKET_MIN {
                    execution_ir::MINIMUM
                } else if op == PACKET_SUM {
                    execution_ir::SUM
                } else {
                    execution_ir::MAXIMUM
                });
                let prior = tags[pos].fetch_max(token);
                if prior == crate::checked::machine::UNTOUCHED || prior == token {
                    let dst = lane + (1usize + pending * 2usize) * count as usize;
                    partials[dst] = pos as f64;
                    partials[dst + count as usize] = r[d];
                    partials[lane] = (pending + 1usize) as f64;
                } else {
                    target = -5i32;
                }
            } else {
                target = -5i32;
            }
        } else if comptime!(op == PACKET_REDUCE) {
            let base = comptime!(a * 8);
            let index = r[b];
            let lane = ABSOLUTE_POS;
            let mask = partials[lane] as u32;
            if target == 0i32
                && mask.count_ones() < execution_ir::PACKET as u32
                && index >= 0.0f64
                && index < BINS as f64
                && index < bind[base + 1usize] as f64
                && index == index.floor()
            {
                let bit = 1u32 << index as u32;
                if mask & bit == 0u32 {
                    partials[lane + (1usize + index as usize) * count as usize] = r[d];
                    partials[lane] = (mask | bit) as f64;
                } else {
                    target = -5i32;
                }
            } else {
                target = -5i32;
            }
        } else if comptime!(op == F_ATOMIC_ADD) {
            let base = comptime!(a * 8);
            let index = r[b];
            if target == 0i32
                && index >= 0.0f64
                && index < bind[base + 1usize] as f64
                && index == index.floor()
            {
                let pos = bind[base + 2usize] as usize + index as usize;
                // Owner IDs span the launch. The staged packet is local
                // to this window, including an unaligned last window.
                let lane = ABSOLUTE_POS;
                tags[pos].store(execution_ir::SUM);
                partials[lane] = 1.0f64;
                partials[lane + count as usize] = pos as f64;
                partials[lane + 2usize * count as usize] = r[d];
            } else {
                target = -2i32;
            }
        } else if comptime!(op == W_ATOMIC_ADD) {
            // Only lane zero may touch this isolated word. A second
            // contributor invalidates the trial before publication.
            let base = comptime!(a * 8);
            let index = r[b];
            if target == 0i32
                && owner == 1i32
                && index >= 0.0f64
                && index < bind[base + 1usize] as f64
                && index == index.floor()
            {
                let pos = bind[base + 2usize] as usize + index as usize;
                staged[pos] = f64::from_bits(staged[pos].to_bits() + r[d].to_bits());
            } else {
                target = -5i32;
            }
        } else if comptime!(op == PRINT_I32) {
            target = -7i32;
        } else if comptime!(op == BRANCH_ZERO) {
            if target == 0i32 && r[a] == 0.0f64 {
                target = d as i32;
            }
        } else if comptime!(op == JUMP) {
            if target == 0i32 {
                target = d as i32;
            }
        } else if comptime!(op == SIZE || op == BOUNDS) {
            let length = bind[comptime!(a * 8 + 4 + b)] as f64;
            if comptime!(op == SIZE) {
                r[d] = length;
            } else {
                let index = r[d];
                if !(index >= 0.0f64 && index < length && index == index.floor()) {
                    target = -2i32;
                }
            }
        } else if comptime!(op == LANE_GET || op == LANE_SET) {
            let index = r[b];
            let width = comptime!(a % 256);
            if index >= 0.0f64 && index < width as f64 && index.floor() == index {
                // Keep short vectors in registers. A dynamic subscript
                // can spill the entire private register file to memory.
                if comptime!(width <= 16) {
                    let source = r[d];
                    #[unroll]
                    for j in 0..width {
                        if j == index as usize {
                            let lane = comptime!(a / 256 + j);
                            if comptime!(op == LANE_GET) {
                                r[d] = r[lane];
                            } else {
                                r[lane] = source;
                            }
                        }
                    }
                } else {
                    let lane = comptime!(a / 256) + index as usize;
                    if comptime!(op == LANE_GET) {
                        r[d] = r[lane];
                    } else {
                        r[lane] = r[d];
                    }
                }
            } else {
                target = -2i32;
            }
        } else if comptime!(op >= U_CAST && op <= U_SHR) {
            if target == 0i32 {
                target = unsigned_word(r, comptime!(ops[i]));
            }
        } else if comptime!(
            op == LOAD
                || op == STORE
                || op == I_FETCH_INC
                || op == I_ATOMIC_LOAD
                || op == I_ATOMIC_CAS
                || op == I_ATOMIC_EXCH
                || op == I_ATOMIC_ADD
                || op == I_ATOMIC_OR
                || op == I_ATOMIC_MAX
                || op == I_ATOMIC_MIN
                || op == I_ATOMIC_CAS_IDX
        ) {
            let mut index = r[b];
            if comptime!(op == I_ATOMIC_CAS || op == I_ATOMIC_EXCH) {
                index = 0.0f64;
            }
            let base = comptime!(a * 8);
            // A failed ownership claim may have changed a tag. This worker
            // must never touch another staged value after that failure.
            if target == 0i32
                && index >= 0.0f64
                && index < (bind[base + 1usize] as f64)
                && index == index.floor()
            {
                let local = index as usize;
                let pos = bind[base + 2usize] as usize + local;
                if comptime!(op == LOAD && matches!(slots.get(a), Some(Source::Float(_)))) {
                    let slot = comptime!(slots[a].position());
                    r[d] = direct[slot][local];
                } else if comptime!(op == LOAD && matches!(slots.get(a), Some(Source::Index(_)))) {
                    let slot = comptime!(slots[a].position());
                    r[d] = indices[slot][local] as f64;
                } else if comptime!(op == LOAD) {
                    let kind = bind[base + 3usize];
                    if kind == 0u32 {
                        r[d] = input[bind[base] as usize + local];
                    } else if kind == 2u32 {
                        r[d] = tags[pos].load() as f64;
                    } else {
                        let mut error = 0i32;
                        if kind != crate::checked::STAGED_INPUT {
                            error = claim_read(tags, pos, owner);
                        }
                        if error == 0i32 {
                            r[d] = staged[pos];
                        } else {
                            target = -error;
                        }
                    }
                } else if comptime!(op == STORE) {
                    if bind[base + 3usize] == crate::checked::FULL_OUTPUT {
                        if local == (owner - 1i32) as usize {
                            staged[pos] = r[d];
                        } else {
                            target = -3i32;
                        }
                    } else if bind[base + 3usize] == 2u32 {
                        let value = r[d];
                        if value >= -2147483648.0f64
                            && value < 2147483648.0f64
                            && value == value.floor()
                        {
                            tags[pos].store(value as i32);
                        } else {
                            target = -6i32;
                        }
                    } else {
                        let error =
                            checked_store(tags, pos, owner, bind[base + 7usize], r[d], staged);
                        if error != 0i32 {
                            target = -error;
                        }
                    }
                } else {
                    if comptime!(op == I_ATOMIC_CAS) {
                        // b is the replacement register, not an array index.
                        let expected = r[d] as i32;
                        let replacement = r[b] as i32;
                        r[d] = tags[pos].compare_exchange_weak(expected, replacement) as f64;
                    } else if comptime!(op == I_ATOMIC_CAS_IDX) {
                        let first = d >> 8usize;
                        let expected = r[first] as i32;
                        let replacement = r[first + 1usize] as i32;
                        r[first] = tags[pos].compare_exchange_weak(expected, replacement) as f64;
                    } else if comptime!(op == I_ATOMIC_MIN) {
                        let value = r[d];
                        if value >= -2147483648.0f64
                            && value < 2147483648.0f64
                            && value == value.floor()
                        {
                            r[d] = tags[pos].fetch_min(value as i32) as f64;
                        } else {
                            target = -6i32;
                        }
                    } else if comptime!(op == I_ATOMIC_EXCH) {
                        let replacement = r[b] as i32;
                        r[d] = tags[pos].exchange(replacement) as f64;
                    } else {
                        target = integer_update(tags, pos, r, op, d);
                    }
                }
            } else {
                target = -2i32;
            }
        } else if comptime!(op == F_ATOMIC_MIN || op == F_ATOMIC_MAX) {
            if target == 0i32 {
                let base = comptime!(a * 8);
                let token = comptime!(if op == F_ATOMIC_MIN {
                    execution_ir::MINIMUM
                } else {
                    execution_ir::MAXIMUM
                });
                target = contribute(
                    tags,
                    partials,
                    report,
                    count,
                    owner,
                    bind[base + 2usize],
                    bind[base + 1usize],
                    r[b],
                    r[d],
                    token,
                );
            }
        } else {
            let error = arithmetic(r, comptime!(ops[i]));
            if error != 0i32 {
                target = error;
            }
        }
    }
    target
}

#[cube]
fn arithmetic(r: &mut Array<f64>, #[comptime] inst: Inst) -> i32 {
    let op = comptime!(inst[0]);
    let d = comptime!(inst[1] as usize);
    let a = comptime!(inst[2] as usize);
    let b = comptime!(inst[3] as usize);
    let mut target = 0i32;
    let x = r[a];
    let y = r[comptime!(if op < ADD { 0 } else { b })];
    if comptime!(op == MOV) {
        r[d] = x;
    } else if comptime!(op == BYTE || op == INT || op == SHORT || op == USHORT) {
        if x >= -2147483648.0f64 && x < 2147483648.0f64 {
            let bits = x as i32;
            if comptime!(op == BYTE) {
                r[d] = (bits & 255i32) as f64;
            } else if comptime!(op == USHORT) {
                r[d] = (bits & 65535i32) as f64;
            } else if comptime!(op == SHORT) {
                r[d] = (((bits & 65535i32) ^ 32768i32) - 32768i32) as f64;
            } else {
                r[d] = bits as f64;
            }
        } else {
            target = -6i32;
        }
    } else if comptime!(op == FLOAT) {
        let mut narrowed = x as f32;
        if narrowed.is_nan() {
            narrowed = f32::NAN;
        }
        r[d] = narrowed as f64;
    } else if comptime!(op == NEG) {
        r[d] = -x;
    } else if comptime!(op == ABS) {
        r[d] = x.abs();
    } else if comptime!(op == SQRT) {
        r[d] = x.sqrt();
    } else if comptime!(op == LOG) {
        r[d] = crate::math::log64(x);
    } else if comptime!(op == FLOOR) {
        r[d] = x.floor();
    } else if comptime!(op == POW32) {
        r[d] = crate::math::pow32_rounded(x as f32, y as f32) as f64;
    } else if comptime!(op == IS_NAN) {
        r[d] = x.is_nan() as u32 as f64;
    } else if comptime!(op == W_FROM_INT) {
        if x >= -2147483648.0f64 && x < 4294967296.0f64 && x == x.floor() {
            r[d] = f64::from_bits(x as i64 as u64);
        } else {
            target = -6i32;
        }
    } else if comptime!(op == W_ADD) {
        r[d] = f64::from_bits(crate::math::add_u64(x.to_bits(), y.to_bits()));
    } else if comptime!(op == W_SUB) {
        r[d] = f64::from_bits(crate::math::sub_u64(x.to_bits(), y.to_bits()));
    } else if comptime!(op == FINITE) {
        r[d] = (x.abs() <= f64::MAX) as u32 as f64;
    } else if comptime!(op == NOT) {
        r[d] = (x == 0.0f64) as u32 as f64;
    } else if comptime!(op == ADD || op == I_ADD) {
        r[d] = x + y;
    } else if comptime!(op == SUB || op == I_SUB) {
        r[d] = x - y;
    } else if comptime!(op == PACKET_PRODUCT) {
        // The evaluator rounds MUL before ADD/SUB. A runtime negative
        // zero preserves both signs of zero and keeps the driver from
        // contracting this product with its consumer. A literal folds away.
        r[d] = fma(x, y, r[r.len() - 1usize]);
    } else if comptime!(op == MUL || op == I_MUL) {
        r[d] = x * y;
    } else if comptime!(op == DIV) {
        r[d] = x / y;
    } else if comptime!(op == POW) {
        r[d] = crate::math::pow64(x, y);
    } else if comptime!(op == MIN) {
        r[d] = x.min(y);
    } else if comptime!(op == MAX) {
        r[d] = x.max(y);
    } else if comptime!(op == EQ) {
        r[d] = (x == y) as u32 as f64;
    } else if comptime!(op == NE) {
        r[d] = (x != y) as u32 as f64;
    } else if comptime!(op == LT) {
        r[d] = (x < y) as u32 as f64;
    } else if comptime!(op == LE) {
        r[d] = (x <= y) as u32 as f64;
    } else if comptime!(op == GT) {
        r[d] = (x > y) as u32 as f64;
    } else if comptime!(op == GE) {
        r[d] = (x >= y) as u32 as f64;
    } else {
        if x >= -2147483648.0f64
            && x < 2147483648.0f64
            && y >= -2147483648.0f64
            && y < 2147483648.0f64
        {
            let left = x as i32;
            let right = y as i32;
            if comptime!(op == I_AND) {
                r[d] = (left & right) as f64;
            } else if comptime!(op == I_OR) {
                r[d] = (left | right) as f64;
            } else if comptime!(op == I_XOR) {
                r[d] = (left ^ right) as f64;
            } else if comptime!(op == I_SHL || op == I_SHR) {
                if right < 0i32 || right >= 32i32 {
                    target = -6i32;
                } else if comptime!(op == I_SHL) {
                    r[d] = (left << right) as f64;
                } else {
                    r[d] = (left >> right) as f64;
                }
            } else if right == 0i32 || (left == i32::MIN && right == -1i32) {
                target = -6i32;
            } else if comptime!(op == I_DIV) {
                r[d] = (left / right) as f64;
            } else {
                r[d] = (left % right) as f64;
            }
        } else {
            target = -6i32;
        }
    }
    if comptime!(op == I_ADD || op == I_SUB || op == I_MUL) {
        if !(r[d] >= -2147483648.0f64 && r[d] < 2147483648.0f64) {
            target = -6i32;
        }
    }
    target
}

#[cube(launch)]
fn direct(
    bind: &[u32],
    input: &[f64],
    staged: &mut [f64],
    tags: &mut [Atomic<i32>],
    partials: &mut [f64],
    report: &mut [Atomic<i32>],
    count: u32,
    direct: &Sequence<Box<[f64]>>,
    indices: &Sequence<Box<[i32]>>,
    #[comptime] plan: Plan,
) {
    let lane = ABSOLUTE_POS;
    if lane < count as usize {
        let owner = lane as i32 + 1i32;
        if comptime!(plan.reduction.is_some()) {
            partials[lane] = 0.0f64;
        }
        let mut r = Array::<f64>::new(comptime!(plan.slots));
        #[unroll]
        for i in 0..comptime!(plan.slots) {
            r[i] = 0.0f64;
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
            comptime!(Vec::new()),
            comptime!(plan.prefix.clone()),
        );
        let index = comptime!(plan.index);
        let step = comptime!(plan.step);
        let bound = comptime!(plan.bound);
        let mut passes = 0u32;
        while status == 0i32
            && r[index] < r[bound]
            && passes < comptime!(execution_ir::MAX_TICKS as u32 - 1)
        {
            r[comptime!(plan.condition)] = 1.0f64;
            let mut jump = 0i32;
            #[unroll]
            for j in 0..comptime!(plan.body.len()) {
                if status == 0i32 && jump <= j as i32 {
                    let result = block(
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
                        comptime!(Vec::new()),
                        comptime!(plan.body[j].clone()),
                    );
                    if result < 0i32 {
                        status = result;
                    }
                    jump = result;
                }
            }
            r[index] += r[step];
            if !(r[index] < 2147483648.0f64) {
                status = -6i32;
            }
            passes += 1u32;
        }
        if r[index] < r[bound] && status == 0i32 {
            status = -1i32;
        }
        if status != 0i32 {
            report[0].fetch_max(status.abs());
        }
        report[1].fetch_add(1i32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checked::{take_compiled_path, Binding, CompiledPath, Program};

    #[test]
    #[ignore = "requires an explicit accelerator"]
    fn compiled_queue_preserves_transaction() -> Result<()> {
        let target = std::env::var("DW_TEST_DEVICE").expect("device").parse()?;
        assert_ne!(target, crate::Target::Cpu);
        let device = Device::open(target)?;
        let ops = [
            [LITERAL, 0, 0, 0],
            [LOAD, 1, 0, 0],
            [TID, 2, 0, 0],
            [SIZE, 3, 1, 0],
            [LOAD, 9, 4, 0],
            [GT, 4, 1, 0],
            [BRANCH_ZERO, 9, 4, 0],
            [LT, 5, 2, 3],
            [JUMP, 10, 0, 0],
            [GT, 5, 2, 3],
            [BRANCH_ZERO, 26, 5, 0],
            [LOAD, 6, 1, 2],
            [BOUNDS, 6, 2, 0],
            [LOAD, 7, 2, 6],
            [GT, 8, 7, 0],
            [BRANCH_ZERO, 18, 8, 0],
            [ADD, 7, 7, 7],
            [JUMP, 19, 0, 0],
            [NEG, 7, 7, 0],
            [STORE, 7, 2, 6],
            [GT, 8, 7, 9],
            [BRANCH_ZERO, 24, 8, 0],
            [LOAD, 8, 5, 0],
            [F_ATOMIC_MAX, 7, 3, 8],
            [I_ADD, 2, 2, 1],
            [JUMP, 6, 0, 0],
            [END, 0, 0, 0],
        ];
        let kernel = Program::new(10, ops.as_flattened(), &[0.]).with_queue(17, true)?;
        let mut indices: Vec<i32> = (0..513).rev().collect();
        let original: Vec<f64> = (-256..257).map(f64::from).collect();
        let mut expected = original.clone();
        for x in &mut expected {
            *x = if *x > 0.0 { *x * 2.0 } else { -*x };
        }
        for trial in 0..5 {
            let mut output = device.upload(&original)?;
            let mut peak = device.upload(&[0f64; 33])?;
            let key = if trial == 2 { 32 } else { 31 };
            let threshold = if matches!(trial, 1 | 2) { 1. } else { 5000. };
            if trial == 3 {
                indices[512] = indices[0];
                expected[512] *= 2.;
                expected[0] = original[0];
            }
            if trial == 4 {
                indices[512] = 513;
            }
            let map = device.upload(&indices)?;
            let result = kernel.execute(
                &device,
                1,
                &mut [
                    Binding::Scalar(1.),
                    Binding::Input(&map, 1, 1),
                    Binding::Update(&mut output, 1, 1),
                    Binding::Update(&mut peak, 1, 1),
                    Binding::Scalar(threshold),
                    Binding::Scalar(key as f64),
                ],
            );
            let route = take_compiled_path();
            if trial == 4 {
                assert!(result.is_err());
                assert_eq!(output.read()?, original);
            } else {
                result?;
                assert_eq!(output.read()?, expected);
            }
            let mut maxima = [0.; 33];
            if matches!(trial, 1 | 2) {
                maxima[key] = 512.;
            }
            assert_eq!(peak.read()?, maxima);
            if trial < 2 {
                assert_eq!(route, Some(CompiledPath::DirectQueue(17)));
            } else {
                assert_eq!(route, None);
            }
        }
        Ok(())
    }
}
