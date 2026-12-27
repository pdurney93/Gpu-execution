// SPDX-License-Identifier: AGPL-3.0-only
//! One worker per logical invocation. The first row holds resumable
//! program counters. Registers are interleaved by worker so simultaneous
//! accesses to the same operand are contiguous on the device.
// CubeCL needs explicit range tests and an outer lane guard on reads.
#![allow(clippy::too_many_arguments, clippy::manual_range_contains)]

// Each staged scalar has one monotonically increasing atomic tag. The
// untouched value is below every negative (reader) ID. Zero means shared
// readers. Positive IDs are exclusive writers or reserved reduction kinds.
// The worker bound in dispatch keeps these five cases disjoint.
pub(super) const UNTOUCHED: i32 = -2147483647;

macro_rules! evaluator {
    ($item:ty; $(#[$attr:meta])* ; $(#[$special:meta])*) => {
        $(#[$attr])*
        #[inline]
        pub(in crate::checked) fn claim_read(tags: &mut [Atomic<i32>], offset: usize, owner: i32) -> i32 {
            let mut error = 0i32;
            let prior = tags[offset].fetch_max(-owner);
            if prior < 0i32 && prior != crate::checked::machine::UNTOUCHED && prior != -owner {
                // A second reader must promote to shared *before*
                // reading or proceeding to any subsequent store.
                // If the original reader became a writer in the
                // meantime, the promotion detects it here.
                if tags[offset].fetch_max(0i32) > 0i32 {
                    error = 4i32;
                }
            } else if prior > 0i32 && prior != owner {
                error = 4i32;
            }
            error
        }

        $(#[$attr])*
        #[inline]
        pub(in crate::checked) fn claim_write(
            tags: &mut [Atomic<i32>], offset: usize, owner: i32
        ) -> i32 {
            let prior = tags[offset].fetch_max(owner);
            // Only the sole reader can upgrade its own tag. A
            // failed claimant exits without touching the value.
            let mut error = 0i32;
            if prior != crate::checked::machine::UNTOUCHED && prior != -owner && prior != owner {
                error = if prior <= 0i32 { 4i32 } else { 3i32 };
            }
            error
        }

        $(#[$attr])*
        #[inline]
        pub(in crate::checked) fn checked_store(
            tags: &mut [Atomic<i32>], offset: usize, owner: i32,
            kind: u32, src: f64, staged: &mut [f64]
        ) -> i32 {
            let mut error = claim_write(tags, offset, owner);
            if error == 0i32 {
                let mut value = src;
                if kind == 1u32 {
                    let mut narrowed = value as f32;
                    if narrowed.is_nan() { narrowed = f32::NAN; }
                    value = narrowed as f64;
                }
                if kind >= 2u32 && kind < crate::checked::storage::SIGNED {
                    let valid = (kind == 2u32
                        && value >= -2147483648.0f64
                        && value < 2147483648.0f64)
                        || (kind == 3u32 && value >= 0.0f64 && value < 256.0f64)
                        || (kind == 4u32 && value >= 0.0f64 && value < 65536.0f64)
                        || (kind == 5u32 && value >= -32768.0f64 && value < 32768.0f64)
                        || (kind == 6u32 && value >= 0.0f64 && value < 4294967296.0f64);
                    if !(valid && value == value.floor()) {
                        error = 6i32;
                    }
                }
                staged[offset] = value;
            }
            error
        }

        $(#[$attr])*
        pub(in crate::checked) fn run(
            lane: usize,
            first: usize,
            owner: i32,
            count: usize,
            packet: usize,
            code: &[u32],
            bind: &[u32],
            input: &[$item],
            staged: &mut [f64],
            regs: &mut [f64],
            tags: &mut [Atomic<i32>],
            budget: u32,
            queued: usize,
            $(#[$special])* extended: bool,
            $(#[$special])* wide: bool,
            $(#[$special])* geometry: bool,
        ) -> i32 {
            let mut pc = regs[lane] as i32;
            let mut error = 0i32;
            let mut work = 0u32;
            let mut pending = queued;
            while pc >= 0i32
                && error == 0i32
                && work < budget
                && pending < execution_ir::PACKET
            {
                let start = (pc as usize) * 4usize;
                let inst = code[start];
                let d = code[start + 1usize] as usize;
                let a = code[start + 2usize] as usize;
                let b = code[start + 3usize] as usize;
                let mut target = lane;
                if inst != op::END && inst != op::JUMP && inst != op::BRANCH_ZERO {
                    let mut output = d;
                    if inst == op::MESH_EVAL_POSITION || inst == op::MESH_QUERY_POINT
                        || inst == op::MESH_QUERY_RAY || inst == op::VOLUME_WORLD_TO_INDEX
                        || inst == op::VOLUME_SAMPLE_GRAD_F
                        || inst == op::I_ATOMIC_CAS_IDX
                    {
                        output = d >> 8usize;
                    }
                    target = lane + (output + 1usize) * count;
                }
                pc += 1i32;
                work += 1u32;
                if inst >= op::W_FROM_INT && inst <= op::W_UNSIGNED_LT {
                    // No floating arithmetic on word payloads, including NaNs and -0.
                    if wide {
                        let x = regs[lane + (a + 1usize) * count];
                        let lhs = x.to_bits();
                        let mut value = 0.0f64;
                        if inst == op::W_FROM_INT {
                            if x >= -2147483648.0f64 && x < 4294967296.0f64 && x == x.floor() {
                                value = f64::from_bits(x as i64 as u64);
                            } else { error = 6i32; }
                        } else if inst == op::W_TO_INT {
                            value = lhs as i32 as f64;
                        } else if inst == op::W_TO_UINT {
                            value = lhs as u32 as f64;
                        } else if inst == op::W_TO_DOUBLE {
                            value = lhs as i64 as f64;
                        } else if inst == op::W_UNSIGNED_TO_DOUBLE {
                            value = lhs as f64;
                        } else {
                            let rhs = regs[lane + (b + 1usize) * count].to_bits();
                            if inst == op::W_EQ { value = (lhs == rhs) as u32 as f64; }
                            else if inst == op::W_LT { value = ((lhs as i64) < (rhs as i64)) as u32 as f64; }
                            else if inst == op::W_UNSIGNED_LT { value = (lhs < rhs) as u32 as f64; }
                            else {
                                let mut bits = 0u64;
                                if inst == op::W_ADD { bits = crate::math::add_u64(lhs, rhs); }
                                else if inst == op::W_SUB { bits = crate::math::sub_u64(lhs, rhs); }
                                else if inst == op::W_MUL { bits = crate::math::mul_u64(lhs, rhs); }
                                else if inst == op::W_AND { bits = lhs & rhs; }
                                else if inst == op::W_OR { bits = lhs | rhs; }
                                else if inst == op::W_XOR { bits = lhs ^ rhs; }
                                else if rhs >= 64u64 { error = 6i32; }
                                else if inst == op::W_SHL { bits = lhs << rhs; }
                                else if inst == op::W_SHR { bits = ((lhs as i64) >> (rhs as i64)) as u64; }
                                else { bits = lhs >> rhs; }
                                value = f64::from_bits(bits);
                            }
                        }
                        regs[target] = value;
                    } else { error = 7i32; }
                } else if inst >= op::U_CAST && inst <= op::U_SHR {
                    // The bank holds every 32-bit integer exactly. Convert
                    // negative signed values modulo 2^32 before shifting.
                    let x = regs[lane + (a + 1usize) * count];
                    let mut value = 0.0f64;
                    if inst == op::U_CAST {
                        if x >= -2147483648.0f64 && x < 2147483648.0f64 && x == x.floor() {
                            value = x;
                            if x < 0.0f64 { value += 4294967296.0f64; }
                        } else { error = 6i32; }
                    } else if x >= 0.0f64 && x < 4294967296.0f64 && x == x.floor() {
                        if inst == op::U_TO_INT {
                            value = x;
                            if x >= 2147483648.0f64 { value -= 4294967296.0f64; }
                        } else {
                            let y = regs[lane + (b + 1usize) * count];
                            if y >= 0.0f64 && y < 4294967296.0f64 && y == y.floor() {
                                let lhs = x as u32;
                                let rhs = y as u32;
                                if inst == op::U_AND { value = (lhs & rhs) as f64; }
                                else if inst == op::U_OR { value = (lhs | rhs) as f64; }
                                else if inst == op::U_XOR { value = (lhs ^ rhs) as f64; }
                                else if rhs >= 32u32 { error = 6i32; }
                                else if inst == op::U_SHL { value = (lhs << rhs) as f64; }
                                else { value = (lhs >> rhs) as f64; }
                            } else { error = 6i32; }
                        }
                    } else { error = 6i32; }
                    regs[target] = value;
                } else if inst == op::POW32 {
                    if extended {
                        let x = regs[lane + (a + 1usize) * count] as f32;
                        let y = regs[lane + (b + 1usize) * count] as f32;
                        let value = crate::math::pow32_rounded(x,y);
                        regs[target] = value as f64;
                    } else {
                        error = 7i32;
                    }
                } else if inst == op::ACOS || inst == op::LOG2
                    || inst == op::ATAN || inst == op::TAN || inst == op::TANH || inst == op::CBRT
                {
                    let x = regs[lane + (a + 1usize) * count];
                    if !extended {
                        error = 7i32;
                    } else if inst == op::ATAN {
                        regs[target] = crate::math::atan64(x);
                    } else if inst == op::TAN {
                        regs[target] = crate::math::tan64(x);
                    } else if inst == op::TANH {
                        regs[target] = crate::math::tanh64(x);
                    } else if inst == op::CBRT {
                        regs[target] = crate::math::cbrt64(x);
                    } else if inst == op::ACOS {
                        regs[target] = crate::math::acos64(x);
                    } else {
                        regs[target] = crate::math::log2_64(x);
                    }
                } else if inst == op::SIN || inst == op::COS {
                    let x = regs[lane + (a + 1usize) * count];
                    if extended {
                        if inst == op::COS {
                            regs[target] = crate::math::cos64(x);
                        } else {
                            regs[target] = crate::math::sin64(x);
                        }
                    } else {
                        error = 7i32;
                    }
                } else if inst >= op::MOV && inst <= op::I_SHR {
                    let x = regs[lane + (a + 1usize) * count];
                    let mut y = 0.0f64;
                    if inst >= op::ADD {
                        y = regs[lane + (b + 1usize) * count];
                    }
                    let mut value = 0.0f64;
                    match inst {
                        op::MOV => {
                            value = x;
                        }
                        op::NEG => {
                            value = -x;
                        }
                        op::ABS => {
                            value = x.abs();
                        }
                        op::SQRT => {
                            value = x.sqrt();
                        }
                        op::LOG => {
                            if extended {
                                value = crate::math::log64(x);
                            } else {
                                error = 7i32;
                            }
                        }
                        op::EXP => {
                            if extended {
                                value = crate::math::exp64(x);
                            } else {
                                error = 7i32;
                            }
                        }
                        op::FLOOR => {
                            value = x.floor();
                        }
                        op::FINITE => {
                            if x.abs() <= 1.7976931348623157e308f64 {
                                value = 1.0f64;
                            }
                        }
                        op::IS_NAN => {
                            if x.is_nan() {
                                value = 1.0f64;
                            }
                        }
                        op::NOT => {
                            if x == 0.0f64 {
                                value = 1.0f64;
                            }
                        }
                        op::INT | op::SHORT | op::BYTE | op::USHORT => {
                            if x >= -2147483648.0f64 && x < 2147483648.0f64 {
                                let bits = x as i32;
                                if inst == op::BYTE {
                                    value = (bits & 255i32) as f64;
                                } else if inst == op::USHORT {
                                    value = (bits & 65535i32) as f64;
                                } else if inst == op::SHORT {
                                    value = (((bits & 65535i32) ^ 32768i32) - 32768i32) as f64;
                                } else {
                                    value = bits as f64;
                                }
                            } else {
                                error = 6i32;
                            }
                        }
                        op::FLOAT => {
                            // Keep the narrowing visible to CubeCL. Nested
                            // casts can collapse to an identity conversion.
                            let mut narrowed = x as f32;
                            if narrowed.is_nan() { narrowed = f32::NAN; }
                            value = narrowed as f64;
                        }
                        op::ADD | op::I_ADD => {
                            value = x + y;
                        }
                        op::SUB | op::I_SUB => {
                            value = x - y;
                        }
                        op::MUL | op::I_MUL => {
                            value = x * y;
                        }
                        op::DIV => {
                            value = x / y;
                        }
                        op::POW => {
                            if extended {
                                value = crate::math::pow64(x, y);
                            } else {
                                error = 7i32;
                            }
                        }
                        op::MIN => {
                            value = x.min(y);
                        }
                        op::MAX => {
                            value = x.max(y);
                        }
                        op::EQ => {
                            if x == y {
                                value = 1.0f64;
                            }
                        }
                        op::NE => {
                            if x != y {
                                value = 1.0f64;
                            }
                        }
                        op::LT => {
                            if x < y {
                                value = 1.0f64;
                            }
                        }
                        op::LE => {
                            if x <= y {
                                value = 1.0f64;
                            }
                        }
                        op::GT => {
                            if x > y {
                                value = 1.0f64;
                            }
                        }
                        op::GE => {
                            if x >= y {
                                value = 1.0f64;
                            }
                        }
                        _ => {
                            if x >= -2147483648.0f64
                                && x < 2147483648.0f64
                                && y >= -2147483648.0f64
                                && y < 2147483648.0f64
                            {
                                let left = x as i32;
                                let right = y as i32;
                                if inst == op::I_DIV || inst == op::I_MOD {
                                    if right == 0i32 || (x == -2147483648.0f64 && right == -1i32) {
                                        error = 6i32;
                                    } else if inst == op::I_DIV {
                                        value = (left / right) as f64;
                                    } else {
                                        value = (left % right) as f64;
                                    }
                                } else if inst == op::I_AND {
                                    value = (left & right) as f64;
                                } else if inst == op::I_OR {
                                    value = (left | right) as f64;
                                } else if inst == op::I_XOR {
                                    value = (left ^ right) as f64;
                                } else if right < 0i32 || right >= 32i32 {
                                    error = 6i32;
                                } else if inst == op::I_SHL {
                                    value = (left << right) as f64;
                                } else {
                                    value = (left >> right) as f64;
                                }
                            } else {
                                error = 6i32;
                            }
                        }
                    }
                    if inst >= op::I_ADD && !(value >= -2147483648.0f64 && value < 2147483648.0f64) {
                        error = 6i32;
                    }
                    regs[target] = value;
                } else if inst == op::END {
                    pc = -1i32;
                } else if inst == op::JUMP {
                    pc = d as i32;
                } else if inst == op::BRANCH_ZERO {
                    if regs[lane + (a + 1usize) * count] == 0.0f64 {
                        pc = d as i32;
                    }
                } else if inst == op::REQUIRE {
                    if regs[target] == 0.0f64 { error = 10i32; }
                } else if inst == op::TID {
                    regs[target] = (first + lane) as f64;
                } else if inst == op::LITERAL {
                    regs[target] = fetch(input, 0usize, a);
                } else if inst == op::PRINT_I32 {
                    let end = tags.len() - 1usize;
                    let prior = tags[end].fetch_add(1i32);
                    let ticket = prior - crate::checked::machine::UNTOUCHED;
                    if (ticket as usize) < crate::checked::DIAGNOSTIC_LIMIT {
                        let slot = end - 2usize * (ticket as usize + 1usize);
                        atomic_store(tags, slot, a as i32);
                        atomic_store(tags, slot + 1usize, regs[target] as i32);
                    } else {
                        error = 9i32;
                    }
                } else if inst == op::RNG_INIT {
                    let seed = regs[lane + (a + 1usize) * count] as i32 as u32;
                    let offset = regs[lane + (b + 1usize) * count] as i32 as u32;
                    regs[target] = pcg_init(seed, offset) as f64;
                } else if inst == op::RNG_INIT_ONE {
                    let seed = regs[lane + (a + 1usize) * count] as i32 as u32;
                    regs[target] = pcg(seed) as f64;
                } else if inst == op::RNG_STEP {
                    let next = pcg(regs[target] as u32);
                    regs[target] = next as f64;
                    regs[lane + (b + 1usize) * count] = ((next >> 8) as f64) / 16777216.0f64;
                } else if inst >= op::MESH_EVAL_POSITION && inst <= op::MESH_AABB_QUERY_NEXT {
                    if geometry {
                        error = spatial(inst, a, b, regs, target, input, lane, count);
                    } else { error = 7i32; }
                } else if inst == op::LANE_GET || inst == op::LANE_SET {
                    let index = regs[lane + (b + 1usize) * count];
                    let width = a % 256usize;
                    if index >= 0.0f64 && index < (width as f64) && index == index.floor() {
                        let slot = lane + ((a / 256usize) + index as usize + 1usize) * count;
                        if inst == op::LANE_GET {
                            let value = regs[slot];
                            regs[target] = value;
                        } else {
                            let value = regs[target];
                            regs[slot] = value;
                        }
                    } else {
                        error = 2i32;
                    }
                } else {
                    let base = a * 8usize;
                    if inst == op::SIZE || inst == op::BOUNDS {
                        let n = bind[base + 4usize + b] as f64;
                        if inst == op::SIZE {
                            regs[target] = n;
                        } else {
                            let pos = regs[target];
                            if !(pos >= 0.0f64 && pos < n && pos == pos.floor()) {
                                error = 2i32;
                            }
                        }
                    } else {
                        let index = if inst == op::I_ATOMIC_CAS || inst == op::I_ATOMIC_EXCH {
                            0.0f64
                        } else {
                            regs[lane + (b + 1usize) * count]
                        };
                        if index >= 0.0f64 && index < (bind[base + 1usize] as f64) && index == index.floor()
                        {
                            let local = index as usize;
                            let offset = bind[base + 2usize] as usize + local;
                            if inst == op::LOAD {
                                let kind = bind[base + 3usize];
                                if kind == 2u32 {
                                    regs[target] = atomic_load(tags, offset) as f64;
                                } else if kind != 0u32 {
                                    if kind != crate::checked::STAGED_INPUT {
                                        error = claim_read(tags,offset,owner);
                                    }
                                    if error == 0i32 {
                                        regs[target] = staged[offset];
                                    }
                                } else {
                                    regs[target] = fetch(input, bind[base] as usize, local);
                                }
                            } else if inst == op::I_ATOMIC_LOAD {
                                regs[target] = atomic_load(tags, offset) as f64;
                            } else if inst == op::I_ATOMIC_CAS {
                                let expected = regs[target] as i32;
                                let replacement = regs[lane + (b + 1usize) * count] as i32;
                                regs[target] = atomic_cas(tags, offset, expected, replacement) as f64;
                            } else if inst == op::I_ATOMIC_CAS_IDX {
                                let expected = regs[target] as i32;
                                let replacement = regs[target + count] as i32;
                                regs[target] = atomic_cas(tags, offset, expected, replacement) as f64;
                            } else if inst == op::I_ATOMIC_MIN {
                                let value = regs[target];
                                if value >= -2147483648.0f64
                                    && value < 2147483648.0f64
                                    && value == value.floor()
                                {
                                    regs[target] = atomic_min(tags, offset, value as i32) as f64;
                                } else {
                                    error = 6i32;
                                }
                            } else if inst == op::I_ATOMIC_EXCH {
                                let replacement = regs[lane + (b + 1usize) * count] as i32;
                                regs[target] = atomic_exchange(tags, offset, replacement) as f64;
                            } else if inst == op::I_FETCH_INC {
                                // The isolated counter lives in the transactional
                                // atomic bank. A wrap aborts before publication.
                                let old=tags[offset].fetch_add(1i32);
                                if old == 2147483647i32 {
                                    error=6i32;
                                } else {
                                    regs[target]=old as f64;
                                }
                            } else if inst == op::STORE {
                                if bind[base + 3usize] == 2u32 {
                                    let value = regs[target];
                                    if value >= -2147483648.0f64 && value < 2147483648.0f64 && value == value.floor() {
                                        atomic_store(tags, offset, value as i32);
                                    } else {
                                        error = 6i32;
                                    }
                                } else {
                                    error = checked_store(tags,offset,owner,bind[base + 7usize],regs[target],staged);
                                }
                            } else if inst == op::W_ATOMIC_ADD || inst == op::W_ATOMIC_MAX
                                || inst == op::F_ATOMIC_ADD
                                || inst == op::F_ATOMIC_MIN
                                || inst == op::TILE_SUM || inst == op::TILE_MAX
                                || inst == op::F_ATOMIC_MAX
                            {
                                // Reserved writer tokens distinguish ordinary reads
                                // and writes from homogeneous packet reductions.
                                let mut token = 2147483647i32;
                                if inst == op::TILE_SUM {
                                    token = execution_ir::GROUP_SUM;
                                } else if inst == op::TILE_MAX {
                                    token = execution_ir::GROUP_MAX;
                                } else if inst == op::W_ATOMIC_ADD {
                                    token = execution_ir::SUM_WORD;
                                } else if inst == op::W_ATOMIC_MAX {
                                    token = execution_ir::MAX_I64;
                                } else if inst == op::F_ATOMIC_MIN {
                                    token -= 1i32;
                                } else if inst == op::F_ATOMIC_MAX {
                                    token -= 2i32;
                                } else if bind[base + 7usize] == 1u32 {
                                    token = execution_ir::SUM32;
                                }
                                let prior = tags[offset].fetch_max(token);
                                if prior != crate::checked::machine::UNTOUCHED && prior != token {
                                    error = 5i32;
                                } else {
                                    // Only the first claimant replaces the old output.
                                    // Packet folding starts after the dispatch barrier.
                                    if prior == crate::checked::machine::UNTOUCHED {
                                        if inst == op::TILE_SUM { staged[offset] = 0.0f64; }
                                        if inst == op::TILE_MAX { staged[offset] = f64::NEG_INFINITY; }
                                    }
                                    let dst = packet + lane + (1usize + pending * 2usize) * count;
                                    regs[dst] = offset as f64;
                                    let contribution = regs[target];
                                    regs[dst + count] = contribution;
                                    pending += 1usize;
                                }
                            } else {
                                let value = regs[target];
                                if value >= -2147483648.0f64
                                    && value < 2147483648.0f64
                                    && value == value.floor()
                                {
                                    if inst == op::I_ATOMIC_MAX {
                                        tags[offset].fetch_max(value as i32);
                                    } else if inst == op::I_ATOMIC_OR {
                                        tags[offset].fetch_or(value as i32);
                                    } else {
                                        let old = tags[offset].fetch_add(value as i32);
                                        let sum = old as f64 + value;
                                        if !(sum >= -2147483648.0f64 && sum < 2147483648.0f64) {
                                            error = 6i32;
                                        }
                                    }
                                } else {
                                    error = 6i32;
                                }
                            }
                        } else {
                            error = 2i32;
                        }
                    }
                }
            }
            if packet > 0usize {
                regs[packet + lane] = pending as f64;
            }
            regs[lane] = pc as f64;
            if pc >= 0i32 && error == 0i32 {
                error = 1i32;
            }
            error
        }

    };
}
pub(super) mod cpu {
    use execution_ir::op;
    // The CPU evaluates one worker at a time and holds the exclusive
    // lease on the tag bank for the whole launch. Use that storage
    // directly, retaining device fetch semantics and the prior value.
    pub(in crate::checked) type Atomic<T> = T;
    pub(in crate::checked) fn atomic_load(tags: &mut [Atomic<i32>], offset: usize) -> i32 {
        tags[offset]
    }
    pub(in crate::checked) fn atomic_store(tags: &mut [Atomic<i32>], offset: usize, value: i32) {
        tags[offset] = value;
    }
    pub(in crate::checked) fn atomic_cas(
        tags: &mut [Atomic<i32>],
        offset: usize,
        expected: i32,
        replacement: i32,
    ) -> i32 {
        let prior = tags[offset];
        if prior == expected {
            tags[offset] = replacement;
        }
        prior
    }
    pub(in crate::checked) fn atomic_min(tags: &mut [Atomic<i32>], offset: usize, value: i32) -> i32 {
        let prior = tags[offset];
        if value < prior {
            tags[offset] = value;
        }
        prior
    }
    pub(in crate::checked) fn atomic_exchange(
        tags: &mut [Atomic<i32>],
        offset: usize,
        value: i32,
    ) -> i32 {
        let prior = tags[offset];
        tags[offset] = value;
        prior
    }
    fn spatial(
        inst: u32,
        a: usize,
        b: usize,
        regs: &mut [f64],
        target: usize,
        _input: &[&[f64]],
        _lane: usize,
        _count: usize,
    ) -> i32 {
        crate::warp_spatial::spatial(inst, a, b, regs, target)
    }
    pub(in crate::checked) fn pcg(state: u32) -> u32 {
        let b = state.wrapping_mul(747796405).wrapping_add(2891336453);
        let c = ((b >> ((b >> 28) + 4)) ^ b).wrapping_mul(277803737);
        (c >> 22) ^ c
    }
    pub(in crate::checked) fn pcg_init(seed: u32, offset: u32) -> u32 {
        pcg(seed.wrapping_add(pcg(offset)))
    }

    trait Fetch {
        fn fetch_max(&mut self, value: i32) -> i32;
        fn fetch_or(&mut self, value: i32) -> i32;
        fn fetch_add(&mut self, value: i32) -> i32;
    }
    impl Fetch for i32 {
        fn fetch_max(&mut self, value: i32) -> i32 {
            let prior = *self;
            *self = prior.max(value);
            prior
        }
        fn fetch_or(&mut self, value: i32) -> i32 {
            let prior = *self;
            *self |= value;
            prior
        }
        fn fetch_add(&mut self, value: i32) -> i32 {
            let prior = *self;
            *self = prior.wrapping_add(value);
            prior
        }
    }
    #[inline]
    fn fetch(input: &[&[f64]], view: usize, index: usize) -> f64 {
        input[view][index]
    }
    evaluator!(&[f64]; ;);
}
pub(super) use cpu::run;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub(super) mod gpu {
    use cubecl::prelude::*;
    use execution_ir::op;
    #[cube]
    fn atomic_load(tags: &mut [Atomic<i32>], offset: usize) -> i32 {
        tags[offset].load()
    }
    #[cube]
    fn atomic_store(tags: &mut [Atomic<i32>], offset: usize, value: i32) {
        tags[offset].store(value)
    }
    #[cube]
    fn atomic_cas(tags: &mut [Atomic<i32>], offset: usize, expected: i32, replacement: i32) -> i32 {
        // CubeCL 0.11.4 lowers this to OpAtomicCompareExchange on SPIR-V
        // and atomicCAS on CUDA/HIP. Both are strong and return the old
        // value. Retrying on equality would repeat a successful operation.
        tags[offset].compare_exchange_weak(expected, replacement)
    }
    #[cube]
    fn atomic_min(tags: &mut [Atomic<i32>], offset: usize, value: i32) -> i32 {
        tags[offset].fetch_min(value)
    }
    #[cube]
    fn atomic_exchange(tags: &mut [Atomic<i32>], offset: usize, value: i32) -> i32 {
        tags[offset].exchange(value)
    }

    // State registers contain opaque tokens, never resource offsets. Only
    // output rows can alias a cursor; the PC, packets and scratch cannot.
    // A slot is reclaimed only after no other output register can hold its
    // token. Tokens themselves are monotonic and never recycled.
    #[cube]
    fn claim_cursor(
        regs: &mut [f64],
        base: usize,
        count: usize,
        slots: usize,
        kind: f64,
        lane: usize,
        ignore_row: usize,
        token_base: f64,
    ) -> usize {
        let rows = slots + 1usize;
        let mut slot = 0usize;
        while slot < slots {
            let at = base + slot * count * 12usize;
            if regs[at + 11usize * count] != 0.0f64 {
                let token = regs[at + 10usize * count];
                let mut referenced = false;
                let mut row = 1usize;
                while row < rows {
                    if row != ignore_row && regs[row * count + lane] == token {
                        referenced = true;
                    }
                    row += 1usize;
                }
                if !referenced {
                    regs[at + 11usize * count] = 0.0f64;
                }
            }
            slot += 1usize;
        }
        let mut selected = slots;
        slot = 0usize;
        while slot < slots {
            let at = base + slot * count * 12usize;
            if regs[at + 11usize * count] == 0.0f64 && selected == slots {
                selected = slot;
            }
            slot += 1usize;
        }
        if selected < slots {
            let mut token = token_base;
            slot = 0usize;
            while slot < slots {
                let candidate = regs[base + slot * count * 12usize + 10usize * count];
                if candidate > token {
                    token = candidate;
                }
                slot += 1usize;
            }
            let at = base + selected * count * 12usize;
            regs[at + 10usize * count] = token + 1.0f64;
            regs[at + 11usize * count] = kind;
        }
        selected
    }

    #[cube]
    fn find_cursor(
        regs: &mut [f64],
        base: usize,
        count: usize,
        slots: usize,
        kind: f64,
        token: f64,
    ) -> usize {
        let mut selected = slots;
        let mut slot = 0usize;
        while slot < slots {
            let at = base + slot * count * 12usize;
            if regs[at + 10usize * count] == token && regs[at + 11usize * count] == kind {
                selected = slot;
            }
            slot += 1usize;
        }
        selected
    }

    // Cursor state survives interpreter tick boundaries. The resource
    // directory carries per-worker output-register cursor capacity.
    #[cube]
    fn spatial(
        inst: u32,
        a: usize,
        b: usize,
        regs: &mut [f64],
        target: usize,
        input: &[f64],
        lane: usize,
        count: usize,
    ) -> i32 {
        let last = input.len() - 1usize;
        let cursors = (input[last - 1usize] as usize).max(1usize);
        let scratch = regs.len() - count * 12usize * cursors + lane;
        let mut first = lane + (1usize + (a >> 8usize)) * count;
        if inst == op::HASH_GRID_POINT_ID
            || inst == op::HASH_GRID_QUERY_NEXT
            || inst == op::MESH_AABB_QUERY_NEXT
        {
            first = lane + (1usize + a) * count;
        }
        let token = regs[first];
        let mut handle = token;
        let mut cursor_slot = cursors;
        let next_kind = if inst == op::HASH_GRID_QUERY_NEXT {
            1.0f64
        } else if inst == op::MESH_AABB_QUERY_NEXT {
            2.0f64
        } else {
            0.0f64
        };
        if next_kind != 0.0f64 {
            cursor_slot = find_cursor(regs, scratch, count, cursors, next_kind, token);
            if cursor_slot < cursors {
                handle = regs[scratch + cursor_slot * count * 12usize + 9usize * count];
            }
        }
        let mut error = 8i32;
        let mut valid = false;
        for j in 0..input[last] as usize {
            if handle == input[last - 2usize - j] {
                valid = true;
            }
        }
        if inst == op::INTERSECT_TRI_TRI {
            let hit = crate::checked::geometry::intersects(regs, first, count);
            regs[target] = hit;
            error = 0i32;
        } else if valid
            && handle >= 0.0f64
            && handle == handle.floor()
            && handle + 7.0f64 <= input.len() as f64
        {
            let start = handle as usize;
            let kind = input[start];
            let n = input[start + 1usize] as usize;
            let data = start + 7usize;
            if kind == 1.0f64 {
                let nx = input[start + 2usize] as i32;
                let ny = input[start + 3usize] as i32;
                let nz = input[start + 4usize] as i32;
                let inv = input[start + 5usize] as f32;
                let ids = data + input[start + 6usize] as usize;
                if inst == op::HASH_GRID_POINT_ID {
                    let id = regs[lane + (1usize + b) * count];
                    if id >= 0.0f64 && id < n as f64 && id == id.floor() {
                        regs[target] = input[ids + id as usize];
                        error = 0i32;
                    }
                } else if inst == op::HASH_GRID_QUERY_NEW {
                    let radius = regs[first + 4usize * count] as f32;
                    let owner = (target - lane) / count;
                    let selected = claim_cursor(
                        regs,
                        scratch,
                        count,
                        cursors,
                        1.0f64,
                        lane,
                        owner,
                        input.len() as f64,
                    );
                    if radius >= 0.0f32 && selected < cursors {
                        let scratch = scratch + selected * count * 12usize;
                        error = 0i32;
                        #[unroll]
                        for axis in 0..3usize {
                            let p = regs[first + (1usize + axis) * count] as f32;
                            let lo = ((p - radius) * inv).floor();
                            let hi = ((p + radius) * inv).floor();
                            if lo > -1048576.0f32 && hi < 1073741824.0f32 {
                                let span = input[start + 2usize + axis] as i32;
                                regs[scratch + axis * count] = (lo as i32 + 1048576i32) as f64;
                                regs[scratch + (3usize + axis) * count] =
                                    ((hi as i32 - lo as i32 + 1i32).min(span)) as f64;
                            } else {
                                error = 8i32;
                            }
                        }
                        regs[scratch + 6usize * count] = 0.0f64;
                        regs[scratch + 7usize * count] = 0.0f64;
                        regs[scratch + 8usize * count] = 0.0f64;
                        regs[scratch + 9usize * count] = handle;
                        regs[target] = regs[scratch + 10usize * count];
                    }
                } else if inst == op::HASH_GRID_QUERY_NEXT {
                    if cursor_slot < cursors {
                        let scratch = scratch + cursor_slot * count * 12usize;
                        let dx = regs[scratch + 3usize * count] as i32;
                        let dy = regs[scratch + 4usize * count] as i32;
                        let dz = regs[scratch + 5usize * count] as i32;
                        let mut scan = regs[scratch + 6usize * count] as i32;
                        let mut slot = regs[scratch + 7usize * count] as usize;
                        let mut end = regs[scratch + 8usize * count] as usize;
                        while slot == end && scan < dx * dy * dz {
                            let x = (regs[scratch] as i32 + scan % dx) % nx;
                            let y = (regs[scratch + count] as i32 + (scan / dx) % dy) % ny;
                            let z = (regs[scratch + 2usize * count] as i32 + scan / (dx * dy)) % nz;
                            let cell = data + ((z * ny + y) * nx + x) as usize;
                            slot = input[cell] as usize;
                            end = input[cell + 1usize] as usize;
                            scan += 1i32;
                        }
                        regs[target] = -1.0f64;
                        if slot < end {
                            regs[target] = input[ids + slot];
                            slot += 1usize;
                        }
                        regs[scratch + 6usize * count] = scan as f64;
                        regs[scratch + 7usize * count] = slot as f64;
                        regs[scratch + 8usize * count] = end as f64;
                        error = 0i32;
                    }
                }
            } else if kind == 3.0f64
                && (inst == op::VOLUME_WORLD_TO_INDEX || inst == op::VOLUME_SAMPLE_GRAD_F)
            {
                error = crate::checked::geometry::volume(
                    inst, input, start, regs, first, target, count,
                );
            } else if kind == 2.0f64 && inst == op::MESH_AABB_QUERY_NEW {
                let owner = (target - lane) / count;
                let selected = claim_cursor(
                    regs,
                    scratch,
                    count,
                    cursors,
                    2.0f64,
                    lane,
                    owner,
                    input.len() as f64,
                );
                if selected < cursors {
                    let scratch = scratch + selected * count * 12usize;
                    for k in 0..6usize {
                        regs[scratch + k * count] = regs[first + (k + 1usize) * count];
                    }
                    regs[scratch + 6usize * count] = 0.0f64;
                    regs[scratch + 9usize * count] = handle;
                    regs[target] = regs[scratch + 10usize * count];
                    error = 0i32;
                }
            } else if kind == 2.0f64 && inst == op::MESH_AABB_QUERY_NEXT {
                if cursor_slot < cursors {
                    let scratch = scratch + cursor_slot * count * 12usize;
                    let face =
                        crate::checked::geometry::next_face(input, data, n, regs, scratch, count);
                    regs[target] = face;
                    error = 0i32;
                }
            } else if kind == 2.0f64 && inst == op::MESH_QUERY_POINT {
                crate::checked::geometry::point(input, data, n, regs, first, target, count);
                error = 0i32;
            } else if kind == 2.0f64 && inst == op::MESH_QUERY_RAY {
                // Dominant-axis shear and shared edge tests as in Warp
                // intersect_ray_tri_woop. Keep the winning hit in locals
                // because result registers can alias the input tuple.
                let origin = first + count;
                let dir = origin + 3usize * count;
                let mut best = regs[dir + 3usize * count] as f32;
                let mut z = 0usize;
                for axis in 1..3usize {
                    if regs[dir + axis * count].abs() > regs[dir + z * count].abs() {
                        z = axis;
                    }
                }
                let dz = regs[dir + z * count] as f32;
                let mut x = (z + 1usize) % 3usize;
                let mut y = (z + 2usize) % 3usize;
                if dz < 0.0f32 {
                    x = (z + 2usize) % 3usize;
                    y = (z + 1usize) % 3usize;
                }
                let sx = regs[dir + x * count] as f32 / dz;
                let sy = regs[dir + y * count] as f32 / dz;
                let sz = 1.0f32 / dz;
                let ox = regs[origin + x * count] as f32;
                let oy = regs[origin + y * count] as f32;
                let oz = regs[origin + z * count] as f32;
                let mut det = 0.0f32;
                let mut hit = 0usize;
                let mut u = 0.0f32;
                let mut v = 0.0f32;
                let points = data + 3usize * n;
                for face in 0..n {
                    let tri = data + 3usize * face;
                    let p = points + 3usize * (input[tri] as usize);
                    let q = points + 3usize * (input[tri + 1usize] as usize);
                    let r = points + 3usize * (input[tri + 2usize] as usize);
                    let az = input[p + z] as f32 - oz;
                    let bz = input[q + z] as f32 - oz;
                    let cz = input[r + z] as f32 - oz;
                    let ax = (input[p + x] as f32 - ox - sx * az) as f64;
                    let ay = (input[p + y] as f32 - oy - sy * az) as f64;
                    let bx = (input[q + x] as f32 - ox - sx * bz) as f64;
                    let by = (input[q + y] as f32 - oy - sy * bz) as f64;
                    let cx = (input[r + x] as f32 - ox - sx * cz) as f64;
                    let cy = (input[r + y] as f32 - oy - sy * cz) as f64;
                    let h = (cx * by - cy * bx) as f32;
                    let i = (ax * cy - ay * cx) as f32;
                    let j = (bx * ay - by * ax) as f32;
                    let d = h + i + j;
                    if d != 0.0f32 && (h.min(i).min(j) >= 0.0f32 || h.max(i).max(j) <= 0.0f32) {
                        let t = (h * (sz * az) + i * (sz * bz) + j * (sz * cz)) / d;
                        if t >= 0.0f32 && t < best {
                            best = t;
                            det = d;
                            hit = face;
                            u = h / d;
                            v = i / d;
                        }
                    }
                }
                for k in 0..9usize {
                    regs[target + k * count] = 0.0f64;
                }
                if det != 0.0f32 {
                    regs[target] = 1.0f64;
                    regs[target + count] = det as f64;
                    regs[target + 2usize * count] = hit as f64;
                    regs[target + 3usize * count] = best as f64;
                    regs[target + 4usize * count] = u as f64;
                    regs[target + 5usize * count] = v as f64;
                    let tri = data + 3usize * hit;
                    let p = points + 3usize * (input[tri] as usize);
                    let q = points + 3usize * (input[tri + 1usize] as usize);
                    let r = points + 3usize * (input[tri + 2usize] as usize);
                    let mut norm = 0.0f32;
                    #[unroll]
                    for k in 0..3usize {
                        let j = (k + 1usize) % 3usize;
                        let l = (k + 2usize) % 3usize;
                        let c = ((input[q + j] - input[p + j]) * (input[r + l] - input[p + l])
                            - (input[q + l] - input[p + l]) * (input[r + j] - input[p + j]))
                            as f32;
                        norm += c * c;
                        regs[target + (6usize + k) * count] = c as f64;
                    }
                    if norm > 0.0f32 {
                        for k in 6..9usize {
                            let idx = target + k * count;
                            regs[idx] = regs[idx] / norm.sqrt() as f64;
                        }
                    }
                }
                error = 0i32;
            } else if kind == 2.0f64 && inst == op::MESH_EVAL_POSITION {
                let face = regs[first + count];
                if face >= 0.0f64 && face == face.floor() && face < n as f64 {
                    let tri = data + 3usize * (face as usize);
                    let points = data + 3usize * n;
                    let v0 = points + 3usize * (input[tri] as usize);
                    let v1 = points + 3usize * (input[tri + 1usize] as usize);
                    let v2 = points + 3usize * (input[tri + 2usize] as usize);
                    let u = regs[target] as f32;
                    let v = regs[target + count] as f32;
                    #[unroll]
                    for axis in 0..3usize {
                        let p = input[v0 + axis] as f32 * u
                            + input[v1 + axis] as f32 * v
                            + input[v2 + axis] as f32 * (1.0f32 - u - v);
                        regs[target + axis * count] = p as f64;
                    }
                    error = 0i32;
                }
            }
        }
        error
    }
    #[cube]
    fn pcg(state: u32) -> u32 {
        let b = state * 747796405u32 + 2891336453u32;
        let c = ((b >> ((b >> 28u32) + 4u32)) ^ b) * 277803737u32;
        (c >> 22u32) ^ c
    }
    #[cube]
    fn pcg_init(seed: u32, offset: u32) -> u32 {
        pcg(seed + pcg(offset))
    }
    #[cube]
    fn fetch(input: &[f64], offset: usize, index: usize) -> f64 {
        input[offset + index]
    }
    evaluator!(f64; #[cube]; #[comptime]);
    #[cube(launch)]
    pub(crate) fn tick(
        code: &[u32],
        bind: &[u32],
        input: &[f64],
        staged: &mut [f64],
        regs: &mut [f64],
        tags: &mut [Atomic<i32>],
        report: &mut [Atomic<i32>],
        n: u32,
        first: u32,
        packet: u32,
        part: u32,
        clear_len: u32,
        last: u32,
        #[comptime] extended: bool,
        #[comptime] wide: bool,
        #[comptime] geometry: bool,
    ) {
        let lane = ABSOLUTE_POS;
        if lane < n as usize {
            // Only a complete worker window can reset in place. All
            // rows, including the packet count and data, then have
            // stride n. A lane never touches another lane's registers.
            let mut index = lane;
            while index < clear_len as usize {
                regs[index] = 0.0f64;
                index += n as usize;
            }
            let base = part as i32 * crate::checked::PACKET_STRIDE;
            let mut paused = false;
            if packet > 0u32 && part > 0u32 {
                // A prior dispatch's packet survives until drained. A
                // concurrent lane in the current dispatch publishes a value
                // strictly above base, so it cannot pause its peers.
                let mark = report[2].load();
                paused = mark > 0i32 && mark < base;
            }
            let mut status = 0i32;
            if paused {
                if regs[lane] >= 0.0f64 {
                    status = 1i32;
                }
            } else {
                status = run(
                    lane,
                    first as usize,
                    (first as usize + lane) as i32 + 1i32,
                    n as usize,
                    packet as usize,
                    code,
                    bind,
                    input,
                    staged,
                    regs,
                    tags,
                    execution_ir::QUANTUM,
                    0usize,
                    extended,
                    wide,
                    geometry,
                );
                if packet > 0u32 {
                    let width = regs[packet as usize + lane] as i32;
                    if width > 0i32 {
                        report[2].fetch_max(base + width);
                    }
                }
            }
            // An error is sticky for the whole batch. Never resume a lane
            // after a failed bounds, ownership or conversion instruction.
            // Completed lanes already have a negative program counter.
            if status > 1i32 {
                regs[lane] = -1.0f64;
            }
            report[1].fetch_add(1i32);
            if status > 1i32 || (status == 1i32 && last != 0u32) {
                report[0].fetch_max(status);
            }
        }
    }
}
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
pub(super) use gpu::tick;
