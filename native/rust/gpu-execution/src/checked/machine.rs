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
                if kind >= 2u32 {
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
        ) -> i32 {
            let owner = (first + lane) as i32 + 1i32;
            let mut pc = regs[lane] as i32;
            let mut error = 0i32;
            let mut work = 0u32;
            let mut pending = queued;
            #[cfg(feature = "warp")]
            let mut spatial_handles = Vec::new();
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
                    let output = if matches!(
                        inst,
                        op::MESH_EVAL_POSITION
                            | op::MESH_QUERY_POINT
                            | op::MESH_QUERY_RAY
                            | op::VOLUME_WORLD_TO_INDEX
                            | op::VOLUME_SAMPLE_GRAD_F
                    ) {
                        d >> 8
                    } else {
                        d
                    };
                    target = lane + (output + 1usize) * count;
                }
                pc += 1i32;
                work += 1u32;
                if inst >= op::U_CAST && inst <= op::U_SHR {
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
                } else if inst == op::ACOS || inst == op::LOG2 {
                    let x = regs[lane + (a + 1usize) * count];
                    if !extended {
                        error = 7i32;
                    } else if inst == op::ACOS {
                        regs[target] = crate::math::acos64(x);
                    } else {
                        regs[target] = crate::math::log2_64(x);
                    }
                } else if inst == op::SIN {
                    let x = regs[lane + (a + 1usize) * count];
                    if extended {
                        regs[target] = crate::math::sin64(x);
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
                } else if inst == op::TID {
                    regs[target] = (first + lane) as f64;
                } else if inst == op::LITERAL {
                    regs[target] = fetch(input, 0usize, a);
                } else if inst == op::PRINT_I32 {
                    print_i32(a as u32, regs[target]);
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
                } else if inst == op::MESH_EVAL_POSITION {
                    #[cfg(feature = "warp")]
                    {
                        let input = a >> 8;
                        let handle = regs[lane + input * count] as u64;
                        let face = regs[lane + (input + 1usize) * count] as i32;
                        let u = regs[target] as f32;
                        let v = regs[target + count] as f32;
                        let point = crate::warp_spatial::mesh_eval_position(handle, face, u, v);
                        for component in 0..3 {
                            regs[target + component * count] = f64::from(point[component]);
                        }
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::HASH_GRID_POINT_ID {
                    #[cfg(feature = "warp")]
                    {
                        let handle = regs[lane + (a + 1usize) * count] as u64;
                        let sorted_index = regs[lane + (b + 1usize) * count] as i32;
                        regs[target] = crate::warp_spatial::hash_grid_point_id(handle, sorted_index) as f64;
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::HASH_GRID_QUERY_NEW {
                    #[cfg(feature = "warp")]
                    {
                        let input = a >> 8;
                        let handle = regs[lane + (input + 0usize) * count] as u64;
                        let point = [
                            regs[lane + (input + 1usize) * count] as f32,
                            regs[lane + (input + 2usize) * count] as f32,
                            regs[lane + (input + 3usize) * count] as f32,
                        ];
                        let radius = regs[lane + (input + 4usize) * count] as f32;
                        let cursor = crate::warp_spatial::hash_grid_query_new(handle, point, radius);
                        if cursor == 0 {
                            error = 7i32;
                        } else {
                            spatial_handles.push((cursor, 0u8));
                            regs[target] = cursor as f64;
                        }
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::HASH_GRID_QUERY_NEXT {
                    #[cfg(feature = "warp")]
                    {
                        let cursor = regs[lane + (a + 1usize) * count] as usize;
                        regs[target] = crate::warp_spatial::hash_grid_query_next(cursor) as f64;
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::MESH_AABB_QUERY_NEW {
                    #[cfg(feature = "warp")]
                    {
                        let input = a >> 8;
                        let handle = regs[lane + (input + 0usize) * count] as u64;
                        let lower = [
                            regs[lane + (input + 1usize) * count] as f32,
                            regs[lane + (input + 2usize) * count] as f32,
                            regs[lane + (input + 3usize) * count] as f32,
                        ];
                        let upper = [
                            regs[lane + (input + 4usize) * count] as f32,
                            regs[lane + (input + 5usize) * count] as f32,
                            regs[lane + (input + 6usize) * count] as f32,
                        ];
                        let cursor = crate::warp_spatial::mesh_query_aabb_new(handle, lower, upper);
                        if cursor == 0 {
                            error = 7i32;
                        } else {
                            spatial_handles.push((cursor, 1u8));
                            regs[target] = cursor as f64;
                        }
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::MESH_AABB_QUERY_NEXT {
                    #[cfg(feature = "warp")]
                    {
                        let cursor = regs[lane + (a + 1usize) * count] as usize;
                        regs[target] = crate::warp_spatial::mesh_query_aabb_next(cursor) as f64;
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::MESH_QUERY_POINT {
                    #[cfg(feature = "warp")]
                    {
                        let input = a >> 8;
                        let id = regs[lane + input * count] as u64;
                        let point = [
                            regs[lane + (input + 1) * count] as f32,
                            regs[lane + (input + 2) * count] as f32,
                            regs[lane + (input + 3) * count] as f32,
                        ];
                        let max_dist = regs[lane + (input + 4) * count] as f32;
                        let result = crate::warp_spatial::mesh_query_point(id, point, max_dist);
                        for component in 0..5 {
                            regs[target + component * count] = f64::from(result[component]);
                        }
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::MESH_QUERY_RAY {
                    #[cfg(feature = "warp")]
                    {
                        let input = a >> 8;
                        let id = regs[lane + input * count] as u64;
                        let origin = [
                            regs[lane + (input + 1) * count] as f32,
                            regs[lane + (input + 2) * count] as f32,
                            regs[lane + (input + 3) * count] as f32,
                        ];
                        let direction = [
                            regs[lane + (input + 4) * count] as f32,
                            regs[lane + (input + 5) * count] as f32,
                            regs[lane + (input + 6) * count] as f32,
                        ];
                        let max_t = regs[lane + (input + 7) * count] as f32;
                        let result = crate::warp_spatial::mesh_query_ray(id, origin, direction, max_t);
                        for component in 0..9 {
                            regs[target + component * count] = f64::from(result[component]);
                        }
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::VOLUME_WORLD_TO_INDEX {
                    #[cfg(feature = "warp")]
                    {
                        let input = a >> 8;
                        let id = regs[lane + input * count] as u64;
                        let point = [
                            regs[lane + (input + 1) * count] as f32,
                            regs[lane + (input + 2) * count] as f32,
                            regs[lane + (input + 3) * count] as f32,
                        ];
                        let result = crate::warp_spatial::volume_world_to_index(id, point);
                        for component in 0..3 {
                            regs[target + component * count] = f64::from(result[component]);
                        }
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::VOLUME_SAMPLE_GRAD_F {
                    #[cfg(feature = "warp")]
                    {
                        let input = a >> 8;
                        let id = regs[lane + input * count] as u64;
                        let point = [
                            regs[lane + (input + 1) * count] as f32,
                            regs[lane + (input + 2) * count] as f32,
                            regs[lane + (input + 3) * count] as f32,
                        ];
                        let mode = regs[lane + (input + 4) * count] as i32;
                        let result = crate::warp_spatial::volume_sample_grad_f(id, point, mode);
                        for component in 0..4 {
                            regs[target + component * count] = f64::from(result[component]);
                        }
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
                } else if inst == op::INTERSECT_TRI_TRI {
                    #[cfg(feature = "warp")]
                    {
                        let input = a >> 8;
                        let mut vertices = [0.0f32; 18];
                        for component in 0..18 {
                            vertices[component] = regs[lane + (input + component) * count] as f32;
                        }
                        let mut first = [0.0f32; 9];
                        let mut second = [0.0f32; 9];
                        first.copy_from_slice(&vertices[..9]);
                        second.copy_from_slice(&vertices[9..]);
                        regs[target] = crate::warp_spatial::intersect_tri_tri(first, second) as f64;
                    }
                    #[cfg(not(feature = "warp"))]
                    {
                        error = 7i32;
                    }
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
                            } else if inst == op::F_ATOMIC_ADD
                                || inst == op::F_ATOMIC_MIN
                                || inst == op::F_ATOMIC_MAX
                            {
                                // Reserved writer tokens distinguish ordinary reads
                                // and writes from homogeneous floating reductions.
                                let mut token = 2147483647i32;
                                if inst == op::F_ATOMIC_MIN {
                                    token -= 1i32;
                                } else if inst == op::F_ATOMIC_MAX {
                                    token -= 2i32;
                                }
                                let prior = tags[offset].fetch_max(token);
                                if prior != crate::checked::machine::UNTOUCHED && prior != token {
                                    error = 5i32;
                                } else {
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
            #[cfg(feature = "warp")]
            for (handle, kind) in spatial_handles {
                if kind == 0 {
                    crate::warp_spatial::hash_grid_query_free(handle);
                } else {
                    crate::warp_spatial::mesh_query_aabb_free(handle);
                }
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
    pub(in crate::checked) fn atomic_exchange(
        tags: &mut [Atomic<i32>],
        offset: usize,
        value: i32,
    ) -> i32 {
        let prior = tags[offset];
        tags[offset] = value;
        prior
    }
    pub(in crate::checked) fn print_i32(format: u32, value: f64) {
        match format {
            0 => println!("Processed item: {}", value as i32),
            1 => println!("Failed to enqueue item: {}", value as i32),
            _ => unreachable!(),
        }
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
        tags[offset].compare_exchange_weak(expected, replacement)
    }
    #[cube]
    fn atomic_exchange(tags: &mut [Atomic<i32>], offset: usize, value: i32) -> i32 {
        tags[offset].exchange(value)
    }
    #[cube]
    fn print_i32(_format: u32, _value: f64) {}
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
