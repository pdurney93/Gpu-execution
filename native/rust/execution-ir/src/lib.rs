// SPDX-License-Identifier: AGPL-3.0-only
//! Shared instruction format for checked parallel programs. One invocation
//! has a private register file and an independent program counter.
#![forbid(unsafe_code)]

mod allocate;
mod grid;
pub use allocate::{allocate, optimize, specialize, Queue};
pub use grid::Grid;

/// Logical addressing always counts records, excluding vector lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Input,
    Update,
    AtomicI32,
    /// Unsigned mask, accessed only by bitwise OR.
    AtomicBits,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub rank: u32,
    pub width: u32,
    pub access: Access,
}
/// Larger records still use independent scalar lanes in the checked IR.
pub const MAX_RECORD_WIDTH: usize = 32;
pub const WORDS: usize = 4;
pub const HEADER: usize = 8;
pub const QUANTUM: u32 = 4096;
/// Maximum ticks per worker without a proven grid-stride extension.
pub const MAX_TICKS: usize = 1024;

// Four words per instruction. The compiler and both backends use the
// same discriminants. Operands denoting registers are checked before any
// allocation or dispatch. Dynamic indices are checked by each worker.
macro_rules! operations {
    ($($id:ident),+ $(,)?) => {
        #[allow(non_camel_case_types)]
        #[repr(u32)]
        #[derive(Debug,Clone,Copy,PartialEq,Eq)]
        pub enum Code { $($id),+ }
        pub mod op { $(pub const $id:u32=super::Code::$id as u32;)+ }
        impl Code {
            fn decode(raw:u32)->Option<Self>{
                match raw { $(op::$id=>Some(Self::$id),)+ _=>None }
            }
        }
    };
}
operations!(
    END,
    TID,
    LITERAL,
    SIZE,
    BOUNDS,
    LOAD,
    STORE,
    I_ATOMIC_MAX,
    I_ATOMIC_ADD,
    I_ATOMIC_LOAD,
    I_ATOMIC_CAS,
    I_ATOMIC_EXCH,
    PRINT_I32,
    RNG_INIT,
    RNG_STEP,
    RNG_INIT_ONE,
    LANE_GET,
    LANE_SET,
    JUMP,
    BRANCH_ZERO,
    MOV,
    NEG,
    ABS,
    SQRT,
    LOG,
    EXP,
    FLOOR,
    FINITE,
    IS_NAN,
    NOT,
    INT,
    SHORT,
    BYTE,
    USHORT,
    FLOAT,
    ADD,
    SUB,
    MUL,
    DIV,
    POW,
    MIN,
    MAX,
    EQ,
    NE,
    LT,
    LE,
    GT,
    GE,
    I_ADD,
    I_SUB,
    I_MUL,
    I_DIV,
    I_MOD,
    I_AND,
    I_OR,
    I_XOR,
    I_SHL,
    I_SHR,
    I_ATOMIC_OR,
    F_ATOMIC_ADD,
    F_ATOMIC_MIN,
    F_ATOMIC_MAX,
    // Keep the discriminants of previously generated programs stable.
    U_CAST,
    U_TO_INT,
    U_AND,
    U_OR,
    U_XOR,
    U_SHL,
    U_SHR,
    LOG2,
    ACOS,
    POW32,
    I_FETCH_INC,
    SIN,
    MESH_EVAL_POSITION,
    HASH_GRID_POINT_ID,
    HASH_GRID_QUERY_NEW,
    HASH_GRID_QUERY_NEXT,
    MESH_QUERY_POINT,
    MESH_QUERY_RAY,
    VOLUME_WORLD_TO_INDEX,
    VOLUME_SAMPLE_GRAD_F,
    INTERSECT_TRI_TRI,
    MESH_AABB_QUERY_NEW,
    MESH_AABB_QUERY_NEXT,
    // Dynamic-index int32 atomics returning the previous value.
    I_ATOMIC_MIN,
    I_ATOMIC_CAS_IDX,
    ATAN,
    TAN,
    TANH,
    CBRT,
    // Opaque 64-bit words share the register bank with binary64 values.
    // Keep unary and binary groups contiguous for verification and dispatch.
    W_FROM_INT,
    W_TO_INT,
    W_TO_UINT,
    W_TO_DOUBLE,
    W_UNSIGNED_TO_DOUBLE,
    W_ADD,
    W_SUB,
    W_MUL,
    W_AND,
    W_OR,
    W_XOR,
    W_SHL,
    W_SHR,
    W_UNSIGNED_SHR,
    W_EQ,
    W_LT,
    W_UNSIGNED_LT,
    W_ATOMIC_ADD,
    W_ATOMIC_MAX,
    COS,
    REQUIRE,
    TILE_SUM,
    TILE_MAX,
);

pub const PACKET: usize = 8;
pub const SUM: i32 = i32::MAX;
pub const MINIMUM: i32 = i32::MAX - 1;
pub const MAXIMUM: i32 = i32::MAX - 2;
/// FP32 atomic sums must round after each update, including the initial value.
pub const SUM32: i32 = i32::MAX - 3;
pub const SUM_WORD: i32 = i32::MAX - 4;
pub const MAX_I64: i32 = i32::MAX - 5;
pub const GROUP_SUM: i32 = i32::MAX - 6;
pub const GROUP_MAX: i32 = i32::MAX - 7;

pub fn packet_atomic(code: u32) -> bool {
    matches!(code, op::W_ATOMIC_ADD | op::W_ATOMIC_MAX) || floating_atomic(code)
}
pub fn floating_atomic(code: u32) -> bool {
    matches!(
        code,
        op::F_ATOMIC_ADD | op::F_ATOMIC_MIN | op::F_ATOMIC_MAX | op::TILE_SUM | op::TILE_MAX
    )
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Instruction {
    pub code: Code,
    pub dest: u32,
    pub left: u32,
    pub right: u32,
}
impl Instruction {
    pub fn words(self) -> [u32; WORDS] {
        [self.code as u32, self.dest, self.left, self.right]
    }
}
pub fn lanes(first: u32, count: u32) -> Result<u32, String> {
    if !(1..=255).contains(&count) || first > 0x00ff_ffff {
        return Err("invalid local component range".into());
    }
    Ok((first << 8) | count)
}
/// The instruction stream is statically generated, but remains an
/// untrusted input to the runtime, including unreachable instructions.
pub fn verify(
    code: &[u32],
    registers: u32,
    literals: usize,
    bindings: &[Layout],
) -> Result<(), String> {
    use op::*;
    if code.is_empty()
        || !code.len().is_multiple_of(WORDS)
        || code.len() > i32::MAX as usize
        || registers == 0
        || registers > 0x00ff_ffff
        || bindings.len() > i32::MAX as usize / HEADER
        || literals > i32::MAX as usize
    {
        return Err("invalid checked program size".into());
    }
    for binding in bindings {
        if binding.rank > 3
            || !(1..=MAX_RECORD_WIDTH as u32).contains(&binding.width)
            || binding.rank == 0 && (binding.width != 1 || binding.access != Access::Input)
        {
            return Err("invalid checked argument layout".into());
        }
    }
    let steps = code.len() / WORDS;
    if code[code.len() - WORDS] != END {
        return Err("checked program lacks a final exit".into());
    }
    for (i, word) in code.as_chunks::<WORDS>().0.iter().enumerate() {
        let (op, d, a, b) = (word[0], word[1], word[2], word[3]);
        let valid = match op {
            END => true,
            REQUIRE | TID => d < registers,
            LITERAL => d < registers && (a as usize) < literals,
            JUMP => (d as usize) < steps,
            PRINT_I32 => d < registers && (2..=256).contains(&b)
                && (a as usize).checked_add(b as usize).is_some_and(|end| end <= literals),
            RNG_INIT => d < registers && a < registers && b < registers,
            RNG_INIT_ONE => d < registers && a < registers,
            RNG_STEP => d < registers && b < registers,
            BRANCH_ZERO => (d as usize) < steps && a < registers,
            LANE_GET | LANE_SET => {
                let count = a & 255;
                d < registers && b < registers && count != 0 && (a >> 8) + count <= registers
            }
            I_ATOMIC_CAS_IDX => {
                // dest packs lanes(first, 2): expected/prior at first, replacement at first+1.
                d & 255 == 2
                    && (d >> 8).checked_add(2).is_some_and(|end| end <= registers)
                    && b < registers
                    && bindings
                        .get(a as usize)
                        .is_some_and(|l| l.access == Access::AtomicI32)
            }
            BOUNDS | SIZE | LOAD | STORE | I_ATOMIC_MAX | I_ATOMIC_ADD | I_ATOMIC_LOAD
            | I_FETCH_INC | I_ATOMIC_CAS | I_ATOMIC_EXCH | I_ATOMIC_OR | F_ATOMIC_ADD
            | F_ATOMIC_MIN | F_ATOMIC_MAX | I_ATOMIC_MIN | W_ATOMIC_ADD | W_ATOMIC_MAX
            | TILE_SUM | TILE_MAX => {
                let layout = bindings
                    .get(a as usize)
                    .ok_or("invalid checked buffer reference")?;
                d < registers
                    && match op {
                        BOUNDS | SIZE => b < layout.rank,
                        LOAD => {
                            b < registers
                                && matches!(
                                    layout.access,
                                    Access::Update | Access::Input | Access::AtomicI32
                                )
                        }
                        I_ATOMIC_OR => {
                            b < registers
                                && matches!(layout.access, Access::AtomicI32 | Access::AtomicBits)
                        }
                        I_ATOMIC_LOAD => b < registers && layout.access == Access::AtomicI32,
                        I_ATOMIC_CAS => b < registers && layout.access == Access::AtomicI32,
                        I_ATOMIC_EXCH => b < registers && layout.access == Access::AtomicI32,
                        STORE => {
                            b < registers
                                && matches!(layout.access, Access::Update | Access::AtomicI32)
                        }
                        F_ATOMIC_ADD | F_ATOMIC_MIN | F_ATOMIC_MAX | W_ATOMIC_ADD
                        | W_ATOMIC_MAX | TILE_SUM | TILE_MAX => {
                            b < registers && layout.access == Access::Update
                        }
                        _ => b < registers && layout.access == Access::AtomicI32,
                    }
            }
            W_FROM_INT..=W_UNSIGNED_TO_DOUBLE | MOV..=FLOAT | U_CAST | U_TO_INT | LOG2 | ACOS | SIN | COS | ATAN | TAN | TANH | CBRT => d < registers && a < registers,
            MESH_EVAL_POSITION => {
                let output_width = d & 255;
                let input_width = a & 255;
                output_width == 3
                    && input_width == 2
                    && (d >> 8)
                        .checked_add(output_width)
                        .is_some_and(|end| end <= registers)
                    && (a >> 8)
                        .checked_add(input_width)
                        .is_some_and(|end| end <= registers)
            }
            HASH_GRID_POINT_ID => d < registers && a < registers && b < registers,
            HASH_GRID_QUERY_NEW => {
                d < registers
                    && (a & 255) == 5
                    && (a >> 8).checked_add(5).is_some_and(|end| end <= registers)
            }
            HASH_GRID_QUERY_NEXT => d < registers && a < registers,
            MESH_QUERY_POINT => {
                d & 255 == 5
                    && a & 255 == 5
                    && (d >> 8).checked_add(5).is_some_and(|end| end <= registers)
                    && (a >> 8).checked_add(5).is_some_and(|end| end <= registers)
            }
            MESH_QUERY_RAY => {
                d & 255 == 9
                    && a & 255 == 8
                    && (d >> 8).checked_add(9).is_some_and(|end| end <= registers)
                    && (a >> 8).checked_add(8).is_some_and(|end| end <= registers)
            }
            VOLUME_WORLD_TO_INDEX => {
                d & 255 == 3
                    && a & 255 == 4
                    && (d >> 8).checked_add(3).is_some_and(|end| end <= registers)
                    && (a >> 8).checked_add(4).is_some_and(|end| end <= registers)
            }
            VOLUME_SAMPLE_GRAD_F => {
                d & 255 == 4
                    && a & 255 == 5
                    && (d >> 8).checked_add(4).is_some_and(|end| end <= registers)
                    && (a >> 8).checked_add(5).is_some_and(|end| end <= registers)
            }
            INTERSECT_TRI_TRI => {
                d < registers
                    && a & 255 == 18
                    && (a >> 8).checked_add(18).is_some_and(|end| end <= registers)
            }
            MESH_AABB_QUERY_NEW => {
                d < registers
                    && a & 255 == 7
                    && (a >> 8).checked_add(7).is_some_and(|end| end <= registers)
            }
            MESH_AABB_QUERY_NEXT => d < registers && a < registers,
            W_ADD..=W_UNSIGNED_LT | ADD..=I_SHR | U_AND..=U_SHR | POW32 => d < registers && a < registers && b < registers,
            _ => false,
        };
        if !valid {
            return Err(format!("invalid checked instruction {i} (operation {op})"));
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use op::*;
    #[test]
    fn invalid_storage_and_control_fail_even_in_dead_code() {
        let inputs = [
            Layout {
                rank: 1,
                width: 1,
                access: Access::Input,
            },
            Layout {
                rank: 0,
                width: 1,
                access: Access::Input,
            },
            Layout {
                rank: 1,
                width: 1,
                access: Access::AtomicI32,
            },
            Layout {
                rank: 1,
                width: 1,
                access: Access::AtomicBits,
            },
        ];
        for invalid in [
            [STORE, 0, 0, 0],
            [SIZE, 0, 0, 1],
            [SIZE, 1, 1, 0],
            [LOAD, 0, 2, 2],
            [LOAD, 0, 3, 0],
            [STORE, 0, 3, 0],
            [I_ATOMIC_ADD, 0, 3, 0],
            [I_FETCH_INC, 0, 3, 0],
            [POW32, 0, 1, 2],
            [I_ATOMIC_MAX, 0, 3, 0],
            [LOAD, 0, 4, 0],
            [I_ATOMIC_ADD, 0, 0, 0],
            [MOV, 2, 1, 0],
            [JUMP, 3, 0, 0],
            [BRANCH_ZERO, 1, 2, 0],
            [LITERAL, 1, 1, 0],
            [LANE_SET, 0, lanes(1, 2).unwrap(), 1],
            [u32::MAX, 0, 0, 0],
        ] {
            let code = [[END, 0, 0, 0], invalid, [END, 0, 0, 0]].concat();
            assert!(verify(&code, 2, 1, &inputs).is_err(), "{invalid:?}");
        }
        assert!(verify(
            &[LITERAL, 0, 0, 0, LOAD, 1, 0, 0, END, 0, 0, 0],
            2,
            1,
            &inputs
        )
        .is_ok());
    }
}
