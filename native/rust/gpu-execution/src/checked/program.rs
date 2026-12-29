// SPDX-License-Identifier: AGPL-3.0-only
//! A verification result belongs to immutable instruction and literal
//! slices. A bounded replay cache keeps layout proofs, never device buffers.
use super::{Binding, Device, Result};
use execution_ir::{Layout, WORDS};
use std::{borrow::Cow, sync::OnceLock};

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
fn recording_sequence() -> bool {
    #[cfg(feature = "vulkan")]
    {
        super::Observation::active()
            || std::env::var("GPU_EXECUTION_SEQUENCES").as_deref() == Ok("on")
    }
    #[cfg(not(feature = "vulkan"))]
    {
        false
    }
}

/// A reusable checked program. Its first verified binding layout is
/// fixed for its lifetime. Later launches can change lengths, argument
/// values, ownership aliases and devices, subject to the usual checks.
pub struct Program<'a> {
    pub(super) registers: u32,
    pub(super) window_registers: u32,
    pub(super) code: Cow<'a, [u32]>,
    pub(super) constants: Cow<'a, [f64]>,
    pub(super) cpu: Option<super::cpu::Kernel>,
    grid_stride: bool,
    pub(super) structured_shader: StructuredPolicy,
    pub(super) settings: Option<super::grid::Settings>,
    verified: OnceLock<Verification>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Reduction {
    Float,
    Tile,
    Word,
    Signed,
}
impl Reduction {
    pub(super) fn accepts(self, kind: u32) -> bool {
        match self {
            Self::Tile => kind == 0,
            Self::Float => kind <= 1,
            Self::Word => matches!(kind, super::storage::SIGNED | super::storage::UNSIGNED),
            Self::Signed => kind == super::storage::SIGNED,
        }
    }
}

pub(super) struct Verification {
    pub(super) layouts: Vec<Layout>,
    pub(super) folds: Vec<Option<Reduction>>,
    pub(super) wide: bool,
    pub(super) packet_slots: usize,
    pub(super) extended: bool,
    pub(super) spatial: bool,
    pub(super) formats: std::collections::BTreeMap<u32, String>,
    pub(super) grid: Option<super::grid::Grid>,
    pub(super) queue: Option<execution_ir::Queue>,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    pub(super) shader: Option<super::shader::Plan>,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    pub(super) replay: super::shader::Replay,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    pub(super) flow: super::shader::FlowCache,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    structured: Option<OnceLock<std::result::Result<super::shader::Structured, &'static str>>>,
}
#[derive(Clone, Copy)]
#[cfg_attr(
    not(any(feature = "vulkan", feature = "cuda", feature = "rocm")),
    allow(dead_code)
)]
pub(super) enum StructuredPolicy {
    Environment,
    Short,
    Chunked,
    Stencil,
    Gather,
    Scalar,
    Tuned,
    Fixed(super::ShaderBudget),
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
fn structured_setting_error(_: String) -> String {
    "GPU_EXECUTION_STRUCTURED_SHADER must be 0, 1, large or auto".into()
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
impl StructuredPolicy {
    pub(super) fn resolve(self, device: &Device, n: usize) -> Result<super::ShaderBudget> {
        use super::ShaderBudget;
        const KEY: &str = "GPU_EXECUTION_STRUCTURED_SHADER";
        match self {
            Self::Fixed(value) => return Ok(value),
            Self::Tuned => {}
            Self::Environment
            | Self::Short
            | Self::Chunked
            | Self::Stencil
            | Self::Gather
            | Self::Scalar => match std::env::var(KEY).as_deref() {
                Err(std::env::VarError::NotPresent)
                    if (matches!(self, Self::Stencil) && n >= 65_536)
                        || matches!(self, Self::Gather)
                        || (matches!(self, Self::Scalar) && n == 1) =>
                {
                    return Ok(ShaderBudget::Large)
                }
                Err(std::env::VarError::NotPresent)
                    if matches!(self, Self::Chunked)
                        || (matches!(self, Self::Short)
                            && (n == 1 || n >= 256
                                // A tiny map can be part of a much larger
                                // recorded sequence. Use the same shader
                                // when validating and when replaying it.
                                || recording_sequence())) =>
                {
                    return Ok(ShaderBudget::Compact)
                }
                Err(std::env::VarError::NotPresent) => return Ok(ShaderBudget::Disabled),
                Ok("auto") => {}
                Ok(value) => {
                    return ShaderBudget::parse(KEY, value).map_err(structured_setting_error)
                }
                Err(_) => return Err("invalid GPU_EXECUTION_STRUCTURED_SHADER".into()),
            },
        }
        #[cfg(feature = "vulkan")]
        if device.tuned_gather(n, false) {
            return Ok(ShaderBudget::Compact);
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = (device, n);
        Ok(ShaderBudget::Disabled)
    }
}

// A partial reduction can launch just a few workers, each scanning a
// contiguous chunk. Recognize min(end, array length or scalar count)
// as a scheduling hint only. Verification and dynamic bounds still apply.
pub(super) fn chunked_loop(code: &[u32]) -> bool {
    use execution_ir::op::{I_ADD, JUMP, LOAD, MIN, SIZE};
    let (ops, tail) = code.as_chunks::<WORDS>();
    if !tail.is_empty() || ops.len() > 128 {
        return false;
    }
    let mut edges = ops
        .iter()
        .enumerate()
        .filter(|(pc, op)| op[0] == JUMP && (op[1] as usize) < *pc);
    let Some((end, jump)) = edges.next() else {
        return false;
    };
    let start = jump[1] as usize;
    edges.next().is_none()
        && ops[..start].windows(2).any(|pair| {
            let [_, dst, ..] = pair[0];
            let [op, _, a, b] = pair[1];
            matches!(pair[0][0], SIZE | I_ADD) && op == MIN && (a == dst || b == dst)
        })
        && ops[start..end].iter().any(|op| op[0] == LOAD)
}

// Limit automatic expansion to modest, loop-free kernels that compute
// grid coordinates and read and write arrays. The structured verifier
// still decides whether all instructions and branches are supported.
fn stencil_candidate(registers: u32, code: &[u32]) -> bool {
    use execution_ir::op::{BRANCH_ZERO, I_MOD, JUMP, LOAD, STORE};
    let (ops, tail) = code.as_chunks::<WORDS>();
    registers <= 32
        && tail.is_empty()
        && ops.len() <= 320
        && ops.iter().any(|op| op[0] == I_MOD)
        && ops.iter().any(|op| op[0] == LOAD)
        && ops
            .iter()
            .any(|op| matches!(op[0], STORE | execution_ir::op::F_ATOMIC_ADD))
        && !ops
            .iter()
            .enumerate()
            .any(|(pc, op)| matches!(op[0], BRANCH_ZERO | JUMP) && (op[1] as usize) <= pc)
}

// Short indirect stencils load a row ID, then gather neighbouring
// coefficients. Repeated smoothing passes can use very small grids.
fn gather_candidate(registers: u32, code: &[u32]) -> bool {
    use execution_ir::op::{
        BOUNDS, BRANCH_ZERO, F_ATOMIC_ADD, JUMP, LANE_GET, LOAD, MOV, SIZE, STORE, TID, TILE_SUM,
        W_ATOMIC_ADD,
    };
    let (ops, tail) = code.as_chunks::<WORDS>();
    if !tail.is_empty() || registers > 64 || ops.len() > 768 {
        return false;
    }
    let has = |opcode| ops.iter().any(|op| op[0] == opcode);
    // Short per-row vectors can contribute several metrics per worker.
    if has(LANE_GET) && has(F_ATOMIC_ADD) {
        return true;
    }
    if registers > 24 || ops.len() > 256 {
        return false;
    }
    if has(W_ATOMIC_ADD) || has(execution_ir::op::F_ATOMIC_MAX) || has(F_ATOMIC_ADD) {
        return true;
    }
    if ops.len() > 160 {
        return false;
    }
    if (registers <= 8 && ops.len() <= 64 && has(TID) && has(SIZE) && has(STORE))
        || has(TILE_SUM)
        || (ops.len() <= 96 && has(STORE) && ops.iter().any(|op| op[0] == SIZE && op[3] == 1))
    {
        return true;
    }
    // Include coarse grids where even a single workgroup can reuse an
    // indirect map. A loaded index is bounds checked before the gather.
    let gather = ops.windows(3).any(|w| {
        w[0][0] == LOAD
            && w[1][0] == BOUNDS
            && w[2][0] == LOAD
            && w[0][1] == w[1][1]
            && w[1][1] == w[2][3]
    });
    // Scalar parameters may be loaded before the lane's indirect
    // selection. Admit short one-product maps on coarse grids too.
    // Restrict the added hint to expressions without an FMA opportunity.
    let selected = ops.len() < 32
        && !has(execution_ir::op::ADD)
        && !has(execution_ir::op::SUB)
        && ops.windows(4).any(|w| {
            matches!(w,
            [[TID,t,..], [BOUNDS,i,..], [LOAD,d,_,j], [MOV,_,r,_]]
            if t==i && i==j && d==r)
        });
    (gather || selected || matches!(ops, [[TID, ..], [BOUNDS, ..], [LOAD, ..], [MOV, ..], ..]))
        && (has(STORE) || has(F_ATOMIC_ADD))
        && !ops
            .iter()
            .enumerate()
            .any(|(pc, op)| matches!(op[0], BRANCH_ZERO | JUMP) && (op[1] as usize) <= pc)
}

impl Program<'static> {
    /// Own a dynamic kernel's instructions so verification and shader plans
    /// can be reused across launches without extending borrowed lifetimes.
    pub fn owned(registers: u32, code: Vec<u32>, constants: Vec<f64>) -> Self {
        Self {
            structured_shader: if gather_candidate(registers, &code) {
                StructuredPolicy::Gather
            } else if chunked_loop(&code) {
                StructuredPolicy::Chunked
            } else if code.len() < 32 * WORDS {
                StructuredPolicy::Short
            } else if registers <= 24
                && code.len() <= 320 * WORDS
                && !code
                    .chunks_exact(WORDS)
                    .any(|op| op[0] == execution_ir::op::TID)
            {
                StructuredPolicy::Scalar
            } else if stencil_candidate(registers, &code) {
                StructuredPolicy::Stencil
            } else {
                StructuredPolicy::Environment
            },
            code: Cow::Owned(code),
            constants: Cow::Owned(constants),
            ..Self::new(registers, &[], &[])
        }
    }
}

impl<'a> Program<'a> {
    /// Static IR dimensions for the optional enqueue profiler. Reading
    /// these must never force shader preparation or successful validation.
    #[doc(hidden)]
    pub fn profile_dimensions(&self) -> [u64; 3] {
        [
            (self.code.len() / WORDS) as u64,
            self.registers as u64,
            self.window_registers as u64,
        ]
    }

    pub const fn new(registers: u32, code: &'a [u32], constants: &'a [f64]) -> Self {
        Self {
            registers,
            window_registers: registers,
            code: Cow::Borrowed(code),
            constants: Cow::Borrowed(constants),
            cpu: None,
            grid_stride: false,
            structured_shader: StructuredPolicy::Environment,
            settings: None,
            verified: OnceLock::new(),
        }
    }
    // Compact programs may use fewer physical slots. Retain the old
    // window so a packet reduction still sees the same groups of workers.
    #[doc(hidden)]
    pub const fn with_window_registers(mut self, previous: u32) -> Self {
        self.window_registers = previous;
        self
    }
    /// Attach the Rust lowering emitted alongside these exact instructions.
    #[doc(hidden)]
    pub const fn with_cpu(mut self, kernel: super::cpu::Kernel) -> Self {
        self.cpu = Some(kernel);
        self
    }
    #[doc(hidden)]
    pub const fn with_grid_stride(mut self) -> Self {
        self.grid_stride = true;
        self
    }
    /// Override direct expansion of small verified loops. The dispatcher
    /// still checks eligibility, ownership, bounds and completion.
    pub const fn with_structured_shader(self, enabled: bool) -> Self {
        self.with_structured_shader_budget(if enabled {
            super::ShaderBudget::Compact
        } else {
            super::ShaderBudget::Disabled
        })
    }
    /// Large nested shaders require explicit opt-in. A small program
    /// always keeps the compact instruction budget.
    pub const fn with_structured_shader_budget(mut self, budget: super::ShaderBudget) -> Self {
        self.structured_shader = StructuredPolicy::Fixed(budget);
        self
    }
    /// Use only persisted, validated compact gather choices for
    /// this launch size. Missing entries keep the original schedule.
    pub const fn with_tuned_structured_shader(mut self) -> Self {
        self.structured_shader = StructuredPolicy::Tuned;
        self
    }

    /// Override the environment for this program. A width of one keeps
    /// the original schedule. Larger widths and direct compilation are
    /// requests subject to verification and transactional retry.
    pub fn with_queue(self, width: usize, compile: bool) -> Result<Self> {
        let mode = if compile {
            super::QueueShader::Compact
        } else {
            super::QueueShader::Disabled
        };
        self.with_queue_shader(width, mode)
    }
    /// Choose a size budget for direct expansion of verified queues.
    pub fn with_queue_shader(self, width: usize, compile: super::QueueShader) -> Result<Self> {
        let mut program = self.with_grid_stride();
        // Recheck queue eligibility even if a previous call already
        // verified the program using the original schedule.
        program.verified = OnceLock::new();
        program.settings = Some(super::grid::Settings::new(width, compile)?);
        Ok(program)
    }
    /// Request a calibrated compact queue. A missing profile leaves
    /// the original worker count untouched.
    pub fn with_tuned_queue(self) -> Self {
        let mut program = self.with_grid_stride();
        program.verified = OnceLock::new();
        program.settings = Some(super::grid::Settings::automatic(false));
        program
    }
    #[cfg(feature = "vulkan")]
    pub(crate) const fn calibration_queue(mut self) -> Self {
        self.grid_stride = true;
        self.settings = Some(super::grid::Settings::automatic(true));
        self
    }
    pub fn execute(&self, device: &Device, n: usize, bindings: &mut [Binding<'_>]) -> Result<()> {
        self.execute_with_aliases(device, n, bindings, &[])
    }
    #[doc(hidden)]
    pub fn execute_with_aliases(
        &self,
        device: &Device,
        n: usize,
        bindings: &mut [Binding<'_>],
        aliases: &[(usize, usize)],
    ) -> Result<()> {
        super::dispatch(self, device, n, bindings, aliases)
    }
    /// A window links a real input buffer to a contained, separately packed
    /// output. The offset counts scalar lanes relative to the input.
    #[doc(hidden)]
    pub fn execute_with_views(
        &self,
        device: &Device,
        n: usize,
        bindings: &mut [Binding<'_>],
        aliases: &[(usize, usize)],
        windows: &[(usize, usize, usize)],
    ) -> Result<()> {
        if windows.is_empty() {
            return self.execute_with_aliases(device, n, bindings, aliases);
        }
        super::RETRY.set(None);
        crate::launch_size(&[n])?;
        let status = super::attempt(
            self,
            device,
            n,
            bindings,
            aliases,
            windows,
            super::buffer_limit(device),
            super::Schedule::Original,
        )?;
        if status == 0 {
            Ok(())
        } else {
            Err(super::failed(status))
        }
    }
    // Avoid cloning potentially large instruction streams for CPU,
    // disabled, or uncalibrated executions. A rejected verified
    // layout needs only one eligibility check for the program.
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    pub(super) fn structured<'p>(
        &self,
        plan: &'p Verification,
    ) -> Option<&'p super::shader::Structured> {
        let Some(slot) = plan.structured.as_ref() else {
            super::expansion::note(if self.grid_stride {
                "compiler_grid_stride"
            } else {
                "compiler_packet_atomic"
            });
            return None;
        };
        match slot.get_or_init(|| {
            super::shader::Structured::lower(&self.code, self.registers, &self.constants)
        }) {
            Ok(shader) => Some(shader),
            Err(reason) => {
                super::expansion::note(reason);
                None
            }
        }
    }

    pub(super) fn verify(&self, bindings: &[Binding<'_>]) -> Result<&Verification> {
        if self.verified.get().is_none() {
            let layouts: Vec<_> = bindings.iter().map(Binding::layout).collect();
            execution_ir::verify(&self.code, self.registers, self.constants.len(), &layouts)?;
            let mut folds = vec![None; layouts.len()];
            let mut wide = false;
            let mut packets = false;
            let mut extended = false;
            let mut spatial = false;
            let mut formats = std::collections::BTreeMap::new();
            for inst in self.code.as_chunks::<WORDS>().0 {
                use execution_ir::op;
                if inst[0] == op::PRINT_I32 {
                    let offset = inst[2] as usize;
                    let bytes = &self.constants[offset..offset + inst[3] as usize];
                    if bytes.iter().any(|&x| x == 0. || x != x as u8 as f64) {
                        return Err("invalid diagnostic byte".into());
                    }
                    let text = String::from_utf8(bytes.iter().map(|&x| x as u8).collect())
                        .map_err(|_| "expected a UTF-8 diagnostic")?;
                    if !text.contains("%d")
                        || text.matches('%').count() != 1
                        || formats
                            .insert(inst[2], text.clone())
                            .is_some_and(|old| old != text)
                    {
                        return Err("invalid or ambiguous diagnostic format".into());
                    }
                }
                spatial |= (op::MESH_EVAL_POSITION..=op::MESH_AABB_QUERY_NEXT).contains(&inst[0]);
                extended |= matches!(
                    inst[0],
                    op::LOG
                        | op::LOG2
                        | op::POW
                        | op::POW32
                        | op::ACOS
                        | op::EXP
                        | op::SIN
                        | op::COS
                        | op::ATAN
                        | op::TAN
                        | op::TANH
                        | op::CBRT
                );
                wide |= (op::W_FROM_INT..=op::W_ATOMIC_MAX).contains(&inst[0]);
                if execution_ir::packet_atomic(inst[0]) {
                    use Reduction::*;
                    let slot = &mut folds[inst[2] as usize];
                    let kind = match inst[0] {
                        op::TILE_SUM | op::TILE_MAX => Tile,
                        op::W_ATOMIC_ADD => Word,
                        op::W_ATOMIC_MAX => Signed,
                        _ => Float,
                    };
                    // Different cells may use different reductions. The owner
                    // tags reject conflicting operations on the same cell.
                    *slot = Some(match (*slot, kind) {
                        (None, k) => k,
                        (Some(Word | Signed), Signed) | (Some(Signed), Word) => Signed,
                        (Some(old), k) if old == k => k,
                        _ => return Err("mixed floating and integer reductions".into()),
                    });
                    packets = true;
                }
            }
            // The winning thread determines the signature. Recheck this
            // caller's arguments after publication even on the cold path.
            let queue = if self.grid_stride {
                execution_ir::Queue::recognize(
                    self.code.as_chunks::<WORDS>().0,
                    self.registers,
                    &self.constants,
                    &layouts,
                )
            } else {
                None
            };
            let _ = self.verified.set(Verification {
                formats,
                queue,
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                replay: Default::default(),
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                flow: Default::default(),
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                shader: match queue {
                    Some(candidate) => {
                        super::shader::Plan::new(&self.code, self.registers, candidate)
                    }
                    None => None,
                },
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                structured: if !self.grid_stride
                    && (!packets
                        || self.code.as_chunks::<WORDS>().0.iter().all(|op| {
                            !execution_ir::packet_atomic(op[0])
                                || matches!(
                                    op[0],
                                    execution_ir::op::TILE_SUM
                                        | execution_ir::op::F_ATOMIC_MAX
                                        | execution_ir::op::F_ATOMIC_MIN
                                        | execution_ir::op::W_ATOMIC_ADD
                                        | execution_ir::op::F_ATOMIC_ADD
                                )
                        })) {
                    Some(OnceLock::new())
                } else {
                    None
                },
                layouts,
                folds,
                wide,
                packet_slots: if packets {
                    packet_bound(self.code.as_chunks::<WORDS>().0)
                } else {
                    0
                },
                extended,
                spatial,
                grid: if self.grid_stride {
                    super::grid::Grid::recognize(self.code.as_chunks::<WORDS>().0)
                } else {
                    None
                },
            });
        }
        let plan = self
            .verified
            .get()
            .ok_or("missing checked program layout")?;
        if plan.layouts.len() != bindings.len() {
            return Err("checked program binding count changed".into());
        }
        for (slot, (layout, arg)) in plan.layouts.iter().zip(bindings).enumerate() {
            if *layout != arg.layout() {
                return Err(format!(
                    "checked program binding {slot} changed rank, width or access"
                ));
            }
        }
        Ok(plan)
    }
}

// Called after verification. Jump targets are in range and the final
// instruction is END. A forward-only program visits each instruction at
// most once. Count the longest path, retaining room for a full packet on
// backedges or if analysis would cost more than one quantum of storage.
fn packet_bound(code: &[[u32; WORDS]]) -> usize {
    use execution_ir::{op, packet_atomic, PACKET, QUANTUM};
    if code.len() > QUANTUM as usize {
        return PACKET;
    }
    let mut widths = vec![0usize; code.len()];
    for (pc, &[inst, d, _, _]) in code.iter().enumerate().rev() {
        let dest = d as usize;
        widths[pc] = match inst {
            op::END => 0,
            op::JUMP | op::BRANCH_ZERO if dest <= pc => return PACKET,
            op::JUMP => widths[dest],
            op::BRANCH_ZERO => widths[dest].max(widths[pc + 1]),
            _ => widths[pc + 1] + usize::from(packet_atomic(inst)),
        };
    }
    // Keep the normal packet path even if a reduction is unreachable.
    widths[0].clamp(1, PACKET)
}

#[cfg(test)]
mod tests {
    use super::packet_bound;
    use execution_ir::{op::*, PACKET};

    #[test]
    fn capacity_follows_the_longer_arm_and_retains_the_full_loop_packet() {
        let add = [F_ATOMIC_ADD, 0, 0, 0];
        let end = [END, 0, 0, 0];
        let mut arms = [[BRANCH_ZERO, 3, 0, 0], add, [JUMP, 5, 0, 0], add, add, end];
        assert_eq!(packet_bound(&arms), 2);
        arms[2][1] = 0;
        assert_eq!(packet_bound(&arms), PACKET);
        let mut long = vec![add; PACKET + 2];
        long.push(end);
        assert_eq!(packet_bound(&long), PACKET);
    }
}
