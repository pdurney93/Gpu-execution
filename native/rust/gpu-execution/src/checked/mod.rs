// SPDX-License-Identifier: AGPL-3.0-only
//! Checked execution for dynamic storage accesses. Each worker gets a
//! private register file. A failed launch leaves all caller data intact.
use crate::{Buffer, Device, Result};
use execution_ir::{Access, HEADER};
mod cpu;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod deferred;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
#[doc(hidden)]
pub use deferred::CompletionSet;
#[doc(hidden)]
pub mod expansion;
mod grid;
pub use grid::{QueueShader, ShaderBudget};
mod journal;
#[doc(hidden)]
pub use cpu::CpuWorker;
#[doc(hidden)]
pub use journal::{Journal, SparseOutput, SparseStorage, UndoStorage};
mod fusion;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod geometry;
mod machine;
mod packets;
mod program;
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
mod shader;
pub use program::Program;
#[cfg(feature = "vulkan")]
#[doc(hidden)]
pub use shader::batch::{Candidate, Lease, Observation, Sequence};
mod storage;
#[cfg(feature = "vulkan")]
mod transfers;
pub use execution_ir::op;
pub use storage::{Array, Binding};

// The optional compatibility layer traces the actual launch on this
// thread. A speculative row run that retries must never be reported as
// a success. This flag carries no buffers or execution policy.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompiledPath {
    Queue(usize),
    DirectQueue(usize),
    DeviceStructured,
    StripedDots,
    Sparse,
    Stencil,
    Rows,
    Range,
}
/// Evidence that a speculative device schedule was discarded. These
/// reasons describe the trial, not the outcome of the original schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceRetry {
    pub schedule: &'static str,
    pub reason: &'static str,
}

thread_local! {
    static SKIP:std::cell::Cell<Option<&'static str>>=const {std::cell::Cell::new(None)};
    static RETRY:std::cell::Cell<Option<DeviceRetry>>=const {std::cell::Cell::new(None)};
    static COMPILED:std::cell::Cell<Option<CompiledPath>>=const {std::cell::Cell::new(None)};
}
// Auxiliary dispatches such as inverse-map construction can precede
// a skipped user kernel. Report the decision at the dispatch site.
#[doc(hidden)]
pub fn skipped_launch(reason: &'static str) {
    SKIP.set(Some(reason));
}
#[doc(hidden)]
pub fn take_skip_reason() -> Option<&'static str> {
    SKIP.take()
}

/// Consume the retry, if any, for this thread's latest checked launch.
pub fn take_device_retry() -> Option<DeviceRetry> {
    RETRY.take()
}

/// Observe one dispatch without consuming the independent kernel trace.
#[doc(hidden)]
pub fn dispatch_evidence() -> (
    Option<CompiledPath>,
    Option<DeviceRetry>,
    Option<&'static str>,
) {
    (COMPILED.get(), RETRY.get(), SKIP.get())
}

fn discarded(schedule: &'static str, status: i32) {
    let reason = match status {
        1 => "instruction budget",
        2 => "index check",
        3 => "write conflict",
        4 => "read and write conflict",
        5 => "reduction guard",
        6 => "integer validation",
        8 => "guarded instruction",
        _ => "execution guard",
    };
    RETRY.set(Some(DeviceRetry { schedule, reason }));
}
#[doc(hidden)]
pub fn submitted_striped_dots() {
    COMPILED.set(Some(CompiledPath::StripedDots));
}
#[doc(hidden)]
pub fn submitted_stencil() {
    // The generated kernel has already recorded its own dispatch.
    COMPILED.set(Some(CompiledPath::Stencil));
}
#[doc(hidden)]
pub fn submitted_rows(device: &Device) {
    COMPILED.set(Some(CompiledPath::Rows));
    device.submitted();
}
#[doc(hidden)]
pub fn submitted_sparse(device: &Device) {
    COMPILED.set(Some(CompiledPath::Sparse));
    device.submitted();
}
#[doc(hidden)]
pub fn submitted_range(device: &Device) {
    COMPILED.set(Some(CompiledPath::Range));
    device.submitted();
}
#[doc(hidden)]
pub fn take_compiled_path() -> Option<CompiledPath> {
    COMPILED.take()
}
#[doc(hidden)]
pub fn take_rows() -> bool {
    take_compiled_path() == Some(CompiledPath::Rows)
}

// Keep one register bank on the serial host. On a GPU, dispatch a
// bounded set of workers at a time. Tags, reductions and staged output
// remain live across these dispatches until the entire launch validates.
const BANK_SLOTS: usize = 32 * 1024 * 1024 / size_of::<f64>();
const MAX_TICKS: usize = execution_ir::MAX_TICKS;
// A nonempty packet encodes the zero-based tick and its widest lane.
// Zero means no packet. Widths 1..=PACKET fit in one stride.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
const PACKET_STRIDE: i32 = execution_ir::PACKET as i32 + 1;
fn size(total: &mut usize, extra: usize) -> Result<u32> {
    let start = *total;
    *total = start.checked_add(extra).ok_or("checked storage overflow")?;
    if *total > i32::MAX as usize {
        return Err("checked storage exceeds int32".into());
    }
    Ok(start as u32)
}
// Kind 3 is a read-only slice in the unused tail of the staged bank.
// It never participates in ownership, atomic indexing or output commit.
const STAGED_INPUT: u32 = 3;
// Kind 4 names an immutable structured-shader argument. Other schedules
// always repack inputs, including on a transactional retry.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
const DIRECT_INPUT: u32 = 4;
// A full FP64 overwrite still goes to private storage until validation.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
const FULL_OUTPUT: u32 = 5;

fn place_input(
    header: &mut [u32; HEADER],
    inputs: &mut usize,
    staged: &mut usize,
    limit: usize,
) -> Result<()> {
    let len = header[1] as usize;
    if len <= limit.saturating_sub(*inputs) {
        header[0] = size(inputs, len)?;
    } else if len <= limit.saturating_sub(*staged) {
        header[2] = size(staged, len)?;
        header[3] = STAGED_INPUT;
    } else {
        return Err(format!(
            "checked input of {len} elements does not fit either bank (limit {limit} each, {inputs} input and {staged} staged elements already reserved)"
        ));
    }
    Ok(())
}

pub fn execute(
    device: &Device,
    n: usize,
    registers: u32,
    code: &[u32],
    constants: &[f64],
    bindings: &mut [Binding<'_>],
) -> Result<()> {
    execute_with_aliases(device, n, registers, code, constants, bindings, &[])
}
/// The bridge can expose one array in more than one parameter position.
/// Resolve exact aliases to their writable owner's snapshot and
/// ownership tags. The Rust API normally enforces exclusivity by borrowing.
#[doc(hidden)]
pub fn execute_with_aliases(
    device: &Device,
    n: usize,
    registers: u32,
    code: &[u32],
    constants: &[f64],
    bindings: &mut [Binding<'_>],
    aliases: &[(usize, usize)],
) -> Result<()> {
    Program::new(registers, code, constants).execute_with_aliases(device, n, bindings, aliases)
}
fn dispatch(
    program: &Program<'_>,
    device: &Device,
    n: usize,
    bindings: &mut [Binding<'_>],
    aliases: &[(usize, usize)],
) -> Result<()> {
    RETRY.set(None);
    dispatch_bounded(program, device, n, bindings, aliases, buffer_limit(device))
}

fn buffer_limit(_device: &Device) -> usize {
    let limit = u32::MAX as usize / size_of::<f64>();
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let limit = _device
        .accelerator()
        .map_or(limit, |gpu| limit.min(gpu.max_len));
    limit
}

fn dispatch_bounded(
    program: &Program<'_>,
    device: &Device,
    n: usize,
    bindings: &mut [Binding<'_>],
    aliases: &[(usize, usize)],
    limit: usize,
) -> Result<()> {
    crate::launch_size(&[n])?;
    #[cfg(not(feature = "spatial"))]
    if program.verify(bindings)?.spatial {
        return Err("spatial queries require the spatial feature".into());
    }
    // A queue uses one worker or one group per logical direction. A
    // per-launch scalar override changes only its induction variable.
    if device.target() != crate::Target::Cpu && (1..=4).contains(&n) && aliases.is_empty() {
        if let Some(queue) = program.verify(bindings)?.queue {
            if (n == 1 || queue.grouped) && matches!(bindings[queue.step], Binding::Scalar(1.0)) {
                let settings = match program.settings {
                    Some(settings) => settings,
                    None => grid::Settings::read()?,
                };
                #[cfg(feature = "vulkan")]
                let settings = {
                    let mut settings = settings;
                    if settings.width == 0 {
                        let compiled = match &program.verify(bindings)?.shader {
                            Some(shader) => shader.enabled(settings.compile),
                            None => false,
                        };
                        settings.resolve(device, bindings, compiled);
                    }
                    settings
                };
                if settings.width > 1 {
                    let trial = Schedule::Queue(queue.step, settings);
                    let status = attempt(program, device, n, bindings, aliases, &[], limit, trial)?;
                    if status == 0 {
                        #[cfg(feature = "vulkan")]
                        if settings.lanes.is_some() {
                            device.committed_queue();
                        }
                        return Ok(());
                    }
                    discarded("expanded_queue", status);
                    // Overlapping iteration footprints can be legal for
                    // the original worker. Discard the whole trial before
                    // rerunning that schedule. Driver errors propagate.
                }
            }
        }
    }
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    if device.target() != crate::Target::Cpu && n != 0 {
        let mode = program.structured_shader.resolve(device, n)?;
        expansion::phase(device, "planning");
        if mode == ShaderBudget::Disabled {
            expansion::note("compiler_policy_disabled");
        } else {
            let window = program.window_registers.max(program.registers);
            let verified = program.verify(bindings)?;
            if let Some(plan) = program.structured(verified).filter(|plan| {
                if !plan.enabled(mode) {
                    expansion::note("compiler_compact_budget");
                    return false;
                }
                if !plan.supports(device, n, window) {
                    expansion::note(plan.unsupported(device, n, window));
                    return false;
                }
                let supported = aliases.is_empty()
                    || (plan.allows_aliases()
                        && aliases.iter().all(|&(src, dst)| {
                            matches!(bindings.get(src), Some(Binding::Alias(..)))
                                && matches!(bindings.get(dst), Some(Binding::Update(..)))
                                && verified.folds[src].is_none()
                                && verified.folds[dst].is_none()
                        }));
                if !supported {
                    expansion::note("compiler_alias_or_fold");
                }
                supported
            }) {
                expansion::phase(device, "direct");
                if aliases.is_empty()
                    && device.1.is_none()
                    && plan.partial_sum(device, n, bindings, &program.constants)?
                {
                    expansion::note("direct_ordered_partial");
                    COMPILED.set(Some(CompiledPath::DeviceStructured));
                    return Ok(());
                }
                // A successful checked dispatch can certify the same access
                // pattern for subsequent launches with new FP64 values.
                let proof = if device.1.is_none() {
                    let key = verified.replay.key(device, n, bindings, plan, aliases)?;
                    if key.is_none() {
                        device
                            .0
                            .metrics
                            .replay_unsupported_binding
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    key
                } else {
                    expansion::note("replay_predicated");
                    None
                };
                if let Some(key) = &proof {
                    if verified
                        .replay
                        .cached(key, device, bindings, plan, program)?
                        || (aliases.is_empty()
                            && !verified.wide
                            && window <= 0x00ff_ffff
                            && verified
                                .replay
                                .static_map(key, device, bindings, plan, program)?)
                    {
                        COMPILED.set(Some(CompiledPath::DeviceStructured));
                        return Ok(());
                    }
                }
                let status = attempt(
                    program,
                    device,
                    n,
                    bindings,
                    aliases,
                    &[],
                    limit,
                    Schedule::Structured(proof, None),
                )?;
                if status == 0 {
                    return Ok(());
                }
                discarded("structured_shader", status);
            }
        }
    }
    let status = attempt(
        program,
        device,
        n,
        bindings,
        aliases,
        &[],
        limit,
        Schedule::Original,
    )?;
    if status == 0 {
        Ok(())
    } else {
        Err(failed(status))
    }
}

enum Schedule {
    Original,
    Queue(usize, grid::Settings),
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    Structured(Option<shader::Key>, Option<deferred::Reports>),
}

#[allow(clippy::too_many_arguments)]
fn attempt(
    program: &Program<'_>,
    device: &Device,
    logical: usize,
    bindings: &mut [Binding<'_>],
    aliases: &[(usize, usize)],
    windows: &[(usize, usize, usize)],
    limit: usize,
    schedule: Schedule,
) -> Result<i32> {
    let compiled = !matches!(schedule, Schedule::Original);
    let queue = match schedule {
        Schedule::Queue(slot, settings) => Some((slot, settings)),
        _ => None,
    };
    let n = match queue {
        None => logical,
        Some((_, settings)) => logical
            .checked_mul(settings.width)
            .ok_or("queue size overflow")?,
    };
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    if device.1.is_some() {
        return Err(
            "checked execution requires a direct launch for ownership and completion checks".into(),
        );
    }
    // One-based worker IDs share the tag array with reduction kinds.
    // A window bounds register offsets, but owners span the entire launch.
    if n >= execution_ir::GROUP_MAX as usize {
        return Err("checked launch exceeds the ownership tag range".into());
    }
    let plan = program.verify(bindings)?;
    if plan.wide && !(device.supports_u64() && device.supports_i64()) {
        return Err("checked 64-bit integer operations require shaderInt64".into());
    }
    let valid_fold =
        |slot: usize, kind: u32| plan.folds[slot].is_none_or(|fold| fold.accepts(kind));
    let layouts = &plan.layouts;
    let (registers, code, constants) = (
        program.registers,
        program.code.as_ref(),
        program.constants.as_ref(),
    );
    device.require(true, 7)?;
    // The original worker window fixes reduction grouping and remains
    // unchanged. Only shrink the backing storage for a verified device
    // program. Host callbacks retain their full one-worker packet.
    let extra = if plan.packet_slots == 0 {
        0
    } else {
        1 + 2 * execution_ir::PACKET
    };
    let window = program.window_registers.max(registers);
    if window > 0x00ff_ffff {
        return Err("checked window exceeds register limit".into());
    }
    // Each physical output register can retain one cursor token. A compact
    // program's retained scheduling window is not part of its register bank.
    let cursor_count = (registers as usize).max(1);
    let spatial_registers = if plan.spatial && device.target() != crate::Target::Cpu {
        cursor_count
            .checked_mul(12)
            .ok_or("spatial cursor storage overflow")?
    } else {
        0
    };
    let per_worker = (window as usize + 1 + extra)
        .checked_add(spatial_registers)
        .ok_or("checked worker storage overflow")?;
    let active = if device.target() == crate::Target::Cpu {
        1
    } else {
        let window_bytes = *device.0.limits.window.as_ref().map_err(Clone::clone)?;
        // Preserve the original accumulation order for reductions and queues.
        let slots = if plan.folds.iter().all(Option::is_none)
            && queue.is_none()
            && plan.packet_slots == 0
        {
            BANK_SLOTS.min(window_bytes / size_of::<f64>())
        } else {
            BANK_SLOTS
        };
        n.min((slots / per_worker).max(1))
    };
    let mut register_count = active
        .checked_mul(registers as usize + 1)
        .ok_or("register size overflow")?;
    let packet = if plan.packet_slots == 0 {
        0
    } else {
        let base = register_count;
        let reserved = if device.target() == crate::Target::Cpu {
            extra
        } else {
            1 + 2 * plan.packet_slots
        };
        let extra = active
            .checked_mul(reserved)
            .ok_or("atomic packet size overflow")?;
        size(&mut register_count, extra)?;
        base
    };
    if spatial_registers != 0 {
        let scratch = active
            .checked_mul(spatial_registers)
            .ok_or("spatial cursor storage overflow")?;
        size(&mut register_count, scratch)?;
    }
    if register_count > i32::MAX as usize {
        return Err("register bank exceeds int32".into());
    }
    let mut geometries = Vec::new();
    let mut prefix = constants.to_vec();
    for (slot, arg) in bindings.iter().enumerate() {
        if let Binding::Resource(id) = arg {
            if device.target() == crate::Target::Cpu {
                if *id > (1u64 << 53) {
                    return Err("invalid CPU resource token".into());
                }
                prefix.push(*id as f64);
            } else {
                geometries.push((prefix.len(), crate::resident::lookup(device, *id)?));
                prefix.push(0.);
            }
        } else if let Binding::Scalar(v) = arg {
            prefix.push(match queue {
                Some((step, settings)) if slot == step => settings.width as f64,
                _ => *v,
            });
        }
    }
    let mut source_len = prefix.len();
    let mut scalar = constants.len();
    let mut staged_len = 0;
    let mut table = Vec::with_capacity(bindings.len() * HEADER);
    for (index, (arg, spec)) in bindings.iter().zip(layouts).enumerate() {
        let mut shape = match arg {
            Binding::Scalar(_) | Binding::Resource(_) => {
                let offset = size(&mut scalar, 1)?;
                table.extend([offset, 1, 0, 0, 0, 0, 0, 0]);
                continue;
            }
            Binding::Alias(..) | Binding::SharedUpdate(..) => {
                // No reader storage is needed. Resolve only to a validated
                // Update header below, before allocating or running anything.
                table.extend([0u32; HEADER]);
                continue;
            }
            Binding::Input(x, _, _) => x.describe(device, spec.rank, spec.width, logical)?,
            Binding::Update(x, _, _) => x.describe(device, spec.rank, spec.width, logical)?,
            Binding::AtomicBits(x, _) => {
                storage::Array::describe(&**x, device, spec.rank, 1, logical)?
            }
            Binding::Atomic(x, _) => storage::Array::describe(&**x, device, spec.rank, 1, logical)?,
        };
        if !valid_fold(index, shape[7]) {
            return Err(match plan.folds[index] {
                Some(program::Reduction::Signed) => "signed maximum needs int64 storage",
                Some(program::Reduction::Word) => "64-bit sums need int64 or uint64 storage",
                _ => "floating reductions need FP32 or FP64 storage",
            }
            .into());
        }
        if spec.access == Access::Update {
            shape[2] = size(&mut staged_len, shape[1] as usize)?;
            shape[3] = 1;
        }
        table.extend(shape);
    }
    let headers = table.as_chunks_mut::<HEADER>().0;
    // Remap each packed writer into its parent's snapshot. Both descriptors
    // retain their own shape and bounds but share ownership tags by address.
    for (i, &(parent, writer, start)) in windows.iter().enumerate() {
        let Some(&dst) = headers.get(writer) else {
            return Err("invalid window writer".into());
        };
        let Some(src) = headers.get_mut(parent) else {
            return Err("invalid window parent".into());
        };
        if !matches!(bindings[parent], Binding::Input(..))
            || !matches!(bindings[writer], Binding::Update(..))
            || src[3] != 0
            || src[7] != dst[7]
            || start > src[1] as usize
            || dst[1] as usize > src[1] as usize - start
            || windows[..i].iter().any(|&(_, other, _)| writer == other)
        {
            return Err("incompatible checked window".into());
        }
        src[2] = size(&mut staged_len, src[1] as usize)?;
        src[3] = 1;
        headers[writer][2] = src[2] + start as u32;
    }
    for &(input, output) in aliases {
        let Some(&writer) = headers.get(output) else {
            return Err("invalid checked alias destination".into());
        };
        let Some(reader) = headers.get_mut(input) else {
            return Err("invalid checked alias source".into());
        };
        if reader[3] != 0
            || (layouts[input].access != Access::Input
                && !matches!(bindings[input], Binding::SharedUpdate(..)))
            || !matches!(bindings[output], Binding::Update(..))
            || !valid_fold(input, writer[7])
            || layouts[input].rank != layouts[output].rank
            || layouts[input].width != layouts[output].width
            || (!matches!(
                bindings[input],
                Binding::Alias(..) | Binding::SharedUpdate(..)
            ) && (reader[1] != writer[1] || reader[4..] != writer[4..]))
        {
            return Err("checked input overlaps incompatible or atomic output".into());
        }
        *reader = writer;
    }
    // Exact aliases use their writer's header. Reserve the output
    // prefix before placing immutable inputs, keeping its logical
    // length for ownership tags and the grouped reduction workspace.
    let mut tag_len = staged_len;
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    if matches!(schedule, Schedule::Structured(..)) {
        let shader = program
            .structured(plan)
            .ok_or("missing structured shader")?;
        tag_len = 0;
        for (slot, h) in headers.iter_mut().enumerate() {
            if h[3] != 1 {
                continue;
            }
            // A trial may continue past a failed guard before the batch is
            // checked. Initialize its entire private state even on failure.
            if matches!(schedule, Schedule::Structured(_, None))
                && aliases.is_empty()
                && h[7] == 0
                && h[1] as usize == n
                && shader.overwrites(slot)
            {
                h[3] = FULL_OUTPUT;
            } else {
                tag_len = tag_len.max(h[2] as usize + h[1] as usize);
            }
        }
    }
    let mut bank_len = staged_len;
    let host = device.target() == crate::Target::Cpu;
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let mut sources = Vec::new();
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let mut indices = Vec::new();
    // Six storage buffers, scalar arguments and binding metadata. A
    // smaller device keeps the ordinary packed snapshot for the tail.
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let direct_limit = if matches!(schedule, Schedule::Structured(..)) {
        device
            .accelerator()
            .map_or(0, |gpu| gpu.storage_bindings.saturating_sub(8))
    } else {
        0
    };
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let typed = direct_limit > 0
        && match std::env::var("GPU_EXECUTION_TYPED_READS").as_deref() {
            Ok("on") => true,
            Ok("off") => false,
            Ok("auto") | Err(std::env::VarError::NotPresent) => {
                matches!(
                    device.target(),
                    crate::Target::Vulkan | crate::Target::VulkanIndex(_) | crate::Target::Arc
                ) && n > 16_384
                    && direct_limit > 4
            }
            _ => return Err("GPU_EXECUTION_TYPED_READS must be auto, on or off".into()),
        };
    for (_slot, (arg, header)) in bindings.iter().zip(headers).enumerate() {
        match arg {
            Binding::Alias(..) | Binding::SharedUpdate(..) if header[3] != 1 => {
                return Err("checked alias has no writable owner".into());
            }
            Binding::Input(x, ..) if header[3] == 0 => {
                #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
                if header[1] != 0 && sources.len() + indices.len() < direct_limit {
                    if typed {
                        if let Some(index) = x.device_indices() {
                            header[3] = DIRECT_INPUT;
                            indices.push((_slot, index));
                            continue;
                        }
                    }
                    if typed || sources.len() < 4 {
                        if let Some(source) = x.device_input() {
                            header[3] = DIRECT_INPUT;
                            sources.push((_slot, source));
                            continue;
                        }
                    }
                }
                if !host || x.host_input().is_none() {
                    place_input(header, &mut source_len, &mut bank_len, limit)?;
                }
            }
            Binding::Atomic(..) | Binding::AtomicBits(..) => {
                header[2] = size(&mut tag_len, header[1] as usize)?;
                header[3] = 2;
            }
            _ => {}
        }
    }
    let mut directory = Vec::new();
    for (slot, bank) in &geometries {
        prefix[*slot] = size(&mut source_len, bank.len())? as f64;
        directory.push(prefix[*slot]);
    }
    if plan.spatial && !host {
        // The evaluator uses the penultimate word for per-worker output-
        // register cursor capacity and the final word to validate offsets.
        directory.push(cursor_count as f64);
        directory.push(geometries.len() as f64);
        size(&mut source_len, directory.len())?;
    }
    // A literal/scalar-only bank can be borrowed in its entirety. Mixed
    // banks still pack immutable arrays behind the prefix on the device.
    let prefix_only = source_len == prefix.len() && !prefix.is_empty();
    expansion::phase(device, "staging");
    let mut packed = if prefix_only {
        None
    } else {
        Some(device.scratch_empty::<f64>(source_len.max(1))?)
    };
    if let Some(inputs) = &mut packed {
        for (slot, bank) in &geometries {
            inputs.copy_from(bank, prefix[*slot] as usize, 0, bank.len())?;
        }
        if !directory.is_empty() {
            inputs.copy_from(
                &device.upload(&directory)?,
                source_len - directory.len(),
                0,
                directory.len(),
            )?;
        }
    }
    let mut staged = device.scratch_empty::<f64>(bank_len.max(1))?;
    // Reserve the tail for a bounded transactional diagnostic journal.
    // Pairs grow backwards from the final word (the reservation counter).
    expansion::phase(device, "validation_init");
    let journal = tag_len;
    if !plan.formats.is_empty() {
        size(&mut tag_len, 2 * DIAGNOSTIC_LIMIT + 1)?;
    }
    // Initialize structured completion counters and tags in one dispatch,
    // before any atomic bindings are copied into the tag bank.
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let (mut tags, mut report) = if matches!(schedule, Schedule::Structured(..)) {
        let (tags, report) = program
            .structured(plan)
            .ok_or("missing structured shader")?
            .prepare(device, n, tag_len.max(1))?;
        (tags, Some(report))
    } else {
        (device.scratch(tag_len.max(1), machine::UNTOUCHED)?, None)
    };
    #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
    let mut tags = device.scratch(tag_len.max(1), machine::UNTOUCHED)?;

    expansion::phase(device, "staging");
    if let Some(inputs) = packed.as_mut().filter(|_| !prefix.is_empty()) {
        match &mut inputs.storage {
            crate::Storage::Cpu(slice) => slice[..prefix.len()].copy_from_slice(&prefix),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            crate::Storage::Gpu(_) => {
                let constants = device.resident(&prefix)?;
                inputs.copy_from(&constants, 0, 0, prefix.len())?;
            }
        }
    }
    #[cfg(feature = "vulkan")]
    let grouped = matches!(
        device.target(),
        crate::Target::Vulkan | crate::Target::VulkanIndex(_) | crate::Target::Arc
    ) && windows.is_empty()
        && matches!(schedule, Schedule::Structured(..))
        && std::env::var("GPU_EXECUTION_GROUP_TRANSFERS").as_deref() == Ok("on");
    #[cfg(feature = "vulkan")]
    let snapshots = if grouped {
        transfers::Transfers::plan(device, bindings, &table, true)
    } else {
        transfers::Transfers::default()
    };
    for (_slot, (arg, header)) in bindings
        .iter()
        .zip(table.as_chunks::<HEADER>().0.iter())
        .enumerate()
    {
        #[cfg(feature = "vulkan")]
        if snapshots.includes(_slot) {
            continue;
        }
        let (start, len, out) = (header[0] as usize, header[1] as usize, header[2] as usize);
        match arg {
            Binding::Scalar(_)
            | Binding::Resource(_)
            | Binding::Alias(..)
            | Binding::SharedUpdate(..) => {}
            Binding::Input(_, _, _) if header[3] == 1 => {}
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            Binding::Input(..) if header[3] == DIRECT_INPUT => {}
            Binding::Input(x, _, _) if header[3] == STAGED_INPUT => x.snapshot(&mut staged, out)?,
            Binding::Input(x, ..) if host && x.host_input().is_some() => {}
            Binding::Input(_, _, _) if len == 0 => {}
            Binding::Input(x, _, _) => {
                x.snapshot(packed.as_mut().ok_or("missing input bank")?, start)?
            }
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            Binding::Update(..) if header[3] == FULL_OUTPUT => {}
            Binding::Update(x, _, _) => x.snapshot(&mut staged, out)?,
            Binding::AtomicBits(x, _) => tags.copy_words(x, out, 0, len)?,
            Binding::Atomic(x, _) => tags.copy_from(x, out, 0, len)?,
        }
    }
    #[cfg(feature = "vulkan")]
    snapshots.snapshot(device, bindings, &table, &mut staged)?;
    // Only the parent is authoritative at launch. Commit still publishes
    // exactly the writer's span and only after successful execution.
    for &(parent, _, _) in windows {
        if let Binding::Input(input, ..) = &bindings[parent] {
            input.snapshot(&mut staged, table[parent * HEADER + 2] as usize)?;
        }
    }
    // A host read header selects a slice. Slot zero holds the literal
    // pool. All accesses to writable aliases still use the staged owner.
    let mut views = Vec::new();
    if host {
        let packed = packed.as_ref().map_or(prefix.as_slice(), |b| b.host());
        views.push(packed);
        for (arg, header) in bindings.iter().zip(table.as_chunks_mut::<HEADER>().0) {
            if header[3] != 0 {
                continue;
            }
            let direct = match arg {
                Binding::Input(x, ..) => x.host_input(),
                _ => None,
            };
            let start = header[0] as usize;
            let len = header[1] as usize;
            header[0] = u32::try_from(views.len()).map_err(|_| "too many input views")?;
            views.push(match direct {
                Some(values) => values,
                None => &packed[start..start + len],
            });
        }
    }
    // Bound cursor progress by real bound storage, never an untrusted scalar.
    let grid = plan.grid.map(|cursor| {
        let limit = table
            .as_chunks::<HEADER>()
            .0
            .iter()
            .map(|header| header[1])
            .max()
            .unwrap_or(0);
        (cursor, limit)
    });
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let resident;
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let inputs = match &packed {
        Some(buffer) => Some(buffer),
        None if host => None,
        None => {
            resident = device.resident(&prefix)?;
            Some(&*resident)
        }
    };
    // A successful specialization needs neither a register bank nor a
    // device copy of the instruction stream. All outputs remain staged
    // until every dispatched worker reports completion.
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    expansion::phase(device, "numerical");
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    let direct = match (queue, &plan.shader) {
        (None, _) if matches!(schedule, Schedule::Structured(..)) => {
            let _validation = crate::memory::time_host(&device.0.metrics.checked_shader_ns);
            let shader = program
                .structured(plan)
                .ok_or("missing structured shader")?;
            let specialized = if std::env::var("GPU_EXECUTION_COMPILER").as_deref() == Ok("flow") {
                plan.flow.specialize(shader, n, bindings, &table)
            } else {
                None
            };
            let shader = specialized.as_ref().unwrap_or(shader);
            Some(
                shader.run(
                    device,
                    n,
                    &table,
                    inputs.ok_or("missing shader input")?,
                    &mut staged,
                    &mut tags,
                    report
                        .as_mut()
                        .ok_or("missing structured completion counters")?,
                    &sources,
                    &indices,
                    active,
                    match &schedule {
                        Schedule::Structured(_, reports) => reports.as_ref(),
                        _ => None,
                    },
                )?,
            )
        }
        (Some((_, settings)), Some(shader)) if shader.enabled(settings.compile) => {
            Some(shader.run(
                device,
                n,
                &table,
                inputs.ok_or("missing shader input")?,
                &mut staged,
                &mut tags,
                settings.lanes,
            )?)
        }
        _ => None,
    };
    #[cfg(not(any(feature = "vulkan", feature = "cuda", feature = "rocm")))]
    let direct: Option<i32> = None;
    let (status, route) = if let Some(result) = direct {
        let path = if queue.is_some() {
            CompiledPath::DirectQueue(n)
        } else {
            CompiledPath::DeviceStructured
        };
        (result, path)
    } else {
        expansion::phase(device, "vm_setup");
        let mut registers = device.scratch_empty::<f64>(register_count)?;
        let mut job = Job {
            grid,
            device,
            uses_spatial: plan.spatial,
            total: n,
            active,
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            queue_lanes: match queue {
                Some((_, settings)) => settings.lanes,
                None => None,
            },
            code,
            table: &table,
            host_inputs: &views,
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            input: inputs,
            staged: &mut staged,
            registers: &mut registers,
            tags: &mut tags,
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            staged_len,
            packet,
        };
        (
            job.run(program.cpu, plan.extended, plan.wide, plan.packet_slots)?,
            CompiledPath::Queue(n),
        )
    };
    if status != 0 {
        return Ok(status);
    }
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    if let Schedule::Structured(Some(key), None) = schedule {
        expansion::phase(device, "certification");
        let shader = program
            .structured(plan)
            .ok_or("missing structured shader")?;
        if plan
            .replay
            .validated(key, device, bindings, shader, program)?
        {
            COMPILED.set(Some(route));
            return Ok(0);
        }
    }
    expansion::phase(device, "publication");
    if !plan.formats.is_empty() {
        let mut log = device.scratch_empty::<i32>(tag_len - journal)?;
        log.copy_from(&tags, 0, journal, tag_len - journal)?;
        let data = log.read()?;
        let end = data.len() - 1;
        let count = data[end].wrapping_sub(machine::UNTOUCHED) as usize;
        if count > DIAGNOSTIC_LIMIT {
            return Err("diagnostic overflow".into());
        }
        let mut output = String::new();
        for i in 0..count {
            let slot = end - 2 * (i + 1);
            let format = plan
                .formats
                .get(&(data[slot] as u32))
                .ok_or("invalid diagnostic id")?;
            output.push_str(&format.replace("%d", &data[slot + 1].to_string()));
        }
        use std::io::Write;
        std::io::stdout()
            .lock()
            .write_all(output.as_bytes())
            .map_err(|e| e.to_string())?;
    }
    #[cfg(feature = "vulkan")]
    let publication = if grouped {
        transfers::Transfers::plan(device, bindings, &table, false)
    } else {
        transfers::Transfers::default()
    };
    #[cfg(feature = "vulkan")]
    let published = publication.mask;
    #[cfg(feature = "vulkan")]
    publication.publish(device, bindings, &table, &staged)?;
    for (_slot, (arg, header)) in bindings
        .iter_mut()
        .zip(table.as_chunks::<HEADER>().0.iter())
        .enumerate()
    {
        #[cfg(feature = "vulkan")]
        if _slot < 64 && published & (1u64 << _slot) != 0 {
            continue;
        }
        let out = header[2] as usize;
        match arg {
            Binding::Update(x, _, _) => x.publish(&mut staged, out)?,
            Binding::AtomicBits(x, _) => x.copy_words(&tags, 0, out, x.len())?,
            Binding::Atomic(x, _) => x.copy_from(&tags, 0, out, x.len())?,
            _ => {}
        }
    }
    if compiled {
        COMPILED.set(Some(route));
    }
    Ok(0)
}
struct Job<'a> {
    uses_spatial: bool,
    grid: Option<(grid::Grid, u32)>,
    device: &'a Device,
    total: usize,
    active: usize,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    queue_lanes: Option<u32>,
    code: &'a [u32],
    table: &'a [u32],
    host_inputs: &'a [&'a [f64]],
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    input: Option<&'a Buffer<f64>>,
    staged: &'a mut Buffer<f64>,
    registers: &'a mut Buffer<f64>,
    tags: &'a mut Buffer<i32>,
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    staged_len: usize,
    packet: usize,
}
const DIAGNOSTIC_LIMIT: usize = 16384;
fn failed(status: i32) -> String {
    match status {
        1 => "checked execution exceeded instruction limit",
        2 => "index outside a checked axis or record",
        3 => "more than one worker wrote a checked element",
        4 => "cross-worker read and write conflict",
        5 => "incompatible concurrent updates of a checked reduction",
        6 => "invalid integer conversion or arithmetic",
        7 => "unsupported checked operation",
        10 => "conditional local used before assignment",
        9 => "checked diagnostic journal full",
        8 => "invalid, stale or incompatible spatial resource or cursor",
        _ => "invalid checked program status",
    }
    .into()
}
impl Job<'_> {
    fn run(
        &mut self,
        compiled: Option<cpu::Kernel>,
        _extended: bool,
        _wide: bool,
        _packet_slots: usize,
    ) -> Result<i32> {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if self.device.accelerator().is_some() {
            return self.run_device(_extended, _wide, _packet_slots);
        }
        // Warp CPU programs can intentionally sequence dependent lanes.
        // Keep the normal conflict checks for parallel programs and all
        // accelerators. Serial boundaries retain staged data and atomics.
        let serial = std::env::var_os("GPU_EXECUTION_CPU_ORDERED").is_some_and(|s| s == "1");
        let limit_ticks = if serial { MAX_TICKS * 16 } else { MAX_TICKS };
        // A serial chain is one owner. Reduction packets also use tags to
        // mark first contributions, so they still need per-worker resets.
        let shared_owner = serial && self.packet == 0;
        for worker in 0..self.total {
            if serial && !shared_owner && worker > 0 {
                let tags = self.tags.host_mut();
                for binding in self.table.chunks_exact(HEADER) {
                    if binding[3] == 1 {
                        let start = binding[2] as usize;
                        tags[start..start + binding[1] as usize].fill(machine::UNTOUCHED);
                    }
                }
            }
            #[cfg(feature = "spatial")]
            let _cursor_scope = if self.uses_spatial {
                Some(crate::warp_spatial::Worker::enter()?)
            } else {
                None
            };
            self.registers.host_mut().fill(0.0);
            let mut status = 1;
            let mut tick = 0;
            let mut prior = 0;
            loop {
                if tick == limit_ticks {
                    let Some((grid, limit)) = self.grid else {
                        break;
                    };
                    if !grid.advance(self.registers.host(), 1, 0, &mut prior, limit) {
                        break;
                    }
                    tick = 0;
                }
                tick += 1;
                let mut state = CpuWorker {
                    worker,
                    owner: if shared_owner { 1 } else { worker as i32 + 1 },
                    code: self.code,
                    table: self.table,
                    input: self.host_inputs,
                    staged: self.staged.host_mut(),
                    tags: self.tags.host_mut(),
                    packet: self.packet,
                    queued: 0,
                    remaining: execution_ir::QUANTUM,
                };
                status = match compiled {
                    Some(kernel) => kernel(&mut state, self.registers.host_mut()),
                    None => state.interpret(self.registers.host_mut()),
                };
                if self.packet != 0 && status <= 1 {
                    self.flush_lane(0);
                }
                if status != 1 {
                    break;
                }
            }
            if status != 0 {
                return Ok(status);
            }
        }
        self.device.submitted();
        Ok(0)
    }
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn run_device(&mut self, extended: bool, wide: bool, packet_slots: usize) -> Result<i32> {
        use crate::tuning::{Family, Kernel, Precision};
        let device = self.device;
        let gpu = device.accelerator().ok_or("expected accelerator")?;
        let input = self.input.ok_or("missing device input")?;
        let table = device.resident(self.table)?;
        let code = device.resident(self.code)?;
        let mut report = device.scratch(if self.packet == 0 { 2 } else { 3 }, 0i32)?;
        let capacity = self.active;
        for first in (0..self.total).step_by(capacity) {
            self.active = capacity.min(self.total - first);
            // Only the physical workgroup changes. The checked evaluator
            // has one worker per lane and uses FP64 registers for all
            // storage types. Re-plan for a short final window, never for
            // each tick. A calibrated queue sizes the workgroup along
            // with the grid stride. The final window can be partial.
            let launch = if let Some(lanes) = self.queue_lanes {
                crate::tuning::Launch {
                    count: cubecl::prelude::CubeCount::Static(
                        (self.active as u32).div_ceil(lanes),
                        1,
                        1,
                    ),
                    dim: cubecl::prelude::CubeDim::new_1d(lanes),
                    items: 1,
                    tiled: false,
                }
            } else {
                device.plan_launch(
                    self.active,
                    &[self.active],
                    Kernel {
                        id: 0,
                        family: Family::Checked,
                        precision: Precision::F64,
                        multiple: false,
                        tiled: false,
                    },
                )?
            };
            // A short final window may have an unaligned packet base.
            // Keep a parallel fill there and for wide register files.
            let clear_len = if self.active == capacity && self.registers.len() / capacity <= 128 {
                self.registers.len() as u32
            } else {
                self.registers.fill(0.)?;
                0
            };
            let mut status = 1;
            // Probe short programs first. Long-running workers share one
            // completion count and sticky error across several ticks.
            // The first nonempty packet stops all later ticks in the
            // batch, so the reduction order and instruction cap stay fixed.
            let mut tick = 0;
            let mut batch = 1;
            let mut prior = Vec::new();
            let mut initial = true;
            loop {
                if tick == MAX_TICKS {
                    let Some((grid, limit)) = self.grid else {
                        break;
                    };
                    // A slow-path snapshot only after the original watchdog
                    // would have aborted. Retain owners, packets and registers.
                    let snapshot = self.registers.read()?;
                    prior.resize(self.active, 0);
                    for (lane, last) in prior.iter_mut().enumerate() {
                        if !grid.advance(&snapshot, self.active, lane, last, limit) {
                            return Err(failed(1));
                        }
                    }
                    tick = 0;
                }
                expansion::phase(device, "vm_setup");
                if !initial || first != 0 {
                    report.fill(0)?;
                }
                let steps = batch.min(MAX_TICKS - tick);
                let expected = self
                    .active
                    .checked_mul(steps)
                    .and_then(|count| i32::try_from(count).ok())
                    .ok_or("checked completion count overflow")?;
                expansion::phase(device, "interpreter");
                for part in 0..steps {
                    machine::tick::launch(
                        &gpu.client,
                        launch.count.clone(),
                        launch.dim,
                        code.arg(),
                        table.arg(),
                        input.arg(),
                        self.staged.arg(),
                        self.registers.arg(),
                        self.tags.arg(),
                        report.arg(),
                        self.active as u32,
                        first as u32,
                        self.packet as u32,
                        part as u32,
                        if initial && part == 0 { clear_len } else { 0 },
                        u32::from(part + 1 == steps),
                        extended,
                        wide,
                        self.uses_spatial,
                    );
                    device.submitted();
                }
                initial = false;
                expansion::phase(device, "completion");
                let result = report.read()?;
                if result[1] != expected {
                    return Err("incomplete checked dispatch".into());
                }
                status = result[0];
                if self.packet > 0 && result[2] != 0 {
                    let part = result[2] / PACKET_STRIDE;
                    let width = result[2] % PACKET_STRIDE;
                    if width <= 0
                        || width as usize > packet_slots
                        || part < 0
                        || part as usize >= steps
                    {
                        return Err("invalid checked packet report".into());
                    }
                    if status <= 1 {
                        expansion::phase(device, "reduction");
                        self.flush_device(width as usize, wide)?;
                    }
                    tick += part as usize + 1;
                    batch = 1;
                } else {
                    tick += steps;
                    if tick >= 2 {
                        batch = (batch * 2).min(16);
                    }
                }
                if status != 1 {
                    break;
                }
            }
            if status != 0 {
                return Ok(status);
            }
        }
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::{dispatch_bounded, op::*, Binding, Device, Program, Result};

    #[test]
    fn direct_host_reads_share_neither_scalar_storage_nor_writable_aliases() -> Result<()> {
        let device = Device::cpu();
        let input = device.upload(&[0.125f64, 2.25, -9.0])?;
        let mut out = device.upload(&[8f64, 9.])?;
        let code = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [LOAD, 2, 0, 0],
            [STORE, 2, 3, 0],
            [LOAD, 3, 2, 0],
            [LOAD, 4, 1, 1],
            [ADD, 5, 3, 4],
            [STORE, 5, 3, 0],
            [END, 0, 0, 0],
        ]
        .concat();
        // Two slots fit the literal and scalar. The three-element input
        // only fits by borrowing. The alias must see the staged store.
        dispatch_bounded(
            &Program::new(6, &code, &[0.]),
            &device,
            2,
            &mut [
                Binding::Input(&input, 1, 1),
                Binding::Scalar(0.5),
                Binding::Alias(1, 1),
                Binding::Update(&mut out, 1, 1),
            ],
            &[(2, 3)],
            2,
        )?;
        assert_eq!(out.read()?, [0.625, 2.75]);
        assert_eq!(input.read()?, [0.125, 2.25, -9.0]);
        Ok(())
    }

    #[test]
    fn read_only_tail_keeps_tags_and_publication_separate() -> Result<()> {
        let device = Device::cpu();
        let first = device.upload(&[10i32, 20, 30])?;
        let second = device.upload(&[1.0f32, 2.])?;
        let third = device.upload(&[3i32])?;
        let mut out = device.upload(&[8f64, 9.])?;
        let mut count = device.upload(&[0i32])?;
        let code = [
            [TID, 0, 0, 0],
            [LITERAL, 1, 0, 0],
            [LOAD, 2, 0, 0],
            [STORE, 2, 3, 0],
            [LOAD, 3, 1, 0],
            [LOAD, 4, 2, 1],
            [ADD, 5, 2, 3],
            [STORE, 5, 3, 0],
            [I_ATOMIC_ADD, 4, 4, 1],
            [END, 0, 0, 0],
        ]
        .concat();
        let program = Program::new(6, &code, &[0.]);
        // With a five-element cap the second input shares the bank
        // with out. The final scalar fits in the first bank again.
        for (workers, limit, valid) in [(2, 3, false), (3, 5, false), (2, 5, true)] {
            let result = dispatch_bounded(
                &program,
                &device,
                workers,
                &mut [
                    Binding::Input(&first, 1, 1),
                    Binding::Input(&second, 1, 1),
                    Binding::Input(&third, 1, 1),
                    Binding::Update(&mut out, 1, 1),
                    Binding::Atomic(&mut count, 1),
                ],
                &[],
                limit,
            );
            assert_eq!(result.is_ok(), valid);
            assert_eq!(out.read()?, if valid { [11., 22.] } else { [8., 9.] });
            assert_eq!(count.read()?, if valid { [6] } else { [0] });
        }
        Ok(())
    }
}
