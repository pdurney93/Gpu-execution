// SPDX-License-Identifier: AGPL-3.0-only
//! Checked execution for dynamic storage accesses. Each worker gets a
//! private register file. A failed launch leaves all caller data intact.
use crate::{Buffer, Device, Result};
use execution_ir::{Access, HEADER};
mod machine;
mod packets;
mod program;
pub use program::Program;
mod storage;
pub use execution_ir::op;
pub use storage::Binding;

// Keep one register bank on the serial host. On a GPU, dispatch a
// bounded set of workers at a time. Tags, reductions and staged output
// remain live across these dispatches until the entire launch validates.
const BANK_SLOTS: usize = 32 * 1024 * 1024 / size_of::<f64>();
const MAX_TICKS: usize = 1024;
fn size(total: &mut usize, extra: usize) -> Result<u32> {
    let start = *total;
    *total = start.checked_add(extra).ok_or("checked storage overflow")?;
    if *total > i32::MAX as usize {
        return Err("checked storage exceeds int32".into());
    }
    Ok(start as u32)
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
/// Resolve exact read-only aliases to their writable owner's snapshot and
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
    crate::launch_size(&[n])?;
    // One-based worker IDs share the tag array with reduction kinds.
    // A window bounds register offsets, but owners span the entire launch.
    if n >= execution_ir::MAXIMUM as usize {
        return Err("checked launch exceeds the ownership tag range".into());
    }
    let plan = program.verify(bindings)?;
    let layouts = &plan.layouts;
    let (registers, code, constants) = (program.registers, program.code, program.constants);
    device.require(true, 7)?;
    let extra = if !plan.packets {
        0
    } else {
        1 + 2 * execution_ir::PACKET
    };
    let per_worker = registers as usize + 1 + extra;
    let active = if device.target() == crate::Target::Cpu {
        1
    } else {
        n.min((BANK_SLOTS / per_worker).max(1))
    };
    let mut register_count = active
        .checked_mul(registers as usize + 1)
        .ok_or("register size overflow")?;
    let packet = if !plan.packets {
        0
    } else {
        let base = register_count;
        let extra = active
            .checked_mul(extra)
            .ok_or("atomic packet size overflow")?;
        size(&mut register_count, extra)?;
        base
    };
    if register_count > i32::MAX as usize {
        return Err("register bank exceeds int32".into());
    }
    let mut prefix = constants.to_vec();
    for arg in bindings.iter() {
        if let Binding::Scalar(v) = arg {
            prefix.push(*v);
        }
    }
    let mut source_len = prefix.len();
    let mut scalar = constants.len();
    let mut staged_len = 0;
    let mut table = Vec::with_capacity(bindings.len() * HEADER);
    for (index, (arg, spec)) in bindings.iter().zip(layouts).enumerate() {
        let mut shape = match arg {
            Binding::Scalar(_) => {
                let offset = size(&mut scalar, 1)?;
                table.extend([offset, 1, 0, 0, 0, 0, 0, 0]);
                continue;
            }
            Binding::Input(x, _, _) => x.describe(device, spec.rank, spec.width, n)?,
            Binding::Update(x, _, _) => x.describe(device, spec.rank, spec.width, n)?,
            Binding::Atomic(x, _) => storage::Array::describe(&**x, device, spec.rank, 1, n)?,
        };
        if plan.folds[index] && shape[7] != 0 {
            return Err("floating reductions need FP64 storage".into());
        }
        if spec.access != Access::AtomicI32 {
            shape[0] = size(&mut source_len, shape[1] as usize)?;
        }
        if spec.access == Access::Update {
            shape[2] = size(&mut staged_len, shape[1] as usize)?;
            shape[3] = 1;
        }
        table.extend(shape);
    }
    let headers = table.as_chunks_mut::<HEADER>().0;
    for &(input, output) in aliases {
        let Some(&writer) = headers.get(output) else {
            return Err("invalid checked alias destination".into());
        };
        let Some(reader) = headers.get_mut(input) else {
            return Err("invalid checked alias source".into());
        };
        if reader[3] != 0
            || writer[3] != 1
            || layouts[input].rank != layouts[output].rank
            || layouts[input].width != layouts[output].width
            || reader[1] != writer[1]
            || reader[4..] != writer[4..]
        {
            return Err("checked input overlaps incompatible or atomic output".into());
        }
        *reader = writer;
    }
    // With no reads of mutable bindings a single writer tag is sufficient.
    // Aliases change per launch, so re-evaluate this choice after binding.
    // Packet reducers still index a three-word record during their merge.
    let check_readers = staged_len != 0 && (plan.reads_updates || !aliases.is_empty());
    let compact = !check_readers && !plan.packets;
    let mut tag_len = if compact {
        staged_len
    } else {
        staged_len.checked_mul(3).ok_or("tag size overflow")?
    };
    size(&mut tag_len, 0)?;
    for (arg, header) in bindings
        .iter()
        .zip(table.as_chunks_mut::<HEADER>().0.iter_mut())
    {
        if compact && header[3] == 1 {
            header[3] = 3;
        }
        if let Binding::Atomic(x, _) = arg {
            header[2] = size(&mut tag_len, x.len())?;
            header[3] = 2;
        }
    }
    let mut inputs = device.scratch_empty::<f64>(source_len.max(1))?;
    let mut staged = device.scratch_empty::<f64>(staged_len.max(1))?;
    let mut tags = device.scratch(tag_len.max(1), 0i32)?;
    let mut registers = device.scratch(register_count, 0f64)?;
    if !prefix.is_empty() {
        match &mut inputs.storage {
            crate::Storage::Cpu(slice) => slice[..prefix.len()].copy_from_slice(&prefix),
            #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
            crate::Storage::Gpu(_) => {
                let constants = device.resident(&prefix)?;
                inputs.copy_from(&constants, 0, 0, prefix.len())?;
            }
        }
    }
    for (arg, header) in bindings.iter().zip(table.as_chunks::<HEADER>().0.iter()) {
        let (start, len, out) = (header[0] as usize, header[1] as usize, header[2] as usize);
        match arg {
            Binding::Scalar(_) => {}
            Binding::Input(_, _, _) if header[3] == 1 => {}
            Binding::Input(x, _, _) => x.snapshot(&mut inputs, start),
            Binding::Update(x, _, _) => {
                x.snapshot(&mut inputs, start);
                staged.copy_from(&inputs, out, start, len)?;
            }
            Binding::Atomic(x, _) => tags.copy_from(x, out, 0, len)?,
        }
    }
    let mut job = Job {
        device,
        total: n,
        active,
        code,
        table: &table,
        input: &inputs,
        staged: &mut staged,
        registers: &mut registers,
        tags: &mut tags,
        staged_len,
        check_readers,
        packet,
    };
    job.run()?;
    for (arg, header) in bindings
        .iter_mut()
        .zip(table.as_chunks::<HEADER>().0.iter())
    {
        let out = header[2] as usize;
        match arg {
            Binding::Update(x, _, _) => x.commit(&staged, out),
            Binding::Atomic(x, _) => x.copy_from(&tags, 0, out, x.len())?,
            _ => {}
        }
    }
    Ok(())
}
struct Job<'a> {
    device: &'a Device,
    total: usize,
    active: usize,
    code: &'a [u32],
    table: &'a [u32],
    input: &'a Buffer<f64>,
    staged: &'a mut Buffer<f64>,
    registers: &'a mut Buffer<f64>,
    tags: &'a mut Buffer<i32>,
    staged_len: usize,
    check_readers: bool,
    packet: usize,
}
fn failed(status: i32) -> String {
    match status {
        1 => "checked execution exceeded instruction limit",
        2 => "index outside a checked axis or record",
        3 => "more than one worker wrote a checked element",
        4 => "cross-worker read and write conflict",
        5 => "incompatible concurrent updates of a checked reduction",
        6 => "invalid integer conversion or arithmetic",
        _ => "invalid checked program status",
    }
    .into()
}
impl Job<'_> {
    fn run(&mut self) -> Result<()> {
        #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
        if self.device.accelerator().is_some() {
            return self.run_device();
        }
        let mut tags = Vec::with_capacity(self.tags.len());
        for &v in self.tags.host() {
            tags.push(machine::cpu::Atomic(std::cell::Cell::new(v)));
        }
        for worker in 0..self.total {
            if worker != 0 {
                self.registers.host_mut().fill(0.0);
            }
            let mut status = 1;
            for _ in 0..MAX_TICKS {
                status = machine::run(
                    0,
                    worker,
                    self.active,
                    self.packet,
                    self.code,
                    self.table,
                    self.input.host(),
                    self.staged.host_mut(),
                    self.registers.host_mut(),
                    &mut tags,
                );
                if self.packet != 0 && status <= 1 {
                    self.flush_lane(0, &tags);
                }
                if status != 1 {
                    break;
                }
            }
            if status != 0 {
                return Err(failed(status));
            }
        }
        for (dst, tag) in self.tags.host_mut().iter_mut().zip(&tags) {
            *dst = tag.load();
        }
        if self.check_readers {
            for i in 0..self.staged_len {
                if machine::conflict(self.tags.host(), i) {
                    return Err(failed(4));
                }
            }
        }
        self.device.submitted();
        Ok(())
    }
    #[cfg(any(feature = "vulkan", feature = "cuda", feature = "rocm"))]
    fn run_device(&mut self) -> Result<()> {
        use crate::{accelerator::count, LANES};
        use cubecl::prelude::CubeDim;
        let device = self.device;
        let gpu = device.accelerator().ok_or("expected accelerator")?;
        let table = device.resident(self.table)?;
        let code = device.resident(self.code)?;
        let mut report = device.scratch(if self.packet == 0 { 2 } else { 3 }, 0i32)?;
        let capacity = self.active;
        for first in (0..self.total).step_by(capacity) {
            self.active = capacity.min(self.total - first);
            if first != 0 {
                self.registers.fill(0.)?;
            }
            let mut status = 1;
            for tick in 0..MAX_TICKS {
                if tick != 0 || first != 0 {
                    report.fill(0)?;
                }
                machine::tick::launch(
                    &gpu.client,
                    count(self.active),
                    CubeDim::new_1d(LANES),
                    code.arg(),
                    table.arg(),
                    self.input.arg(),
                    self.staged.arg(),
                    self.registers.arg(),
                    self.tags.arg(),
                    report.arg(),
                    self.active as u32,
                    first as u32,
                    self.packet as u32,
                );
                device.submitted();
                // Readers and writers can belong to different windows. Check
                // the complete tag set after the last one. Validation only
                // publishes conflicts on the final, successful tick.
                if self.check_readers && first + self.active == self.total {
                    machine::validate::launch(
                        &gpu.client,
                        count(self.staged_len),
                        CubeDim::new_1d(LANES),
                        self.tags.arg(),
                        report.arg(),
                        self.staged_len as u32,
                    );
                    device.submitted();
                    device
                        .0
                        .metrics
                        .validation_dispatches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let result = report.read()?;
                if result[1] as usize != self.active {
                    return Err("incomplete checked dispatch".into());
                }
                status = result[0];
                if status <= 1 && self.packet > 0 && result[2] != 0 {
                    self.flush_device(result[2] as usize)?;
                }
                if status != 1 {
                    break;
                }
            }
            if status != 0 {
                return Err(failed(status));
            }
        }
        Ok(())
    }
}
