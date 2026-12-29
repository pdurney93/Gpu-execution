// SPDX-License-Identifier: AGPL-3.0-only
//! Restricted, process-local direct Vulkan worker. Only use trusted local SPIR-V.
mod context;
use ash::vk;
use context::Context;
use std::{
    collections::HashMap,
    ffi::CString,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const COMPUTE: vk::PipelineStageFlags = vk::PipelineStageFlags::COMPUTE_SHADER;
const TRANSFER: vk::PipelineStageFlags = vk::PipelineStageFlags::TRANSFER;

#[derive(Clone, Copy)]
struct Bindings {
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
}
struct Runner {
    ctx: Context,
    dir: PathBuf,
    n: u32,
    buffers: Vec<vk::Buffer>,
    staging: vk::Buffer,
    bindings: Bindings,
    addresses: [u32; 8],
    prolong: [u32; 10],
    direction: [u32; 12],
    pipelines: HashMap<String, vk::Pipeline>,
    output: usize,
    scalar: Option<usize>,
    count: u32,
    record_ns: u128,
    compile_ns: u128,
}

fn bytes(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no uninitialized padding and the result borrows words.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}
unsafe fn bind(ctx: &mut Context, buffers: &[vk::Buffer]) -> Result<Bindings> {
    let d = &ctx.device;
    let slots: Vec<_> = (0..buffers.len() as u32)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let layout = d.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&slots),
        None,
    )?;
    ctx.set_layouts.push(layout);
    let sets = [layout];
    let set = d.allocate_descriptor_sets(
        &vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(ctx.descriptors)
            .set_layouts(&sets),
    )?[0];
    for (i, &buffer) in buffers.iter().enumerate() {
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .range(vk::WHOLE_SIZE)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(i as u32)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info);
        d.update_descriptor_sets(&[write], &[]);
    }
    let constants = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(48)];
    let layout = d.create_pipeline_layout(
        &vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&sets)
            .push_constant_ranges(&constants),
        None,
    )?;
    ctx.layouts.push(layout);
    Ok(Bindings { set, layout })
}

impl Runner {
    unsafe fn new(dir: PathBuf, n: u32, pci: &str) -> Result<Self> {
        let mut ctx = Context::open(pci)?;
        if !(2..=8_000_000).contains(&n) || n.div_ceil(128) > ctx.limit {
            return Err("grid outside probe limits".into());
        }
        let size = n as u64 * 8;
        let mut buffers = Vec::new();
        for _ in 0..5 {
            buffers.push(ctx.allocate(size, false)?);
        }
        for _ in 0..2 {
            buffers.push(ctx.allocate(8 * n.div_ceil(256) as u64, false)?);
        }
        // Separate scalar storage for the application probes. Only the
        // qualified parameter offsets below are read by the generated code.
        let mut params = [0.0f64; 16];
        params[1] = 1.0;
        params[2] = 4.0;
        params[12] = 0.125;
        let param_bytes = std::mem::size_of_val(&params) as u64;
        buffers.push(ctx.allocate(param_bytes, false)?);
        let staging = ctx.allocate((size + 8).max(param_bytes), true)?;
        let bindings = bind(&mut ctx, &buffers)?;
        let mut runner = Self {
            ctx,
            dir,
            n,
            buffers,
            staging,
            bindings,
            addresses: [0; 8],
            prolong: [0; 10],
            direction: [0; 12],
            pipelines: HashMap::new(),
            output: 2,
            scalar: None,
            count: 0,
            record_ns: 0,
            compile_ns: 0,
        };
        let ptr = runner.ctx.map(staging)?;
        std::ptr::copy_nonoverlapping(params.as_ptr(), ptr.cast::<f64>(), params.len());
        runner.ctx.unmap(staging);
        runner.copy(staging, runner.buffers[7], param_bytes)?;
        for index in [0, 1, 3] {
            let ptr = runner.ctx.map(staging)?;
            for i in 0..n as usize {
                if index == 3 {
                    let pair = ptr.cast::<u32>().add(i * 2);
                    *pair = ((i * 197 + 23) % n as usize) as u32;
                    *pair.add(1) = ((i * 67 + 11) % n as usize) as u32;
                } else {
                    *ptr.cast::<f64>().add(i) = if index == 0 {
                        1. + (i % 127) as f64 / 1024.
                    } else {
                        0.5 + (i % 31) as f64 / 512.
                    };
                }
            }
            runner.ctx.unmap(staging);
            runner.copy(staging, runner.buffers[index], size)?;
        }
        if runner.ctx.physical_addresses {
            // CubeCL's checked add specialization uses one unused parameter
            // pointer, two dense FP64 bindings and an extent at info[0].
            let info = runner.ctx.allocate(24, false)?;
            let data = [n, 0, 0, n, n, n];
            let ptr = runner.ctx.map(staging)?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u32>(), data.len());
            runner.ctx.unmap(staging);
            runner.copy(staging, info, 24)?;
            let b = &runner.buffers;
            // Replay SPIR-V uses the parameter image, FP64 inputs, index
            // arrays, outputs and metadata in order. Each shader reads n
            // from metadata[0]. The direction parameters are unused.
            for (words, slots) in [
                (&mut runner.addresses[..], &[b[1], b[0], b[2], info][..]),
                (&mut runner.prolong[..], &[b[7], b[1], b[3], b[2], info][..]),
                (
                    &mut runner.direction[..],
                    &[b[7], b[0], b[1], b[7], b[2], info][..],
                ),
            ] {
                for (index, &buffer) in slots.iter().enumerate() {
                    let address = runner.ctx.device.get_buffer_device_address(
                        &vk::BufferDeviceAddressInfo::default().buffer(buffer),
                    );
                    if address == 0 || address % 8 != 0 {
                        return Err("invalid buffer address".into());
                    }
                    words[2 * index] = address as u32;
                    words[2 * index + 1] = (address >> 32) as u32;
                }
            }
        }
        Ok(runner)
    }

    // Verification can supply two contiguous FP64 vectors in place of
    // the exactly representable, throughput-oriented default inputs.
    unsafe fn vectors(&mut self, path: &Path) -> Result<()> {
        let size = self.n as usize * 8;
        let input = std::fs::read(path)?;
        if input.len() != 2 * size {
            return Err("expected two complete FP64 vectors".into());
        }
        for (index, data) in input.chunks_exact(size).enumerate() {
            let ptr = self.ctx.map(self.staging)?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), size);
            self.ctx.unmap(self.staging);
            self.copy(self.staging, self.buffers[index], size as u64)?;
        }
        Ok(())
    }

    unsafe fn copy(&mut self, from: vk::Buffer, to: vk::Buffer, size: u64) -> Result<()> {
        let c = &self.ctx;
        c.begin(c.transfer)?;
        c.barrier(c.transfer, vk::PipelineStageFlags::ALL_COMMANDS, TRANSFER);
        c.device.cmd_copy_buffer(
            c.transfer,
            from,
            to,
            &[vk::BufferCopy::default().size(size)],
        );
        c.barrier(c.transfer, TRANSFER, COMPUTE);
        c.end(c.transfer)?;
        c.submit(c.transfer)?;
        Ok(())
    }

    unsafe fn pipeline(
        &mut self,
        name: &str,
        entry: &str,
        bindings: Bindings,
    ) -> Result<vk::Pipeline> {
        if let Some(&p) = self.pipelines.get(name) {
            return Ok(p);
        }
        let start = Instant::now();
        let entry = CString::new(entry)?;
        let code = ash::util::read_spv(&mut std::fs::File::open(
            self.dir.join(format!("{name}.spv")),
        )?)?;
        let d = &self.ctx.device;
        let module =
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry);
        let entries = [vk::SpecializationMapEntry::default().constant_id(0).size(4)];
        let width = [self.ctx.fold_width];
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(bytes(&width));
        if name.starts_with("serial_") {
            stage = stage.specialization_info(&spec);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .layout(bindings.layout)
            .stage(stage);
        let result = d.create_compute_pipelines(self.ctx.cache, &[info], None);
        d.destroy_shader_module(module, None);
        let pipeline = match result {
            Ok(mut ps) => ps.remove(0),
            Err((partial, e)) => {
                self.ctx.pipelines.extend(partial);
                return Err(e.into());
            }
        };
        self.ctx.pipelines.push(pipeline);
        self.pipelines.insert(name.to_owned(), pipeline);
        self.compile_ns += start.elapsed().as_nanos();
        Ok(pipeline)
    }

    unsafe fn dispatch(&mut self, name: &str, n: u32, stage: u32) -> Result<()> {
        let bindings = self.bindings;
        let entry = match name {
            "generated" => "execute_6bcfe278",
            "generated_direction" => "execute_34e4287c",
            "generated_prolong" => "execute_666475bf",
            _ => "main",
        };
        let generated = entry != "main";
        if generated && !self.ctx.physical_addresses {
            return Err(
                "shader requires Vulkan 1.3 physical storage addresses and Vulkan memory model"
                    .into(),
            );
        }
        let pipeline = self.pipeline(name, entry, bindings)?;
        let c = &self.ctx;
        let groups = if name.starts_with("serial_") {
            n.div_ceil(2048)
        } else if name.starts_with("shuffle_")
            || name.starts_with("shared_")
            || matches!(name, "reduce" | "tree")
        {
            n.div_ceil(256)
        } else {
            n.div_ceil(128)
        };
        if self.count > 0 {
            c.barrier(c.work, COMPUTE, COMPUTE);
        }
        c.device
            .cmd_bind_pipeline(c.work, vk::PipelineBindPoint::COMPUTE, pipeline);
        c.device.cmd_bind_descriptor_sets(
            c.work,
            vk::PipelineBindPoint::COMPUTE,
            bindings.layout,
            0,
            &[bindings.set],
            &[],
        );
        let short = [n, stage];
        let constants = match name {
            "generated_direction" => bytes(&self.direction),
            "generated_prolong" => bytes(&self.prolong),
            "generated" => bytes(&self.addresses),
            _ => bytes(&short),
        };
        c.device.cmd_push_constants(
            c.work,
            bindings.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            constants,
        );
        c.device.cmd_dispatch(c.work, groups, 1, 1);
        self.count += 1;
        Ok(())
    }

    unsafe fn record(&mut self, kind: &str, reps: u32) -> Result<()> {
        if !(1..=1000).contains(&reps) {
            return Err("invalid repeat count".into());
        }
        let begin = Instant::now();
        self.ctx.begin(self.ctx.work)?;
        self.output = 2;
        self.scalar = None;
        self.compile_ns = 0;
        self.count = 0;
        let n = self.n;
        for _ in 0..reps {
            match kind {
                "prolong"
                | "direction"
                | "generated_direction"
                | "generated_prolong"
                | "add"
                | "generated"
                | "axpy"
                | "triad"
                | "stencil"
                | "gather" => self.dispatch(kind, n, 0)?,
                "relax" | "smooth" => {
                    let sweeps = if kind == "smooth" { 5 } else { 1 };
                    for _ in 0..sweeps {
                        self.dispatch("relax", n, 0)?;
                        self.dispatch("relax", n, 1)?;
                    }
                }
                "flux" | "water" => {
                    self.dispatch("flux", n, 0)?;
                    if kind == "water" {
                        self.dispatch("update", n, 0)?
                    } else {
                        self.output = 4;
                    }
                }
                "serial_dot" | "serial_project" | "shared_dot" | "shared_project"
                | "shuffle_dot" | "shuffle_project" | "dot" | "project" | "tree" => {
                    if kind.starts_with("shuffle_") && !self.ctx.shuffle32 {
                        return Err("requires 32-lane relative subgroup shuffle".into());
                    }
                    let fold = match kind {
                        "dot" | "project" | "tree" => {
                            self.dispatch(if kind == "project" { "project" } else { "dot" }, n, 0)?;
                            if kind == "tree" {
                                "tree"
                            } else {
                                "reduce"
                            }
                        }
                        _ => kind,
                    };
                    let mut len = n;
                    let mut stage = 0;
                    while len > 1 {
                        self.dispatch(fold, len, stage)?;
                        self.scalar = Some(if stage == 1 { 6 } else { 5 });
                        len = len.div_ceil(256);
                        stage += 1;
                    }
                }
                _ => return Err("unknown operation".into()),
            }
        }
        self.ctx.end(self.ctx.work)?;
        self.record_ns = begin.elapsed().as_nanos().saturating_sub(self.compile_ns);
        Ok(())
    }

    unsafe fn run(&mut self, path: &Path) -> Result<()> {
        if self.count == 0 {
            return Err("empty command buffer".into());
        }
        let size = self.n as u64 * 8;
        self.copy(self.buffers[0], self.buffers[2], size)?;
        let timing = self.ctx.submit(self.ctx.work)?;
        let c = &self.ctx;
        c.begin(c.transfer)?;
        c.barrier(c.transfer, COMPUTE, TRANSFER);
        c.device.cmd_copy_buffer(
            c.transfer,
            self.buffers[self.output],
            self.staging,
            &[vk::BufferCopy::default().size(size)],
        );
        let mut len = size;
        if let Some(index) = self.scalar {
            c.device.cmd_copy_buffer(
                c.transfer,
                self.buffers[index],
                self.staging,
                &[vk::BufferCopy::default().size(8).dst_offset(size)],
            );
            len += 8;
        }
        c.end(c.transfer)?;
        c.submit(c.transfer)?;
        let ptr = c.map(self.staging)?;
        let written = std::fs::write(path, std::slice::from_raw_parts(ptr, len as usize));
        c.unmap(self.staging);
        written?;
        let gpu = timing
            .gpu
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        println!("{{\"wall_ns\":{},\"submit_ns\":{},\"gpu_ns\":{},\"dispatches\":{},\"submits\":1,\"syncs\":1,\"record_ns\":{},\"pipeline_ns\":{},\"peak_bytes\":{},\"reset_d2d_bytes\":{},\"verify_d2h_bytes\":{}}}",timing.wall,timing.submit,gpu,self.count,self.record_ns,self.compile_ns,c.peak,size,len);
        Ok(())
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if !(5..=6).contains(&args.len()) {
        return Err("usage: vulkan-probe TRUSTED_SHADER_DIR ELEMENTS PCI OUTPUT [XY]".into());
    }
    // SAFETY: the fixed shader suite is built locally. Only known operations
    // and validated extents can select a shader. All handles belong to ctx.
    let mut runner = unsafe { Runner::new(PathBuf::from(&args[1]), args[2].parse()?, &args[3])? };
    if let Some(input) = args.get(5) {
        unsafe { runner.vectors(Path::new(input))? };
    }
    println!("ready");
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["exit"] => break,
            ["run"] => unsafe { runner.run(Path::new(&args[4]))? },
            [kind, reps] => {
                unsafe {
                    runner.record(kind, reps.parse()?)?;
                }
                println!("ready");
            }
            _ => return Err("bad request".into()),
        }
        io::stdout().flush()?;
    }
    Ok(())
}
