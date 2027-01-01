// SPDX-License-Identifier: AGPL-3.0-only
//! One descriptor set and one primary command per reusable decision interval.
mod cache;
pub(super) const COPY_REGIONS: usize = 4096;
use crate::{
    context::{Context, Timing},
    model::{Model, Params},
    Result,
};
use ash::vk::{self, PipelineStageFlags as Stage};
use std::{cell::Cell, collections::HashMap, io::Cursor, time::Instant};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
const CHUNK: usize = 8 << 20;
pub const REPORT: usize = 20;
const COMPUTE: Stage = Stage::COMPUTE_SHADER;

/// Completed bulk staging calls. Wall times include host copies, command
/// recording, queue submission and fence waits. Inline solver reductions
/// are reported separately with each numerical solve.
#[derive(Default, Clone, Copy)]
pub struct TransferStats {
    pub uploaded: usize,
    pub upload_ns: u128,
    pub downloaded: usize,
    pub download_ns: u128,
}

pub struct Engine {
    pub transfers: Cell<TransferStats>,
    pub c: Context,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    buffers: Vec<vk::Buffer>,
    staging: vk::Buffer,
    // The only host-visible allocation. Uploads and fenced reads are
    // sequential. HOST_COHERENT removes the need to re-map between them.
    mapped: *mut u8,
    pipelines: HashMap<&'static str, vk::Pipeline>,
    pub mode: String,
    pub z_width: u32,
    pub buffer_bytes: [usize; 6],
    pub pipeline_s: f64,
    pub batch: usize,
    pub block: u32,
    pub split: bool,
    pub column: bool,
    pub coarse: bool,
    pub directed: bool,
    pub head_pair: bool,
    pub tight_derivatives: bool,
    pub planes: bool,
    pub reencode: bool,
    pub reuse: bool,
    sizes: Vec<u32>,
}
pub struct Commands<'a> {
    e: &'a Engine,
    pub cmd: vk::CommandBuffer,
    count: u32,
    pub indirect: bool,
    labels: Vec<&'static str>,
}
pub struct Replay {
    cmd: vk::CommandBuffer,
    pub count: u32,
    pub labels: Vec<&'static str>,
    pub download: bool,
}

fn bytes<T>(data: &[T]) -> &[u8] {
    // Only used with plain integer and IEEE arrays, never struct padding.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

pub(super) fn field_bytes(values: &[f64]) -> &[u8] {
    bytes(values)
}

unsafe fn bindings(
    c: &mut Context,
    buffers: &[vk::Buffer],
    sizes: &[usize],
) -> Result<(vk::Buffer, vk::PipelineLayout, vk::DescriptorSet)> {
    let staging = c.allocate(CHUNK as u64, true)?;
    let d = &c.device;
    let mut bindings = Vec::new();
    for i in 0..sizes.len() {
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        );
    }
    let set_layout = d.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
        None,
    )?;
    c.set_layouts.push(set_layout);
    let layout = d.create_pipeline_layout(
        &vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&[set_layout])
            .push_constant_ranges(&[vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(128)]),
        None,
    )?;
    c.layouts.push(layout);
    let set = d.allocate_descriptor_sets(
        &vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(c.descriptors)
            .set_layouts(&[set_layout]),
    )?[0];
    for (i, &buffer) in buffers.iter().enumerate() {
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .range(sizes[i] as u64)];
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info)],
            &[],
        );
    }
    Ok((staging, layout, set))
}

unsafe fn make_pipeline(
    c: &mut Context,
    layout: vk::PipelineLayout,
    blob: &[u8],
    constant: Option<u32>,
) -> Result<vk::Pipeline> {
    let d = &c.device;
    let code = ash::util::read_spv(&mut Cursor::new(blob))?;
    let module =
        d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
    let entries = [vk::SpecializationMapEntry::default()
        .constant_id(0)
        .offset(0)
        .size(4)];
    let val = constant.unwrap_or_default().to_ne_bytes();
    let spec = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(&val);
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    if constant.is_some() {
        stage = stage.specialization_info(&spec);
    }
    let result = d.create_compute_pipelines(
        c.cache,
        &[vk::ComputePipelineCreateInfo::default()
            .layout(layout)
            .stage(stage)],
        None,
    );
    d.destroy_shader_module(module, None);
    let pipeline = result.map_err(|(_, err)| err)?[0];
    c.pipelines.push(pipeline);
    Ok(pipeline)
}

impl Engine {
    // Explicit finite volumes share device selection, pipelines, command
    // recording, fencing and reports, without allocating a Krylov basis.
    pub(super) unsafe fn explicit(
        pci: &str,
        prefix: &str,
        fields: usize,
        indices: &[i32],
        threads: usize,
        linear: Option<(usize, usize)>,
        specialization: Option<u32>,
    ) -> Result<Self> {
        let mut c = Context::open(pci)?;
        if !cfg!(target_endian = "little")
            || threads.div_ceil(256) > c.limit as usize
            || fields > i32::MAX as usize
            || indices.len() > i32::MAX as usize
        {
            return Err("explicit problem exceeds device limits".into());
        }
        let (rows, restart) = linear.unwrap_or((1, 1));
        if !(1..=64).contains(&restart) || rows * restart > i32::MAX as usize {
            return Err("invalid finite-volume basis".into());
        }
        let mode = if c.shuffle32 { "lanes" } else { "shared" };
        let column = c.group_size >= 1024 && c.shuffle32 && rows <= 4096;
        let basis = 8 * rows * restart;
        let gravity = prefix == "sw_" && specialization.unwrap_or(0) & 256 != 0;
        let state = if linear.is_some() {
            4608
        } else if prefix == "lf_"
            || gravity
            || (prefix == "sw_" && specialization.unwrap_or(0) & 1024 != 0)
        {
            96
        } else {
            REPORT
        };
        let sizes = [8 * fields, 4 * indices.len(), basis, basis, 8 * state, 4096];
        let mut buffers = Vec::new();
        for size in sizes {
            buffers.push(c.allocate(size as u64, false)?);
        }
        let start = Instant::now();
        let (staging, layout, set) = bindings(&mut c, &buffers, &sizes)?;
        let mut pipelines = HashMap::new();
        for &(name, reduction, width, variant, blob) in SHADERS {
            if specialization.unwrap_or(0) & 512 == 0
                && (name.starts_with("sw_gr_local_")
                    || name.starts_with("sw_ad_lo_")
                    || matches!(
                        name,
                        "sw_gr_mark" | "sw_gr_pack" | "sw_gr_enable" | "sw_gr_next"
                    ))
            {
                continue;
            }
            if name.starts_with("lf_ad_") && specialization.unwrap_or(0) & 4 == 0 {
                continue;
            }
            if name.starts_with("lf_sc_") && specialization.unwrap_or(0) & 2 == 0 {
                continue;
            }
            if (name.starts_with("lf_gr_") || name.starts_with("lf_ad_gr_"))
                && specialization.unwrap_or(0) & 1 == 0
            {
                continue;
            }
            if name.starts_with("sw_pump_") && specialization.unwrap_or(0) & 131072 == 0 {
                continue;
            }
            if (name.starts_with("sw_link_") || name.starts_with("sw_ad_link_"))
                && specialization.unwrap_or(0) & 65536 == 0
            {
                continue;
            }
            if name.starts_with("sw_ad_gr_") && !gravity {
                continue;
            }
            if name.starts_with("sw_ad_") && specialization.unwrap_or(0) & 1024 == 0 {
                continue;
            }
            if name.starts_with("sw_gr_") && !gravity {
                continue;
            }
            let krylov = linear.is_some()
                && (name.starts_with("fv_")
                    || matches!(
                        name,
                        "combine" | "project" | "rotate" | "backsolve" | "correction"
                    )
                    || (name == "column" && column))
                && (reduction.is_empty() || reduction == mode)
                && variant == 0
                && width != 32;
            let limited = prefix == "tvd_"
                && (name.starts_with("ht_")
                    || (name.starts_with("tvd_") && (reduction.is_empty() || reduction == mode)));
            if (prefix != "tvd_" && name.starts_with(prefix)) || limited || krylov {
                pipelines.insert(name, make_pipeline(&mut c, layout, blob, specialization)?);
            }
        }
        if pipelines.is_empty() {
            return Err("missing explicit shaders".into());
        }
        let e = Self {
            mapped: c.map(staging)?,
            transfers: Cell::default(),
            c,
            set,
            layout,
            buffers,
            staging,
            pipelines,
            buffer_bytes: sizes,
            pipeline_s: start.elapsed().as_secs_f64(),
            mode: "explicit".into(),
            z_width: 64,
            block: 256,
            head_pair: false,
            tight_derivatives: false,
            directed: false,
            planes: false,
            batch: restart.min(4),
            column,
            split: false,
            coarse: false,
            reencode: false,
            reuse: false,
            sizes: vec![1, 1, 1, rows.div_ceil(256) as u32, 1, 1],
        };
        e.upload(1, bytes(indices))?;
        Ok(e)
    }

    pub unsafe fn new(model: &Model, mode: &str, pci: &str) -> Result<Self> {
        if !cfg!(target_endian = "little") {
            return Err("little endian host required".into());
        }
        let mut c = Context::open(pci)?;
        let block = std::env::var("DW_VK_BLOCK")
            .unwrap_or_else(|_| "256".into())
            .parse::<u32>()?;
        if !matches!(block, 32 | 64 | 128 | 256) || (block != 256 && mode != "lanes") {
            return Err("select lanes for projection blocks of 32, 64 or 128".into());
        }
        let projection = (model.rows as u32).div_ceil(256) * (256 / block);
        if projection > c.limit {
            return Err("projection block count exceeds device limit".into());
        }
        let mut groups = vec![1, projection];
        for p in &model.levels {
            for count in [p[0], p[1], p[0] - p[1], p[28], p[30] - p[28]] {
                let width = (count as u32).div_ceil(256);
                if width != 0 && !groups.contains(&width) {
                    groups.push(width);
                }
            }
        }
        if let Some(schedule) = &model.schedule {
            let count = schedule.reaches.div_ceil(256) as u32;
            if count != 0 && !groups.contains(&count) {
                groups.push(count);
            }
        }
        let mut table = Vec::new();
        for width in groups {
            table.extend([width, 1, 1]);
        }

        let mode = match mode {
            "auto" if c.shuffle32 => "lanes",
            "auto" | "shared" => "shared",
            "shuffle" | "lanes" if c.shuffle32 => mode,
            "tree" => "tree",
            _ => return Err("unsupported reduction mode".into()),
        };
        if model.rows.div_ceil(256) > c.limit as usize {
            return Err("dispatch exceeds limit".into());
        }
        let z_width = std::env::var("DW_VK_Z_BITS")
            .unwrap_or_else(|_| "64".into())
            .parse::<u32>()?;
        if !matches!(z_width, 32 | 64) {
            return Err("select 32 or 64 bits for preconditioned storage".into());
        }
        // Trial commands see the same buffer as FP64. They run after
        // correction, when no Z column is live, even for restart one.
        let head_pair = std::env::var("DW_VK_HEAD_PAIR").as_deref() == Ok("1");
        if head_pair
            && !model.directed()
            && (model.sensitivity.is_some()
                || !matches!(model.schedule.as_ref(), Some(s)
                    if s.reaches > 0 && s.lakes == 0 && s.soils == 0))
        {
            return Err(
                "compensated heads require a steady directed plane or forward stream schedule"
                    .into(),
            );
        }
        let soils = model.schedule.as_ref().is_some_and(|s| s.soils > 0);
        let backup = if head_pair { 16 } else { 8 };
        let z_bytes = (model.z_size * (z_width as usize / 8)).max(backup * model.rows);
        let sizes = [
            8 * model.doubles,
            4 * model.indices.len(),
            8 * model.rows * model.restart,
            z_bytes,
            8 * 4608,
            4096,
        ];
        if model.directed() && z_width != 64 {
            return Err("directed planes require FP64 basis storage".into());
        }
        let mut buffers = Vec::new();
        let n = model.rows as u64;
        for (slot, &size) in sizes.iter().enumerate() {
            // V doubles as component labels, Z backs up heads during
            // trials. Coarse corrections follow the last virtual Z row.
            let bytes = size as u64;
            let buffer = match slot {
                2 => c.basis_buffer(
                    bytes,
                    8 * n,
                    model.restart,
                    if soils { 16 * n } else { 8 * n },
                )?,
                3 => c.basis_buffer(
                    bytes,
                    n * u64::from(z_width / 8),
                    model.restart,
                    n * backup as u64,
                )?,
                _ => c.allocate(bytes, false)?,
            };
            buffers.push(buffer);
        }
        let start = Instant::now();
        let (staging, layout, set) = bindings(&mut c, &buffers, &sizes)?;
        let lines = model.levels[0][27] != 0;
        let planes = model.planes && std::env::var("DW_VK_PLANES").as_deref() != Ok("0");
        let column = c.group_size >= 1024 && mode == "lanes" && block == 256 && model.rows <= 4096;
        let default_batch = if column && model.restart <= 8 {
            model.restart
        } else {
            model.restart.min(4)
        };
        let batch = std::env::var("DW_VK_BATCH")
            .unwrap_or_else(|_| default_batch.to_string())
            .parse::<usize>()?;
        if !(1..=model.restart).contains(&batch) {
            return Err("invalid column batch".into());
        }
        c.ensure_columns(batch)?;
        let mut pipelines = HashMap::new();
        let convertible = model.schedule.as_ref().is_some_and(|s| s.convertible);
        let directed = model.directed();
        let lakes = model.schedule.as_ref().is_some_and(|s| s.lakes > 0);
        let streams = model.schedule.as_ref().is_some_and(|s| s.reaches > 0);
        let wave = model.schedule.as_ref().is_some_and(|s| s.wave);
        let tables = matches!(&model.schedule,Some(s) if s.sections!=0);
        let mut selected = Vec::new();
        for &(name, reduction, width, variant, blob) in SHADERS {
            if name.starts_with("ht_")
                || name.starts_with("tvd_")
                || name.starts_with("tr_")
                || name.starts_with("sw_")
                || name.starts_with("fv_")
            {
                continue;
            }
            let select = match name {
                "budget" | "budget_sum"
                    if directed || !model.schedule.as_ref().is_some_and(|s| s.needs_budget()) =>
                {
                    continue
                }
                "column" if !column => continue,
                "channel_source" | "channel_memory" if !wave || model.sensitivity.is_none() => {
                    continue
                }
                "channel_action" | "channel_bind" if !streams || model.sensitivity.is_none() => {
                    continue
                }
                "mixed_route" | "mixed_wave_route"
                    if !model.schedule.as_ref().is_some_and(|s| {
                        s.lake_channels > 0 && s.mixed_storage == (name == "mixed_wave_route")
                    }) =>
                {
                    continue
                }
                "uzf_sources" if !model.schedule.as_ref().is_some_and(|s| s.providers > 0) => {
                    continue
                }
                "uzf_export" if !model.schedule.as_ref().is_some_and(|s| s.pack_terminal()) => {
                    continue
                }
                "uzf_balance" | "uzf_action" | "uzf_trial" if !soils => continue,
                "lake_balance" | "lake_action" if !lakes => continue,
                "jacobian" | "verify"
                    if streams && (lakes || soils || model.sensitivity.is_some()) =>
                {
                    3
                }
                "route" | "slope" if soils || lakes || !streams || wave || tables => continue,
                "section_route" | "section_slope" if !tables || wave => continue,
                "section_wave_route" | "section_wave_slope" if !tables || !wave => continue,
                "wave_route" | "wave_slope" if !wave || tables => continue,
                "physical" | "stage" | "trial" | "budget" if head_pair && streams => 5,
                "physical" | "stage" | "metrics" if streams => 3,
                "physical" | "trial" if head_pair => 4,
                "roots" | "join" | "labels" | "grounded" | "local_plane" | "confirm_plane"
                | "install_plane" | "diagonal_plane" | "interpolate" | "assemble_plane"
                | "scaled_rhs" | "scaled_norm" | "local_sweeps" | "local_interpolate"
                    if !directed =>
                {
                    continue
                }
                "stage" | "physical" | "jacobian" | "verify" | "metrics" | "trial" | "prolong"
                | "correction" | "relax" | "residual" | "restrict_grid" | "gather"
                    if directed =>
                {
                    2
                }
                "differentiate" if !convertible || model.sensitivity.is_none() => continue,
                "differentiate" | "stage" | "physical" | "budget" | "jacobian" | "verify"
                | "seed" | "gradient"
                    if convertible =>
                {
                    1
                }
                _ => 0,
            };
            if variant != select {
                continue;
            }
            if (model.sensitivity.is_none()
                && matches!(name, "seed" | "seed_norm" | "gradient" | "check_gradient"))
                || (!reduction.is_empty() && reduction != mode)
                || (!lines && name.ends_with("_lines"))
                || (matches!(name, "solve_triplet" | "short_triplets") && !planes)
                || (name == "solve_lines" && planes)
                || (width != 0 && width != z_width)
            {
                continue;
            }
            selected.push((
                name,
                blob,
                (name == "project" && mode == "lanes").then_some(block),
            ));
        }
        let path = cache::path(&c, &selected);
        if let Some(file) = path.as_deref() {
            c.cache_read = cache::restore(&mut c, file).unwrap_or(0);
        }
        for (name, blob, constant) in selected {
            let pipeline = make_pipeline(&mut c, layout, blob, constant)?;
            pipelines.insert(name, pipeline);
        }
        if c.cache_read == 0 {
            if let Some(file) = path.as_deref() {
                c.cache_written = cache::save(&c, file).unwrap_or(0);
            }
        }
        let pipeline_s = start.elapsed().as_secs_f64();
        let e = Self {
            mapped: c.map(staging)?,
            transfers: Cell::default(),
            c,
            set,
            layout,
            buffers,
            staging,
            pipelines,
            planes,
            mode: mode.into(),
            z_width,
            directed,
            head_pair,
            tight_derivatives: model.sensitivity.is_some()
                && std::env::var("DW_VK_TIGHT_DERIVATIVES").as_deref() == Ok("1"),
            buffer_bytes: sizes,
            pipeline_s,
            batch,
            block,
            column,
            split: !lines && std::env::var("DW_VK_SPLIT").as_deref() != Ok("0"),
            coarse: (!lines || planes) && std::env::var("DW_VK_COARSE").as_deref() != Ok("0"),
            reencode: std::env::var("DW_VK_REENCODE").as_deref() == Ok("1"),
            reuse: model.schedule.is_none() && std::env::var("DW_VK_REUSE").as_deref() == Ok("1"),
            sizes: table,
        };
        e.upload(1, bytes(&model.indices))?;
        e.install(model)?;
        Ok(e)
    }

    pub(super) unsafe fn install(&self, model: &Model) -> Result<()> {
        self.upload(0, bytes(&model.input))?;
        if let Some(data) = &model.sensitivity {
            self.upload_at(0, data.base * 8, bytes(&data.input))?;
        }
        if let Some(schedule) = &model.schedule {
            self.upload_at(0, schedule.upload * 8, bytes(&schedule.forcing))?;
        }
        Ok(())
    }

    pub(super) unsafe fn write_fields(&self, offset: usize, values: &[f64]) -> Result<()> {
        if offset
            .checked_add(values.len())
            .ok_or("invalid field range")?
            > self.buffer_bytes[0] / 8
        {
            return Err("field upload exceeds buffer".into());
        }
        self.upload_at(0, 8 * offset, bytes(values))
    }

    /// Copy an accepted packed wave export into the next immutable seed.
    /// Both offsets and the count are in FP64 values in the main buffer.
    pub(super) unsafe fn copy_seed(&self, from: usize, to: usize, len: usize) -> Result<()> {
        let bound = self.buffer_bytes[0] / 8;
        if len == 0 || from > bound || len > bound - from || to > from || len > from - to {
            return Err("invalid device wave copy".into());
        }
        let region = vk::BufferCopy::default()
            .src_offset((from * 8) as u64)
            .dst_offset((to * 8) as u64)
            .size((len * 8) as u64);
        let c = &self.c;
        c.begin(c.transfer)?;
        c.barrier(c.transfer, COMPUTE | Stage::TRANSFER, Stage::TRANSFER);
        c.device
            .cmd_copy_buffer(c.transfer, self.buffers[0], self.buffers[0], &[region]);
        c.barrier(c.transfer, Stage::TRANSFER, COMPUTE | Stage::TRANSFER);
        c.end(c.transfer)?;
        c.submit(c.transfer)?;
        Ok(())
    }

    unsafe fn upload(&self, slot: usize, data: &[u8]) -> Result<()> {
        self.upload_at(slot, 0, data)
    }

    unsafe fn upload_at(&self, slot: usize, offset: usize, data: &[u8]) -> Result<()> {
        let start = Instant::now();
        let c = &self.c;
        for (i, chunk) in data.chunks(CHUNK).enumerate() {
            let ptr = self.mapped;
            std::ptr::copy_nonoverlapping(chunk.as_ptr(), ptr, chunk.len());
            c.begin(c.transfer)?;
            c.device.cmd_copy_buffer(
                c.transfer,
                self.staging,
                self.buffers[slot],
                &[vk::BufferCopy::default()
                    .dst_offset((offset + i * CHUNK) as u64)
                    .size(chunk.len() as u64)],
            );
            c.barrier(c.transfer, Stage::TRANSFER, COMPUTE | Stage::TRANSFER);
            c.end(c.transfer)?;
            c.submit(c.transfer)?;
        }
        let mut stats = self.transfers.get();
        stats.uploaded += data.len();
        stats.upload_ns += start.elapsed().as_nanos();
        self.transfers.set(stats);
        Ok(())
    }
    pub unsafe fn read(&self, offset: usize, count: usize) -> Result<Vec<f64>> {
        self.read_plane(0, offset, count)
    }
    // Only fully committed FP64 ranges may be read. The first Arnoldi
    // probe also reads V, Z and the device-resident dot before projection.
    pub(super) unsafe fn read_plane(
        &self,
        slot: usize,
        offset: usize,
        count: usize,
    ) -> Result<Vec<f64>> {
        if offset.checked_add(count).ok_or("invalid read size")? > self.buffer_bytes[slot] / 8 {
            return Err("read exceeds buffer length".into());
        }
        let start = Instant::now();
        let mut output = vec![0.; count];
        for (i, chunk) in output.chunks_mut(CHUNK / 8).enumerate() {
            let region = vk::BufferCopy::default()
                .src_offset((offset * 8 + i * CHUNK) as u64)
                .size(std::mem::size_of_val(chunk) as u64);
            self.read_regions(slot, &[region], chunk)?;
        }
        self.track_download(start, count);
        Ok(output)
    }

    /// Copy only the requested FP64 samples to consecutive host values.
    /// Duplicate source positions are legal. Output ranges never overlap.
    pub(super) fn gather(&self, offsets: &[usize]) -> Result<Vec<f64>> {
        for &offset in offsets {
            if offset >= self.buffer_bytes[0] / 8 {
                return Err("sample exceeds field range".into());
            }
        }
        let start = Instant::now();
        let mut output = vec![0.; offsets.len()];
        // Cap the command description for very large observation lists.
        const LIMIT: usize = 4096;
        let mut regions: Vec<vk::BufferCopy> = Vec::with_capacity(offsets.len().min(LIMIT));
        for (indices, chunk) in offsets.chunks(LIMIT).zip(output.chunks_mut(LIMIT)) {
            regions.clear();
            for (i, &index) in indices.iter().enumerate() {
                let src = (index * 8) as u64;
                if let Some(last) = regions.last_mut() {
                    if last.src_offset + last.size == src {
                        last.size += 8;
                        continue;
                    }
                }
                regions.push(
                    vk::BufferCopy::default()
                        .src_offset(src)
                        .dst_offset((8 * i) as u64)
                        .size(8),
                );
            }
            // SAFETY: checked input offsets and consecutive outputs within staging.
            unsafe {
                self.read_regions(0, &regions, chunk)?;
            }
        }
        self.track_download(start, offsets.len());
        Ok(output)
    }

    /// Copy a ragged history with one transfer submission per staging
    /// window. The rectangular trial planes never leave the GPU.
    pub(super) fn read_prefixes(
        &self,
        start: usize,
        stride: usize,
        lengths: &[usize],
    ) -> Result<Vec<f64>> {
        let end = stride
            .checked_mul(lengths.len())
            .and_then(|n| start.checked_add(n));
        if end.ok_or("invalid history extent")? > self.buffer_bytes[0] / 8
            || lengths.iter().any(|&n| n == 0 || n > stride)
        {
            return Err("invalid history range".into());
        }
        let clock = Instant::now();
        let mut output = vec![0.; lengths.iter().sum()];
        let mut regions = Vec::with_capacity(COPY_REGIONS);
        let mut cursor = 0;
        let mut fill = 0;
        for (i, &count) in lengths.iter().enumerate() {
            let mut offset = start + i * stride;
            let mut left = count;
            while left > 0 {
                let width = left.min(CHUNK / 8 - fill);
                regions.push(
                    vk::BufferCopy::default()
                        .src_offset((offset * 8) as u64)
                        .dst_offset((fill * 8) as u64)
                        .size((width * 8) as u64),
                );
                offset += width;
                fill += width;
                left -= width;
                if fill == CHUNK / 8
                    || regions.len() == COPY_REGIONS
                    || (i + 1 == lengths.len() && left == 0)
                {
                    // SAFETY: all source intervals lie in buffer 0 and
                    // destination intervals tile a bounded staging window.
                    unsafe {
                        self.read_regions(0, &regions, &mut output[cursor..cursor + fill])?;
                    }
                    cursor += fill;
                    fill = 0;
                    regions.clear();
                }
            }
        }
        self.track_download(clock, output.len());
        Ok(output)
    }

    unsafe fn read_regions(
        &self,
        slot: usize,
        regions: &[vk::BufferCopy],
        output: &mut [f64],
    ) -> Result<()> {
        let c = &self.c;
        c.begin(c.transfer)?;
        c.barrier(c.transfer, COMPUTE | Stage::TRANSFER, Stage::TRANSFER);
        c.device
            .cmd_copy_buffer(c.transfer, self.buffers[slot], self.staging, regions);
        c.barrier(c.transfer, Stage::TRANSFER, Stage::HOST);
        c.end(c.transfer)?;
        c.submit(c.transfer)?;
        std::ptr::copy_nonoverlapping(
            self.mapped,
            output.as_mut_ptr().cast(),
            std::mem::size_of_val(output),
        );
        Ok(())
    }

    fn track_download(&self, start: Instant, count: usize) {
        let mut stats = self.transfers.get();
        stats.downloaded += count * 8;
        stats.download_ns += start.elapsed().as_nanos();
        self.transfers.set(stats);
    }
    pub unsafe fn record(&self) -> Result<Commands<'_>> {
        self.record_into(self.c.command()?)
    }
    pub unsafe fn rerecord(&self, replay: &Replay) -> Result<Commands<'_>> {
        // Every previous submission has been fenced. Reuse its VkCommandBuffer
        // allocation while measuring the cost of encoding its dispatches.
        self.record_into(replay.cmd)
    }
    unsafe fn record_into(&self, cmd: vk::CommandBuffer) -> Result<Commands<'_>> {
        let c = &self.c;
        c.begin(cmd)?;
        c.device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.layout,
            0,
            &[self.set],
            &[],
        );
        Ok(Commands {
            e: self,
            cmd,
            count: 0,
            indirect: false,
            labels: Vec::new(),
        })
    }
    pub unsafe fn run(&self, replay: &Replay, out: &mut [f64; REPORT]) -> Result<Timing> {
        let t = self.c.submit(replay.cmd)?;
        if replay.download {
            let ptr = self.mapped;
            std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr().cast(), REPORT * 8);
            if out[0] != 0.0 {
                return Err(format!("solver guard {out:?}").into());
            }
        }
        Ok(t)
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        // No outstanding host access. Context owns and frees the
        // allocation after waiting for the device.
        unsafe {
            self.c.unmap(self.staging);
        }
    }
}
impl Commands<'_> {
    pub fn directed(&self) -> bool {
        self.e.directed
    }
    pub fn column(&self) -> bool {
        self.e.column
    }
    pub fn split(&self, n: i32) -> bool {
        self.e.split && n >= 16384
    }
    pub fn line_shader(&self) -> &'static str {
        if self.e.planes {
            "solve_triplet"
        } else {
            "solve_lines"
        }
    }
    pub fn short_lines(&self, p: &Params) -> bool {
        self.e.planes && self.coarse() && p[30] <= 256
    }
    pub fn coarse(&self) -> bool {
        self.e.coarse
    }
    pub unsafe fn restore(&self, p: Params) {
        let c = &self.e.c;
        c.barrier(self.cmd, COMPUTE | Stage::TRANSFER, Stage::TRANSFER);
        for &b in &self.e.buffers[4..] {
            c.device.cmd_fill_buffer(self.cmd, b, 0, vk::WHOLE_SIZE, 0);
        }
        c.device.cmd_copy_buffer(
            self.cmd,
            self.e.buffers[0],
            self.e.buffers[0],
            &[vk::BufferCopy::default()
                .dst_offset(8 * p[18] as u64)
                .size(8 * p[20] as u64)],
        );
        c.barrier(self.cmd, Stage::TRANSFER, COMPUTE);
    }
    pub unsafe fn save_heads(&self, p: Params, dst: usize) {
        let c = &self.e.c;
        c.barrier(self.cmd, COMPUTE | Stage::TRANSFER, Stage::TRANSFER);
        c.device.cmd_copy_buffer(
            self.cmd,
            self.e.buffers[0],
            self.e.buffers[0],
            &[vk::BufferCopy::default()
                .src_offset(8 * p[18] as u64)
                .dst_offset(8 * dst as u64)
                .size(8 * p[0] as u64)],
        );
        c.barrier(self.cmd, Stage::TRANSFER, COMPUTE | Stage::TRANSFER);
    }

    pub unsafe fn begin_batch(&self) {
        let c = &self.e.c;
        c.barrier(
            self.cmd,
            Stage::DRAW_INDIRECT | COMPUTE | Stage::TRANSFER,
            Stage::TRANSFER,
        );
        c.device
            .cmd_update_buffer(self.cmd, self.e.buffers[5], 16, bytes(&self.e.sizes));
        c.barrier(self.cmd, Stage::TRANSFER, Stage::DRAW_INDIRECT | COMPUTE);
    }
    pub unsafe fn launch(&mut self, name: &'static str, mut p: Params, threads: i32) {
        if threads <= 0 {
            return;
        }
        let c = &self.e.c;
        let groups = if matches!(name, "rotate" | "backsolve" | "column") {
            1
        } else {
            (threads as u32).div_ceil(256)
                * if name == "project" {
                    256 / self.e.block
                } else {
                    1
                }
        };
        c.device.cmd_bind_pipeline(
            self.cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.e.pipelines[name],
        );
        let gate = name == "rotate" && self.e.batch > 1;
        // Tiled surface plans reuse the control buffer for two indirect
        // dispatch triples. Never overwrite counts still being consumed.
        let tiled = p[15] != 0 && name.starts_with("sw_");
        let gravity_dispatch = matches!(
            name,
            "sw_gr_select"
                | "sw_gr_enable"
                | "sw_gr_choose"
                | "sw_gr_limit"
                | "sw_gr_save"
                | "sw_ad_gr_stage"
        );
        let leaf = p[31] == 1 && name.starts_with("lf_");
        let leaf_dispatch = (leaf && matches!(name, "lf_begin" | "lf_queue"))
            || matches!(
                name,
                "lf_gr_init" | "lf_gr_next" | "lf_sc_enter" | "lf_sc_clock"
            );
        if (tiled && name == "sw_begin") || gravity_dispatch || leaf_dispatch {
            c.barrier(self.cmd, Stage::DRAW_INDIRECT, COMPUTE);
        }
        if gate {
            p[31] = self.e.sizes.len() as i32;
            // No previous indirect read may race with the rotation disabling a batch.
            c.barrier(self.cmd, Stage::DRAW_INDIRECT, COMPUTE);
        }
        c.device.cmd_push_constants(
            self.cmd,
            self.e.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytes(&p),
        );
        let cycle_slot = if p[15] == 2 && name.starts_with("lf_") {
            match name {
                "lf_sc_cap" | "lf_predict" | "lf_donor" => Some(40),
                "lf_sc_wave" => Some(44),
                "lf_source" => Some(48),
                "lf_face" | "lf_accept" => Some(52),
                "lf_sc_clear" => Some(56),
                "lf_sc_save" => Some(60),
                "lf_sc_integral" => Some(64),
                "lf_update" | "lf_commit" => Some(68),
                _ => None,
            }
        } else {
            None
        };
        if let Some(slot) = cycle_slot {
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], slot * 4);
        } else if leaf
            && !matches!(
                name,
                "lf_begin" | "lf_queue" | "lf_decide" | "lf_auto_report"
            )
        {
            let offset = match name {
                "lf_face" | "lf_accept" => 8,
                "lf_seed" | "lf_ring" | "lf_pack" => 12,
                "lf_edges" => 16,
                _ => 4,
            };
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], offset * 4);
        } else if matches!(
            name,
            "lf_gr_restrict"
                | "lf_gr_smooth"
                | "lf_gr_prolong"
                | "lf_gr_post"
                | "lf_gr_dot"
                | "lf_gr_direction"
                | "lf_gr_action"
                | "lf_gr_update"
        ) {
            c.device.cmd_dispatch_indirect(
                self.cmd,
                self.e.buffers[5],
                (24 + 4 * p[13] as u64) * 4,
            );
        } else if name.starts_with("sw_gr_local_") || name.starts_with("sw_ad_lo_") {
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], 140 * 4);
        } else if matches!(name, "sw_gr_mark" | "sw_gr_pack") {
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], 148 * 4);
        } else if matches!(name, "sw_gr_matrix" | "sw_gr_mid") {
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], 152 * 4);
        } else if name == "sw_gr_sweep" {
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], 64 + 12 * p[28] as u64);
        } else if tiled
            && matches!(
                name,
                "sw_predict"
                    | "sw_flux"
                    | "sw_donor"
                    | "sw_commit"
                    | "sw_gr_correct"
                    | "sw_gr_screen"
            )
        {
            let offset = if matches!(name, "sw_flux" | "sw_gr_correct") {
                28
            } else {
                16
            };
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], offset);
        } else if self.indirect {
            let i = self
                .e
                .sizes
                .chunks(3)
                .position(|row| row[0] == groups)
                .unwrap();
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], 16 + 12 * i as u64);
        } else {
            c.device.cmd_dispatch(self.cmd, groups, 1, 1);
        }
        c.barrier(
            self.cmd,
            COMPUTE,
            if gate || (tiled && name == "sw_queue") || gravity_dispatch || leaf_dispatch {
                COMPUTE | Stage::DRAW_INDIRECT
            } else {
                COMPUTE
            },
        );
        if c.profile {
            assert!(self.count < 16384);
            let query = 2 + self.count;
            c.device.cmd_reset_query_pool(self.cmd, c.queries, query, 1);
            c.device
                .cmd_write_timestamp(self.cmd, Stage::COMPUTE_SHADER, c.queries, query);
            self.labels.push(name);
        }
        self.count += 1;
    }
    pub unsafe fn finish(self, download: bool) -> Result<Replay> {
        self.finish_report(download, 4, 0)
    }

    /// Return the wave mask with the usual submission, leaving the
    /// endpoint's accepted physical report available for other requests.
    pub unsafe fn finish_export(self, slot: usize) -> Result<Replay> {
        self.finish_report(true, 0, slot)
    }

    unsafe fn finish_report(self, download: bool, buffer: usize, slot: usize) -> Result<Replay> {
        let c = &self.e.c;
        if download {
            c.barrier(self.cmd, COMPUTE, Stage::TRANSFER);
            c.device.cmd_copy_buffer(
                self.cmd,
                self.e.buffers[buffer],
                self.e.staging,
                &[vk::BufferCopy::default()
                    .src_offset((8 * slot) as u64)
                    .size((8 * REPORT) as u64)],
            );
            c.barrier(self.cmd, Stage::TRANSFER, Stage::HOST | COMPUTE);
        }
        c.end(self.cmd)?;
        Ok(Replay {
            cmd: self.cmd,
            count: self.count,
            labels: self.labels,
            download,
        })
    }
}

// All slots in a pool use the same packed length. A context owns and
// recycles the allocations until the plan is dropped. Only fenced copies
// touch these buffers, never a mapped host pointer.
#[derive(Default)]
pub(crate) struct Checkpoints {
    buffers: Vec<(vk::Buffer, bool)>,
    size: u64,
}

impl Checkpoints {
    pub fn save(&mut self, engine: &mut Engine, regions: &[(usize, usize)]) -> Result<usize> {
        let size = self.validate(engine, regions)?;
        let mut available = None;
        for (i, (_, used)) in self.buffers.iter().enumerate() {
            if !used {
                available = Some(i);
                break;
            }
        }
        let slot = match available {
            Some(slot) => slot,
            None => {
                // SAFETY: size is bounded by validated device field ranges.
                let buffer = unsafe { engine.c.allocate(size, false)? };
                self.size = size;
                self.buffers.push((buffer, false));
                self.buffers.len() - 1
            }
        };
        self.copy(engine, slot, regions, false)?;
        self.buffers[slot].1 = true;
        Ok(slot)
    }

    pub fn release(&mut self, slot: usize) -> Result<()> {
        self.require(slot)?;
        self.buffers[slot].1 = false;
        Ok(())
    }

    pub fn require(&self, slot: usize) -> Result<()> {
        if !matches!(self.buffers.get(slot), Some((_, true))) {
            return Err("invalid device checkpoint".into());
        }
        Ok(())
    }

    pub fn restore(&self, engine: &Engine, slot: usize, regions: &[(usize, usize)]) -> Result<()> {
        self.require(slot)?;
        self.validate(engine, regions)?;
        self.copy(engine, slot, regions, true)
    }

    fn validate(&self, engine: &Engine, regions: &[(usize, usize)]) -> Result<u64> {
        let mut total = 0usize;
        for &(field, n) in regions {
            if field > engine.buffer_bytes[0] / 8 || n > engine.buffer_bytes[0] / 8 - field {
                return Err("checkpoint exceeds field range".into());
            }
            total = total.checked_add(n).ok_or("checkpoint size overflow")?;
        }
        let size = total.checked_mul(8).ok_or("checkpoint size overflow")? as u64;
        if size == 0 || (self.size != 0 && self.size != size) {
            return Err("invalid device checkpoint size".into());
        }
        Ok(size)
    }

    fn copy(
        &self,
        engine: &Engine,
        slot: usize,
        regions: &[(usize, usize)],
        restore: bool,
    ) -> Result<()> {
        let c = &engine.c;
        let backup = self.buffers[slot].0;
        let mut copies = Vec::with_capacity(regions.len());
        let mut cursor = 0;
        for &(field, n) in regions {
            if n == 0 {
                continue;
            }
            let (src, dst) = if restore {
                (cursor, field)
            } else {
                (field, cursor)
            };
            copies.push(
                vk::BufferCopy::default()
                    .src_offset((8 * src) as u64)
                    .dst_offset((8 * dst) as u64)
                    .size((8 * n) as u64),
            );
            cursor += n;
        }
        let (src, dst) = if restore {
            (backup, engine.buffers[0])
        } else {
            (engine.buffers[0], backup)
        };
        // SAFETY: the owner supplies disjoint planes of the same plan.
        // The ranges and packed length were checked before recording.
        unsafe {
            c.begin(c.transfer)?;
            c.barrier(c.transfer, COMPUTE | Stage::TRANSFER, Stage::TRANSFER);
            c.device.cmd_copy_buffer(c.transfer, src, dst, &copies);
            c.barrier(c.transfer, Stage::TRANSFER, COMPUTE | Stage::TRANSFER);
            c.end(c.transfer)?;
            c.submit(c.transfer)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(values: &[f64]) -> f64 {
        let mut partial = [0.; 256];
        partial[..values.len()].copy_from_slice(values);
        let mut sum = 0.;
        for subgroup in partial.as_chunks_mut::<32>().0 {
            for distance in [16, 8, 4, 2, 1] {
                for i in 0..distance {
                    subgroup[i] += subgroup[i + distance];
                }
            }
            sum += subgroup[0];
        }
        sum
    }

    fn ordered(values: &[f64]) -> f64 {
        let mut partial = [0.; 256];
        for (i, block) in values.chunks(256).enumerate() {
            partial[i % 256] += tile(block);
        }
        tile(&partial)
    }

    #[test]
    #[ignore = "requires a Vulkan device with shaderFloat64"]
    fn ordered_projection_and_norm() -> Result<()> {
        // More than 256 partials plus a tail of 19. Include cancellation
        // large enough to distinguish a different reduction tree.
        let n: usize = 256 * 258 + 19;
        let mut p = [0; 32];
        p[0] = n as i32;
        p[25] = n as i32;
        p[30] = 1;
        let w: Vec<_> = (0..n).map(|i| (i % 49) as f64 - 21.1).collect();
        let mut v: Vec<_> = (0..n).map(|i| (i % 31) as f64 * 0.3).collect();
        v.extend((0..n).map(|i| match i % 17 {
            0 => -1e12,
            1 => 1e12,
            _ => (i % 5) as f64 / 3.,
        }));
        let model = Model {
            face_owners: Vec::new(),
            levels: vec![p],
            planes: false,
            indices: vec![0],
            input: w.clone(),
            doubles: n + 9 * n.div_ceil(256),
            z_size: n,
            cells: n,
            rows: n,
            restart: 4,
            schedule: None,
            period_grid: None,
            sensitivity: None,
        };
        let factor = 1.125;
        let wanted: Vec<_> = w
            .iter()
            .zip(&v)
            .map(|(&q, &b)| b.mul_add(-factor, q))
            .collect();
        let pci = std::env::var("DW_VK_PCI").unwrap_or_default();
        for mode in ["shared", "auto"] {
            // SAFETY: all scratch, basis and scalar buffers cover the ranges
            // touched by both kernels and each read waits for its fence.
            unsafe {
                let e = Engine::new(&model, mode, &pci)?;
                e.upload(2, bytes(&v))?;
                for norm in [false, true] {
                    let mut report = [0.; REPORT];
                    report[4] = factor;
                    e.upload(4, bytes(&report))?;
                    e.upload(0, bytes(&w))?;
                    p[31] = i32::from(norm);
                    let mut cmd = e.record()?;
                    cmd.launch("project", p, p[0]);
                    cmd.launch("combine", p, 256);
                    e.run(&cmd.finish(true)?, &mut report)?;
                    let rhs = if norm { &wanted[..] } else { &v[n..] };
                    let terms: Vec<_> = wanted.iter().zip(rhs).map(|(x, y)| x * y).collect();
                    assert_eq!(
                        ordered(&terms).to_bits(),
                        report[4].to_bits(),
                        "{mode} norm={norm}"
                    );
                    assert!(e.read(0, n)?.iter().eq(wanted.iter()));
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires a Vulkan device with shaderFloat64"]
    fn two_pass_column_with_cancellation() -> Result<()> {
        let n: usize = 4096 - 13;
        let mut p = [0; 32];
        p[0] = n as i32;
        p[25] = n as i32;
        p[26] = 2;
        let v: Vec<_> = (0..3 * n)
            .map(|i| ((i * 31 % 53) as f64 - 27.0) / 1000.0)
            .collect();
        let mut w: Vec<_> = (0..n)
            .map(|i| match i % 47 {
                0 => 1e10,
                1 => -1e10,
                _ => ((i * 17) % 43) as f64 - 11.25,
            })
            .collect();
        let mut input = w.clone();
        let first: Vec<_> = w.iter().zip(&v).map(|(a, b)| a * b).collect();
        input.extend(first.chunks(32).map(tile));
        let model = Model {
            face_owners: Vec::new(),
            levels: vec![p],
            planes: false,
            indices: vec![0],
            input,
            doubles: n + 9 * n.div_ceil(256),
            z_size: n,
            cells: n,
            rows: n,
            restart: 3,
            schedule: None,
            period_grid: None,
            sensitivity: None,
        };
        for _ in 0..2 {
            for row in v.chunks_exact(n) {
                let terms: Vec<_> = w.iter().zip(row).map(|(a, b)| a * b).collect();
                let a = ordered(&terms);
                for (wi, &vi) in w.iter_mut().zip(row) {
                    *wi = vi.mul_add(-a, *wi);
                }
            }
        }
        let squares: Vec<_> = w.iter().map(|a| a * a).collect();
        let pci = std::env::var("DW_VK_PCI").unwrap_or_default();
        // SAFETY: input contains each live 32-lane sum and all three V rows
        // are uploaded before use. The fenced report includes the norm.
        unsafe {
            let e = Engine::new(&model, "auto", &pci)?;
            if !e.column {
                return Ok(());
            }
            e.upload(2, bytes(&v))?;
            let mut report = [0.; REPORT];
            e.upload(4, bytes(&report))?;
            let mut cmd = e.record()?;
            cmd.launch("column", p, 1024);
            e.run(&cmd.finish(true)?, &mut report)?;
            assert_eq!(ordered(&squares).to_bits(), report[4].to_bits());
            assert!(e.read(0, n)?.iter().eq(w.iter()));
        }
        Ok(())
    }
}
