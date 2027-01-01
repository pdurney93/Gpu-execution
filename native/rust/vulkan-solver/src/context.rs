// SPDX-License-Identifier: AGPL-3.0-only
//! Adapted from pdurney93/Gpu-execution f98bbdf native/rust/vulkan-probe/src/context.rs.
//! Single-queue Vulkan session. Handles never escape the owning session.
use crate::Result;
use std::cell::RefCell;
mod basis;
use ash::{vk, Entry};
use basis::{Allocation, Basis};
use std::ffi::CStr;
use std::time::Instant;

pub struct Context {
    _loader: Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    pool: vk::CommandPool,
    pub work: vk::CommandBuffer,
    pub transfer: vk::CommandBuffer,
    fence: vk::Fence,
    pub queries: vk::QueryPool,
    valid: u32,
    pub profile: bool,
    period: f64,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory, u64)>,
    allocations: RefCell<Allocation>,
    basis: RefCell<Basis>,
    pub lazy: bool,
    pub initial_local_bytes: u64,
    pub budget_ext: bool,
    pub range: u32,
    pub shuffle32: bool,
    pub name: String,
    pub driver: u32,
    pub limit: u32,
    pub group_size: u32,
    pub cache: vk::PipelineCache,
    pub cache_id: [u8; 24],
    pub cache_read: usize,
    pub cache_written: usize,
    pub pipelines: Vec<vk::Pipeline>,
    pub layouts: Vec<vk::PipelineLayout>,
    pub set_layouts: Vec<vk::DescriptorSetLayout>,
    pub descriptors: vk::DescriptorPool,
}

pub struct Timing {
    pub submit: u128,
    pub wall: u128,
    pub gpu: Option<f64>,
    pub start: u64,
}

impl Context {
    // The loader outlives the instance and the device. A private pool and
    // fence serialize the command buffers owned by this context.
    pub unsafe fn open(pci: &str) -> Result<Self> {
        let lazy = match std::env::var("DW_VK_BASIS").as_deref() {
            Ok("lazy") => true,
            Ok("full") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("DW_VK_BASIS must be full or lazy".into()),
        };
        let loader = Entry::load()?;
        let version = loader
            .try_enumerate_instance_version()?
            .unwrap_or(vk::API_VERSION_1_0);
        let app = vk::ApplicationInfo::default().api_version(version.min(vk::API_VERSION_1_3));
        let instance = loader.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        // Only an explicit test selector may request the Mesa software ICD.
        // Never substitute software when a physical adapter is unavailable.
        let lavapipe = pci == "lavapipe";
        let mut selection = None;
        for adapter in instance.enumerate_physical_devices()? {
            let extensions = instance.enumerate_device_extension_properties(adapter)?;
            let has_bus = extensions
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::pci_bus_info::NAME);
            let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut details = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
            if has_bus {
                details = details.push_next(&mut bus);
            }
            instance.get_physical_device_properties2(adapter, &mut details);
            let p = details.properties;
            if lavapipe {
                let name = CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy();
                if p.device_type != vk::PhysicalDeviceType::CPU || !name.starts_with("llvmpipe") {
                    continue;
                }
            } else if !matches!(
                p.device_type,
                vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU
            ) {
                continue;
            }
            let address = format!(
                "{:04x}:{:02x}:{:02x}.{}",
                bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function
            );
            if !lavapipe && !pci.is_empty() && (!has_bus || address != pci) {
                continue;
            }
            let f = instance.get_physical_device_features(adapter);
            if f.shader_float64 == 0
                || f.robust_buffer_access == 0
                || p.api_version < vk::API_VERSION_1_2
            {
                continue;
            }
            for (i, q) in instance
                .get_physical_device_queue_family_properties(adapter)
                .into_iter()
                .enumerate()
            {
                if lazy
                    && (f.sparse_binding == 0
                        || f.sparse_residency_buffer == 0
                        || !q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING))
                {
                    continue;
                }
                if q.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    let shuffle32 = subgroup.subgroup_size == 32
                        && subgroup
                            .supported_stages
                            .contains(vk::ShaderStageFlags::COMPUTE)
                        && subgroup
                            .supported_operations
                            .contains(vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE);
                    if selection.is_none() || p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                    {
                        selection = Some((adapter, p, i as u32, q.timestamp_valid_bits, shuffle32));
                    }
                    break;
                }
            }
        }
        let Some((adapter, p, family, valid, shuffle32)) = selection else {
            instance.destroy_instance(None);
            if lavapipe {
                return Err("no matching Mesa Lavapipe FP64 adapter with Vulkan 1.2".into());
            }
            if lazy {
                return Err(
                    "no matching sparse-residency compute queue, use DW_VK_BASIS=full".into(),
                );
            }
            return Err("no matching physical FP64 adapter with Vulkan 1.2".into());
        };
        let l = p.limits;
        if l.max_compute_work_group_invocations < 256
            || l.max_compute_work_group_size[0] < 256
            || l.max_per_stage_descriptor_storage_buffers < 6
            || l.max_compute_shared_memory_size < 4096
        {
            instance.destroy_instance(None);
            return Err("insufficient compute limits".into());
        }
        let qs = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.])];
        let features = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(lazy)
            .sparse_residency_buffer(lazy)
            .shader_float64(true)
            .robust_buffer_access(true);
        let created = instance.create_device(
            adapter,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&qs)
                .enabled_features(&features),
            None,
        );
        let device = match created {
            Ok(d) => d,
            Err(e) => {
                instance.destroy_instance(None);
                return Err(e.into());
            }
        };
        let memory = instance.get_physical_device_memory_properties(adapter);
        let queue = device.get_device_queue(family, 0);
        let budget_ext = instance
            .enumerate_device_extension_properties(adapter)?
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::memory_budget::NAME);
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        if budget_ext {
            let mut info = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            instance.get_physical_device_memory_properties2(adapter, &mut info);
        }
        let mut remaining = [0; vk::MAX_MEMORY_HEAPS];
        let mut initial_local_bytes = 0;
        for (i, free) in remaining
            .iter_mut()
            .enumerate()
            .take(memory.memory_heap_count as usize)
        {
            let heap = memory.memory_heaps[i];
            *free = if budget_ext {
                budget.heap_budget[i]
                    .saturating_sub(budget.heap_usage[i])
                    .min(heap.size)
            } else {
                heap.size
            };
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                initial_local_bytes = initial_local_bytes.max(*free);
            }
        }
        let mut c = Self {
            _loader: loader,
            instance,
            device,
            memory,
            allocations: RefCell::new(Allocation::new(remaining)),
            basis: RefCell::new(Basis::new(l.sparse_address_space_size)),
            lazy,
            initial_local_bytes,
            budget_ext,
            queue,
            shuffle32,
            name: CStr::from_ptr(p.device_name.as_ptr())
                .to_string_lossy()
                .into_owned(),
            driver: p.driver_version,
            pool: vk::CommandPool::null(),
            work: vk::CommandBuffer::null(),
            transfer: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            queries: vk::QueryPool::null(),
            valid,
            profile: valid > 0 && std::env::var_os("DW_VK_PROFILE").is_some(),
            period: l.timestamp_period as f64,
            buffers: Vec::new(),
            range: l.max_storage_buffer_range,
            limit: l.max_compute_work_group_count[0],
            group_size: l
                .max_compute_work_group_invocations
                .min(l.max_compute_work_group_size[0]),
            cache: vk::PipelineCache::null(),
            cache_read: 0,
            cache_written: 0,
            cache_id: {
                let mut id = [0; 24];
                id[..4].copy_from_slice(&p.vendor_id.to_le_bytes());
                id[4..8].copy_from_slice(&p.device_id.to_le_bytes());
                id[8..].copy_from_slice(&p.pipeline_cache_uuid);
                id
            },
            pipelines: Vec::new(),
            layouts: Vec::new(),
            set_layouts: Vec::new(),
            descriptors: vk::DescriptorPool::null(),
        };
        let d = &c.device;
        c.pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?;
        let commands = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(c.pool)
                .command_buffer_count(2),
        )?;
        c.work = commands[0];
        c.transfer = commands[1];
        c.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        if valid > 0 {
            c.queries = d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(if c.profile { 16386 } else { 2 }),
                None,
            )?;
        }
        c.cache = d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)?;
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 32,
        }];
        c.descriptors = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(4)
                .pool_sizes(&sizes),
            None,
        )?;
        let name = CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy();
        eprintln!(
            "{} PCI {} driver {} timestamp bits {} period {} ns",
            name, pci, p.driver_version, valid, c.period
        );
        Ok(c)
    }

    pub unsafe fn allocate(&mut self, len: u64, host: bool) -> Result<vk::Buffer> {
        self.buffer(len, host, None)
    }
    pub unsafe fn basis_buffer(
        &mut self,
        len: u64,
        column: u64,
        restart: usize,
        minimum: u64,
    ) -> Result<vk::Buffer> {
        self.buffer(len, false, self.lazy.then_some((column, restart, minimum)))
    }
    unsafe fn buffer(
        &mut self,
        len: u64,
        host: bool,
        sparse: Option<(u64, usize, u64)>,
    ) -> Result<vk::Buffer> {
        if len == 0 || len > self.range as u64 {
            return Err("storage range unsupported".into());
        }
        let d = &self.device;
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if !host {
            usage |= vk::BufferUsageFlags::INDIRECT_BUFFER;
        }
        let mut flags = vk::BufferCreateFlags::empty();
        if sparse.is_some() {
            flags |=
                vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
        }
        let b = d.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(len)
                .usage(usage)
                .flags(flags),
            None,
        )?;
        self.buffers.push((b, vk::DeviceMemory::null(), len));
        let req = d.get_buffer_memory_requirements(b);
        let flags = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        // Prefer cacheable coherent staging for bulk CPU readback. Some
        // discrete GPUs enumerate write-combined upload memory first.
        let mut compatible = None;
        for i in 0..self.memory.memory_type_count {
            let properties = self.memory.memory_types[i as usize].property_flags;
            if req.memory_type_bits & (1 << i) == 0 || !properties.contains(flags) {
                continue;
            }
            compatible.get_or_insert(i);
            if !host || properties.contains(vk::MemoryPropertyFlags::HOST_CACHED) {
                compatible = Some(i);
                break;
            }
        }
        let idx = compatible.ok_or("no compatible memory type")?;
        if host && self.profile {
            eprintln!(
                "staging memory {idx} flags {:#x}",
                self.memory.memory_types[idx as usize]
                    .property_flags
                    .as_raw()
            );
        }
        if let Some((column, restart, minimum)) = sparse {
            self.basis.get_mut().register(
                b,
                req,
                idx,
                column,
                minimum,
                (len > column * restart as u64).then_some(column * restart as u64),
            )?;
        } else {
            let mem = self.reserve(req.size, idx)?;
            self.buffers.last_mut().unwrap().1 = mem;
            d.bind_buffer_memory(b, mem, 0)?;
        }
        Ok(b)
    }

    // Only called on the dedicated coherent staging buffer after the last fence.
    pub unsafe fn map(&self, buffer: vk::Buffer) -> Result<*mut u8> {
        let (_, m, len) = self
            .buffers
            .iter()
            .find(|v| v.0 == buffer)
            .ok_or("unknown buffer")?;
        Ok(self
            .device
            .map_memory(*m, 0, *len, vk::MemoryMapFlags::empty())?
            .cast())
    }
    pub unsafe fn unmap(&self, b: vk::Buffer) {
        self.device
            .unmap_memory(self.buffers.iter().find(|v| v.0 == b).unwrap().1)
    }
    pub unsafe fn command(&self) -> Result<vk::CommandBuffer> {
        Ok(self.device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1),
        )?[0])
    }
    pub unsafe fn begin(&self, command: vk::CommandBuffer) -> Result<()> {
        self.device
            .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())?;
        self.device
            .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
        if command != self.transfer && self.valid > 0 {
            self.device
                .cmd_reset_query_pool(command, self.queries, 0, 2);
            self.device.cmd_write_timestamp(
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.queries,
                0,
            );
        }
        Ok(())
    }
    pub unsafe fn end(&self, command: vk::CommandBuffer) -> Result<()> {
        if command != self.transfer && self.valid > 0 {
            self.device.cmd_write_timestamp(
                command,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.queries,
                1,
            );
        }
        self.device.end_command_buffer(command)?;
        Ok(())
    }
    pub unsafe fn submit(&self, command: vk::CommandBuffer) -> Result<Timing> {
        let commands = [command];
        let info = [vk::SubmitInfo::default().command_buffers(&commands)];
        let start = Instant::now();
        self.device.reset_fences(&[self.fence])?;
        self.device.queue_submit(self.queue, &info, self.fence)?;
        let submit = start.elapsed().as_nanos();
        self.device
            .wait_for_fences(&[self.fence], true, 60_000_000_000)?;
        let wall = start.elapsed().as_nanos();
        let mut gpu = None;
        let mut first = 0;
        if command != self.transfer && self.valid > 0 {
            let mut pair = [0u64; 2];
            self.device.get_query_pool_results(
                self.queries,
                0,
                &mut pair,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            first = pair[0];
            let ticks = pair[1].wrapping_sub(pair[0]) & (u64::MAX >> (64 - self.valid));
            gpu = Some(ticks as f64 * self.period);
        }
        Ok(Timing {
            submit,
            wall,
            gpu,
            start: first,
        })
    }
    pub unsafe fn times(&self, start: u64, count: usize) -> Result<Vec<f64>> {
        let mut samples = vec![0u64; count];
        self.device.get_query_pool_results(
            self.queries,
            2,
            &mut samples,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )?;
        let mut previous = start;
        let mut ns = Vec::with_capacity(count);
        for sample in samples {
            let ticks = sample.wrapping_sub(previous) & (u64::MAX >> (64 - self.valid));
            ns.push(ticks as f64 * self.period);
            previous = sample;
        }
        Ok(ns)
    }
    pub unsafe fn barrier(
        &self,
        cmd: vk::CommandBuffer,
        src: vk::PipelineStageFlags,
        dst: vk::PipelineStageFlags,
    ) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        self.device.cmd_pipeline_barrier(
            cmd,
            src,
            dst,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: no other session can reference these private handles.
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            d.destroy_command_pool(self.pool, None);
            for pipeline in self.pipelines.drain(..) {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_descriptor_pool(self.descriptors, None);
            for layout in self.layouts.drain(..) {
                d.destroy_pipeline_layout(layout, None);
            }
            for layout in self.set_layouts.drain(..) {
                d.destroy_descriptor_set_layout(layout, None);
            }
            d.destroy_pipeline_cache(self.cache, None);
            d.destroy_query_pool(self.queries, None);
            d.destroy_fence(self.fence, None);
            for (b, _, _) in self.buffers.drain(..) {
                d.destroy_buffer(b, None);
            }
            for m in self.allocations.get_mut().memory.drain(..) {
                d.free_memory(m, None);
            }
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
