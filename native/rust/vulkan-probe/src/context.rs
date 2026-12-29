// SPDX-License-Identifier: AGPL-3.0-only
//! Single-queue Vulkan session. Handles never escape the owning session.
use crate::Result;
use ash::{vk, Entry};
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
    period: f64,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory, u64)>,
    pub peak: u64,
    pub range: u32,
    pub physical_addresses: bool,
    pub shuffle32: bool,
    pub fold_width: u32,
    pub limit: u32,
    pub cache: vk::PipelineCache,
    pub pipelines: Vec<vk::Pipeline>,
    pub layouts: Vec<vk::PipelineLayout>,
    pub set_layouts: Vec<vk::DescriptorSetLayout>,
    pub descriptors: vk::DescriptorPool,
}

pub struct Timing {
    pub submit: u128,
    pub wall: u128,
    pub gpu: Option<f64>,
}

impl Context {
    // The loader outlives the instance and the device. A private pool and
    // fence serialize the only two command buffers owned by this context.
    pub unsafe fn open(pci: &str) -> Result<Self> {
        let loader = Entry::load()?;
        let version = loader
            .try_enumerate_instance_version()?
            .unwrap_or(vk::API_VERSION_1_0);
        let app = vk::ApplicationInfo::default().api_version(version.min(vk::API_VERSION_1_3));
        let instance = loader.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        let mut selection = None;
        for adapter in instance.enumerate_physical_devices()? {
            let extensions = instance.enumerate_device_extension_properties(adapter)?;
            if !extensions
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::pci_bus_info::NAME)
            {
                continue;
            }
            let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut details = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut bus)
                .push_next(&mut subgroup);
            instance.get_physical_device_properties2(adapter, &mut details);
            let p = details.properties;
            if !matches!(
                p.device_type,
                vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU
            ) {
                continue;
            }
            let address = format!(
                "{:04x}:{:02x}:{:02x}.{}",
                bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function
            );
            if address != pci {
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
                if q.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    let shuffle32 = subgroup.subgroup_size == 32
                        && subgroup
                            .supported_stages
                            .contains(vk::ShaderStageFlags::COMPUTE)
                        && subgroup
                            .supported_operations
                            .contains(vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE);
                    selection = Some((adapter, p, i as u32, q.timestamp_valid_bits, shuffle32));
                    break;
                }
            }
        }
        let Some((adapter, p, family, valid, shuffle32)) = selection else {
            instance.destroy_instance(None);
            return Err(
                "no matching physical FP64 adapter with PCI identity and Vulkan 1.2".into(),
            );
        };
        let l = p.limits;
        if l.max_compute_work_group_invocations < 128
            || l.max_compute_work_group_size[0] < 128
            || l.max_per_stage_descriptor_storage_buffers < 8
            || l.max_compute_shared_memory_size < 16 * 1024
        {
            instance.destroy_instance(None);
            return Err("insufficient compute limits".into());
        }
        let qs = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.])];
        let features = vk::PhysicalDeviceFeatures::default()
            .shader_float64(true)
            .robust_buffer_access(true);
        let mut supported = vk::PhysicalDeviceVulkan12Features::default();
        instance.get_physical_device_features2(
            adapter,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut supported),
        );
        let physical_addresses = version.min(p.api_version) >= vk::API_VERSION_1_3
            && supported.buffer_device_address != 0
            && supported.vulkan_memory_model != 0;
        let mut extra = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(physical_addresses)
            .vulkan_memory_model(physical_addresses);
        let created = instance.create_device(
            adapter,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&qs)
                .enabled_features(&features)
                .push_next(&mut extra),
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
        let mut c = Self {
            _loader: loader,
            instance,
            device,
            memory,
            queue,
            physical_addresses,
            shuffle32,
            fold_width: if l
                .max_compute_work_group_invocations
                .min(l.max_compute_work_group_size[0])
                >= 256
            {
                256
            } else {
                128
            },
            pool: vk::CommandPool::null(),
            work: vk::CommandBuffer::null(),
            transfer: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            queries: vk::QueryPool::null(),
            valid,
            period: l.timestamp_period as f64,
            buffers: Vec::new(),
            peak: 0,
            range: l.max_storage_buffer_range,
            limit: l.max_compute_work_group_count[0],
            cache: vk::PipelineCache::null(),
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
                    .query_count(2),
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
        if len == 0 || len > self.range as u64 {
            return Err("storage range unsupported".into());
        }
        let d = &self.device;
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let address = self.physical_addresses && !host;
        if address {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let b = d.create_buffer(
            &vk::BufferCreateInfo::default().size(len).usage(usage),
            None,
        )?;
        self.buffers.push((b, vk::DeviceMemory::null(), len));
        let req = d.get_buffer_memory_requirements(b);
        let flags = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let idx = (0..self.memory.memory_type_count)
            .find(|i| {
                req.memory_type_bits & (1 << i) != 0
                    && self.memory.memory_types[*i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or("no compatible memory type")?;
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(idx);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        if address {
            info = info.push_next(&mut flags);
        }
        let mem = d.allocate_memory(&info, None)?;
        self.buffers.last_mut().unwrap().1 = mem;
        self.peak += req.size;
        d.bind_buffer_memory(b, mem, 0)?;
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
    pub unsafe fn begin(&self, command: vk::CommandBuffer) -> Result<()> {
        self.device
            .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())?;
        self.device
            .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
        if command == self.work && self.valid > 0 {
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
        if command == self.work && self.valid > 0 {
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
        if command == self.work && self.valid > 0 {
            let mut pair = [0u64; 2];
            self.device.get_query_pool_results(
                self.queries,
                0,
                &mut pair,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            let ticks = pair[1].wrapping_sub(pair[0]) & (u64::MAX >> (64 - self.valid));
            gpu = Some(ticks as f64 * self.period);
        }
        Ok(Timing { submit, wall, gpu })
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
            for (b, m, _) in self.buffers.drain(..) {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
