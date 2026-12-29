// SPDX-License-Identifier: AGPL-3.0-only
//! Optionally reserve the full Arnoldi address range and populate pages a
//! batch at a time. The queue is idle at every growth point. Never move a
//! live column, change the restart, or evict pages between Newton solves.
use super::{vk, Context, Instant, Result};

pub(super) struct Allocation {
    remaining: [u64; vk::MAX_MEMORY_HEAPS],
    bytes: u64,
    pub(super) memory: Vec<vk::DeviceMemory>,
}

impl Allocation {
    pub(super) fn new(remaining: [u64; vk::MAX_MEMORY_HEAPS]) -> Self {
        Self {
            remaining,
            bytes: 0,
            memory: Vec::new(),
        }
    }
}

#[derive(Default)]
pub(super) struct Basis {
    address_left: u64,
    regions: Vec<Region>,
    columns: usize,
    binds: u32,
    ns: u128,
}

struct Region {
    buffer: vk::Buffer,
    index: u32,
    page: u64,
    size: u64,
    limit: u64,
    stride: u64,
    minimum: u64,
    covered: u64,
    tail_bound: bool,
}

impl Region {
    fn ranges(&mut self, columns: usize) -> Vec<(u64, u64)> {
        let length = self.minimum.max(columns as u64 * self.stride);
        let end = self.limit.min(length.div_ceil(self.page) * self.page);
        let mut ranges = Vec::new();
        if end > self.covered {
            ranges.push((self.covered, end - self.covered));
            self.covered = end;
        }
        // Whole pages containing *any* coarse-grid entries are permanent.
        // This can include the final bytes of the last fine Z column.
        if !self.tail_bound && self.limit < self.size {
            ranges.push((self.limit, self.size - self.limit));
            self.tail_bound = true;
        }
        ranges
    }
}

impl Basis {
    pub(super) fn new(address_left: u64) -> Self {
        Self {
            address_left,
            ..Self::default()
        }
    }
    pub(super) fn register(
        &mut self,
        buffer: vk::Buffer,
        req: vk::MemoryRequirements,
        index: u32,
        stride: u64,
        minimum: u64,
        tail: Option<u64>,
    ) -> Result<()> {
        self.address_left = self
            .address_left
            .checked_sub(req.size)
            .ok_or("basis exceeds virtual sparse address space")?;
        let page = req.alignment;
        let limit = tail.unwrap_or(req.size) / page * page;
        self.regions.push(Region {
            buffer,
            index,
            page,
            size: req.size,
            limit,
            stride,
            minimum,
            covered: 0,
            tail_bound: false,
        });
        Ok(())
    }
}

impl Context {
    pub(super) unsafe fn reserve(&self, size: u64, index: u32) -> Result<vk::DeviceMemory> {
        let heap = self.memory.memory_types[index as usize].heap_index as usize;
        let mut a = self.allocations.borrow_mut();
        if size > a.remaining[heap] {
            return Err(format!("buffer requires {size} bytes, heap {heap} has {} bytes remaining in the initial Vulkan budget",a.remaining[heap]).into());
        }
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(index);
        let mem = self.device.allocate_memory(&info, None)?;
        a.memory.push(mem);
        a.bytes += size;
        a.remaining[heap] -= size;
        Ok(mem)
    }
    pub fn committed(&self) -> u64 {
        self.allocations.borrow().bytes
    }
    pub fn basis_stats(&self) -> String {
        let b = self.basis.borrow();
        format!(
            r#""committed_bytes":{},"basis_binds":{},"basis_bind_ns":{}"#,
            self.committed(),
            b.binds,
            b.ns
        )
    }

    // Errors terminate this solve. All successful allocations, including
    // those in an incomplete batch, belong to Context until teardown.
    pub unsafe fn ensure_columns(&self, columns: usize) -> Result<()> {
        if !self.lazy {
            return Ok(());
        }
        let mut b = self.basis.borrow_mut();
        if columns <= b.columns {
            return Ok(());
        }
        let start = Instant::now();
        let mut entries = Vec::new();
        for region in &mut b.regions {
            let mut binds = Vec::new();
            for (offset, size) in region.ranges(columns) {
                let memory = self.reserve(size, region.index)?;
                binds.push(
                    vk::SparseMemoryBind::default()
                        .resource_offset(offset)
                        .size(size)
                        .memory(memory),
                );
            }
            if !binds.is_empty() {
                entries.push((region.buffer, binds));
            }
        }
        if !entries.is_empty() {
            let mut infos = Vec::new();
            for (buffer, binds) in &entries {
                infos.push(
                    vk::SparseBufferMemoryBindInfo::default()
                        .buffer(*buffer)
                        .binds(binds),
                );
            }
            let info = [vk::BindSparseInfo::default().buffer_binds(&infos)];
            self.device.reset_fences(&[self.fence])?;
            self.device
                .queue_bind_sparse(self.queue, &info, self.fence)?;
            self.device
                .wait_for_fences(&[self.fence], true, 60_000_000_000)?;
            b.binds += 1;
        }
        b.ns += start.elapsed().as_nanos();
        b.columns = columns;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn page_boundaries_and_trial_aliases() {
        let mut basis = Basis::new(1024);
        let req = vk::MemoryRequirements::default().alignment(64).size(384);
        // Z has ten 28-byte columns. The last shares its page with coarse Z.
        basis
            .register(vk::Buffer::null(), req, 0, 28, 112, Some(280))
            .unwrap();
        let z = &mut basis.regions[0];
        assert_eq!(z.ranges(1), [(0, 128), (256, 128)]);
        assert!(z.ranges(4).is_empty());
        assert_eq!(z.ranges(8), [(128, 128)]);
        assert!(z.ranges(10).is_empty());
        basis
            .register(vk::Buffer::null(), req, 0, 56, 56, None)
            .unwrap();
        let v = &mut basis.regions[1];
        assert_eq!(v.ranges(1), [(0, 64)]);
        assert_eq!(v.ranges(6), [(64, 320)]);
        assert!(basis
            .register(vk::Buffer::null(), req, 0, 28, 56, None)
            .is_err());
        let req = req.size(128);
        basis
            .register(vk::Buffer::null(), req, 0, 24, 48, Some(24))
            .unwrap();
        assert_eq!(basis.regions[2].ranges(1), [(0, 128)]);
        assert!(basis.regions[2].ranges(1).is_empty());
    }
}
