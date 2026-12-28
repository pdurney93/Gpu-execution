// SPDX-License-Identifier: AGPL-3.0-only
//! Save only the direct dispatches that already passed the access proof.
//! Build the wgpu recording from these descriptors outside user code, so
//! no host operation or speculative validation can enter a capture.
use super::*;
use crate::accelerator::RawBuffer;
use crate::{Buffer, Storage, Target};
use cubecl::client::Graph;
use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;

enum Operation {
    Sum(u32),
    Direct {
        plan: Structured,
        ports: Vec<Port>,
        params: RawBuffer<f64>,
    },
}
struct Dispatch {
    device: Device,
    operation: Operation,
    n: usize,
    flags: Vec<RawBuffer<i32>>,
    input: Vec<RawBuffer<f64>>,
    indices: Vec<(RawBuffer<i32>, Arc<()>)>,
    output: Vec<RawBuffer<f64>>,
}

/// A single direct execution, opaque to the graph front end.
pub struct Candidate(Box<Dispatch>);
thread_local! {
    static OBSERVE: RefCell<Option<Vec<Candidate>>> = const { RefCell::new(None) };
}

/// Observe a single checked launch on this thread. A nested observer or
/// multiple dispatches cannot qualify a single command.
#[derive(Default)]
pub struct Observation {
    active: bool,
    thread: PhantomData<Rc<()>>,
}
impl Observation {
    pub fn begin() -> Self {
        let active = OBSERVE.with_borrow_mut(|slot| {
            if slot.is_some() {
                return false;
            }
            *slot = Some(Vec::new());
            true
        });
        Self {
            active,
            thread: PhantomData,
        }
    }

    pub fn finish(mut self) -> Option<Candidate> {
        if !self.active {
            return None;
        }
        self.active = false;
        let mut observed = OBSERVE.take()?;
        if observed.len() == 1 {
            observed.pop()
        } else {
            None
        }
    }
}
impl Drop for Observation {
    fn drop(&mut self) {
        if self.active {
            OBSERVE.take();
        }
    }
}

fn raw<T: crate::Element>(buffer: &Buffer<T>) -> Option<&RawBuffer<T>> {
    match &buffer.storage {
        Storage::Gpu(raw) => Some(raw),
        _ => None,
    }
}

pub(in crate::checked) fn observe_sum(
    device: &Device,
    n: usize,
    len: usize,
    src: &Buffer<f64>,
    dst: &Buffer<f64>,
) {
    if device.1.is_some()
        || !matches!(
            device.target(),
            Target::Vulkan | Target::VulkanIndex(_) | Target::VulkanSoftware | Target::Arc
        )
    {
        return;
    }
    OBSERVE.with_borrow_mut(|slot| {
        if let Some(list) = slot {
            let (Some(src), Some(dst)) = (raw(src), raw(dst)) else {
                return;
            };
            list.push(Candidate(Box::new(Dispatch {
                device: device.clone(),
                operation: Operation::Sum(len as u32),
                n,
                input: vec![src.retain()],
                output: vec![dst.retain()],
                indices: vec![],
                flags: vec![],
            })));
        }
    });
}

pub(super) fn observe(
    device: &Device,
    key: &Key,
    plan: &Structured,
    bindings: &[Binding<'_>],
    params: &Buffer<f64>,
) {
    if !OBSERVE.with_borrow(Option::is_some) || plan.scatter.is_some() || device.1.is_some() {
        return;
    }
    if !matches!(
        device.target(),
        Target::Vulkan | Target::VulkanIndex(_) | Target::VulkanSoftware | Target::Arc
    ) {
        return;
    }
    let mut input = Vec::new();
    let mut indices = Vec::new();
    let mut output = Vec::new();
    let mut flags = Vec::new();
    for (port, binding) in key.ports.iter().zip(bindings) {
        match (port, binding) {
            (Port::Scalar { .. }, _) | (_, Binding::Alias(..)) => {}
            (Port::Input(_), Binding::Input(x, ..)) => {
                let Some(buffer) = x.device_input().and_then(raw) else {
                    return;
                };
                input.push(buffer.retain());
            }
            (&Port::Index(i), Binding::Input(x, ..)) => {
                let Some(buffer) = x.device_indices().and_then(raw) else {
                    return;
                };
                indices.push((buffer.retain(), key.indices[i].0.clone()));
            }
            (Port::Flag(_), Binding::Update(x, ..)) => {
                let Some(buffer) = x.device_indices().and_then(raw) else {
                    return;
                };
                flags.push(buffer.retain());
            }
            (Port::Flag(_), Binding::Atomic(x, _)) => {
                let Some(buffer) = raw(x) else {
                    return;
                };
                flags.push(buffer.retain());
            }
            (Port::Output(_), Binding::Update(x, ..)) => {
                let Some(buffer) = x.device_input().and_then(raw) else {
                    return;
                };
                output.push(buffer.retain());
            }
            _ => return,
        }
    }
    let Some(values) = raw(params) else { return };
    let command = Dispatch {
        device: device.clone(),
        operation: Operation::Direct {
            plan: plan.clone(),
            ports: key.ports.clone(),
            params: values.retain(),
        },
        n: key.n,
        flags,
        input,
        indices,
        output,
    };
    OBSERVE.with_borrow_mut(|slot| {
        if let Some(list) = slot {
            list.push(Candidate(Box::new(command)));
        }
    });
}

impl Dispatch {
    // IndirectPlan uses units of LANES. Convert the verified geometry to
    // the corresponding number of logical lanes, including cooperative maps.
    fn extent(&self) -> usize {
        if let Operation::Direct { plan, .. } = &self.operation {
            if plan.tile.is_some() {
                return self.n.div_ceil(256) * crate::LANES as usize;
            }
            if plan.chunk.as_ref().is_some_and(|c| c.use_workgroup(self.n)) {
                return self.n * crate::LANES as usize;
            }
        }
        self.n
    }

    fn encode(&self, client: &Client, count: CubeCount) {
        let dim = CubeDim::new_1d(crate::LANES);
        let (plan, ports, params) = match &self.operation {
            Operation::Sum(len) => {
                partial::sum::launch(
                    client,
                    count,
                    dim,
                    self.input[0].arg(),
                    self.output[0].arg(),
                    *len,
                );
                return;
            }
            Operation::Direct {
                plan,
                ports,
                params,
            } => (plan, ports, params),
        };
        let mut input = SequenceArg::new();
        let mut indices = SequenceArg::new();
        let mut output = SequenceArg::new();
        let mut flags = SequenceArg::new();
        for x in &self.input {
            input.push(x.arg());
        }
        for (x, _) in &self.indices {
            indices.push(x.arg());
        }
        for x in &self.output {
            output.push(x.arg());
        }
        for x in &self.flags {
            flags.push(x.arg());
        }
        if let Some(chunk) = plan.chunk.as_ref().filter(|c| c.use_workgroup(self.n)) {
            let prefix = Section {
                first: 1,
                next: 1 + chunk.prefix.len() as i32,
                block: chunk.prefix.clone(),
                nested: vec![],
            };
            ordered::launch(
                client,
                count,
                dim,
                params.arg(),
                input,
                indices,
                output,
                flags,
                ports.clone(),
                chunk.clone(),
                vec![prefix],
            );
            return;
        }
        let dim = if plan.tile.is_some() {
            CubeDim::new_1d(256)
        } else {
            dim
        };
        execute::launch(
            client,
            count,
            dim,
            params.arg(),
            input,
            indices,
            output,
            flags,
            self.n as u32,
            ports.clone(),
            plan.clone(),
        );
    }
}

/// Reborrow the live buffers on every replay. An index version change or
/// an allocation replacement takes the normal checked path instead.
pub enum Lease<'a> {
    Values(&'a mut Buffer<f64>),
    Index(&'a mut Buffer<i32>),
}
enum Use {
    Values(bool),
    Flag,
    Index(Arc<()>),
}
fn id<T: crate::Element>(raw: &RawBuffer<T>) -> usize {
    raw.handle().memory.descriptor().id.value
}

impl<T: crate::Element> Buffer<T> {
    #[doc(hidden)]
    pub fn allocation_id(&self) -> Option<usize> {
        raw(self).map(id)
    }
}

pub struct Sequence {
    graph: Graph,
    gated: Option<(Graph, crate::IndirectPlan)>,
    uses: HashMap<usize, Use>,
    // Keep the underlying handles (including immutable uniforms) alive,
    // even if the ordinary resident cache evicts a parameter image.
    commands: Vec<Candidate>,
    thread: PhantomData<Rc<()>>,
}
impl Sequence {
    /// The kernels already ran once on the ordinary checked path. Encode
    /// their resolved dispatches once more without executing any of them.
    pub fn record(commands: Vec<Candidate>) -> Result<Option<Self>> {
        Self::record_prefixes(commands, &[])
    }

    /// A proven dense prefix has the same address calculations as its
    /// packed scratch. Bind the root with exactly that byte extent. Each
    /// root must be exclusive to one scratch throughout the entire graph.
    pub fn record_prefixes(
        mut commands: Vec<Candidate>,
        prefixes: &[(usize, &Buffer<f64>)],
    ) -> Result<Option<Self>> {
        let Some(first) = commands.first() else {
            return Ok(None);
        };
        let device = first.0.device.clone();
        if !prefixes.is_empty() {
            let mut backing = HashMap::new();
            let mut roots = std::collections::HashSet::new();
            for &(key, parent) in prefixes {
                let Some(value) = raw(parent) else {
                    return Ok(None);
                };
                if !device.same_session(parent.device())
                    || backing.insert(key, value).is_some()
                    || !roots.insert(id(value))
                {
                    return Ok(None);
                }
            }
            for Candidate(c) in &mut commands {
                for value in c.input.iter_mut().chain(&mut c.output) {
                    if roots.contains(&id(value)) {
                        return Ok(None);
                    }
                    if let Some(parent) = backing.get(&id(value)) {
                        let Some(prefix) = parent.prefix(value.len()) else {
                            return Ok(None);
                        };
                        *value = prefix;
                    }
                }
            }
        }
        let mut uses = HashMap::new();
        for Candidate(c) in &commands {
            if !device.same_session(&c.device) {
                return Ok(None);
            }
            for (position, buffer) in c.input.iter().chain(&c.output).enumerate() {
                let Use::Values(written) = uses.entry(id(buffer)).or_insert(Use::Values(false))
                else {
                    return Ok(None);
                };
                *written |= position >= c.input.len();
            }
            for flag in &c.flags {
                if !matches!(uses.insert(id(flag), Use::Flag), None | Some(Use::Flag)) {
                    return Ok(None);
                }
            }
            for (buffer, version) in &c.indices {
                let last = uses.insert(id(buffer), Use::Index(version.clone()));
                match last {
                    None => {}
                    Some(Use::Index(v)) if Arc::ptr_eq(&v, version) => {}
                    _ => return Ok(None),
                }
            }
        }
        let counts = commands
            .iter()
            .map(|c| crate::accelerator::count(c.0.extent()))
            .collect();
        let Some(graph) = Self::capture(&commands, counts)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            graph,
            gated: None,
            uses,
            commands,
            thread: PhantomData,
        }))
    }

    fn capture(commands: &[Candidate], counts: Vec<CubeCount>) -> Result<Option<Graph>> {
        let device = &commands[0].0.device;
        let client = &device
            .accelerator()
            .ok_or("expected Vulkan session")?
            .client;
        if client.is_capturing() {
            return Ok(None);
        }
        client
            .graph_prepare()
            .map_err(|e| format!("graph preparation failed: {e:?}"))?;
        client
            .start_capture()
            .map_err(|e| format!("opening graph failed: {e:?}"))?;
        for (Candidate(c), count) in commands.iter().zip(counts) {
            c.encode(client, count);
        }
        let graph = client
            .stop_capture()
            .map_err(|e| format!("closing graph failed: {e:?}"))?;
        Ok(Some(graph))
    }

    pub fn writes(&self, key: usize) -> bool {
        matches!(self.uses.get(&key), Some(Use::Flag | Use::Values(true)))
    }

    pub fn replay(
        &mut self,
        leases: &mut [Lease<'_>],
        predicate: Option<(usize, usize)>,
    ) -> Result<bool> {
        let device = &self.commands[0].0.device;
        Device::check_target(device.target())?;
        if predicate.is_some_and(|(key, _)| !matches!(self.uses.get(&key), Some(Use::Flag))) {
            return Ok(false);
        }
        if leases.len() != self.uses.len() {
            return Ok(false);
        }
        let mut seen = std::collections::HashSet::with_capacity(leases.len());
        for lease in leases.iter() {
            let key = match lease {
                Lease::Values(buffer) => {
                    if !device.same_session(buffer.device()) {
                        return Ok(false);
                    }
                    let Some(value) = raw(buffer) else {
                        return Ok(false);
                    };
                    let key = id(value);
                    if !matches!(self.uses.get(&key), Some(Use::Values(_))) {
                        return Ok(false);
                    }
                    key
                }
                Lease::Index(buffer) => {
                    if !device.same_session(buffer.device()) {
                        return Ok(false);
                    }
                    let Some(value) = raw(buffer) else {
                        return Ok(false);
                    };
                    let key = id(value);
                    if matches!(self.uses.get(&key), Some(Use::Flag)) {
                        if !seen.insert(key) {
                            return Ok(false);
                        }
                        continue;
                    }
                    let Some(Use::Index(expected)) = self.uses.get(&key) else {
                        return Ok(false);
                    };
                    let cache = buffer
                        .index_cache
                        .lock()
                        .map_err(|_| "index proof unavailable")?;
                    if !cache
                        .identity
                        .as_ref()
                        .is_some_and(|v| Arc::ptr_eq(v, expected))
                    {
                        return Ok(false);
                    }
                    key
                }
            };
            if !seen.insert(key) {
                return Ok(false);
            }
        }
        let mut test = None;
        for lease in leases {
            match lease {
                Lease::Values(buffer) => {
                    if buffer.allocation_id().is_some_and(|id| self.writes(id)) {
                        buffer.invalidate();
                    }
                }
                Lease::Index(buffer) => {
                    let key = buffer.allocation_id().ok_or("missing allocation")?;
                    if matches!(self.uses.get(&key), Some(Use::Flag)) {
                        buffer.invalidate();
                        if predicate.is_some_and(|(id, _)| id == key) && buffer.len() == 1 {
                            test = Some(&**buffer);
                        }
                    }
                }
            }
        }
        let n = self.commands.len();
        if let Some((_, batch)) = predicate {
            let Some(condition) = test else {
                return Ok(false);
            };
            if !(1..=64).contains(&batch) {
                return Err("invalid predicate batch".into());
            }
            if self.gated.is_none() {
                let sizes: Vec<_> = self.commands.iter().map(|c| c.0.extent()).collect();
                let grids = device.indirect_plan(&sizes)?;
                let mut counts = Vec::with_capacity(n);
                for size in sizes {
                    counts.push(grids.count(size)?);
                }
                let Some(graph) = Self::capture(&self.commands, counts)? else {
                    return Ok(false);
                };
                self.gated = Some((graph, grids));
            }
            let (graph, grids) = self.gated.as_mut().unwrap();
            for _ in 0..batch {
                grids.update(condition)?;
                // SAFETY: same leases and ordering as below. The only extra
                // binding is the persistent grid owned alongside this graph.
                unsafe { graph.replay() }.map_err(|e| format!("indirect replay failed: {e:?}"))?;
                device.0.metrics.dispatches.fetch_add(n, Relaxed);
                device.0.metrics.indirect_submissions.fetch_add(n, Relaxed);
            }
        } else {
            // SAFETY: the graph is local to its recording thread. Captured
            // dispatches use only these leased allocations and retained,
            // immutable parameter buffers. The same unpinned session orders
            // writes, replay and reads. All handles remain owned by commands.
            unsafe { self.graph.replay() }
                .map_err(|e| format!("Vulkan graph replay failed: {e:?}"))?;
            device.0.metrics.dispatches.fetch_add(n, Relaxed);
            device.0.launches.fetch_add(n, Relaxed);
        }
        Ok(true)
    }
}
