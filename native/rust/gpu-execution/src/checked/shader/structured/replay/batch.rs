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

struct Dispatch {
    device: Device,
    plan: Structured,
    ports: Vec<Port>,
    n: usize,
    params: RawBuffer<f64>,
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
        plan: plan.clone(),
        ports: key.ports.clone(),
        n: key.n,
        params: values.retain(),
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
    fn encode(&self, client: &Client) {
        let mut input = SequenceArg::new();
        let mut indices = SequenceArg::new();
        let mut output = SequenceArg::new();
        for x in &self.input {
            input.push(x.arg());
        }
        for (x, _) in &self.indices {
            indices.push(x.arg());
        }
        for x in &self.output {
            output.push(x.arg());
        }
        let (count, dim) = if self.plan.tile.is_some() {
            (CubeCount::Static(self.n.div_ceil(256) as u32, 1, 1), 256)
        } else {
            (crate::accelerator::count(self.n), crate::LANES)
        };
        execute::launch(
            client,
            count,
            CubeDim::new_1d(dim),
            self.params.arg(),
            input,
            indices,
            output,
            self.n as u32,
            self.ports.clone(),
            self.plan.clone(),
        );
    }
}

/// Reborrow the live buffers on every replay. An index version change or
/// an allocation replacement takes the normal checked path instead.
pub enum Lease<'a> {
    Values(&'a mut Buffer<f64>),
    Index(&'a Buffer<i32>),
}
enum Use {
    Values,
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
        let Some(first) = commands.first() else {
            return Ok(None);
        };
        let device = &first.0.device;
        let mut uses = HashMap::new();
        for Candidate(c) in &commands {
            if !device.same_session(&c.device) {
                return Ok(None);
            }
            for buffer in c.input.iter().chain(&c.output) {
                if matches!(uses.insert(id(buffer), Use::Values), Some(Use::Index(_))) {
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
        for Candidate(c) in &commands {
            c.encode(client);
        }
        let graph = client
            .stop_capture()
            .map_err(|e| format!("closing graph failed: {e:?}"))?;
        Ok(Some(Self {
            graph,
            uses,
            commands,
            thread: PhantomData,
        }))
    }

    pub fn replay(&self, leases: &mut [Lease<'_>]) -> Result<bool> {
        let device = &self.commands[0].0.device;
        Device::check_target(device.target())?;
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
                    if !matches!(self.uses.get(&key), Some(Use::Values)) {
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
        for lease in leases {
            if let Lease::Values(buffer) = lease {
                buffer.invalidate();
            }
        }
        // SAFETY: the graph is local to its recording thread. Captured
        // dispatches use only these leased allocations and retained,
        // immutable parameter buffers. The same unpinned session orders
        // writes, replay and reads. All handles remain owned by commands.
        unsafe { self.graph.replay() }.map_err(|e| format!("Vulkan graph replay failed: {e:?}"))?;
        let n = self.commands.len();
        device.0.metrics.dispatches.fetch_add(n, Relaxed);
        device.0.launches.fetch_add(n, Relaxed);
        Ok(true)
    }
}
