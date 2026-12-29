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

mod sweeps;

enum Operation {
    Sum(u32),
    Copy {
        from: u32,
        to: u32,
    },
    Fill(f64),
    Direct {
        plan: Structured,
        ports: Vec<Port>,
        params: RawBuffer<f64>,
        scatter: Option<Box<Scatter>>,
        counter: Option<(usize, RawBuffer<i64>)>,
    },
}
struct Scatter {
    groups: Arc<crate::GroupedRows>,
    values: Buffer<f64>,
}

#[cube(launch)]
fn transfer(input: &[f64], output: &mut [f64], from: u32, to: u32, length: u32) {
    let i = ABSOLUTE_POS;
    if i < length as usize {
        output[to as usize + i] = input[from as usize + i];
    }
}

#[cube(launch)]
fn fill(output: &mut [f64], value: f64) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] = value;
    }
}

struct Dispatch {
    device: Device,
    operation: Operation,
    n: usize,
    flags: Vec<RawBuffer<i32>>,
    input: Vec<RawBuffer<f64>>,
    indices: Vec<(RawBuffer<i32>, Version)>,
    output: Vec<RawBuffer<f64>>,
}

/// A single direct execution, opaque to the graph front end.
pub struct Candidate(Box<Dispatch>);

impl Candidate {
    /// Only same-session, disjoint, checked device ranges qualify.
    pub fn copy(
        src: &Buffer<f64>,
        dst: &Buffer<f64>,
        from: usize,
        to: usize,
        n: usize,
    ) -> Option<Self> {
        if n == 0
            || from.checked_add(n)? > src.len()
            || to.checked_add(n)? > dst.len()
            || !src.device().same_session(dst.device())
            || src.allocation_id() == dst.allocation_id()
        {
            return None;
        }
        let op = Operation::Copy {
            from: from.try_into().ok()?,
            to: to.try_into().ok()?,
        };
        Self::memory(dst, vec![raw(src)?.retain()], op, n)
    }

    pub fn fill(dst: &Buffer<f64>, value: f64) -> Option<Self> {
        if dst.is_empty() {
            return None;
        }
        Self::memory(dst, vec![], Operation::Fill(value), dst.len())
    }

    fn memory(
        dst: &Buffer<f64>,
        input: Vec<RawBuffer<f64>>,
        operation: Operation,
        n: usize,
    ) -> Option<Self> {
        let device = dst.device();
        if device.1.is_some()
            || !matches!(
                device.target(),
                Target::Vulkan | Target::VulkanIndex(_) | Target::VulkanSoftware | Target::Arc
            )
        {
            return None;
        }
        Some(Self(Box::new(Dispatch {
            device: device.clone(),
            operation,
            n,
            input,
            output: vec![raw(dst)?.retain()],
            indices: vec![],
            flags: vec![],
        })))
    }

    /// A complete overwrite as the first use needs no incoming window.
    pub fn initializes(&self, key: usize) -> Option<bool> {
        if self.0.input.iter().any(|x| id(x) == key) {
            return Some(false);
        }
        let output = self.0.output.iter().find(|x| id(x) == key)?;
        Some(
            matches!(
                self.0.operation,
                Operation::Fill(_) | Operation::Copy { to: 0, .. }
            ) && self.0.n == output.len(),
        )
    }

    pub fn writes(&self, key: usize) -> bool {
        self.0.output.iter().any(|x| id(x) == key)
    }
}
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
    pub(crate) fn active() -> bool {
        OBSERVE.with_borrow(Option::is_some)
    }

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
    groups: Option<&Arc<crate::GroupedRows>>,
) {
    if !OBSERVE.with_borrow(Option::is_some) || device.1.is_some() {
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
    let mut counter = None;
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
                indices.push((buffer.retain(), key.indices[i].clone()));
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
            (&Port::Word(position), Binding::Update(x, ..)) => {
                let Some(word) = x.signed_counter().and_then(raw) else {
                    return;
                };
                if counter.replace((position, word.retain())).is_some() || groups.is_some() {
                    return;
                }
            }
            _ => return,
        }
    }
    let Some(values) = raw(params) else { return };
    let scatter = if let Some(groups) = groups {
        if plan.tile.is_some() || plan.chunk.is_some() || output.len() != 1 {
            return;
        }
        // Do not retain a pooled scratch handle after the caller returns
        // it to the free list. The graph owns this lease until eviction.
        let Ok(values) = device.scratch_empty::<f64>(key.n) else {
            return;
        };
        Some(Box::new(Scatter {
            groups: groups.clone(),
            values,
        }))
    } else {
        None
    };
    let command = Dispatch {
        device: device.clone(),
        operation: Operation::Direct {
            plan: plan.clone(),
            ports: key.ports.clone(),
            params: values.retain(),
            scatter,
            counter,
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
        if matches!(self.operation, Operation::Sum(_)) {
            return partial::extent(&self.device.accelerator().unwrap().client, self.n);
        }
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

    fn sizes(&self, sizes: &mut Vec<usize>) {
        sizes.push(self.extent());
        if let Operation::Direct {
            scatter: Some(scatter),
            ..
        } = &self.operation
        {
            sizes.push(scatter.groups.groups());
        }
    }

    fn encode(
        &self,
        client: &Client,
        counts: &mut std::vec::IntoIter<CubeCount>,
        run: &[Candidate],
    ) {
        let count = counts.next().expect("one dispatch per operation");
        let dim = CubeDim::new_1d(crate::LANES);
        let (plan, ports, params, scatter, counter) = match &self.operation {
            Operation::Copy { from, to } => {
                transfer::launch(
                    client,
                    count,
                    dim,
                    self.input[0].arg(),
                    self.output[0].arg(),
                    *from,
                    *to,
                    self.n as u32,
                );
                return;
            }
            Operation::Fill(value) => {
                fill::launch(client, count, dim, self.output[0].arg(), *value);
                return;
            }
            Operation::Sum(len) => {
                partial::launch(
                    client,
                    count,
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
                scatter,
                counter,
            } => (plan, ports, params, scatter, counter),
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
        if let Some(scatter) = scatter {
            output.push(scatter.values.arg());
        } else if let Some((slot, word)) = counter {
            // Preserve the port order used by the validated direct shader.
            for x in &self.output[..*slot] {
                output.push(x.arg());
            }
            output.push(word.arg());
            for x in &self.output[*slot..] {
                output.push(x.arg());
            }
        } else {
            for x in &self.output {
                output.push(x.arg());
            }
        }
        for x in &self.flags {
            flags.push(x.arg());
        }
        if run.len() > 1 && self.indices.is_empty() {
            sweeps::repeat_map::launch(
                client,
                count,
                dim,
                params.arg(),
                input,
                indices,
                output,
                flags,
                self.n as u32,
                run.len() as u32,
                ports.clone(),
                plan.clone(),
            );
            return;
        }
        if run.len() > 1 {
            let mut second = SequenceArg::new();
            for (x, _) in &run[1].0.indices {
                second.push(x.arg());
            }
            sweeps::alternate::launch(
                client,
                count,
                dim,
                params.arg(),
                input,
                indices,
                second,
                output,
                flags,
                self.n as u32,
                (run.len() / 2) as u32,
                ports.clone(),
                plan.clone(),
            );
            return;
        }
        if let Some(chunk) = plan.chunk.as_ref().filter(|c| c.use_workgroup(self.n)) {
            let prefix = Section {
                first: 1,
                next: 1 + chunk.prefix.len() as i32,
                cost: chunk.prefix.len() as u32,
                block: chunk.prefix.clone(),
                nested: vec![],
            };
            ordered::launch(
                client,
                count,
                CubeDim::new_1d(self.device.ordered_lanes(self.n)),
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
        if let Some(scatter) = scatter {
            accumulate::launch(
                client,
                counts.next().expect("one fold per scatter"),
                CubeDim::new_1d(crate::LANES),
                scatter.values.arg(),
                scatter.groups.offsets().arg(),
                scatter.groups.members().arg(),
                params.arg(),
                self.output[0].arg(),
            );
        }
    }
}

/// Reborrow the live buffers on every replay. An index version change or
/// an allocation replacement takes the normal checked path instead.
pub enum Lease<'a> {
    Values(&'a mut Buffer<f64>),
    Index(&'a mut Buffer<i32>),
    Counter(&'a mut Buffer<i64>),
}
enum Use {
    Values(bool),
    Flag,
    Counter,
    Index(Version),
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

struct Gated {
    graph: Graph,
    // These bindings are referenced by both the predicate writer and
    // the indirect dispatches. Keep their storage leased until graph drop.
    _grids: crate::IndirectPlan,
    predicate: usize,
}

pub struct Sequence {
    graph: Graph,
    sizes: Vec<usize>,
    spans: Vec<usize>,
    pointwise_saved: usize,
    gated: Option<Gated>,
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
            if let Operation::Direct {
                counter: Some((_, word)),
                ..
            } = &c.operation
            {
                if !matches!(
                    uses.insert(id(word), Use::Counter),
                    None | Some(Use::Counter)
                ) {
                    return Ok(None);
                }
            }
            for (buffer, version) in &c.indices {
                let last = uses.insert(id(buffer), Use::Index(version.clone()));
                match last {
                    None => {}
                    Some(Use::Index(v)) if &v == version => {}
                    _ => return Ok(None),
                }
            }
        }
        let mut sizes = Vec::with_capacity(commands.len());
        let mut spans = Vec::new();
        let mut pointwise_saved = 0;
        let combine = std::env::var("GPU_EXECUTION_SWEEPS").as_deref() == Ok("on");
        let pointwise = std::env::var("GPU_EXECUTION_POINTWISE").as_deref() == Ok("on");
        let limit = device
            .accelerator()
            .ok_or("missing Vulkan session")?
            .storage_bindings;
        let mut pos = 0;
        while pos < commands.len() {
            let span = if pointwise && commands[pos].0.indices.is_empty() {
                let length = sweeps::repetitions(&commands[pos..]);
                pointwise_saved += length - 1;
                length
            } else if combine {
                sweeps::span(&commands[pos..], limit)
            } else {
                1
            };
            commands[pos].0.sizes(&mut sizes);
            spans.push(span);
            pos += span;
        }
        let counts = sizes
            .iter()
            .copied()
            .map(crate::accelerator::count)
            .collect();
        let Some(graph) = Self::capture(&commands, &spans, counts, None)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            graph,
            sizes,
            spans,
            pointwise_saved,
            gated: None,
            uses,
            commands,
            thread: PhantomData,
        }))
    }

    fn capture(
        commands: &[Candidate],
        spans: &[usize],
        counts: Vec<CubeCount>,
        mut predicate: Option<(&mut crate::IndirectPlan, &Buffer<i32>)>,
    ) -> Result<Option<Graph>> {
        let device = &commands[0].0.device;
        let _record = crate::memory::time_host(&device.0.metrics.graph_record_ns);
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
        // The regular commands already ran, but a newly gated sequence
        // has private, potentially lazy grid allocations. Materialize
        // them before opening CubeCL's allocation-free capture window.
        // Do not warm the body here: it may change caller-owned values.
        if let Some((grids, condition)) = predicate.as_mut() {
            if let Err(error) = grids.update(*condition) {
                let _ = client.stop_capture();
                return Err(error);
            }
        }
        client
            .start_capture()
            .map_err(|e| format!("opening graph failed: {e:?}"))?;
        if let Some((grids, condition)) = predicate {
            if let Err(error) = grids.encode(condition) {
                let _ = client.stop_capture();
                return Err(error);
            }
        }
        let mut counts = counts.into_iter();
        let mut pos = 0;
        for &span in spans {
            commands[pos]
                .0
                .encode(client, &mut counts, &commands[pos..pos + span]);
            pos += span;
        }
        let graph = client
            .stop_capture()
            .map_err(|e| format!("closing graph failed: {e:?}"))?;
        Ok(Some(graph))
    }

    pub fn writes(&self, key: usize) -> bool {
        matches!(
            self.uses.get(&key),
            Some(Use::Flag | Use::Counter | Use::Values(true))
        )
    }

    pub fn dispatches(&self) -> usize {
        self.sizes.len()
    }

    /// Physical work for each original command, including scatter folds.
    /// Charge fused work to the first member and zero to the other members.
    #[doc(hidden)]
    pub fn dispatch_profile(&self) -> Vec<usize> {
        let mut result = vec![0; self.commands.len()];
        let mut pos = 0;
        let mut sizes = Vec::new();
        for &span in &self.spans {
            sizes.clear();
            self.commands[pos].0.sizes(&mut sizes);
            result[pos] = sizes.len();
            pos += span;
        }
        debug_assert_eq!(result.iter().sum::<usize>(), self.dispatches());
        result
    }

    /// Dispatches removed by lane-local repetition alone, per encoded body.
    pub fn pointwise_saved(&self) -> usize {
        self.pointwise_saved
    }

    pub fn replay(
        &mut self,
        leases: &mut [Lease<'_>],
        predicate: Option<(usize, usize)>,
    ) -> Result<bool> {
        let device = &self.commands[0].0.device;
        let binding = crate::memory::time_host(&device.0.metrics.graph_binding_ns);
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
                Lease::Counter(buffer) => {
                    let Some(key) = buffer.allocation_id() else {
                        return Ok(false);
                    };
                    if !device.same_session(buffer.device())
                        || !matches!(self.uses.get(&key), Some(Use::Counter))
                    {
                        return Ok(false);
                    }
                    key
                }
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
                    let mut cache = buffer
                        .index_cache
                        .lock()
                        .map_err(|_| "index proof unavailable")?;
                    if &Version::current(&mut cache) != expected {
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
                Lease::Counter(buffer) => buffer.invalidate(),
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
        drop(binding);
        let n = self.dispatches();
        if let Some((key, batch)) = predicate {
            let Some(condition) = test else {
                return Ok(false);
            };
            if !(1..=64).contains(&batch) {
                return Err("invalid predicate batch".into());
            }
            if self.gated.as_ref().is_none_or(|g| g.predicate != key) {
                let mut grids = device.indirect_plan(&self.sizes)?;
                let mut counts = Vec::with_capacity(n);
                for &size in &self.sizes {
                    counts.push(grids.count(size)?);
                }
                let Some(graph) = Self::capture(
                    &self.commands,
                    &self.spans,
                    counts,
                    Some((&mut grids, condition)),
                )?
                else {
                    return Ok(false);
                };
                self.gated = Some(Gated {
                    graph,
                    _grids: grids,
                    predicate: key,
                });
            }
            let graph = &self.gated.as_ref().unwrap().graph;
            let _submit = crate::memory::time_host(&device.0.metrics.graph_submit_ns);
            for _ in 0..batch {
                // SAFETY: the predicate is one of the checked flag leases
                // retained by the commands. Each replay refreshes its grids
                // before any dependent dispatch, even in a partial batch.
                unsafe { graph.replay() }.map_err(|e| format!("indirect replay failed: {e:?}"))?;
                device.0.metrics.dispatches.fetch_add(n + 1, Relaxed);
                device.0.metrics.predicate_dispatches.fetch_add(1, Relaxed);
                device.0.metrics.indirect_submissions.fetch_add(n, Relaxed);
            }
        } else {
            let _submit = crate::memory::time_host(&device.0.metrics.graph_submit_ns);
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
