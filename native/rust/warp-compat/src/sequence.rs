// SPDX-License-Identifier: AGPL-3.0-only
//! Compile only contiguous runs of certified dispatches. Host effects,
//! dynamic validation, unproven transfers and nested control split a run.
use super::*;
use gpu_execution::checked::{Candidate, Lease, Observation, Sequence};
use std::collections::HashSet;

const MINIMUM: usize = 6;

pub(super) struct Block {
    pub(super) ops: Vec<Op>,
    cache: RefCell<Option<Vec<Range>>>,
}
struct Range {
    start: usize,
    len: usize,
    largest: usize,
    sequence: Sequence,
    imports: usize,
    arrays: Vec<(Py<Array>, usize)>,
}
impl Range {
    fn try_replay(
        &mut self,
        py: Python<'_>,
        ops: &[Op],
        predicate: Option<(usize, usize)>,
    ) -> PyResult<bool> {
        let mut arrays = Vec::with_capacity(self.arrays.len());
        for (handle, _) in &self.arrays {
            let a = handle.bind(py).try_borrow()?;
            if a.recording_root()
                .is_none_or(|(root, _)| root.host_view.active())
            {
                return Ok(false);
            }
            arrays.push(a);
        }
        let mut storage = Vec::with_capacity(arrays.len());
        for a in &arrays {
            storage.push(a.typed_storage()?);
        }
        let mut leases = Vec::with_capacity(arrays.len());
        for (b, (_, expected)) in storage.iter_mut().zip(&self.arrays) {
            match &mut **b {
                Storage::F64(x) if x.allocation_id() == Some(*expected) => {
                    leases.push(Lease::Values(x))
                }
                Storage::I32(x) if x.allocation_id() == Some(*expected) => {
                    leases.push(Lease::Index(x))
                }
                Storage::I64(x) if x.allocation_id() == Some(*expected) => {
                    leases.push(Lease::Counter(x))
                }
                _ => return Ok(false),
            }
        }
        if !self
            .sequence
            .replay(&mut leases, predicate)
            .map_err(value_error)?
        {
            return Ok(false);
        }
        for (a, (_, id)) in arrays.iter().zip(&self.arrays) {
            if self.sequence.writes(*id) {
                a.revision.set(a.revision.get().saturating_add(1));
            }
        }
        if profile::active() {
            let count = predicate.map_or(1, |(_, n)| n as u64);
            let members = ops
                .get(self.start..self.start + self.len)
                .expect("valid range");
            for (index, issued) in self.sequence.dispatch_profile().into_iter().enumerate() {
                let member = index.checked_sub(self.imports).and_then(|i| members.get(i));
                let (name, n) = match member {
                    Some(Op::Generated(cmd) | Op::Pair(_, _, cmd)) => {
                        (cmd.profile_name(), cmd.extent())
                    }
                    Some(Op::Fill(..)) => ("@fill", 0),
                    Some(Op::Copy(..)) => ("@copy", 0),
                    _ => ("@window", 0),
                };
                profile::sequence(name, n, count, issued, predicate.is_some());
            }
        }
        COUNTERS.with_borrow_mut(|c| {
            let count = predicate.map_or(1, |(_, n)| n as u64);
            c.sequence_replays += count;
            c.sequence_dispatches += self.sequence.dispatches() as u64 * count;
            // Count encoded dispatch slots, including predicated batches.
            // A stale lease or a capture without replay earns no savings.
            c.pointwise_replay_savings += self.sequence.pointwise_saved() as u64 * count;
        });
        Ok(true)
    }
}

fn arguments<'a, 'py>(py: Python<'py>, op: &'a Op) -> Vec<&'a Bound<'py, Array>> {
    match op {
        Op::Generated(cmd) | Op::Pair(_, _, cmd) => cmd
            .flat
            .iter()
            .filter_map(|value| value.bind(py).cast::<Array>().ok())
            .collect(),
        Op::Fill(dst, _) => vec![dst.bind(py)],
        Op::Copy(dst, src, ..) => vec![dst.bind(py), src.bind(py)],
        _ => vec![],
    }
}

fn memory(py: Python<'_>, op: &Op) -> PyResult<Option<Candidate>> {
    let dst = match op {
        Op::Fill(dst, _) | Op::Copy(dst, ..) => dst.bind(py).try_borrow()?,
        _ => return Ok(None),
    };
    if dst.gradient.is_some() || dst.dtype_name != "float64" || !vulkan_storage(&dst.target) {
        return Ok(None);
    }
    let data = dst.data()?;
    let Storage::F64(output) = &*data else {
        return Ok(None);
    };
    match op {
        Op::Fill(_, value) => {
            let scalar = match value {
                None => 0.,
                Some(v) => v.bind(py).extract::<f64>()?,
            };
            Ok(Candidate::fill(output, scalar))
        }
        Op::Copy(_, src, to, from, count) => {
            let src = src.bind(py).try_borrow()?;
            if src.gradient.is_some()
                || src.dtype_name != "float64"
                || src.target != dst.target
                || src.interval().overlaps(&dst.interval())
            {
                return Ok(None);
            }
            let data = src.data()?;
            let Storage::F64(input) = &*data else {
                return Ok(None);
            };
            Ok(Candidate::copy(
                input,
                output,
                *from,
                *to,
                count.unwrap_or(src.size()),
            ))
        }
        _ => Ok(None),
    }
}

fn compile(
    py: Python<'_>,
    ops: &[Op],
    start: usize,
    commands: Vec<Candidate>,
) -> PyResult<Option<Range>> {
    let len = commands.len();
    if len < MINIMUM {
        return Ok(None);
    }
    let mut largest = 1;
    let mut arrays = Vec::new();
    let mut seen = HashSet::new();
    let mut owners = HashSet::new();
    let mut windows = Vec::new();
    let mut snapshots = Vec::new();
    let mut imports = Vec::new();
    let mut exports = Vec::new();
    for op in &ops[start..start + len] {
        if let Op::Generated(cmd) | Op::Pair(_, _, cmd) = op {
            largest = largest.max(cmd.extent());
        }
        for handle in arguments(py, op) {
            let a = handle.try_borrow()?;
            let Some((root, snapshot)) = a.recording_root() else {
                return Ok(None);
            };
            if root.host_view.active()
                || !matches!(base(&a.dtype_name), "float64" | "int32" | "int64")
            {
                return Ok(None);
            }
            if seen.insert(Rc::as_ptr(&a.storage)) {
                if !owners.insert(Rc::as_ptr(&root.storage)) {
                    return Ok(None);
                }
                if snapshot {
                    let id = match &*a.data()? {
                        Storage::F64(x) => x.allocation_id(),
                        Storage::I32(x) => x.allocation_id(),
                        _ => None,
                    };
                    let Some(id) = id else {
                        return Ok(None);
                    };
                    snapshots.push(id);
                    arrays.push((handle.clone().unbind(), id));
                    continue;
                }
                if a.window.is_some() {
                    let data = a.data()?;
                    let Storage::F64(buffer) = &*data else {
                        return Ok(None);
                    };
                    let Some(scratch) = buffer.allocation_id() else {
                        return Ok(None);
                    };
                    let offset = a.recording_offset();
                    if offset == 0 {
                        windows.push((scratch, root.storage.clone()));
                    } else {
                        // The offset need not meet storage binding alignment.
                        // Transfer once per group on the same predicate as the
                        // body. Keep the parent exclusive until publication.
                        let parent = root.data()?;
                        let Storage::F64(parent) = &*parent else {
                            return Ok(None);
                        };
                        let n = a.size();
                        if !commands
                            .iter()
                            .find_map(|c| c.initializes(scratch))
                            .unwrap_or(false)
                        {
                            let Some(read) = Candidate::copy(parent, buffer, offset, 0, n) else {
                                return Ok(None);
                            };
                            imports.push(read);
                        }
                        if commands.iter().any(|c| c.writes(scratch)) {
                            let Some(write) = Candidate::copy(buffer, parent, 0, offset, n) else {
                                return Ok(None);
                            };
                            exports.push(write);
                        }
                        arrays.push((handle.clone().unbind(), scratch));
                    }
                }
                let id = match &*root.data()? {
                    Storage::F64(x) => x.allocation_id(),
                    Storage::I32(x) => x.allocation_id(),
                    Storage::I64(x) => x.allocation_id(),
                    _ => None,
                };
                let Some(id) = id else {
                    return Ok(None);
                };
                let owner = if let Some(parent) = a.allocation_root()? {
                    Py::new(py, parent)?
                } else {
                    handle.clone().unbind()
                };
                arrays.push((owner, id));
            }
        }
    }
    let mut storage = Vec::new();
    for (_, root) in &windows {
        storage.push(root.try_borrow().map_err(alias_error)?);
    }
    let mut prefixes = Vec::new();
    for ((key, _), root) in windows.iter().zip(&storage) {
        let Storage::F64(buffer) = &**root else {
            return Ok(None);
        };
        prefixes.push((*key, buffer));
    }
    let import_count = imports.len();
    imports.extend(commands);
    imports.extend(exports);
    let Some(sequence) = Sequence::record_prefixes(imports, &prefixes).map_err(value_error)? else {
        return Ok(None);
    };
    // A cached window cannot publish a write to the parent. Check the
    // complete use table, including integer flags and implicit outputs.
    for key in snapshots {
        if sequence.writes(key) {
            return Ok(None);
        }
    }
    COUNTERS.with_borrow_mut(|c| {
        c.sequence_captures += 1;
        c.pointwise_recorded_savings += sequence.pointwise_saved() as u64;
    });
    Ok(Some(Range {
        start,
        len,
        sequence,
        imports: import_count,
        largest,
        arrays,
    }))
}

impl Block {
    pub(super) fn gated(&self, py: Python<'_>, test: &Py<Array>, repeat: bool) -> PyResult<bool> {
        if trace::active() || std::env::var("GPU_EXECUTION_INDIRECT").as_deref() == Ok("off") {
            return Ok(false);
        }
        // A long run of skipped branches can reuse one host predicate.
        // Prefer indirect batching for complete loops. Explicit sequence
        // mode also allows isolated branches for adapter-specific trials.
        if !repeat && std::env::var("GPU_EXECUTION_SEQUENCES").as_deref() != Ok("on") {
            return Ok(false);
        }
        let Some(mut ranges) = self.cache.take() else {
            return Ok(false);
        };
        let mut launched = false;
        if let [range] = ranges.as_mut_slice() {
            if range.len == self.ops.len() {
                let a = test.bind(py).try_borrow()?;
                if a.window.is_none() && !a.host_view.active() {
                    let settings = match &*a.data()? {
                        Storage::I32(x) => {
                            let batch = if repeat {
                                indirect::batch_size(x.device(), range.largest)?
                            } else {
                                1
                            };
                            x.allocation_id().map(|id| (id, batch))
                        }
                        _ => None,
                    };
                    drop(a);
                    if let Some(settings) = settings {
                        launched = range.try_replay(py, &self.ops, Some(settings))?;
                    }
                }
            }
        }
        self.cache.replace(Some(ranges));
        if launched {
            COUNTERS.with_borrow_mut(|c| c.indirect_branches += 1);
        }
        Ok(launched)
    }

    pub(super) fn run(&self, py: Python<'_>) -> PyResult<()> {
        if trace::active() {
            return replay(py, &self.ops);
        }
        let Some(mut ranges) = self.cache.take() else {
            let mut commands = Vec::new();
            let mut ranges = Vec::new();
            let mut owners = std::collections::HashMap::new();
            let mut bindings = Vec::new();
            for (pos, op) in self.ops.iter().enumerate() {
                let observed = match op {
                    Op::Generated(cmd) | Op::Pair(_, _, cmd) => {
                        let observe = Observation::begin();
                        cmd.launch(py)?;
                        observe.finish()
                    }
                    _ => {
                        replay(py, std::slice::from_ref(op))?;
                        memory(py, op)?
                    }
                };
                // A change of view requires publication, even if the next
                // command uses the whole array. Cut the recording there
                // instead of discarding the certified ranges on both sides.
                // compile still rejects aliases within one command.
                bindings.clear();
                if observed.is_some() {
                    for handle in arguments(py, op) {
                        let a = handle.try_borrow()?;
                        if let Some((root, _)) = a.recording_root() {
                            bindings.push((Rc::as_ptr(&root.storage), Rc::as_ptr(&a.storage)));
                        }
                    }
                }
                let split = bindings.iter().any(|(owner, view)| {
                    owners.get(owner).is_some_and(|previous| previous != view)
                });
                if (split || observed.is_none()) && !commands.is_empty() {
                    if let Some(range) = compile(
                        py,
                        &self.ops,
                        pos - commands.len(),
                        std::mem::take(&mut commands),
                    )? {
                        ranges.push(range);
                    }
                    owners.clear();
                }
                if let Some(c) = observed {
                    owners.extend(bindings.iter().copied());
                    commands.push(c);
                }
            }
            if let Some(range) = compile(py, &self.ops, self.ops.len() - commands.len(), commands)?
            {
                ranges.push(range);
            }
            self.cache.replace(Some(ranges));
            return Ok(());
        };
        let mut next = 0;
        let mut valid = true;
        for range in &mut ranges {
            replay(py, &self.ops[next..range.start])?;
            next = range.start + range.len;
            if !range.try_replay(py, &self.ops, None)? {
                valid = false;
                COUNTERS.with_borrow_mut(|c| c.sequence_invalidations += 1);
                replay(py, &self.ops[range.start..next])?;
            }
        }
        replay(py, &self.ops[next..])?;
        if valid {
            self.cache.replace(Some(ranges));
        }
        Ok(())
    }
}

pub(super) fn group(ops: Vec<Op>) -> Plan {
    let mut plan = Vec::new();
    let mut run = Vec::new();
    fn flush(plan: &mut Vec<Op>, run: &mut Vec<Op>) {
        if run.len() >= MINIMUM {
            plan.push(Op::Block(Box::new(Block {
                ops: std::mem::take(run),
                cache: RefCell::default(),
            })));
        } else {
            plan.append(run);
        }
    }
    for op in ops {
        let recordable = match &op {
            Op::Generated(cmd) | Op::Pair(_, _, cmd) => cmd.can_record_sequence(),
            Op::Fill(..) | Op::Copy(..) => true,
            _ => false,
        };
        if recordable {
            run.push(op);
        } else {
            flush(&mut plan, &mut run);
            plan.push(op);
        }
    }
    flush(&mut plan, &mut run);
    plan.into()
}
