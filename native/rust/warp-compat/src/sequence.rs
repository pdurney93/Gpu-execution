// SPDX-License-Identifier: AGPL-3.0-only
//! Compile only contiguous runs of certified dispatches. Host effects,
//! dynamic validation, window transfers and nested control split a run.
use super::*;
use gpu_execution::checked::{Candidate, Lease, Observation, Sequence};
use std::collections::HashSet;

const MINIMUM: usize = 6;

pub(super) struct Block {
    ops: Vec<Op>,
    cache: RefCell<Option<Vec<Range>>>,
}
struct Range {
    start: usize,
    len: usize,
    largest: usize,
    sequence: Sequence,
    arrays: Vec<(Py<Array>, usize)>,
}
impl Range {
    fn try_replay(&mut self, py: Python<'_>, predicate: Option<(usize, usize)>) -> PyResult<bool> {
        let mut arrays = Vec::with_capacity(self.arrays.len());
        for (handle, _) in &self.arrays {
            let a = handle.bind(py).try_borrow()?;
            if a.recording_root()
                .is_none_or(|root| root.host_view.active())
            {
                return Ok(false);
            }
            arrays.push(a);
        }
        let mut storage = Vec::with_capacity(arrays.len());
        for a in &arrays {
            storage.push(a.recording_root().unwrap().typed_storage()?);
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
                let root = a.recording_root().unwrap();
                root.revision.set(root.revision.get().saturating_add(1));
            }
        }
        COUNTERS.with_borrow_mut(|c| {
            let count = predicate.map_or(1, |(_, n)| n as u64);
            c.sequence_replays += count;
            c.sequence_dispatches += self.len as u64 * count;
        });
        Ok(true)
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
    for op in &ops[start..start + len] {
        let Op::Generated(cmd) = op else {
            return Ok(None);
        };
        largest = largest.max(cmd.extent());
        for value in &cmd.flat {
            let Ok(handle) = value.bind(py).cast::<Array>() else {
                continue;
            };
            let a = handle.try_borrow()?;
            let Some(root) = a.recording_root() else {
                return Ok(None);
            };
            if root.host_view.active() || !matches!(a.dtype_name.as_str(), "float64" | "int32") {
                return Ok(None);
            }
            if seen.insert(Rc::as_ptr(&a.storage)) {
                if !owners.insert(Rc::as_ptr(&root.storage)) {
                    return Ok(None);
                }
                if a.window.is_some() {
                    let data = a.data()?;
                    let Storage::F64(buffer) = &*data else {
                        return Ok(None);
                    };
                    let Some(scratch) = buffer.allocation_id() else {
                        return Ok(None);
                    };
                    windows.push((scratch, root.storage.clone()));
                }
                let id = match &*root.data()? {
                    Storage::F64(x) => x.allocation_id(),
                    Storage::I32(x) => x.allocation_id(),
                    _ => None,
                };
                let Some(id) = id else {
                    return Ok(None);
                };
                arrays.push((handle.clone().unbind(), id));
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
    let Some(sequence) = Sequence::record_prefixes(commands, &prefixes).map_err(value_error)?
    else {
        return Ok(None);
    };
    COUNTERS.with_borrow_mut(|c| c.sequence_captures += 1);
    Ok(Some(Range {
        start,
        len,
        sequence,
        largest,
        arrays,
    }))
}

impl Block {
    pub(super) fn gated(&self, py: Python<'_>, test: &Py<Array>, repeat: bool) -> PyResult<bool> {
        if trace::active() || std::env::var("GPU_EXECUTION_INDIRECT").as_deref() == Ok("off") {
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
                        Storage::I32(x) => x.allocation_id().map(|id| {
                            let batch = if repeat {
                                x.device().indirect_batch(range.largest).clamp(1, 64)
                            } else {
                                1
                            };
                            (id, batch)
                        }),
                        _ => None,
                    };
                    drop(a);
                    if let Some(settings) = settings {
                        launched = range.try_replay(py, Some(settings))?;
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
            for (pos, op) in self.ops.iter().enumerate() {
                let Op::Generated(cmd) = op else {
                    unreachable!()
                };
                let observe = Observation::begin();
                cmd.launch(py)?;
                if let Some(c) = observe.finish() {
                    commands.push(c);
                } else if !commands.is_empty() {
                    if let Some(range) = compile(
                        py,
                        &self.ops,
                        pos - commands.len(),
                        std::mem::take(&mut commands),
                    )? {
                        ranges.push(range);
                    }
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
            if !range.try_replay(py, None)? {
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
        if matches!(&op, Op::Generated(cmd) if cmd.can_record_sequence()) {
            run.push(op);
        } else {
            flush(&mut plan, &mut run);
            plan.push(op);
        }
    }
    flush(&mut plan, &mut run);
    plan.into()
}
