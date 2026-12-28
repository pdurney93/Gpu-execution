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
    sequence: Sequence,
    arrays: Vec<(Py<Array>, usize)>,
}
impl Range {
    fn try_replay(&self, py: Python<'_>) -> PyResult<bool> {
        let mut arrays = Vec::with_capacity(self.arrays.len());
        for (handle, _) in &self.arrays {
            let a = handle.bind(py).try_borrow()?;
            if a.window.is_some() || a.host_view.active() {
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
                _ => return Ok(false),
            }
        }
        if !self.sequence.replay(&mut leases).map_err(value_error)? {
            return Ok(false);
        }
        for a in &arrays {
            if a.dtype_name == "float64" {
                a.revision.set(a.revision.get().saturating_add(1));
            }
        }
        COUNTERS.with_borrow_mut(|c| {
            c.sequence_replays += 1;
            c.sequence_dispatches += self.len as u64;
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
    let mut arrays = Vec::new();
    let mut seen = HashSet::new();
    for op in &ops[start..start + len] {
        let Op::Generated(cmd) = op else {
            return Ok(None);
        };
        for value in &cmd.flat {
            let Ok(handle) = value.bind(py).cast::<Array>() else {
                continue;
            };
            let a = handle.try_borrow()?;
            if a.window.is_some()
                || a.host_view.active()
                || !matches!(a.dtype_name.as_str(), "float64" | "int32")
            {
                return Ok(None);
            }
            if seen.insert(Rc::as_ptr(&a.storage)) {
                let id = match &*a.data()? {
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
    let Some(sequence) = Sequence::record(commands).map_err(value_error)? else {
        return Ok(None);
    };
    COUNTERS.with_borrow_mut(|c| c.sequence_captures += 1);
    Ok(Some(Range {
        start,
        len,
        sequence,
        arrays,
    }))
}

impl Block {
    pub(super) fn run(&self, py: Python<'_>) -> PyResult<()> {
        if trace::active() {
            return replay(py, &self.ops);
        }
        let Some(ranges) = self.cache.take() else {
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
        for range in &ranges {
            replay(py, &self.ops[next..range.start])?;
            next = range.start + range.len;
            if !range.try_replay(py)? {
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
