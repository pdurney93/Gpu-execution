// SPDX-License-Identifier: AGPL-3.0-only
//! Speculative replay of a bounded straight-line graph segment. All mutable
//! arrays have private GPU storage. The caller retains the original handles
//! and only receives validated results. No proof is acquired from a trial.
use super::*;
use gpu_execution::checked::CompletionSet;

struct Shadow {
    original: Py<Array>,
    trial: Py<Array>,
}

pub(super) struct Transaction {
    shadows: HashMap<usize, Shadow>,
    pub(super) reports: CompletionSet,
    pub(super) declined: bool,
}

fn key(array: &Array) -> usize {
    Rc::as_ptr(&array.storage) as usize
}

impl Command {
    pub(crate) fn accepts_trial(&self) -> bool {
        let p = &self.plan.plan;
        !self.reverse
            && (self.target.starts_with("vulkan") || self.target == "arc")
            && p.launch.snapshots.is_empty()
            && p.launch.append.is_none()
            && p.launch.ballot.is_none()
    }
}

impl Transaction {
    fn private(&mut self, py: Python<'_>, value: &Bound<'_, Array>) -> PyResult<bool> {
        let array = value.try_borrow()?;
        if array.host_view.active() || array.window.is_some() {
            return Ok(false);
        }
        let id = key(&array);
        if self.shadows.contains_key(&id) {
            return Ok(true);
        }
        let mut trial = array.reshaped(array.dims.clone())?;
        let copy = scratch(&*array.typed_storage()?)?;
        trial.storage = Rc::new(RefCell::new(copy));
        trial.revision = Rc::new(std::cell::Cell::new(0));
        self.shadows.insert(
            id,
            Shadow {
                original: value.clone().unbind(),
                trial: Py::new(py, trial)?,
            },
        );
        Ok(true)
    }

    pub(super) fn bind<'py>(
        &self,
        py: Python<'py>,
        flat: &mut [Bound<'py, PyAny>],
    ) -> PyResult<()> {
        for value in flat {
            let Ok(array) = value.cast::<Array>() else {
                continue;
            };
            let id = key(&*array.try_borrow()?);
            if let Some(copy) = self.shadows.get(&id) {
                *value = copy.trial.bind(py).clone().into_any();
            }
        }
        Ok(())
    }
}

/// End a trial before an incompatible rebind. In particular, a buffer
/// may be reused as scratch under a different scalar type in a later
/// kernel. That command must see the published bytes of the earlier one.
pub(crate) fn prefix(py: Python<'_>, commands: &[&Command]) -> PyResult<usize> {
    let mut layouts: HashMap<usize, PyRef<'_, Array>> = HashMap::new();
    for (position, command) in commands.iter().enumerate() {
        if command.target != commands[0].target {
            profile::boundary(&command.meta.key, "transaction_device");
            return Ok(position);
        }
        for (field, value) in command.plan.plan.arguments.iter().zip(&command.flat) {
            if !field.array {
                continue;
            }
            let array = value.bind(py).cast::<Array>()?.try_borrow()?;
            if array.window.is_some() {
                profile::boundary(&command.meta.key, "transaction_window");
                return Ok(position);
            }
            if array.host_view.active() {
                profile::boundary(&command.meta.key, "transaction_host_view");
                return Ok(position);
            }
            if let Some(original) = layouts.get(&key(&array)) {
                if original.dtype_name != array.dtype_name || original.dims != array.dims {
                    profile::boundary(&command.meta.key, "transaction_layout_change");
                    return Ok(position);
                }
            } else {
                layouts.insert(key(&array), array);
            }
        }
    }
    Ok(commands.len())
}

pub(crate) fn run(py: Python<'_>, commands: &[&Command]) -> PyResult<bool> {
    let Some(first) = commands.first() else {
        return Ok(false);
    };
    let device = open(&first.target)?;
    let mut batch = Transaction {
        reports: CompletionSet::new(&device, commands.len()).map_err(value_error)?,
        shadows: HashMap::new(),
        declined: false,
    };
    for &command in commands {
        if command.target != first.target || !command.accepts_trial() {
            return Ok(false);
        }
        for (field, value) in command.plan.plan.arguments.iter().zip(&command.flat) {
            if field.array
                && field.writable
                && !batch.private(py, value.bind(py).cast::<Array>()?)?
            {
                return Ok(false);
            }
        }
    }
    for &command in commands {
        command.run(py, &device, Some(&mut batch))?;
        if batch.declined {
            return Ok(false);
        }
    }
    if !batch.reports.finish().map_err(value_error)? {
        return Ok(false);
    }
    // Pre-borrow every destination before the first publication. Keep the
    // allocation identities used by the ordinary sequence and proof caches.
    let mut writers = Vec::with_capacity(batch.shadows.len());
    let mut sources = Vec::with_capacity(batch.shadows.len());
    for entry in batch.shadows.values() {
        writers.push(entry.original.bind(py).try_borrow()?);
        sources.push(entry.trial.bind(py).try_borrow()?);
    }
    let mut destinations = Vec::with_capacity(writers.len());
    for dst in &writers {
        destinations.push(dst.data_mut()?);
    }
    for (dst, src) in destinations.iter_mut().zip(&sources) {
        publish(dst, &*src.data()?)?;
    }
    Ok(true)
}
