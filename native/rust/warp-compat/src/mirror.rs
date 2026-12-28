// SPDX-License-Identifier: AGPL-3.0-only
//! A CPU array may be viewed through NumPy. Borrowed storage always
//! stays live. An owning mirror created here can retire after its last
//! external view disappears and the final edits have been imported.
use super::*;

// Windows of a single mirror use allocation-relative interval checks.
// Distinct mirrors can still share bytes through copy=False wrappers.
pub(super) fn overlap(py: Python<'_>, a: &Py<PyAny>, b: &Py<PyAny>) -> PyResult<bool> {
    if a.as_ptr() == b.as_ptr() {
        return Ok(false);
    }
    py.import("numpy")?
        .call_method1("shares_memory", (a.bind(py), b.bind(py)))?
        .is_truthy()
}

#[derive(Default)]
pub(super) struct Mirror {
    pub(super) staging: bool,
    current: RefCell<Option<Entry>>,
}

struct Entry {
    owner: Py<PyAny>,
    private: bool,
}

impl Mirror {
    pub(super) fn get(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        let entry = self.current.borrow();
        Some(entry.as_ref()?.owner.clone_ref(py))
    }

    #[cfg(feature = "vulkan")]
    pub(super) fn active(&self) -> bool {
        self.current.borrow().is_some()
    }

    pub(super) fn set(&self, owner: Py<PyAny>, private: bool) -> PyResult<()> {
        let mut entry = self.current.borrow_mut();
        if entry.is_some() {
            return Err(value_error("host view already initialized"));
        }
        *entry = Some(Entry { owner, private });
        Ok(())
    }

    pub(super) fn imported(&self, py: Python<'_>, view: Py<PyAny>) {
        let mut current = self.current.borrow_mut();
        let Some(entry) = current.as_ref() else {
            return;
        };
        if !entry.private || entry.owner.as_ptr() != view.as_ptr() {
            return;
        }
        // The local reference and our slot must be the only owners.
        // Every exported ndarray, descendant slice and memoryview
        // retains this allocation. Never apply this test to a view
        // into someone else's allocation, including copy=False.
        // Use the safe wrapper while supporting PyO3 0.29. Calling
        // Py_REFCNT directly would require unsafe FFI in this crate.
        #[allow(deprecated)]
        let references = entry.owner.get_refcnt(py);
        if references == 2 {
            let retired = current.take();
            // Weakref callbacks may enter Python again.
            drop(current);
            drop(retired);
        }
    }
}

// Reference counts are not an exclusivity test on free-threaded
// interpreters. Other interpreters keep the ordinary persistent mirror.
pub(super) fn can_retire(py: Python<'_>) -> PyResult<bool> {
    let sys = py.import("sys")?;
    if sys
        .getattr("implementation")?
        .getattr("name")?
        .extract::<String>()?
        != "cpython"
    {
        return Ok(false);
    }
    let flags = sys.getattr("abiflags")?.extract::<String>()?;
    Ok(!flags.contains('t'))
}
