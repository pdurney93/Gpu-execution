// SPDX-License-Identifier: AGPL-3.0-only
//! Recognize a recurrent flag and floating-point value in the Python host.
//! A pair predicts only which buffers to read. Values never survive a
//! mutable borrow, including through a different array over the same storage.
use super::{Array, Storage};
use gpu_execution::{tuning::Precision, Buffer, Element, Result};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

type Slot = Weak<RefCell<Storage>>;

#[derive(Default)]
enum State {
    #[default]
    Empty,
    Flag(Slot),
    Pair(Slot, Slot),
    Ready(Slot, Slot, Vec<u8>),
}

// Arrays are unsendable. Weak storage references neither own Python
// objects nor prolong buffer lifetimes, and prevent address reuse.
thread_local! {
    static STATE: Cell<State> = const { Cell::new(State::Empty) };
    static OVERRIDE: Cell<Option<bool>> = Cell::new(match std::env::var("GPU_EXECUTION_PAIRED_READS").as_deref() {
        Ok("on") => Some(true),
        Ok("off") => Some(false),
        _ => None,
    });
}

pub(super) fn invalidate() {
    if let pair @ State::Pair(..) = STATE.take() {
        STATE.set(pair);
    }
}

fn read_two<T: Element + bytemuck::Pod>(
    flag: &Buffer<i32>,
    value: &Buffer<T>,
    precision: Precision,
) -> Result<Option<(i32, Vec<u8>)>> {
    let d = flag.device();
    if !d.same_session(value.device()) || flag.len() != 1 || value.len() != 1 {
        return Ok(None);
    }
    if !OVERRIDE
        .get()
        .unwrap_or_else(|| d.pair_scalar_reads(precision))
    {
        return Ok(None);
    }
    let (x, y) = flag.read_scalar_pair(value)?;
    Ok(Some((x, bytemuck::bytes_of(&y).to_vec())))
}

fn predict(flag: &Buffer<i32>, other: &Slot) -> Result<Option<(i32, Vec<u8>)>> {
    let Some(other) = other.upgrade() else {
        return Ok(None);
    };
    let Ok(storage) = other.try_borrow() else {
        return Ok(None);
    };
    match &*storage {
        Storage::F32(v) => read_two(flag, v, Precision::F32),
        Storage::F64(v) => read_two(flag, v, Precision::F64),
        _ => Ok(None),
    }
}

pub(super) fn snapshot(array: &Array, data: &Storage) -> Result<Option<Vec<u8>>> {
    if array.window.is_some()
        || !array.dims.iter().all(|&n| n == 1)
        || !(array.target.starts_with("vulkan") || array.target == "arc")
        || super::width(&array.dtype_name) != 1
        || OVERRIDE.get() == Some(false)
    {
        return Ok(None);
    }
    let this = Rc::downgrade(&array.storage);
    let next = match (STATE.take(), data) {
        (State::Ready(a, b, bytes), _) if b.ptr_eq(&this) => {
            STATE.set(State::Pair(a, b));
            return Ok(Some(bytes));
        }
        (State::Flag(a), Storage::F32(_) | Storage::F64(_)) => State::Pair(a, this),
        (State::Pair(a, b), Storage::I32(flag)) if a.ptr_eq(&this) => {
            if let Some((first, second)) = predict(flag, &b)? {
                STATE.set(State::Ready(a, b, second));
                return Ok(Some(first.to_ne_bytes().to_vec()));
            }
            State::Flag(this)
        }
        (_, Storage::I32(_)) => State::Flag(this),
        _ => State::Empty,
    };
    STATE.set(next);
    Ok(None)
}
