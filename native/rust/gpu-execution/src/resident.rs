// SPDX-License-Identifier: AGPL-3.0-only
//! Opaque handles are resolved before submission. A kernel receives only a
//! bounded offset into its immutable device input, never an address.
use crate::{checked::Array, Buffer, Device, Result};
use std::{
    cell::RefCell,
    collections::HashMap,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

type Bank = Rc<Buffer<f64>>;
thread_local! {
    static BANKS: RefCell<HashMap<u64, Bank>> = RefCell::new(HashMap::new());
}

pub struct Resident(u64, std::marker::PhantomData<Rc<()>>);

impl Drop for Resident {
    fn drop(&mut self) {
        let _ = BANKS.try_with(|banks| banks.borrow_mut().remove(&self.0));
    }
}

impl Resident {
    pub fn id(&self) -> u64 {
        self.0
    }

    fn save(data: Buffer<f64>) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1u64 << 63);
        let id = NEXT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| "exhausted geometry handles")?;
        BANKS.with(|banks| banks.borrow_mut().insert(id, Rc::new(data)));
        Ok(Self(id, std::marker::PhantomData))
    }

    pub fn grid(points: &Buffer<f32>, dims: [i32; 3], width: f32) -> Result<Self> {
        let rows = crate::neighbours::warp_cells(points, dims, width)?;
        let device = points.device();
        let header = [
            1.,
            (points.len() / 3) as f64,
            dims[0] as f64,
            dims[1] as f64,
            dims[2] as f64,
            (1.0f32 / width) as f64,
            rows.offsets().len() as f64,
        ];
        let mut bank = device.empty::<f64>(7 + rows.offsets().len() + rows.members().len())?;
        bank.copy_from(&device.upload(&header)?, 0, 0, 7)?;
        rows.offsets().snapshot(&mut bank, 7)?;
        rows.members().snapshot(&mut bank, 7 + rows.offsets().len())?;
        Self::save(bank)
    }

    pub fn mesh(points: &Buffer<f32>, indices: &Buffer<i32>) -> Result<Self> {
        let device = points.device();
        if points.is_empty()
            || indices.is_empty()
            || !points.len().is_multiple_of(3)
            || !indices.len().is_multiple_of(3)
            || points.len() + indices.len() > i32::MAX as usize - 7
        {
            return Err("invalid triangle storage".into());
        }
        indices.check(device, 0, false, "triangles")?;
        if !indices.is_empty() {
            indices.validate_indices(device, indices.len(), points.len() / 3, false)?;
        }
        let header = [
            2.,
            (indices.len() / 3) as f64,
            points.len() as f64,
            0.,
            0.,
            0.,
            0.,
        ];
        let mut bank = device.empty::<f64>(7 + points.len() + indices.len())?;
        bank.copy_from(&device.upload(&header)?, 0, 0, 7)?;
        indices.snapshot(&mut bank, 7)?;
        points.snapshot(&mut bank, 7 + indices.len())?;
        Self::save(bank)
    }
}

pub(crate) fn lookup(device: &Device, id: u64) -> Result<Bank> {
    let bank = BANKS
        .with(|banks| banks.borrow().get(&id).cloned())
        .ok_or("invalid or stale device geometry")?;
    if !device.same_session(bank.device()) {
        return Err("foreign geometry handle".into());
    }
    Ok(bank)
}

#[path = "resident_volume.rs"]
mod volume;
