// SPDX-License-Identifier: AGPL-3.0-only
//! Read-only leases for repeated device uploads. Store the actual bits,
//! including signed zeros and NaN payloads, to prevent collisions.
//! Retained storage shares the normal scratch eviction and byte limits.
use super::*;
use std::ops::Deref;

pub(crate) trait Exact: Element {
    fn identical(a: &[Self], b: &[Self]) -> bool;
}
impl Exact for u32 {
    fn identical(a: &[Self], b: &[Self]) -> bool {
        a == b
    }
}
impl Exact for f64 {
    fn identical(a: &[Self], b: &[Self]) -> bool {
        a.len() == b.len()
            && a.iter()
                .copied()
                .map(f64::to_bits)
                .eq(b.iter().copied().map(f64::to_bits))
    }
}

// Deliberately different from the type used by scratch_empty. This
// prevents a mutable scratch lease from recycling a retained image.
struct Image<T: Element> {
    storage: Storage<T>,
    values: Vec<T>,
}

pub(crate) struct Resident<T: Element> {
    buffer: Buffer<T>,
    values: Vec<T>,
}
impl<T: Element> Deref for Resident<T> {
    type Target = Buffer<T>;
    fn deref(&self) -> &Buffer<T> {
        &self.buffer
    }
}
impl Device {
    pub(crate) fn resident<T: Exact>(&self, values: &[T]) -> Result<Resident<T>> {
        let lookup = super::time_host(&self.0.metrics.parameter_lookup_ns);
        let bytes = std::mem::size_of_val(values);
        if let Ok(mut pool) = self.0.pool.lock() {
            for i in (0..pool.cached.len()).rev() {
                let entry = &pool.cached[i];
                if entry.bytes != bytes {
                    continue;
                }
                let Some(image) = entry.storage.downcast_ref::<Image<T>>() else {
                    continue;
                };
                if !T::identical(&image.values, values) {
                    continue;
                }
                let entry = pool.cached.remove(i);
                pool.total -= bytes;
                self.0.metrics.scratch_hits.fetch_add(1, Relaxed);
                self.0.metrics.resident_hits.fetch_add(1, Relaxed);
                let Ok(image) = entry.storage.downcast::<Image<T>>() else {
                    unreachable!()
                };
                return Ok(Resident {
                    buffer: Buffer {
                        owner: self.clone(),
                        len: values.len(),
                        storage: image.storage,
                        recycle: false,
                        index_cache: Default::default(),
                        shape: vec![],
                    },
                    values: image.values,
                });
            }
        }
        self.0.metrics.resident_misses.fetch_add(1, Relaxed);
        drop(lookup);
        let _upload = super::time_host(&self.0.metrics.parameter_upload_ns);
        let buffer = self.upload(values)?;
        Ok(Resident {
            buffer,
            values: values.to_vec(),
        })
    }
}
impl<T: Element> Drop for Resident<T> {
    fn drop(&mut self) {
        let b = &mut self.buffer;
        let bytes = b.len * size_of::<T>();
        if let Ok(mut pool) = b.owner.0.pool.lock() {
            if pool.admit(bytes, &b.owner.0.metrics) {
                let image = Image {
                    storage: std::mem::replace(&mut b.storage, Storage::Cpu(Vec::new())),
                    values: std::mem::take(&mut self.values),
                };
                // The pool now accounts for these bytes.
                b.len = 0;
                pool.cached.push(Entry {
                    bytes,
                    storage: Box::new(image),
                });
                pool.total += bytes;
            }
        }
    }
}
