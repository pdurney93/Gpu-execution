// SPDX-License-Identifier: AGPL-3.0-only
//! Rollback for irregular CPU writes. Save a contiguous block only on
//! its first write. Repeated and dense stores have bounded memory use.
//! The destination is exclusively borrowed until rollback or commit.
use super::{Buffer, Device, Result};
use crate::{Element, Target};
use std::ops::{Index, IndexMut};

const BLOCK: usize = 128;

#[doc(hidden)]
pub struct UndoStorage<T: Element> {
    original: Buffer<T>,
    touched: Buffer<i32>,
}

impl<T: Element> UndoStorage<T> {
    pub fn new(device: &Device, len: usize) -> Result<Self> {
        if device.target() != Target::Cpu {
            return Err("write journal requires CPU storage".into());
        }
        Ok(Self {
            original: device.scratch_empty(len)?,
            touched: device.scratch_empty(len.div_ceil(BLOCK))?,
        })
    }

    pub fn begin<'a>(&'a mut self, data: &'a mut [T]) -> Journal<'a, T> {
        assert_eq!(self.original.len(), data.len());
        let touched = self.touched.host_mut();
        touched.fill(0);
        Journal {
            data,
            original: self.original.host_mut(),
            touched,
            committed: false,
        }
    }
}

#[doc(hidden)]
pub struct Journal<'a, T: Copy> {
    data: &'a mut [T],
    original: &'a mut [T],
    touched: &'a mut [i32],
    committed: bool,
}

impl<T: Copy> Journal<'_, T> {
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn commit(mut self) {
        self.committed = true;
    }
}
impl<T: Copy> Journal<'_, T> {
    // Generated single-worker ranges may use this interface on
    // non-reduction outputs. There are no peer claims. Keep the
    // original owner check and the undo log on the first store.
    #[inline]
    pub fn read(&self, i: usize, owner: i32) -> Option<T> {
        if owner == 1 {
            self.data.get(i).copied()
        } else {
            None
        }
    }
    #[inline]
    pub fn write(&mut self, i: usize, owner: i32, value: T) -> bool {
        if owner != 1 || i >= self.len() {
            return false;
        }
        self[i] = value;
        true
    }

    #[inline]
    pub fn read_record<const N: usize>(&self, start: usize) -> Option<[T; N]> {
        self.data.get(start..)?.first_chunk().copied()
    }

    // A record can straddle a journal boundary. Save every affected
    // block before writing any lane, including on a partial last block.
    #[inline]
    pub fn write_record<const N: usize>(&mut self, start: usize, record: [T; N]) -> bool {
        let Some(end) = start.checked_add(N) else {
            return false;
        };
        if N == 0 || N > BLOCK || end > self.len() {
            return false;
        }
        self.save(start);
        if start / BLOCK != (end - 1) / BLOCK {
            self.save(end - 1);
        }
        self.data[start..end].copy_from_slice(&record);
        true
    }

    #[inline]
    fn save(&mut self, i: usize) -> Option<std::ops::Range<usize>> {
        let block = i / BLOCK;
        if self.touched[block] != 0 {
            return None;
        }
        let start = block * BLOCK;
        let end = start.saturating_add(BLOCK).min(self.len());
        self.original[start..end].copy_from_slice(&self.data[start..end]);
        self.touched[block] = 1;
        Some(start..end)
    }
}
impl<T: Copy> Index<usize> for Journal<'_, T> {
    type Output = T;
    #[inline]
    fn index(&self, i: usize) -> &T {
        &self.data[i]
    }
}
impl<T: Copy> IndexMut<usize> for Journal<'_, T> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut T {
        self.save(i);
        &mut self.data[i]
    }
}
impl<T: Copy> Drop for Journal<'_, T> {
    fn drop(&mut self) {
        if !self.committed {
            for ((dst, src), &touched) in self
                .data
                .chunks_mut(BLOCK)
                .zip(self.original.chunks(BLOCK))
                .zip(self.touched.iter())
            {
                if touched != 0 {
                    dst.copy_from_slice(src);
                }
            }
        }
    }
}
/// A sparse typed output uses the same reader and writer tags as a
/// regular checked launch. Initialize tags and save values only where
/// a worker accesses the output. Scratch allocation remains bounded.
#[doc(hidden)]
pub struct SparseStorage<T: Element = f64> {
    undo: UndoStorage<T>,
    tags: Buffer<i32>,
}
impl<T: Element> SparseStorage<T> {
    pub fn new(device: &Device, len: usize) -> Result<Self> {
        Ok(Self {
            undo: UndoStorage::new(device, len)?,
            tags: device.scratch_empty(len)?,
        })
    }
    pub fn begin<'a>(&'a mut self, data: &'a mut [T]) -> SparseOutput<'a, T> {
        SparseOutput {
            journal: self.undo.begin(data),
            tags: self.tags.host_mut(),
        }
    }
}
#[doc(hidden)]
pub struct SparseOutput<'a, T: Copy = f64> {
    journal: Journal<'a, T>,
    tags: &'a mut [i32],
}
impl<T: Copy> SparseOutput<'_, T> {
    pub fn len(&self) -> usize {
        self.journal.len()
    }
    pub fn is_empty(&self) -> bool {
        self.journal.is_empty()
    }
    pub fn commit(self) {
        self.journal.commit();
    }
    #[inline]
    fn prepare(&mut self, i: usize) {
        if let Some(block) = self.journal.save(i) {
            self.tags[block].fill(super::machine::UNTOUCHED);
        }
    }
    #[inline]
    pub fn read(&mut self, i: usize, owner: i32) -> Option<T> {
        self.prepare(i);
        if super::machine::cpu::claim_read(self.tags, i, owner) != 0 {
            return None;
        }
        Some(self.journal.data[i])
    }
    #[inline]
    pub fn write(&mut self, i: usize, owner: i32, value: T) -> bool {
        self.prepare(i);
        if super::machine::cpu::claim_write(self.tags, i, owner) != 0 {
            return false;
        }
        self.journal.data[i] = value;
        true
    }
}
impl SparseOutput<'_, f64> {
    // Only the same reduction may access this location. No ordinary
    // read can observe a partial sum. Workers and contributions execute
    // in packet order, so direct accumulation preserves host rounding.
    #[inline]
    pub fn reduce(&mut self, i: usize, token: i32, value: f64) -> bool {
        self.prepare(i);
        let prior = self.tags[i];
        if prior != super::machine::UNTOUCHED && prior != token {
            return false;
        }
        self.tags[i] = token;
        let old = self.journal.data[i];
        self.journal.data[i] = match token {
            execution_ir::SUM => old + value,
            execution_ir::MINIMUM => old.min(value),
            execution_ir::MAXIMUM => old.max(value),
            _ => return false,
        };
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn record_crosses_partial_block_and_rolls_back() {
        let mut data = [3; BLOCK + 2];
        let mut old = [-1; BLOCK + 2];
        let mut flags = [0; 2];
        {
            let mut log = Journal {
                data: &mut data,
                original: &mut old,
                touched: &mut flags,
                committed: false,
            };
            assert!(!log.write_record(usize::MAX, [1, 2, 3]));
            assert!(!log.write_record(0, [0; BLOCK + 1]));
            assert!(!log.write_record(BLOCK, [1, 2, 3]));
            assert_eq!(log.read_record::<3>(BLOCK), None);
            assert_eq!(log.read_record::<3>(BLOCK - 1), Some([3; 3]));
            assert!(log.write_record(BLOCK - 1, [7, 8, 9]));
            assert_eq!(log.read_record::<3>(BLOCK - 1), Some([7, 8, 9]));
        }
        assert_eq!(flags, [1, 1]);
        assert_eq!(data, [3; BLOCK + 2]);
    }

    #[test]
    fn partial_block_repeated_writes_and_reuse() {
        let mut data = [3; BLOCK * 3 + 1];
        let mut old = [-2; BLOCK * 3 + 1];
        let mut flags = [0; 4];
        for commit in [false, true] {
            flags.fill(0);
            let mut log = Journal {
                data: &mut data,
                original: &mut old,
                touched: &mut flags,
                committed: false,
            };
            assert_eq!(log.read(0, 1), Some(3));
            assert_eq!(log.read(0, 2), None);
            assert!(!log.write(1, 2, 11));
            assert!(!log.write(log.len(), 1, 11));
            assert!(log.write(1, 1, 7));
            log[1] += 2;
            log[BLOCK - 1] = 4;
            log[BLOCK * 3] = -5;
            assert_eq!(log[1], 9);
            if commit {
                log.commit();
            } else {
                drop(log);
            }
            assert_eq!(flags, [1, 0, 0, 1]);
            assert_eq!(data[1], if commit { 9 } else { 3 });
            assert_eq!(data[BLOCK * 3], if commit { -5 } else { 3 });
            assert!(data[BLOCK..BLOCK * 3].iter().all(|&v| v == 3));
        }
    }
}
