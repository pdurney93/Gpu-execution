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
        let block = i / BLOCK;
        if self.touched[block] == 0 {
            let start = block * BLOCK;
            let end = start.saturating_add(BLOCK).min(self.len());
            self.original[start..end].copy_from_slice(&self.data[start..end]);
            self.touched[block] = 1;
        }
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
#[cfg(test)]
mod tests {
    use super::*;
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
            log[1] = 7;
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
